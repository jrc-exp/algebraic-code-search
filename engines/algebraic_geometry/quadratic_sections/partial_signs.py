"""Reoptimize every circle sign and short tail after choosing a partial orbit."""
import argparse
from collections import Counter
from functools import cache
import hashlib
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from audit import HERE, enumerate_words
from compare import consequences
from cyclic_constituents import new_floors
from extend import space
from joint_signs import control, search
from run import EXP, LOG, combine, trace


TR=[trace(x,8) for x in EXP]
REPS=[(u,a) for u in EXP[:15] for a in range(256)]+[(0,a) for a in EXP[:15]]


@cache
def term(coef,exponent,circle,phase):
    if not coef: return 0
    return sum(TR[(LOG[coef]+phase+exponent*(circle+15*j))%255]<<j for j in range(17))


@cache
def patterns(circle,phase):
    return [term(u,1,circle,0)^term(a,127,circle,phase) for u,a in REPS]


def core(full,circle,phase,subset):
    groups=[(j,0,131071) for j in full]+[(circle,phase,subset)]
    rows=[0]*16
    blocks=[]
    n=0
    for j,q,mask in groups:
        pos=[s for s in range(17) if mask>>s&1]
        for i in range(16):
            v=term(1<<(i%8),1 if i<8 else 127,j,0 if i<8 else q)
            rows[i]|=sum(((v>>s)&1)<<(n+h) for h,s in enumerate(pos))
        blocks.append(((1<<len(pos))-1)<<n)
        n+=len(pos)
    return n,rows,blocks


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cost-solver",type=Path,required=True)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--budget",type=int,default=200000)
    cli.add_argument("--max-tail",type=int,default=6)
    cli.add_argument("--max-rank",type=int,default=5)
    cli.add_argument("--all-frontiers",action="store_true")
    cli.add_argument("sources",nargs="+")
    args=cli.parse_args()
    control(args.solver.resolve())
    grassl,local=new_floors()
    for c in json.loads((HERE/"partial_cells.json").read_text())["cells"]:
        local.append((c["n"],c["k"],c["d"]))
    @cache
    def goal(n,k):
        return 1+max(grassl[n,k][0],consequences(local,n,k))
    domains={}
    for source in args.sources:
        data=json.loads((HERE/source).read_text())
        for index,c in enumerate(data["frontier" if args.all_frontiers else "cells"]):
            q=c["recipe"]
            full=tuple(j for j in range(15) if q["parent_mask"]>>j&1 and j!=q["removed"])
            subset=q["subset"]
            if not (0<subset<131071): continue
            # Simultaneously rotating all full circles preserves them and sends any
            # rotation of the partial mask to the same code up to row relabeling.
            subset=min(((subset<<j)|(subset>>(17-j)))&131071 for j in range(17))
            domains.setdefault((full,q["added"],q["phase"],subset),(source,index))
    if not domains: raise ValueError("no partial domains in sources")
    checks=Counter()
    reports=[]
    cells={}
    digest=hashlib.sha256()
    full_data={}
    with TemporaryDirectory() as tmp:
        src,dst=Path(tmp)/"orbit.bin",Path(tmp)/"cost.bin"
        for ix,((full,circle,phase,subset),origin) in enumerate(domains.items()):
            if full not in full_data:
                block_weights=[[w.bit_count() for w in patterns(j,0)] for j in full]
                full_data[full]=b"".join(bytes(p) for p in zip(*block_weights,strict=True))
            src.write_bytes(struct.pack("<III",len(full),len(REPS),subset)+full_data[full]+
                            struct.pack(f"<{len(REPS)}I",*patterns(circle,phase)))
            subprocess.run([args.cost_solver.resolve(),src,dst],check=True,stderr=subprocess.DEVNULL)
            table=dst.read_bytes()
            assert len(table)==1<<(len(full)+1)
            digest.update(table)
            n,rows,blocks=core(full,circle,phase,subset)
            if ix%16==0:
                words=space(rows)
                for sign in (0,1,1<<len(full),0x345%len(table)):
                    offset=combine(blocks,sign)
                    assert table[sign]==min((w^offset).bit_count() for w in (words if sign else words[1:]))
            record=dict(full=full,circle=circle,phase=phase,subset=subset,source=origin,n=n,
                        core_distance=table[0],table_sha256=hashlib.sha256(table).hexdigest(),limited=[])
            jobs=[]
            for r in range(1,min(args.max_rank,len(blocks))+1):
                for t in range(args.max_tail+1):
                    target=goal(n+t,16+r)
                    if target>table[0] or target>17*grassl[len(blocks),r][1]+t:
                        checks["upper_bound_rejections"]+=1
                        continue
                    # All 2^r sign vectors must have cost >= target-t.
                    if sum(v>=target-t for v in table)<1<<r:
                        checks["cardinality_rejections"]+=1
                        continue
                    jobs.append((r,t,target))
            answers=search(args.solver.resolve(),list(table),jobs,args.budget) if jobs else []
            for (r,t,target),(status,probes,_,hit) in zip(jobs,answers,strict=True):
                checks["probes"]+=probes
                checks[{0:"excluded",1:"found",-1:"limited"}[status]]+=1
                if status<0: record["limited"].append([r,t,target])
                if hit is None: continue
                key=n+t,16+r
                if key in cells and cells[key]["d"]>=hit["d"]: continue
                signs=[combine(blocks,s) | sum(((c>>j)&1)<<(n+i) for i,c in enumerate(hit["tail"]))
                       for j,s in enumerate(hit["basis"])]
                data,_=enumerate_words(rows+signs,n+t)
                assert data["d"]==hit["d"] and data["k"]==16+r and data["d"]>=target
                cells[key]=dict(**data,recipe=dict(domain=ix,**hit),floor=target-1)
            reports.append(record)
    report=dict(sources=args.sources,all_frontiers=args.all_frontiers,budget=args.budget,max_rank=args.max_rank,
                max_tail=args.max_tail,domains=reports,table_sha256=digest.hexdigest(),checks=checks,
                cells=[cells[k] for k in sorted(cells)])
    tag=hashlib.sha256("\n".join(args.sources).encode()).hexdigest()[:12]
    path=HERE/f"partial_signs_{tag}_{int(args.all_frontiers)}_{args.max_rank}_{args.max_tail}_{args.budget}.json"
    path.write_text(json.dumps(report,indent=1)+"\n")
    print(path.name,len(reports),"domains",checks,[(n,k,c["d"]) for (n,k),c in sorted(cells.items())],flush=True)


if __name__=="__main__":
    main()
