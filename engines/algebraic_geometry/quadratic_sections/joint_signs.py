"""Jointly choose linear signs on circles and on short appended coordinates."""
import argparse
from array import array
from collections import Counter
import itertools
import json
from pathlib import Path
import struct
import subprocess

from audit import HERE,ROOT,enumerate_words
from circle_outer import translate_tables
from compare import consequences,local_records
from extend import space
from run import EXP,combine,domains,generator


def batch_search(exe, cases, budget):
    lines=[]
    for table,requests in cases:
        bits=len(table).bit_length()-1
        lines.extend([f"{bits} {len(requests)} {budget}"," ".join(map(str,table))])
        lines.extend(f"{r} {t} {goal}" for r,t,goal in requests)
    raw=subprocess.check_output([str(exe)],input="\n".join(lines)+"\n",text=True,
                                stderr=subprocess.DEVNULL)
    output=iter(raw.splitlines())
    batches=[]
    for table,requests in cases:
        result=[]
        for r,t,goal in requests:
            status,probes,patterns,*certificate=map(int,next(output).split())
            hit=None
            if status==1:
                assert len(certificate)==r+t
                basis,tail=certificate[:r],certificate[r:]
                signs=space(basis)
                assert len(set(signs))==1<<r
                d=min(table[s]+sum((c&m).bit_count()%2 for c in tail) for m,s in enumerate(signs))
                assert d>=goal
                hit=dict(basis=basis,tail=tail,d=d)
            result.append((status,probes,patterns,hit))
        batches.append(result)
    assert next(output,None) is None
    return batches


def search(exe, table, requests, budget):
    return batch_search(exe,[(table,requests)],budget)[0]


def control(exe):
    table=[12,7,6,9,5,8,7,4]
    requests=[(2,t,d) for t in (0,1,2) for d in (7,8,9,10)]
    answers=search(exe,table,requests,1000000)
    for (r,t,d),(status,_,_,_) in zip(requests,answers):
        possible=any(min(table[s]+sum((m & c).bit_count()%2 for c in tail)
                         for m,s in enumerate((0,x,y,x^y))) >=d
                     for x,y in itertools.permutations(range(1,8),2)
                     for tail in itertools.product(range(1,4),repeat=t))
        assert status==int(possible)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--cost-solver",type=Path,required=True)
    cli.add_argument("--power",type=int,default=127)
    cli.add_argument("--budget",type=int,default=50000)
    cli.add_argument("--max-tail",type=int,default=6)
    cli.add_argument("--max-rank",type=int,default=4)
    cli.add_argument("--masks",type=int,nargs="+")
    args=cli.parse_args()
    control(args.solver.resolve())
    all_masks=[m for m,o,_,_ in domains(17) if not o]
    masks=args.masks or all_masks
    assert set(masks)<=set(all_masks) and 1<args.power<255 and args.power%17
    grassl={tuple(map(int,k.split(","))):v for k,v in json.loads((ROOT/"codetables_gf2.json").read_text()).items()}
    local=local_records()
    for name in ("matrices.json","extensions.json","inversion_cells.json"):
        for c in json.loads((HERE/name).read_text())["cells"]:
            local.append((c["n"],c["k"],c["d"]))
    for c in json.loads((HERE/"inversion_comparison.json").read_text())["cells"]:
        local.append((c["n"],c["k"],max(c["bounds"].values())))
    circles=[sum(1<<EXP[i] for i in range(j,255,15)) for j in range(15)]
    requests={}
    for b in set(m.bit_count() for m in masks):
        jobs=[]
        for r in range(1,args.max_rank+1):
            for t in range(1,args.max_tail+1):
                n,k=17*b+t,16+r
                if (n,k) not in grassl:
                    continue
                target=1+max(grassl[n,k][0],consequences(local,n,k))
                if 17*grassl[b,r][1]+t>=target and target<=grassl[n,k][1]:
                    jobs.append((r,t,target))
        requests[b]=jobs
    tables=translate_tables(args.power,args.cost_solver.resolve(),masks,circles,
                            {b:min((x[2] for x in v),default=256) for b,v in requests.items()})
    offset=0
    counts=Counter()
    hits=[]
    limited=[]
    for mask in masks:
        b=mask.bit_count()
        size,=struct.unpack_from("<I",tables,offset)
        offset+=4
        table=array("H")
        table.frombytes(tables[offset:offset+2*size])
        offset+=2*size
        jobs=[q for q in requests[b] if q[2]<=table[0]]
        counts["core_rejections"]+=len(requests[b])-len(jobs)
        if not jobs:
            continue
        assert size==1<<b
        for q,(status,probes,patterns,hit) in zip(jobs,search(args.solver.resolve(),table,jobs,args.budget)):
            counts["probes"]+=probes
            counts["patterns"]+=patterns
            if status<0:
                limited.append((mask,*q))
            elif status==0:
                counts["exhausted"]+=1
            else:
                r,t,target=q
                hits.append(dict(mask=mask,r=r,t=t,target=target,**hit))
    assert offset==len(tables)
    best={}
    for h in hits:
        key=17*h["mask"].bit_count()+h["t"],16+h["r"]
        if key not in best or h["d"]>best[key]["d"]:
            best[key]=h
    verified=[]
    base=generator((args.power,),False)
    for (n,k),h in sorted(best.items()):
        kept=[c for j,c in enumerate(circles) if h["mask"]>>j&1]
        domain=combine(kept,(1<<len(kept))-1)
        points=[x for x in range(1,256) if domain>>x&1]
        rows=base+[combine(kept,v) for v in h["basis"]]
        matrix=[sum(((w>>x)&1)<<i for i,x in enumerate(points)) for w in rows]
        for i in range(k-16):
            matrix[16+i]|=sum(((c>>i)&1)<<(j+len(points)) for j,c in enumerate(h["tail"]))
        cell,_=enumerate_words(matrix,n)
        assert cell["d"]==h["d"] and cell["k"]==k
        verified.append(dict(recipe=h,**cell))
    tag="_".join(map(str,masks)) if args.masks else "all"
    name=f"joint_{args.power}_{tag}_{args.max_rank}_{args.max_tail}_{args.budget}.json"
    result=dict(power=args.power,domain_count=len(masks),max_rank=args.max_rank,max_tail=args.max_tail,
                budget=args.budget,counts=dict(counts),limited=limited,hits=hits,cells=verified)
    (HERE/name).write_text(json.dumps(result,indent=1)+"\n")
    print(name,counts,"limited",len(limited),"cells",[(c["n"],c["k"],c["d"]) for c in verified],flush=True)


if __name__=="__main__":
    main()
