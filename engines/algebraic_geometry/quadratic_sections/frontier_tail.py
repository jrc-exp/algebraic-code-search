"""Test arbitrary binary tail columns on every recoverable pool winner, including ties."""
import argparse
from functools import cache
from itertools import combinations_with_replacement
import json
from pathlib import Path
import subprocess

from audit import HERE,enumerate_words
from compare import consequences
from cyclic_constituents import new_floors
from exchange_radius import replace
from partial_circle import base_variants,compress
from partial_signs import term
from run import EXP,lanes


def native(exe,rows,n,jobs,budget):
    lines=[]
    for r,target in jobs:
        lines.extend([f"{len(rows)} {n} {target} {r} 5 {budget}",*map(lanes,rows)])
    if not lines: return []
    raw=subprocess.check_output([exe,"--append"],input="\n".join(lines)+"\n",text=True,stderr=subprocess.DEVNULL)
    return [list(map(int,line.split())) for line in raw.splitlines()]


def control(exe):
    rows=[43,38,28]
    jobs=[(r,d) for r in (1,2,3) for d in (2,3,4,5)]
    for (r,d),(status,*cols) in zip(jobs,native(exe,rows,6,jobs,100000),strict=True):
        feasible=False
        for test in combinations_with_replacement(range(8),r):
            matrix=replace(rows,range(6,6+r),test)
            if enumerate_words(matrix,6+r)[0]["d"]>=d:
                feasible=True
                break
        assert status!=4 and (status==3)==feasible
        if feasible: assert enumerate_words(replace(rows,range(6,6+r),cols),6+r)[0]["d"]>=d


def rebuild(q,source,variants):
    mask=q["parent_mask"]
    variant=q.get("base",q.get("variant"))
    n,k,_,rows,_=next(v for v in variants[mask,variant["parent"][1]] if dict(v[4],tail=list(v[4]["tail"]))==variant)
    if "circles" in q:
        a,b=q["circles"]
        s,t=q["signs"]
        pos=[(i+q["shift"])%17 for i in source["right"]]
        pool=[compress(term(1<<(j%8),1 if j<8 else 127,a,0),source["left"])|
              (compress(term(1<<(j%8),1 if j<8 else 127,b,0 if j<8 else source["phase"]),pos)<<8)
              for j in range(16)]
        pool += [(255*((s>>j)&1))|(0x1ff00*((t>>j)&1)) for j in range(k-16)]
    else:
        removed=q["removed"]
        if removed>=0:
            points=sorted(EXP[c+15*i] for c in range(15) if mask>>c&1 for i in range(17))
            deleted={EXP[removed+15*i] for i in range(17)}
            pos=[j for j in range(n) if j>=len(points) or points[j] not in deleted]
            rows=[compress(w,pos) for w in rows]
            n=len(pos)
        pool=[term(1<<(j%8),1 if j<8 else 127,q["added"],0 if j<8 else q["phase"]) for j in range(16)]
        pool += [131071*((q["sign"]>>j)&1) for j in range(k-16)]
    chosen=[j for j in range(17) if q["subset"]>>j&1]
    return [w|(compress(t,chosen)<<n) for w,t in zip(rows,pool,strict=True)]


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--budget",type=int,default=30000)
    cli.add_argument("sources",nargs="+")
    args=cli.parse_args()
    exe=args.solver.resolve()
    control(exe)
    grassl,local=new_floors()
    for c in json.loads((HERE/"partial_cells.json").read_text())["cells"]:
        local.append((c["n"],c["k"],c["d"]))
    @cache
    def goal(n,k):
        return 1+max(grassl[n,k][0],consequences(local,n,k))
    variants={(c["mask"],c["k"]):list(base_variants(c)) for c in json.loads((HERE/"outer_127.json").read_text())["cells"]}
    for filename in args.sources:
        source=json.loads((HERE/filename).read_text())
        tested=[]
        cells={}
        for ix,seed in enumerate(source["frontier"]):
            n,k,d=seed["n"],seed["k"],seed["d"]
            jobs=[(t,goal(n+t,k)) for t in (1,2,3) if d+t>=goal(n+t,k)]
            if not jobs: continue
            rows=rebuild(seed["recipe"],source,variants)
            data,_=enumerate_words(rows,n)
            assert (data["k"],data["d"],data["A_d"])==(k,d,seed["A_d"])
            for (r,target),(status,*cols) in zip(jobs,native(exe,rows,n,jobs,args.budget),strict=True):
                tested.append([ix,r,target,status])
                if status!=3: continue
                new=replace(rows,range(n,n+r),cols)
                cert,_=enumerate_words(new,n+r)
                assert cert["d"]>=target
                key=n+r,k
                if key in cells and cells[key]["d"]>=cert["d"]: continue
                cells[key]=dict(**cert,floor=target-1,recipe=dict(frontier_index=ix,tail=cols))
        report=dict(source=filename,budget=args.budget,tests=tested,cells=[cells[key] for key in sorted(cells)])
        path=HERE/f"frontier_tail_{Path(filename).stem}_{args.budget}.json"
        path.write_text(json.dumps(report,indent=1)+"\n")
        print(path.name,len(tested),"tests",sum(t[-1]==4 for t in tested),"limited",
              [(n,k,c["d"]) for (n,k),c in sorted(cells.items())],flush=True)


if __name__=="__main__":
    main()
