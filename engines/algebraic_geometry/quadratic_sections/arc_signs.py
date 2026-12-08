"""Evaluate affine and quadratic ray signs, then search their linear spaces and short tails."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import subprocess

from arc_rays import domain,matrix,mult8
from audit import HERE,enumerate_words
from domain_bank import baseline
from extend import space
from joint_signs import batch_search,control


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cost-solver",type=Path,required=True)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--per-shape",type=int,default=2)
    cli.add_argument("--quadratic",action="store_true")
    cli.add_argument("--max-tail",type=int,default=8)
    cli.add_argument("--budget",type=int,default=100000)
    cli.add_argument("source")
    args=cli.parse_args()
    control(args.solver.resolve())
    extra=3 if args.quadratic else 0
    source=json.loads((HERE/args.source).read_text())
    grassl,floor=baseline()
    counts=Counter();cells={};logs=[]
    digest=hashlib.sha256()
    for entry in source["exponents"]:
        e=entry["power"]
        grouped=defaultdict(list)
        for chart,shape,d in entry["survivors"]:
            n=7*len(source["shapes"][shape])
            if not any(d>floor(n,18+r) for r in range(1,7)): continue
            grouped[shape].append((d,chart))
        cases=[]
        for shape,charts in sorted(grouped.items()):
            ranked=sorted(charts,key=lambda x:(-x[0],x[1]))
            for d,i in ranked[:args.per_shape] if args.per_shape else ranked:
                uv=source["shapes"][shape]
                rays=domain(source["charts"][i],uv)
                pts=[(x+8*y,ray,mult8(x,x)^mult8(x,y)^mult8(y,y)) for (x,y),ray in zip(uv,rays)]
                cases.append((shape,i,d,rays,pts))
        if not cases: continue
        lines=[f"{e} {len(cases)} {extra}"]
        for _,_,_,rays,pts in cases:
            lines.append(str(len(pts)))
            lines.extend(f"{t} {v} {q}" for t,v,q in pts)
        raw=subprocess.check_output([args.cost_solver.resolve()],input="\n".join(lines)+"\n",text=True,stderr=subprocess.DEVNULL)
        digest.update(raw.encode())
        queries=[];meta=[]
        for ci,((shape,i,d,rays,pts),line) in enumerate(zip(cases,raw.splitlines(),strict=True)):
            n=7*len(pts)
            table=list(map(int,line.split()))
            assert len(table)==128<<extra and table[0]==d
            tags=[(a|(b<<6 if extra else 0)|(1<<(6+extra))) for a,_,b in pts]
            def sign_row(s):
                return sum(127<<(7*j) for j,t in enumerate(tags) if (t&s).bit_count()%2)
            if ci==0:
                words=space(matrix(e,rays))
                for s in (1,len(table)//2,len(table)-1):
                    offset=sign_row(s)
                    assert table[s]==min((w^offset).bit_count() for w in words)
            ordered=sorted(table[1:],reverse=True)
            jobs=[]
            for r in range(1,7):
                for t in range(args.max_tail+1):
                    nk=n+t,18+r
                    if nk not in grassl: continue
                    goal=floor(*nk)+1
                    best=ordered[:(1<<r)-1]
                    if goal>table[0] or best[-1]+t<goal or sum(max(0,goal-v) for v in best)>t*(1<<(r-1)):
                        counts["screened"]+=1;continue
                    jobs.append((r,t,goal))
            record=dict(power=e,shape=shape,chart=i,core=d,jobs=len(jobs),limited=[])
            logs.append(record)
            if jobs:
                queries.append((table,jobs));meta.append((record,rays,tags,n))
        if not queries: continue
        for (record,rays,tags,n),(_,jobs),answers in zip(meta,queries,batch_search(args.solver.resolve(),queries,args.budget),strict=True):
            for (r,t,goal),(status,probes,_,hit) in zip(jobs,answers,strict=True):
                counts["probes"]+=probes
                counts[{-1:"limited",0:"excluded",1:"found"}[status]]+=1
                if status<0: record["limited"].append([r,t,goal])
                if not hit: continue
                key=n+t,18+r
                if key in cells and cells[key]["d"]>=hit["d"]: continue
                signs=[sum(127<<(7*i) for i,a in enumerate(tags) if (a&s).bit_count()%2)|
                       sum(((c>>j)&1)<<(n+h) for h,c in enumerate(hit["tail"])) for j,s in enumerate(hit["basis"])]
                cert,_=enumerate_words(matrix(e,rays)+signs,n+t)
                assert (cert["d"],cert["k"])==(hit["d"],18+r)
                recipe=dict(power=e,shape=record["shape"],chart=record["chart"],**hit)
                cells[key]=dict(**cert,floor=goal-1,recipe=recipe)
    path=HERE/f"arc_signs_{Path(args.source).stem}_{extra}_{args.per_shape}_{args.max_tail}_{args.budget}.json"
    path.write_text(json.dumps(dict(source=args.source,quadratic=args.quadratic,per_shape=args.per_shape,
                                    max_tail=args.max_tail,budget=args.budget,cases=logs,counts=counts,
                                    table_sha256=digest.hexdigest(),cells=[cells[nk] for nk in sorted(cells)]),indent=1)+"\n")
    print(path.name,len(logs),"charts",counts,[(n,k,c["d"]) for (n,k),c in sorted(cells.items())],flush=True)


if __name__=="__main__":
    main()
