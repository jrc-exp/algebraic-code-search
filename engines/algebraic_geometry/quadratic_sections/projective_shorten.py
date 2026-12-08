"""Search all coordinate pencils after shortening or puncturing a public or local parent."""
import argparse
from functools import cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audit import HERE,ROOT
from projective_lines import archive,bank,field,field_table,matrix_product,native,nullspace,reconstruct,spectrum


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--q",type=int,choices=(2,3,4,5,7,8,9),required=True)
    cli.add_argument("--parent",nargs=2,type=int)
    cli.add_argument("--mode",choices=("shorten","puncture"),default="shorten")
    cli.add_argument("--per-parent",type=int,default=8,help="Number of projective coordinate types; zero selects all")
    cli.add_argument("--messages",type=int,default=20000000)
    cli.add_argument("--delta",type=int,default=10)
    args=cli.parse_args()
    q,exe=args.q,args.solver.resolve()
    _,mul,_,inv=field(q)
    records,donors=bank(q)
    if q==3:
        for i,c in enumerate(json.loads((HERE/"ternary_completion_cells.json").read_text())["cells"]):
            records.append((c["n"],c["k"],c["d"]))
            donors.setdefault(tuple(c["rows"]),("ternary_completion_cells.json",i,c))
    table=field_table(q)
    records.extend(tuple(map(int,line.split()[1:])) for line in (ROOT/"external_floors_2026.txt").read_text().splitlines()
                   if line.startswith(f"GF{q} "))
    records.extend((n,k,v[0]) for (n,k),v in table.items())
    if q==2:
        records.extend([(n+1,k,d+1) for n,k,d in records if d%2])
    @cache
    def floor(n,k):
        return max((d-max(0,l-(j-k)-n) for l,j,d in records if j>=k),default=0)
    @cache
    def thresholds(k):
        return np.array([[floor(n,k-r) if (n,k-r) in table and floor(n,k-r)<table[n,k-r][1] else 1000
                          for n in range(257)] for r in range(3)],dtype=np.int32)
    logs,best={},{}
    for rows,(file,index,parent) in donors.items():
        n,k=parent["n"],parent["k"]
        newk=k-int(args.mode=="shorten")
        if newk<3 or q**newk>args.messages or n>256 or (args.parent and [n,k]!=args.parent):
            continue
        g=np.array([list(map(int,s)) for s in rows],dtype=np.uint8)
        reps={}
        for j,col in enumerate(g.T):
            nz=np.flatnonzero(col)
            if len(nz):
                key=mul[inv[col[nz[0]]],col].tobytes()
                reps.setdefault(key,[]).append(j)
        types=list(reps.values())
        sha=sha256("".join(rows).encode()).hexdigest()
        if args.per_parent and len(types)>args.per_parent:
            rng=np.random.default_rng(int(sha[:16],16))
            steps=sorted(range(len(types)),key=lambda j:(-len(types[j]),-int(j>=len(types)-3),rng.random()))
            types=[types[j] for j in steps[:args.per_parent]]
        log=dict(file=file,index=index,n=n,k=k,sha256=sha,selected=len(types),available=len(reps),lines=0,
                 minimum_histogram={})
        logs[sha]=log
        for positions in types:
            col=positions[0]
            if args.mode=="shorten":
                u=matrix_product(q,nullspace(q,g[:,[col]].T),g)
                mask=u.any(axis=0)
                removed=np.flatnonzero(~mask).tolist()
                child=u[:,mask]
            else:
                removed=[col]
                child=np.delete(g,col,axis=1)
            dd,nn=child.shape
            floors=thresholds(dd).copy()
            for (length,dimension),item in best.items():
                if dimension<=dd<=dimension+2:
                    floors[dd-dimension,length]=max(floors[dd-dimension,length],item[0])
            head,wins=native(exe,q,child,floors,args.delta)
            md,ad,linecount,_,_=head
            log["lines"]+=linecount
            log["minimum_histogram"][md]=log["minimum_histogram"].get(md,0)+1
            if md<parent["d"]-int(args.mode=="puncture"):
                raise ValueError(f"parent bound failed after editing {sha} at {col}")
            provenance=dict(mode=args.mode,position=col,removed_parent_columns=removed,
                            parent_sha256=sha,parent_n=n,parent_k=k,parent_d=parent["d"])
            if md>floors[0,nn]:
                best[nn,dd]=md,child,file,index,dict(**provenance,native=None)
            for w in wins:
                length,dimension,d=w[:3]
                if d<=best.get((length,dimension),(0,))[0]:
                    continue
                final,cut=reconstruct(q,child,w)
                best[length,dimension]=d,final,file,index,dict(**provenance,native=w,removed_child_columns=cut)
    cells=[]
    for (n,k),(d,g,file,index,recipe) in sorted(best.items()):
        hist=spectrum(q,g)
        assert min(w for w in hist if w)==d
        cells.append(dict(n=n,k=k,d=d,A_d=hist[d],spectrum=hist,rows=["".join(map(str,v)) for v in g],
                          guaranteed=d,floor=floor(n,k),file=file,index=index,recipe=recipe))
    tag="_".join(map(str,args.parent)) if args.parent else "all"
    name=f"projective_shorten_{q}_{tag}_{args.mode}_{args.per_parent}_{args.delta}_{args.messages}.json"
    name=archive(HERE/name,dict(field=q,mode=args.mode,trials=list(logs.values()),candidates=cells)).name
    print(name,len(logs),sum(r["lines"] for r in logs.values()),[(c["n"],c["k"],c["d"]) for c in cells],flush=True)


if __name__=="__main__":
    main()
