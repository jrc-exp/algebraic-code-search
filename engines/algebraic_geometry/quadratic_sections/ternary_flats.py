"""Shorten on every occupied projective point or line before imposing ternary divisibility."""
import argparse
from collections import Counter
from functools import cache
from itertools import combinations
import json
import numpy as np

from audit import HERE,ROOT
from ternary_completion import decompositions,inputs


def normal(v):
    nz=np.flatnonzero(v)
    return bytes((v*int(v[nz[0]])%3).astype(np.uint8)) if len(nz) else None


def restriction(matrix,columns):
    g=matrix.copy()
    for col in columns:
        u=g[:,col]
        i=np.flatnonzero(u)[0]
        g=np.delete((g-(u*int(u[i]))[:,None]*g[i])%3,i,axis=0)
    return g[:,g.any(axis=0)]


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rank",type=int,choices=(1,2),required=True)
    cli.add_argument("--cut",action="store_true",help="Allow one more coordinate deletion after shortening")
    args=cli.parse_args()
    table={tuple(map(int,key.split(","))):v for key,v in json.loads((ROOT/"codetables_gf3.json").read_text()).items()}
    records,matrices=inputs()
    for line in (ROOT/"external_floors_expanded_2026-12-06.txt").read_text().splitlines():
        if line.startswith("GF3 "):
            records.append(tuple(map(int,line.split()[1:])))
    records.extend((n,k,v[0]) for (n,k),v in table.items())
    known=[(c["n"],c["k"],c["d"]) for c in json.loads((HERE/"ternary_completion_cells.json").read_text())["cells"]]
    @cache
    def floor(n,k):
        return max(d-max(0,l-(j-k)-n) for l,j,d in [*records,*known] if j>=k)
    cells,logs={},[]
    for rows,(name,index,r) in matrices.items():
        parent=np.array([list(map(int,s)) for s in rows],dtype=np.int32)
        k,n=parent.shape
        dim=k-args.rank
        d=r["d"]
        keys=[normal(v) for v in parent.T]
        counts=Counter(keys)
        zeros=counts.pop(None,0)
        directions=list(counts)
        positions={s:keys.index(s) for s in directions}
        cases=Counter()
        scored=0
        maximum=sum(sorted(counts.values(),reverse=True)[:(1 if args.rank==1 else 4)])+zeros
        if all(3*((d-cut+2)//3)<=floor(n-maximum-cut,dim) for cut in range(int(args.cut)+1)):
            logs.append(dict(file=name,index=index,excluded_by_length=True))
            continue
        for subset in combinations(directions,args.rank):
            cols=[positions[v] for v in subset]
            occupied=list(subset)
            if args.rank==2:
                a,b=parent[:,cols].T
                extra=[normal((a+b)%3),normal((a-b)%3)]
                occupied.extend(v for v in extra if v in counts)
                if sorted(occupied,key=positions.get)[:2]!=list(subset):
                    continue
            length=n-zeros-sum(counts[v] for v in occupied)
            cases[length]+=1
            g=None
            for cut in range(int(args.cut)+1):
                distance=3*((d-cut+2)//3)
                if distance<=floor(length-cut,dim):
                    continue
                if g is None:
                    g=restriction(parent,cols)
                    assert g.shape==(dim,length)
                    h=g@g.T%3
                for j in (range(length) if cut else [-1]):
                    target=(-h if j<0 else np.outer(g[:,j],g[:,j])-h)%3
                    full,prefix,v=decompositions(target)
                    scored+=1
                    for b,res in ([(full,None),(prefix,v)] if v is not None and (d-cut)%3==2 else [(full,None)]):
                        nout=length-cut+b.shape[1]
                        if (nout,dim) not in table or distance<=floor(nout,dim):
                            continue
                        key=nout,dim
                        if key in cells and distance<=cells[key]["guaranteed"]:
                            continue
                        final=np.column_stack((np.delete(g,j,axis=1) if j>=0 else g,b))
                        assert np.all(final@final.T%3==(0 if res is None else np.outer(res,res)%3))
                        cells[key]=dict(n=nout,k=dim,guaranteed=distance,floor=floor(nout,dim),
                                file=name,index=index,shorten_columns=cols,shortened_length=length,cut=j,
                                added=b.T.tolist(),residual_square=res.tolist() if res is not None else None,
                                rows=["".join(map(str,z)) for z in final])
        logs.append(dict(file=name,index=index,lengths=cases,tested=scored))
    path=HERE/f"ternary_flats_{args.rank}_{int(args.cut)}.json"
    path.write_text(json.dumps(dict(prior_cells=known,trials=logs,candidates=list(cells.values())),indent=1)+"\n")
    print(path.name,sum(t.get("tested",0) for t in logs),[(n,k,c["guaranteed"]) for (n,k),c in cells.items()],flush=True)


if __name__=="__main__":
    main()
