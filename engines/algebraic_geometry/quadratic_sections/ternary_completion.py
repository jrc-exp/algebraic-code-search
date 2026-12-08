"""Complete a ternary Gram matrix so all codeword weights are divisible by three."""
import argparse
from collections import Counter
from functools import cache
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
import numpy as np

from audit import HERE,ROOT


def decompositions(target):
    h=target.copy()
    signs=[[],[],[]]
    while h.any():
        diag=np.flatnonzero(np.diag(h))
        if len(diag):
            v=h[:,diag[0]].copy()
            z=int(h[diag[0],diag[0]])
        else:
            i,j=np.argwhere(h!=0)[0]
            v=(h[:,i]+h[:,j])%3
            z=int(2*h[i,j]%3)
        signs[z].append(v)
        # Every nonzero ternary scalar is its own multiplicative inverse.
        h=(h-z*np.outer(v,v))%3
    cols=signs[1].copy()
    minus=signs[2]
    for i in range(0,len(minus)-1,2):
        x,y=minus[i:i+2]
        cols.extend(((x+y)%3,(x-y)%3))
    prefix=np.stack(cols,axis=1) if cols else np.empty((len(h),0),dtype=np.int32)
    omit=minus[-1] if len(minus)%2 else None
    out=np.column_stack((prefix,omit,omit)) if omit is not None else prefix
    assert np.array_equal(out@out.T%3,target)
    return out,prefix,omit


def factor(target):
    return decompositions(target)[0]


def inputs(public=False):
    records=[]
    matrices={}
    for f in [*sorted(ROOT.glob("records*.json")),ROOT/"results/tier1_magma_independent.json"]:
        raw=json.loads(f.read_text(encoding="utf-8-sig"))
        if not isinstance(raw,list):
            continue
        for i,r in enumerate(raw):
            if not isinstance(r,dict) or "ternary_completion_cells.json" in str(r.get("provenance","")):
                continue
            if r.get("q",3 if "gf3" in f.stem.lower() or r.get("field")=="GF(3)" else None)!=3:
                continue
            if all(isinstance(r.get(key),int) for key in ("n","k","d")):
                records.append((r["n"],r["k"],r["d"]))
            rows=r.get("rows",[])
            if len(rows)==r.get("k") and all(isinstance(s,str) and len(s)==r["n"] and set(s)<=set("012") for s in rows):
                matrices.setdefault(tuple(rows),(f.relative_to(ROOT).as_posix(),i,r))
    if public:
        for f in (HERE/"ternary_public_parents.json",HERE/"ternary_chen_parents.json",HERE/"public_high_gf3.json",HERE/"extra_parents_gf3.json"):
            if f.exists():
                for i,r in enumerate(json.loads(f.read_text())["parents"]):
                    if f.name=="extra_parents_gf3.json" and ("ternary_completion_cells.json" in str(r.get("credit","")) or
                                                           Path(r["source_file"]).name.startswith("records_quadratic_")):
                        continue
                    matrices.setdefault(tuple(r["rows"]),(f.relative_to(ROOT).as_posix(),i,r))
                    records.append((r["n"],r["k"],r["d"]))
    return records,matrices


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--max-cuts",type=int,choices=(0,1,2,3),default=1)
    cli.add_argument("--signed",action="store_true",help="Also target a positive rank-one Gram matrix")
    cli.add_argument("--public",action="store_true",help="Also consider the locally cached public parent matrices")
    args=cli.parse_args()
    rng=np.random.default_rng(107)
    for k in range(1,9):
        for n in range(1,13):
            a=rng.integers(0,3,size=(k,n),dtype=np.int32)
            b=factor((-a@a.T)%3)
            full=np.column_stack((a,b))
            assert not (full@full.T%3).any()
    table={tuple(map(int,key.split(","))):v for key,v in json.loads((ROOT/"codetables_gf3.json").read_text()).items()}
    records,matrices=inputs(args.public)
    records.extend((n,k,v[0]) for (n,k),v in table.items())
    for line in (ROOT/"external_floors_expanded_2026-12-06.txt").read_text().splitlines():
        if line.startswith("GF3 "):
            records.append(tuple(map(int,line.split()[1:])))
    @cache
    def floor(n,k):
        return max(d-max(0,l-(j-k)-n) for l,j,d in records if j>=k)
    trials,cells=[],{}
    for rows,(name,index,r) in matrices.items():
        g=np.array([list(map(int,s)) for s in rows],dtype=np.int32)
        k,n=g.shape
        d=r["d"]
        h=g@g.T%3
        histogram=Counter()
        gram_rank=len(factor((-h)%3).T)
        # Minimal factor length is the rank or the rank plus one.
        rank_lower=max(0,gram_rank-1)
        updates=[np.outer(col,col)%3 for col in g.T]
        for rcut in range(args.max_cuts+1):
            distance=3*((d-rcut+2)//3)
            allowed={t for t in range(k+2) if (n-rcut+t,k) in table and
                     distance>floor(n-rcut+t,k)}
            signed=args.signed and (d-rcut)%3==2
            if rcut>=2 and (not allowed or max(allowed)<rank_lower-rcut-int(signed)):
                continue
            for drop in combinations(range(n),rcut):
                target=(-h+sum(updates[i] for i in drop))%3
                full,prefix,omit=decompositions(target)
                histogram[rcut,full.shape[1]]+=1
                choices=[(full,None)]
                if signed and omit is not None:
                    choices.append((prefix,omit))
                for b,v in choices:
                    t=b.shape[1]
                    length=n+t-rcut
                    if t not in allowed:
                        continue
                    key=length,k
                    if key not in cells or distance>cells[key]["guaranteed"]:
                        final=np.column_stack((np.delete(g,drop,axis=1),b))
                        assert np.all(final@final.T%3==(0 if v is None else np.outer(v,v)%3))
                        cells[key]=dict(n=length,k=k,guaranteed=distance,floor=floor(length,k),
                                        rows=["".join(map(str,z)) for z in final],file=name,index=index,
                                        cut=drop[0] if rcut==1 else -1 if not drop else list(drop),added=b.T.tolist(),
                                        residual_square=v.tolist() if v is not None else None)
        trials.append(dict(file=name,index=index,n=n,k=k,d=d,parent_sha256=sha256("".join(rows).encode()).hexdigest(),
                           added_columns={f"{cut}_{t}":count for (cut,t),count in sorted(histogram.items())}))
    path=HERE/f"ternary_completion_{args.max_cuts}{'_signed' if args.signed else ''}{'_public' if args.public else ''}.json"
    path.write_text(json.dumps(dict(trials=trials,candidates=list(cells.values())),indent=1)+"\n")
    print(path.name,len(trials),[(n,k,c["guaranteed"]) for (n,k),c in cells.items()],flush=True)


if __name__=="__main__":
    main()
