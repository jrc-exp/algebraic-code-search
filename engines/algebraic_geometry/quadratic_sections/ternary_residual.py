"""Verify ternary residual distances on zero positions of a projective center."""
import argparse
from functools import cache
import json
from pathlib import Path
import subprocess

import numpy as np

from audit import HERE,ROOT
from ternary_completion import inputs
from ternary_completion_cells import certificate
from ternary_coset import rref
from ternary_suffix import encode


def native(exe,g,d,floors,cap,budget):
    k,n=g.shape
    data="\n".join([f"{n} {k} {d} {cap} {budget}"," ".join(map(str,floors)),*map(encode,g)])+"\n"
    raw=subprocess.check_output([exe],input=data,text=True,stderr=subprocess.DEVNULL)
    ds,values=raw.splitlines()
    numbers=list(map(int,values.split()))
    assert len(numbers)%8==0
    return int(ds),[numbers[i:i+8] for i in range(0,len(numbers),8)]


def restrict(g,center):
    coeff=np.array([center//3**j%3 for j in range(len(g))],dtype=np.int32)
    v=coeff@g%3
    sub=rref(g[:,v==0])[0]
    assert len(sub)==len(g)-1
    return sub.astype(np.int8)


def control(exe):
    rng=np.random.default_rng(9234)
    g=np.column_stack((np.eye(4,dtype=np.int32),rng.integers(0,3,size=(4,19))))
    d=certificate(g)["d"]
    for f in (0,3,6):
        found,stats=native(exe,g,d,[f]*24,8,500)
        assert found==d
        expected={}
        for i in range(1,81):
            m=np.array([i//3**j%3 for j in range(4)])
            if m[np.flatnonzero(m)[-1]]!=1:
                continue
            w=int(np.count_nonzero(m@g%3))
            if 2*w>=3*d:
                continue
            expected[w]=max(expected.get(w,0),certificate(restrict(g,i))["d"])
        assert {r[0] for r in stats}==set(expected)
        for w,total,sampled,exact,limited,id,dd,after in stats:
            assert not limited and total==sampled+exact+(id>=0)+after
            assert (id>=0)==(expected[w]>f)
            if id>=0:
                assert certificate(restrict(g,id))["d"]==dd


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--cap",type=int,default=768)
    cli.add_argument("--budget",type=int,default=500)
    cli.add_argument("--new-only",action="store_true")
    cli.add_argument("--public",action="store_true")
    args=cli.parse_args()
    exe=args.solver.resolve()
    control(exe)
    records,donors=inputs(args.public)
    if args.new_only:
        donors={}
    for i,c in enumerate(json.loads((HERE/"ternary_completion_cells.json").read_text())["cells"]):
        records.append((c["n"],c["k"],c["d"]))
        donors.setdefault(tuple(c["rows"]),("ternary_completion_cells.json",i,c))
    table={tuple(map(int,key.split(","))):v for key,v in json.loads((ROOT/"codetables_gf3.json").read_text()).items()}
    records.extend((n,k,v[0]) for (n,k),v in table.items())
    records.extend(tuple(map(int,line.split()[1:])) for line in (ROOT/"external_floors_expanded_2026-12-06.txt").read_text().splitlines()
                   if line.startswith("GF3 "))
    @cache
    def floor(n,k):
        return max(d-max(0,l-(j-k)-n) for l,j,d in records if j>=k)
    trials,cells=[],{}
    for rows,(file,index,c) in donors.items():
        k,n=c["k"],c["n"]
        if k>16 or n>256:
            continue
        g=np.array([list(map(int,s)) for s in rows],dtype=np.int32)
        floors=[]
        for l in range(n+1):
            f=max(floor(l,k-1),cells.get((l,k-1),{}).get("d",0)) if (l,k-1) in table else -1
            floors.append(f if f>=0 and f<table[l,k-1][1] else -1)
        exact,stats=native(exe,g,c["d"],floors,args.cap,args.budget)
        trials.append(dict(file=file,index=index,n=n,k=k,d=c["d"],exact=exact,by_center_weight=stats))
        for w,_,_,_,_,id,d,_ in stats:
            if id<0:
                continue
            sub=restrict(g,id)
            cert=certificate(sub)
            assert (cert["n"],cert["k"],cert["d"])==(n-w,k-1,d)
            cells[n-w,k-1]=dict(**cert,file=file,index=index,guaranteed=d,floor=floor(n-w,k-1),
                               recipe=dict(center=id,center_weight=w,method="residual on zero positions"))
    name=f"ternary_residual_{'new' if args.new_only else 'all'}_{args.cap}_{args.budget}{'_public' if args.public else ''}.json"
    (HERE/name).write_text(json.dumps(dict(schema=["center_weight","centers","screened","exact_negative","limited",
                          "first_witness","distance","skipped_after_witness"],trials=trials,
                          candidates=list(cells.values())),indent=1)+"\n")
    print(name,len(trials),[(n,k,v["d"]) for (n,k),v in sorted(cells.items())],flush=True)


if __name__=="__main__":
    main()
