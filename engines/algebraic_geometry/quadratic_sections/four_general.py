"""Search the distance-five high-rate boundary using exchanges of parity-check points."""
import argparse
from itertools import product
from pathlib import Path
import subprocess

import numpy as np

from audit import HERE
from field_quotient import echelon,search_bank
from projective_lines import archive,field,nullspace


PAPER="https://doi.org/10.1007/s10801-025-01383-w"


def cubic_seed(q):
    """Use the ternary parabola or the quaternary inverse-square graph over a cubic extension."""
    add,mul,neg,inv=field(q)
    coeffs=np.array(list(product(range(q),repeat=3)),dtype=np.uint8)
    modulus=None
    for coeff in coeffs:
        if all(add[mul[add[mul[add[x,coeff[2]],x],coeff[1]],x],coeff[0]] for x in range(q)):
            modulus=coeff
            break
    assert modulus is not None
    def multiply(a,b):
        v=np.zeros(5,dtype=np.uint8)
        for i in range(3):
            for j in range(3):
                v[i+j]=add[v[i+j],mul[a[i],b[j]]]
        for i in (4,3):
            v[i-3:i]=add[v[i-3:i],mul[neg[v[i]],modulus]]
        return v[:3]
    one=np.array([1,0,0],dtype=np.uint8)
    cols=set()
    for x in coeffs:
        y=multiply(x,x)
        if q==3:
            col=np.r_[1,x,y]
        else:
            if not x.any():
                continue
            z=next(v for v in coeffs if np.array_equal(multiply(y,v),one))
            col=np.r_[x,z]
        col=mul[inv[col[np.flatnonzero(col)[0]]],col]
        cols.add(int(col@(q**np.arange(len(col)))))
    expected=27 if q==3 else 21
    assert len(cols)==expected
    return sorted(cols),modulus.tolist()


def verify(q,r,ids):
    """Independent secant-collision test. Every internal point of a secant must be unique."""
    g=(np.array(ids)[:,None]//(q**np.arange(r))%q).astype(np.uint8)
    add,mul,_,inv=field(q)
    seen=set(ids)
    for i,x in enumerate(g):
        sums=add[x,mul[np.arange(1,q)[:,None,None],g[None,:i,:]]].reshape(-1,r)
        if not len(sums):
            continue
        if not sums.any(axis=1).all():
            raise ValueError("Repeated projective point")
        canonical=mul[sums,inv[sums[np.arange(len(sums)),(sums!=0).argmax(axis=1)]][:,None]]
        values=set((canonical@(q**np.arange(r))).tolist())
        assert len(values)==len(sums) and seen.isdisjoint(values),"Two secants meet outside their endpoints"
        seen.update(values)
    assert len(echelon(q,g.T)[0])==r
    return g.T


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--q",required=True,type=int,choices=(2,3,4,5,7,8,9))
    cli.add_argument("--rank",required=True,type=int)
    cli.add_argument("--solver",required=True,type=Path)
    cli.add_argument("--steps",type=int,default=20000)
    cli.add_argument("--seed",type=int,default=84731)
    args=cli.parse_args()
    q,r=args.q,args.rank
    donors,floors=search_bank(q)
    targets=[n for n in range(r+1,257) if floors(n,n-r)[0]<5<=floors(n,n-r)[1]]
    if not targets:
        print("No open distance-five target",q,r,flush=True)
        return
    target=min(targets)
    inputs=[("basis",[q**j for j in range(r)],{})]
    if (q,r) in ((3,7),(4,6)):
        ids,modulus=cubic_seed(q)
        inputs.insert(0,("published",ids,dict(source=PAPER,cubic_modulus=modulus)))
    for rows,(file,index,c) in donors.items():
        if c["n"]-c["k"]!=r or c["d"]<5 or c["n"]+10<target:
            continue
        g=nullspace(q,np.array([list(map(int,s)) for s in rows],dtype=np.uint8))
        cols=g.T
        _,mul,_,inv=field(q)
        ids=mul[cols,inv[cols[np.arange(len(cols)),(cols!=0).argmax(axis=1)]][:,None]]@(q**np.arange(r))
        inputs.append(("repository",list(map(int,ids)),dict(file=file,index=index)))
    add,mul,_,_=field(q)
    logs=[]
    for name,ids,recipe in inputs:
        verify(q,r,ids)
        lines=[f"{q} {r} {args.steps} {target} {args.seed} {len(ids)}",
               " ".join(map(str,add.flat))," ".join(map(str,mul.flat))," ".join(map(str,ids))]
        txt=subprocess.check_output([args.solver.resolve()],input="\n".join(lines)+"\n",text=True,stderr=subprocess.DEVNULL)
        first,dist=txt.splitlines()
        initially_free,done,n,*points=map(int,first.split())
        assert len(points)==n
        h=verify(q,r,points)
        if name=="published" and q==4:
            assert initially_free==0
        values=list(map(int,dist.split()))
        logs.append(dict(initial=name,input_recipe=recipe,input_points=ids,initially_free=initially_free,
                         steps=done,terminal_sizes=dict(zip(values[::2],values[1::2],strict=True)),
                         n=n,k=n-r,verified_distance_at_least=5,points=points,
                         check_rows=["".join(map(str,row)) for row in h]))
        if n>=target:
            break
    tag=f"{q}_{r}_{args.steps}_{args.seed}"
    path=archive(HERE/f"four_general_{tag}.json",dict(field=q,rank=r,first_target=target,trials=logs))
    print(path.name,target,[(v["initial"],v["n"],v["initially_free"]) for v in logs],flush=True)


if __name__=="__main__":
    main()
