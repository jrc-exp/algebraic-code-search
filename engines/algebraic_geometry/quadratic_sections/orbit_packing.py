"""Enumerate unions of full projective orbits containing optional prescribed orbits."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import subprocess

import numpy as np

from audit import HERE
from four_general import verify
from projective_lines import archive,field,matrix_product


def solve(exe,q,m,frobenius,order,pins,target,budget,seed=0):
    r=len(m)
    add,mul,_,_=field(q)
    lines=[f"{q} {r} {budget} {target} {seed} 0"," ".join(map(str,add.flat))," ".join(map(str,mul.flat)),
           f"{order} {frobenius}"," ".join(map(str,(q**np.arange(r))@m)),str(len(pins))," ".join(map(str,pins))]
    out=subprocess.check_output([exe,"--pack"],input="\n".join(lines)+"\n",text=True,stderr=subprocess.DEVNULL)
    visits,limited,options,n,*pts=map(int,out.split())
    assert n==len(pts)
    if n>=target:
        verify(q,r,pts)
    return dict(pins=pins,visits=visits,limited=bool(limited),initial_options=options,n=n,points=pts)


def partition(q,m,frobenius):
    r=len(m)
    _,mul,_,inv=field(q)
    pts=np.arange(1,q**r)
    vectors=(pts[:,None]//(q**np.arange(r))%q).astype(np.uint8)
    use=vectors[np.arange(len(pts)),(vectors!=0).argmax(axis=1)]==1
    pts,vectors=pts[use],vectors[use]
    phi=np.arange(q,dtype=np.uint8)
    for _ in range(frobenius-1):
        phi=mul[phi,np.arange(q)]
    out=matrix_product(q,phi[vectors],m.T)
    out=mul[out,inv[out[np.arange(len(pts)),(out!=0).argmax(axis=1)]][:,None]]
    perm=dict(zip(pts.tolist(),(out@(q**np.arange(r))).tolist(),strict=True))
    blocks=[]
    while perm:
        x=next(iter(perm));b=[]
        while x in perm:
            b.append(x);x=perm.pop(x)
        assert x==b[0]
        blocks.append(b)
    return blocks


def control(exe):
    q=3
    m=np.roll(np.eye(4,dtype=np.uint8),1,axis=0)
    blocks=partition(q,m,1)
    full=[b for b in blocks if len(b)==4]
    for pins,target in (([],8),([next(b[0] for b in blocks if len(b)==1)],9)):
        possible=False
        for x,y in combinations(full,2):
            try:
                verify(q,4,pins+x+y)
                possible=True
                break
            except (AssertionError,ValueError):
                pass
        v=solve(exe,q,m,1,4,pins,target,100000)
        assert not v["limited"] and (v["n"]>=target)==possible


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("--solver",required=True,type=Path)
    p.add_argument("--target",required=True,type=int)
    p.add_argument("--budget",type=int,default=250000)
    p.add_argument("--anchors",choices=("free","fixed","fixed-pair","fixed-affine","affine","diagonal","affine-triangle"),required=True)
    p.add_argument("--controls",action="store_true")
    p.add_argument("--samples",type=int,default=1,help="Search in independently shuffled branch orders")
    a=p.parse_args()
    raw=json.loads(a.source.read_text())
    q,r=raw["field"],raw["rank"]
    m=np.asarray(raw["matrix"],dtype=np.uint8)
    order,phi=raw["projective_order"],raw["frobenius"]
    exe=a.solver.resolve()
    if a.controls:
        control(exe)
    blocks=partition(q,m,phi)
    assert max(map(len,blocks))==order
    anchors=[[]]
    if "fixed" in a.anchors:
        anchors=[[b[0]] for b in blocks if len(b)==1]
    if a.anchors=="fixed-pair":
        anchors=[list(v) for v in combinations([b[0] for b in blocks if len(b)==1],2)]
        if raw["action"]==f"extension{r-2}order{order}":
            # GL(2,q) on the fixed summand is transitive on pairs of distinct points,
            # provided all projectively fixed points lie in that summand.
            if all(x%(q**(r-2))==0 for pair in anchors for x in pair):
                anchors=anchors[:1]
    if a.anchors=="diagonal":
        assert np.array_equal(m,np.diag(np.diag(m))) and len(set(np.diag(m)))==r and order>=4
        # Invertible diagonal maps commute with m and are transitive on each support.
        # Every admissible full block has rank at least four.
        anchors=[[sum(q**i for i in support)] for t in range(4,r+1) for support in combinations(range(r),t)]
    if a.anchors=="affine-triangle":
        assert q==8 and r==5 and raw["action"]=="unipotent2pairs" and order==2
        anchors=[[q**4,1+q**4,q+q**4]]
    if "affine" in a.anchors:
        assert raw["action"]==f"extension{r-1}order{order}"
        point=1+q**(r-1)
        assert any(point in b and len(b)==order for b in blocks)
        anchors=[a+[point] for a in anchors]
    trials=[]
    for i in range(a.samples):
        for pins in anchors:
            seed=0 if i==0 else 98181+i
            trial=solve(exe,q,m,phi,order,pins,a.target,a.budget,seed)
            if a.samples>1:
                trial["shuffle_seed"]=seed
            trials.append(trial)
            if trial["n"]>=a.target:
                break
    pts=max((t["points"] for t in trials),key=len,default=[])
    tag=f"{q}_{r}_{raw['action']}_{a.anchors}_{a.target}_{a.budget}"
    if a.samples>1:
        tag+=f"_samples{a.samples}"
    path=archive(HERE/f"orbit_packing_{tag}.json",dict(field=q,rank=r,source=a.source.name,target=a.target,
                 anchors=a.anchors,trials=trials,n=len(pts),points=pts))
    print(path.name,[(v["n"],v["visits"],v["limited"]) for v in trials],flush=True)


if __name__=="__main__":
    main()
