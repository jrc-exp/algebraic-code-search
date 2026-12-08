"""Search parity-check sets inside monomial graphs over a quadratic field extension."""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import subprocess

import numpy as np

from audit import HERE
from field_quotient import echelon
from four_general import verify
from projective_lines import archive,field


def graph(q,e,infinity):
    add,mul,neg,inv=field(q)
    a,b=next((a,b) for a in range(1,q) for b in range(q)
             if all(mul[x,x]!=add[a,mul[b,x]] for x in range(q)))
    def product(x,y):
        u,v=x%q,x//q
        s,t=y%q,y//q
        z=mul[v,t]
        return int(add[mul[u,s],mul[a,z]])+q*int(add[add[mul[u,t],mul[v,s]],mul[b,z]])
    pts=[]
    for x in range(q*q):
        y=1
        for _ in range(e):
            y=product(x,y)
        pts.append([1,x%q,x//q,y%q,y//q])
    if infinity:
        directions=[[1,s] for s in range(q)]+[[0,1]]
        pts.extend([0,*z,0,0] for z in directions)
        pts.extend([0,0,0,*z] for z in directions)
    pts=np.array(pts,dtype=np.uint8)
    pts=mul[pts,inv[pts[np.arange(len(pts)),(pts!=0).argmax(axis=1)]][:,None]]
    return pts,[a,b]


def constraints(q,g):
    add,mul,_,inv=field(q)
    place=q**np.arange(g.shape[1])
    index=dict(zip((g@place).tolist(),range(len(g)),strict=True))
    secants=defaultdict(list)
    triples=set()
    for i,x in enumerate(g):
        if not i:
            continue
        sums=add[x,mul[g[:i,None,:],np.arange(1,q)[None,:,None]]].reshape(-1,len(x))
        canon=mul[sums,inv[sums[np.arange(len(sums)),(sums!=0).argmax(axis=1)]][:,None]]
        for j,hit in enumerate(canon@place):
            pair=(j//(q-1),i)
            if hit in index:
                triples.add(tuple(sorted((*pair,index[hit]))))
            secants[int(hit)].append(pair)
    quads=set()
    for lines in secants.values():
        for x,y in combinations(lines,2):
            if x[0] not in y and x[1] not in y:
                quads.add(tuple(sorted((*x,*y))))
    if triples:
        quads={v for v in quads if all(t not in triples for t in combinations(v,3))}
    return sorted(triples)+sorted(quads)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--q",required=True,type=int,choices=(7,8,9))
    p.add_argument("--target",required=True,type=int)
    p.add_argument("--steps",type=int,default=9000)
    p.add_argument("--infinity",action="store_true")
    p.add_argument("--solver",required=True,type=Path)
    p.add_argument("--max-exponent",type=int,default=24)
    a=p.parse_args()
    q=a.q
    for e in range(2,min(a.max_exponent,q*q-2)+1):
        if e>e*q%(q*q-1):
            continue
        tag=f"{q}_5_{e}_{a.target}_{a.steps}_{int(a.infinity)}"
        path=HERE/f"four_graphs_{tag}.json"
        if path.exists():
            continue
        pts,modulus=graph(q,e,a.infinity)
        if len(echelon(q,pts.T)[0])!=5:
            continue
        edges=constraints(q,pts)
        seed=90000+q*100+e
        lines=[f"{len(pts)} {len(edges)} {a.target} {a.steps} {seed}",
               *[" ".join(map(str,(len(edge),*edge))) for edge in edges]]
        out=subprocess.check_output([a.solver.resolve()],input="\n".join(lines)+"\n",text=True,stderr=subprocess.DEVNULL)
        loss,steps,*indices=map(int,out.split())
        mask=set(indices)
        assert len(mask)==a.target and sum(mask.issuperset(edge) for edge in edges)==loss
        selected=(pts[indices]@(q**np.arange(5))).tolist()
        if not loss:
            verify(q,5,selected)
        archive(path,dict(field=q,rank=5,target=a.target,exponent=e,modulus=modulus,infinity=a.infinity,seed=seed,
                          domain_size=len(pts),forbidden_triples=sum(len(v)==3 for v in edges),
                          forbidden_quadruples=sum(len(v)==4 for v in edges),steps=steps,loss=loss,
                          indices=indices,points=selected if not loss else []))
        print(path.name,loss,flush=True)
        if not loss:
            break


if __name__=="__main__":
    main()
