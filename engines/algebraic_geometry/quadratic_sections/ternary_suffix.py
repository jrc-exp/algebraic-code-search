"""Replace a ternary tail using exact minima on the Gram quotient and projective incidence."""
import argparse
from functools import cache
import json
from pathlib import Path
import subprocess
import warnings

import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp

from audit import HERE,ROOT
from ternary_completion import inputs
from ternary_completion_cells import certificate
from ternary_coset import kernel,rref


def encode(row):
    p=[sum((int(s)==c)<<i for i,s in enumerate(row)) for c in (1,2)]
    return " ".join(f"{(z>>(64*j))&((1<<64)-1):x}" for z in p for j in range(4))


@cache
def projective(r):
    points=[]
    ids=[]
    for i in range(1,3**r):
        v=[i//3**j%3 for j in range(r)]
        if next(x for x in v if x)==1:
            points.append(v)
            ids.append(i)
    points=np.array(points,dtype=np.int32)
    return points,np.array(ids),(points@points.T%3!=0).astype(np.int32)


def profile(exe,g,q):
    k,n=g.shape
    r=q.shape[1]
    _,piv=rref(q.T)
    inv=rref(np.column_stack((q[piv],np.eye(r,dtype=np.int32))))[0][:,r:]
    section=np.zeros((r,k),dtype=np.int32)
    section[:,piv]=inv
    assert np.array_equal(section@q%3,np.eye(r))
    basis=np.vstack((kernel(q.T),section))@g%3
    data="\n".join([f"{n} {k} {r}",*map(encode,basis)])+"\n"
    distances=np.fromstring(subprocess.check_output([exe],input=data,text=True,stderr=subprocess.DEVNULL),
                            dtype=np.int32,sep=" ")
    assert len(distances)==3**r
    return int(distances[0]),distances[projective(r)[1]]


def optimize(cost,core,r,t,goal,seconds):
    points,_,hits=projective(r)
    cap=min(core,int(cost.min())+t)
    if goal>cap or np.maximum(0,goal-cost).sum()>3**(r-1)*t:
        return None,"bound"
    if r<=2:
        while np.maximum(0,cap-cost).sum()>(3 if r==2 else 1)*t:
            cap-=1
        if cap<goal:
            return None,"bound"
        if r==1:
            return np.array([t]),"optimal"
        copies=np.zeros(len(cost),dtype=np.int32)
        for j,c in enumerate(cost):
            copies[np.flatnonzero(hits[j]==0)[0]]=min(t-int(copies.sum()),t+int(c)-cap)
        assert copies.sum()==t
        return copies,"optimal"
    count=len(points)
    # Optimize distance directly; enumerate and certify any returned incumbent.
    matrix=np.vstack((np.r_[np.ones(count),0],np.column_stack((hits,-np.ones(count)))))
    constraints=LinearConstraint(matrix,np.r_[t,-cost],np.r_[t,np.full(count,np.inf)])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="Unrecognized options detected.*")
        res=milp(np.r_[np.zeros(count),-1],integrality=np.ones(count+1),
                 bounds=Bounds(np.r_[np.zeros(count),goal],np.r_[np.full(count,t),cap]),
                 constraints=constraints,options=dict(time_limit=seconds,threads=1))
    if res.x is None:
        return None,"excluded" if res.status==2 else "limited"
    x=np.rint(res.x[:count]).astype(np.int32)
    assert (x>=0).all() and x.sum()==t and min(core,int((cost+hits@x).min()))>=goal
    return x,"optimal" if res.status==0 else "incumbent"


def control(exe):
    rng=np.random.default_rng(324)
    g=rng.integers(0,3,size=(5,137),dtype=np.int32)
    q=rref(rng.integers(0,3,size=(3,5)))[0].T
    core,cost=profile(exe,g,q)
    pt,ids,hits=projective(3)
    expected=np.full(27,138,dtype=np.int32)
    for i in range(1,243):
        m=np.array([i//3**j%3 for j in range(5)])
        z=int((m@q%3)@np.array([1,3,9]))
        expected[z]=min(expected[z],int(np.count_nonzero(m@g%3)))
    assert core==expected[0] and np.array_equal(expected[ids],cost)
    for r in (1,2,3):
        points,_,hits=projective(r)
        c=rng.integers(10,14,size=len(points))
        for t in range(1,4):
            from itertools import combinations_with_replacement
            best=max(min(15,int((c+hits[:,list(cols)].sum(axis=1)).min()))
                     for cols in combinations_with_replacement(range(len(points)),t))
            mult,status=optimize(c,15,r,t,best,2)
            assert status=="optimal" and min(15,int((c+hits@mult).min()))==best


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--drop",type=int,default=7)
    cli.add_argument("--tail",type=int,default=12)
    cli.add_argument("--max-rank",type=int,choices=range(1,7),default=4)
    cli.add_argument("--seconds",type=float,default=1)
    cli.add_argument("--parent",nargs=2,type=int)
    cli.add_argument("--public",action="store_true")
    cli.add_argument("--only-chen",action="store_true",help="Use only the recovered public QC/QT donors")
    args=cli.parse_args()
    exe=args.solver.resolve()
    control(exe)
    table={tuple(map(int,key.split(","))):v for key,v in json.loads((ROOT/"codetables_gf3.json").read_text()).items()}
    records,donors=inputs(args.public or args.only_chen)
    records.extend(tuple(map(int,line.split()[1:])) for line in (ROOT/"external_floors_expanded_2026-12-06.txt").read_text().splitlines()
                   if line.startswith("GF3 "))
    records.extend((n,k,v[0]) for (n,k),v in table.items())
    for i,c in enumerate(json.loads((HERE/"ternary_completion_cells.json").read_text())["cells"]):
        records.append((c["n"],c["k"],c["d"]))
        donors.setdefault(tuple(c["rows"]),("ternary_completion_cells.json",i,c))
    @cache
    def floor(n,k):
        return max(d-max(0,l-(j-k)-n) for l,j,d in records if j>=k)
    logs,cells=[],{}
    for rows,(file,index,parent) in donors.items():
        if args.only_chen and not file.endswith("ternary_chen_parents.json"):
            continue
        k,n=parent["k"],parent["n"]
        if k>15 or n>256 or (args.parent and [n,k]!=args.parent):
            continue
        g=np.array([list(map(int,s)) for s in rows],dtype=np.int32)
        for drop in range(min(args.drop,n-k)+1):
            length=n-drop
            base=g[:,:length]
            old=g[:,length:]
            gram=base@base.T%3
            seen=set()
            for label,space in (("removed",old),("Gram",gram),("both",np.column_stack((old,gram)))):
                q=rref(space.T)[0].T
                r=q.shape[1]
                if not 1<=r<=args.max_rank or q.tobytes() in seen:
                    continue
                seen.add(q.tobytes())
                jobs=[(t,max(floor(length+t,k),cells.get((length+t,k),{}).get("d",0))+1) for t in range(args.tail+1)
                      if (length+t,k) in table and length+t<=256]
                jobs=[(t,d) for t,d in jobs if d<=min(parent["d"]+t,table[length+t,k][1])]
                if not jobs:
                    continue
                core,cost=profile(exe,base,q)
                record=dict(file=file,index=index,n=n,k=k,drop=drop,projection=label,rank=r,core=core,
                            minima=cost.tolist(),trials=[])
                logs.append(record)
                for t,d in jobs:
                    mult,status=optimize(cost,core,r,t,d,args.seconds)
                    record["trials"].append([t,d,status])
                    if mult is None:
                        continue
                    pts,_,hits=projective(r)
                    add=np.repeat(q@pts.T%3,mult,axis=1)
                    final=np.column_stack((base,add))
                    cert=certificate(final.astype(np.int8))
                    assert cert["d"]==min(core,int((cost+hits@mult).min())) and cert["d"]>=d
                    cells[length+t,k]=dict(**cert,guaranteed=cert["d"],floor=floor(length+t,k),file=file,index=index,
                              recipe=dict(drop=drop,projection=label,columns=add.T.tolist(),multiplicities=mult.tolist()))
    tag="_".join(map(str,args.parent)) if args.parent else "chen" if args.only_chen else "all"
    name=f"ternary_suffix_{tag}_{args.drop}_{args.tail}_{args.max_rank}_{args.seconds:g}{'_public' if args.public else ''}.json"
    (HERE/name).write_text(json.dumps(dict(trials=logs,candidates=list(cells.values())),indent=1)+"\n")
    print(name,len(logs),[(n,k,c["d"]) for (n,k),c in sorted(cells.items())],flush=True)


if __name__=="__main__":
    main()
