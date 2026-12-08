"""Remove short messages from Fourier near misses by one or two linear constraints."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from audit import HERE
from field_quotient import points,search_bank
from global_checks import columns
from projective_lines import archive,field,matrix_product,nullspace,spectrum


def native(exe,q,g,targets,budget):
    add,mul,_,_=field(q)
    k,n=g.shape
    lines=[f"{q} {n} {k} 0"," ".join(map(str,add.flat))," ".join(map(str,mul.flat)),"0 "*(3*257),
           *["".join(map(str,row)) for row in g],f"{len(targets)} {budget}",
           *[" ".join(map(str,entry)) for entry in targets]]
    raw=subprocess.check_output([exe,"--fourier-subcodes"],input="\n".join(lines)+"\n",text=True,stderr=subprocess.DEVNULL)
    head,*rest=raw.splitlines()
    md,count=map(int,head.split())
    assert count==len(rest)==len(targets)
    return md,[list(map(int,s.split())) for s in rest]


def control(exe):
    rng=np.random.default_rng(8277)
    for q in (2,3,4,5,7,8,9):
        pts,hits=points(q,3)
        g=np.column_stack((np.eye(3,dtype=np.uint8),rng.integers(0,q,(3,8),dtype=np.uint8)))
        weights=np.count_nonzero(matrix_product(q,pts,g),axis=1)
        d=int(weights.min())+1
        targets=[(d,cut,cut) for cut in (0,1,3)]
        _,results=native(exe,q,g,targets,1000000)
        evaluations=matrix_product(q,pts,g)
        for (d,cut,_),(_,bad,a,b,c,__,___,limited) in zip(targets,results,strict=True):
            assert not limited and bad==np.sum(weights<d)
            normals=pts
            feasible1=False
            for i in range(len(normals)):
                sub=~hits[:,i].astype(bool)
                if np.min(weights[sub])>=d and np.all(evaluations[sub]==0,axis=0).sum()>=cut:
                    feasible1=True
            # In rank three, every codimension-two kernel is a projective point.
            feasible2=np.any((weights>=d)&(g.shape[1]-weights>=cut))
            assert bool(a)==feasible1 and bool(b and c)==bool(feasible2)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--solver",type=Path,required=True)
    p.add_argument("--q",type=int,required=True,choices=(2,3,4,5,7,8,9))
    p.add_argument("--trials",type=int,default=45)
    p.add_argument("--budget",type=int,default=500000)
    p.add_argument("--max-remove",type=int,default=8)
    p.add_argument("--messages",type=int,default=2300000)
    p.add_argument("--all-controls",action="store_true")
    a=p.parse_args()
    q,exe=a.q,a.solver.resolve()
    if a.all_controls:
        control(exe)
    donors,floors=search_bank(q)
    lookup={sha256("".join(rows).encode()).hexdigest():(rows,file,index,parent)
            for rows,(file,index,parent) in donors.items() if q**parent["k"]<=a.messages}
    pool={}
    for src in sorted(HERE.glob("fourier_checks_*.json")):
        if not (src.name.startswith(f"fourier_checks_{q}_") or src.name.startswith(f"fourier_checks_resume_{q}_")):
            continue
        for i,t in enumerate(json.loads(src.read_text())["trials"]):
            if t["parent"] in lookup and t["steps"]:
                key=t["parent"],tuple(t["drop"]),tuple(sorted(t["checks"]))
                if key not in pool or t["loss"]<pool[key][0]:
                    pool[key]=t["loss"],src.name,i,t
    cases=sorted(pool.values(),key=lambda v:(v[0],-v[3]["target"]))
    best,logs={},[]
    for _,src,trial,t in cases[:a.trials]:
        rows,file,index,parent=lookup[t["parent"]]
        g=np.array([list(map(int,s)) for s in rows],dtype=np.uint8)
        initial_keep=np.delete(np.arange(g.shape[1]),t["drop"])
        initial_add=columns(q,len(g),t["checks"])
        near=np.column_stack((g[:,initial_keep],initial_add))
        k,n=near.shape
        goals={}
        for r in (1,2):
            for removed in range(min(n-k,a.max_remove)+1):
                nn,kk=n-removed,k-r
                floor,upper=floors(nn,kk)
                goal=1+max(floor,best.get((nn,kk),{}).get("d",0))
                if goal<=upper and goal<=n:
                    limits=goals.setdefault(goal,[-1,-1])
                    if limits[r-1]<0:
                        limits[r-1]=removed
        targets=[(d,*limits) for d,limits in sorted(goals.items())]
        if not targets:
            continue
        md,results=native(exe,q,near,targets,a.budget)
        logs.append(dict(source=src,trial=trial,parent=t["parent"],minimum=md,goals=targets,results=results))
        for d,_,one,left,right,*__ in results:
            for directions in ([one] if one else [],[left,right] if left else []):
                if not directions:
                    continue
                tr=nullspace(q,columns(q,k,directions).T)
                projected=matrix_product(q,tr,near)
                nonzero=projected.any(axis=0)
                final=projected[:,nonzero]
                kk,nn=final.shape
                floor,upper=floors(nn,kk)
                if d<=max(floor,best.get((nn,kk),{}).get("d",0)) or d>upper:
                    continue
                hist=spectrum(q,final)
                dd=min(w for w in hist if w)
                assert dd>=d
                kept=initial_keep[nonzero[:len(initial_keep)]]
                added=projected[:,len(initial_keep):][:,nonzero[len(initial_keep):]]
                best[nn,kk]=dict(n=nn,k=kk,d=dd,A_d=hist[dd],spectrum=hist,guaranteed=dd,floor=floor,
                    file=file,index=index,rows=["".join(map(str,row)) for row in final],
                    recipe=dict(parent_sha256=t["parent"],keep=kept.tolist(),transform=tr.tolist(),
                                columns=added.T.tolist(),normals=directions,near_source=src,near_index=trial))
    tag="_".join(map(str,(q,a.trials,a.budget,a.max_remove,a.messages)))
    path=archive(HERE/f"expurgate_{tag}.json",dict(field=q,trials=logs,candidates=list(best.values())))
    print(path.name,len(logs),[(v["n"],v["k"],v["d"]) for v in best.values()],flush=True)


if __name__=="__main__":
    main()
