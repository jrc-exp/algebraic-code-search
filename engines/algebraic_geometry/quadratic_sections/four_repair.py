"""Permit coplanar quadruples temporarily while searching for a larger parity-check set."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from audit import HERE
from four_general import verify
from projective_lines import archive,field


def violations(q,r,pts):
    """Count intersections between distinct secants. Each coplanar quadruple contributes three."""
    add,mul,_,inv=field(q)
    bases=q**np.arange(r)
    g=(np.array(pts)[:,None]//bases%q).astype(np.uint8)
    seen=np.zeros(q**r,dtype=np.int32)
    for j in range(1,len(pts)):
        v=add[g[j],mul[np.arange(1,q)[:,None,None],g[None,:j,:]]].reshape(-1,r)
        assert v.any(axis=1).all()
        canonical=mul[v,inv[v[np.arange(len(v)),(v!=0).argmax(axis=1)]][:,None]]
        np.add.at(seen,canonical@bases,1)
    assert not seen[pts].any()
    hits=int((seen.astype(np.int64)*(seen-1)//2).sum())
    assert hits%3==0
    return hits//3


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--q",type=int,required=True)
    p.add_argument("--rank",type=int,default=5)
    p.add_argument("--target",type=int,required=True)
    p.add_argument("--solver",type=Path,required=True)
    p.add_argument("--steps",type=int,default=4000)
    p.add_argument("--seeds",type=int,default=8)
    p.add_argument("--salt",type=int,default=94003)
    a=p.parse_args()
    q,r=a.q,a.rank
    pool={}
    for prefix in ("four_orbits","four_general","four_exchange","orbit_packing","four_repair"):
        for path in sorted(HERE.glob(f"{prefix}_{q}_*.json")):
            data=json.loads(path.read_text())
            if data["rank"]!=r or data.get("full_rank") is False:
                continue
            cases=data["trials"] if "trials" in data else [data.get("trial",data)]
            for case in cases:
                pts=case["points"]
                if case.get("loss",0) or len(pts)<a.target-3 or len(pts)>=a.target:
                    continue
                key=sha256(",".join(map(str,sorted(pts))).encode()).hexdigest()
                pool.setdefault(key,(path.name,pts))
    add,mul,_,_=field(q)
    logs=[]
    order=sorted(pool.items(),key=lambda v:(-len(v[1][1]),int(v[0][:12],16)^((a.salt*9931091)%2**48)))
    for sha,(source,ids) in order[:a.seeds]:
        verify(q,r,ids)
        seed=int(sha[:13],16)+a.salt
        inp=[f"{q} {r} {a.steps} {a.target} {seed} {len(ids)}"," ".join(map(str,add.flat)),
             " ".join(map(str,mul.flat))," ".join(map(str,ids))]
        raw=subprocess.check_output([a.solver.resolve(),"--repair"],input="\n".join(inp)+"\n",
                                    text=True,stderr=subprocess.DEVNULL)
        initial,loss,steps,n,*pts=map(int,raw.split())
        assert n==len(pts)==a.target and violations(q,r,pts)==loss
        if not loss:
            verify(q,r,pts)
        logs.append(dict(input=source,input_points=ids,seed=seed,initial_loss=initial,loss=loss,
                         steps=steps,n=n,points=pts))
        if not loss:
            break
    tag=f"{q}_{r}_{a.target}_{a.steps}_{a.seeds}_{a.salt}"
    path=archive(HERE/f"four_repair_{tag}.json",dict(field=q,rank=r,target=a.target,trials=logs,
               points=next((v["points"] for v in logs if not v["loss"]),[])))
    print(path.name,[(v["initial_loss"],v["loss"],v["steps"]) for v in logs],flush=True)


if __name__=="__main__":
    main()
