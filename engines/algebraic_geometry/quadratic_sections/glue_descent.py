"""Search rare quotient identifications with rank-one moves that preserve a chosen hyperplane."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from audit import HERE,ROOT
from field_quotient import echelon
from glue_search import join,request
from projective_lines import archive,field,matrix_product,spectrum


def native(exe,q,r,d,A,B,steps,fan,seed):
    add,mul,_,_=field(q)
    text="\n".join([f"{q} {r} {d} {steps} {fan} {seed}",*[" ".join(map(str,v.flat)) for v in (add,mul,A,B)]])+"\n"
    raw=subprocess.check_output([exe],input=text,text=True,stderr=subprocess.DEVNULL)
    energy,bad,moves,*basis=map(int,raw.split())
    T=(np.array(basis)[:,None]//q**np.arange(r)%q).astype(np.uint8)
    assert len(echelon(q,T)[0])==r
    ids=np.concatenate([np.arange(q**i,2*q**i) for i in range(r)])
    m=(ids[:,None]//q**np.arange(r)%q).astype(np.uint8)
    loss=np.maximum(0,d-A[ids].astype(np.int32)-B[matrix_product(q,m,T)@(q**np.arange(r))])
    assert int(loss@loss)==energy and np.count_nonzero(loss)==bad
    return energy,bad,moves,T


def control(exe):
    rng=np.random.default_rng(7326)
    for q in (2,3,4,5):
        r=3
        # Construct homogeneous profiles by taking actual generator weights.
        m=(np.arange(q**r)[:,None]//q**np.arange(r)%q).astype(np.uint8)
        profiles=[np.count_nonzero(matrix_product(q,m,rng.integers(0,q,(r,13),dtype=np.uint8)),axis=1) for _ in range(2)]
        for goal in (10,21):
            native(exe,q,r,goal,*profiles,5,2,q)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--profile",type=Path,required=True)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--steps",type=int,default=90)
    cli.add_argument("--fan",type=int,default=3)
    cli.add_argument("--pairs",type=int,default=24)
    args=cli.parse_args()
    exe=args.solver.resolve()
    control(exe)
    data=json.loads(args.source.read_text())
    q,profiles=data["field"],data["profiles"]
    @lru_cache(maxsize=12)
    def load(i):
        p=profiles[i]
        path=ROOT/p["file"]
        if not path.exists():
            path=HERE/p["file"]
        raw=json.loads(path.read_text(encoding="utf-8-sig"))
        entries=raw if isinstance(raw,list) else raw.get("parents",raw.get("cells"))
        def digest(c):
            return sha256("".join(c.get("rows",c.get("rows_hex",[]))).encode()).hexdigest()
        c=entries[p["index"]]
        if digest(c)!=p["parent_sha256"]:
            c=next(v for v in entries if digest(v)==p["parent_sha256"])
        g=np.array([list(map(int,v)) for v in c.get("rows",c.get("rows_hex",[]))],dtype=np.uint8)
        return g,request(args.profile.resolve(),q,g,p["center"],True)
    jobs=[v for v in data["trials"] if 2<=profiles[v["left"]]["r"] and q**profiles[v["left"]]["r"]<=4096]
    # Keep several distinct lengths in the inexpensive first pass.
    counts=Counter()
    def order(v):
        key=v["n"],v["k"]
        seen=counts[key]
        counts[key]+=1
        return (seen,v["expected_numerator"]/(q**profiles[v["left"]]["r"]-1))
    jobs=sorted(jobs,key=order)[:args.pairs]
    best,logs={},[]
    for job in jobs:
        i,j=job["left"],job["right"]
        a,b=profiles[i],profiles[j]
        r=a["r"]
        G,A=load(i)
        H,B=load(j)
        n,k,d=job["n"],job["k"],job["target"]
        if (n,k) in best:
            continue
        energy,bad,moves,T=native(exe,q,r,d,A,B,args.steps,args.fan,937+i*181+j)
        logs.append(dict(left=i,right=j,n=n,k=k,target=d,bad=bad,energy=energy,moves=moves,transform=T.tolist()))
        if energy:
            continue
        final=join(q,G,H,a["center"],b["center"],T)
        h=spectrum(q,final)
        md=min(w for w in h if w)
        assert md>=d
        best[n,k]=dict(n=n,k=k,d=md,A_d=h[md],spectrum=h,rows=["".join(map(str,v)) for v in final],
            guaranteed=md,floor=d-1,file=a["file"],index=a["index"],recipe=dict(parent_sha256=a["parent_sha256"],
            right_file=b["file"],right_index=b["index"],right_sha256=b["parent_sha256"],
            left_kernel=a["center"],right_kernel=b["center"],transform=T.tolist()))
    path=HERE/f"glue_descent_{args.source.stem}_{args.steps}_{args.fan}_{args.pairs}.json"
    path=archive(path,dict(field=q,source=args.source.name,trials=logs,candidates=list(best.values())))
    print(path.name,len(logs),min((v["bad"] for v in logs),default=None),[(v["n"],v["k"],v["d"]) for v in best.values()],flush=True)


if __name__=="__main__":
    main()
