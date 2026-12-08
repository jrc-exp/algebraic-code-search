"""Choose each appended column by an exact additive-character best response."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess

import numpy as np

from audit import HERE
from field_quotient import points,search_bank
from global_checks import columns,cut_sets
from projective_lines import archive,field,matrix_product,spectrum


def native(exe,q,g,t,d,iterations,seed,initial,breakout=False,paired=False):
    add,mul,_,_=field(q)
    k,n=g.shape
    lines=[f"{q} {n} {k} 0"," ".join(map(str,add.flat))," ".join(map(str,mul.flat)),
           "0 "*(3*257),*["".join(map(str,row)) for row in g],f"{t} {d} {iterations} {seed} {len(initial)}",
           " ".join(map(str,initial))]
    mode="--pair-fourier-checks" if paired else "--weighted-fourier-checks" if breakout else "--fourier-checks"
    raw=subprocess.check_output([exe,mode],input="\n".join(lines)+"\n",text=True,stderr=subprocess.DEVNULL)
    md,count,done,loss,*w=map(int,raw.split())
    assert len(w)==t
    return md,count,done,loss,w


def control(exe,fields):
    rng=np.random.default_rng(349572)
    for q in fields:
        k=4 if q<=4 else 3
        pts,hits=points(q,k)
        for t in (1,3,5):
            g=np.column_stack((np.eye(k,dtype=np.uint8),rng.integers(0,q,(k,10),dtype=np.uint8)))
            weights=np.count_nonzero(matrix_product(q,pts,g),axis=1)
            initial=rng.integers(1,q**k,t).tolist()
            for step in (1,2):
                d=int(weights.min())+min(t,step)
                md,_,_,loss,w=native(exe,q,g,t,d,1,601,initial)
                other=np.count_nonzero(matrix_product(q,pts,columns(q,k,initial[1:])),axis=1)
                delta=np.maximum(0,d-weights[:,None]-other[:,None]-hits)
                optimum=int((delta*(delta+1)//2).sum(axis=0).min())
                actual=np.maximum(0,d-weights-np.count_nonzero(matrix_product(q,pts,columns(q,k,w)),axis=1))
                assert md==weights.min() and loss==optimum==int((actual*(actual+1)//2).sum())


def pair_control(exe,fields):
    rng=np.random.default_rng(17123)
    for q in fields:
        k=3
        pts,hits=points(q,k)
        g=np.column_stack((np.eye(k,dtype=np.uint8),rng.integers(0,q,(k,13),dtype=np.uint8)))
        weights=np.count_nonzero(matrix_product(q,pts,g),axis=1)
        for t in (2,4):
            initial=rng.integers(1,q**k,t).tolist()
            d=int(weights.min())+t
            md,_,__,loss,w=native(exe,q,g,t,d,1,3451,initial,paired=True)
            rest=np.count_nonzero(matrix_product(q,pts,columns(q,k,initial[2:])),axis=1)
            optimum=None
            for i in range(len(pts)):
                delta=np.maximum(0,d-weights[:,None]-rest[:,None]-hits[:,i,None]-hits[:,:i+1])
                v=int((delta*(delta+1)//2).sum(axis=0).min())
                optimum=v if optimum is None else min(v,optimum)
            actual=np.maximum(0,d-weights-np.count_nonzero(matrix_product(q,pts,columns(q,k,w)),axis=1))
            assert md==weights.min() and loss==optimum==int((actual*(actual+1)//2).sum())


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--q",type=int,choices=(2,3,4,5,7,8,9),required=True)
    cli.add_argument("--parent",type=int,nargs=2,required=True)
    cli.add_argument("--depth",type=int,default=7)
    cli.add_argument("--random",type=int,default=5)
    cli.add_argument("--tail",type=int,nargs=2,default=(4,7))
    cli.add_argument("--steps",type=int,default=32)
    cli.add_argument("--messages",type=int,default=2000000)
    cli.add_argument("--restarts",type=int,default=1)
    cli.add_argument("--all-controls",action="store_true")
    cli.add_argument("--paired",action="store_true")
    args=cli.parse_args()
    q,exe=args.q,args.solver.resolve()
    control(exe,(2,3,4,5,7,8,9) if args.all_controls else (q,))
    if args.paired:
        pair_control(exe,(2,3,4,5,7,8,9) if args.all_controls else (q,))
    donors,floors=search_bank(q)
    logs,best=[],{}
    for rows,(file,index,parent) in donors.items():
        n,k=parent["n"],parent["k"]
        if [n,k]!=args.parent or q**k>args.messages:
            continue
        sha=sha256("".join(rows).encode()).hexdigest()
        seed=int(sha[:15],16)
        g=np.array([list(map(int,row)) for row in rows],dtype=np.uint8)
        rng=np.random.default_rng(seed)
        for cut in cut_sets(g,min(args.depth,n-k),args.random,rng):
            base=np.delete(g,cut,axis=1)
            original=(g[:,list(cut)].T@(q**np.arange(k))).tolist()
            for t in range(args.tail[0],args.tail[1]+1):
                nn=base.shape[1]+t
                lower,upper=floors(nn,k)
                target=max(lower,best.get((nn,k),{}).get("d",0))+1
                if target>min(upper,parent["d"]+t):
                    continue
                for restart in range(args.restarts):
                    initial=original[:t] if restart%2==0 else []
                    md,count,done,loss,w=native(exe,q,base,t,target,args.steps,seed+restart,initial,paired=args.paired)
                    assert md>=parent["d"]-len(cut) and (cut or md==parent["d"])
                    logs.append(dict(parent=sha,drop=cut,t=t,target=target,base_minimum=md,
                                     deficient_projective_words=count,steps=done,loss=loss,restart=restart,checks=w))
                    if loss:
                        continue
                    add=columns(q,k,w)
                    final=np.column_stack((base,add))
                    hist=spectrum(q,final)
                    d=min(v for v in hist if v)
                    assert d>=target
                    best[nn,k]=dict(n=nn,k=k,d=d,A_d=hist[d],spectrum=hist,rows=["".join(map(str,row)) for row in final],
                                    file=file,index=index,guaranteed=d,floor=lower,
                                    recipe=dict(parent_sha256=sha,drop=list(cut),columns=add.T.tolist()))
                    break
    tag="_".join(map(str,(q,*args.parent,args.depth,args.random,*args.tail,args.steps,args.messages,args.restarts)))
    if args.paired:
        tag+="_paired"
    path=archive(HERE/f"fourier_checks_{tag}.json",dict(field=q,trials=logs,candidates=list(best.values())))
    print(path.name,len(logs),[(v["n"],v["k"],v["d"]) for v in best.values()],flush=True)


if __name__=="__main__":
    main()
