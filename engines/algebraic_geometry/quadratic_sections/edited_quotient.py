"""Puncture or shorten a coordinate before optimizing a different quotient space."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from audit import HERE
from field_quotient import batch_profiles,echelon,evaluate,points,projections,search_bank
from incidence_allocate import Allocator
from projective_lines import archive,field,matrix_product,nullspace


def coordinate_types(q,g,limit,seed):
    """Keep the last two projective types and sample the others reproducibly."""
    _,mul,_,inv=field(q)
    reps={}
    for j,col in enumerate(g.T):
        nz=np.flatnonzero(col)
        if len(nz):
            reps[mul[inv[col[nz[0]]],col].tobytes()]=j
    order=sorted(reps.values(),reverse=True)
    rng=np.random.default_rng(seed)
    tail=order[2:]
    rng.shuffle(tail)
    selected=order[:2]+tail
    return selected[:limit] if limit else selected


def child_matrix(q,g,pos,mode):
    tr=np.eye(len(g),dtype=np.uint8) if mode=="puncture" else nullspace(q,g[:,[pos]].T)
    restricted=matrix_product(q,tr,g)
    mask=restricted.any(axis=0)
    mask[pos]=False
    keep=np.flatnonzero(mask)
    return tr,keep,restricted[:,keep]


def lift(q,g,c,tr,keep,pos,mode):
    rec=c["recipe"]
    comb=matrix_product(q,np.array(rec["transform"],dtype=np.uint8),tr)
    ix=keep[rec["keep"]]
    added=np.array(rec["columns"],dtype=np.uint8).reshape(-1,len(comb)).T
    rebuilt=np.column_stack((matrix_product(q,comb,g[:,ix]),added))
    assert ["".join(map(str,row)) for row in rebuilt]==c["rows"]
    rec.update(transform=comb.tolist(),keep=ix.tolist(),initial_position=pos,initial_mode=mode)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q",type=int,required=True,choices=(2,3,4,5,7,8,9))
    parser.add_argument("--parent",type=int,nargs=2,required=True)
    parser.add_argument("--solver",type=Path,required=True)
    parser.add_argument("--allocator",type=Path,required=True)
    parser.add_argument("--mode",choices=("puncture","shorten"),required=True)
    parser.add_argument("--positions",type=int,default=8)
    parser.add_argument("--rank",type=int,default=5,choices=(3,4,5,6))
    parser.add_argument("--inner",type=int,default=4,choices=(3,4,5))
    parser.add_argument("--sample",type=int,default=500)
    parser.add_argument("--budget",type=int,default=80)
    parser.add_argument("--nodes",type=int,default=12000)
    parser.add_argument("--messages",type=int,default=20000000)
    args=parser.parse_args()
    q,exe=args.q,args.solver.resolve()
    if (q**args.inner-1)//(q-1)>1024:
        parser.error("Maximum quotient has more than 1024 projective points")
    donors,floors=search_bank(q)
    allocator=Allocator(args.allocator,args.nodes)
    allocator.control(points)
    best,logs={},[]
    for rows,(file,index,parent) in donors.items():
        if [parent["n"],parent["k"]]!=args.parent:
            continue
        g=np.array([list(map(int,row)) for row in rows],dtype=np.uint8)
        sha=sha256("".join(rows).encode()).hexdigest()
        if q**(len(g)-int(args.mode=="shorten"))>args.messages:
            continue
        for pos in coordinate_types(q,g,args.positions,int(sha[:16],16)):
            tr,keep,child=child_matrix(q,g,pos,args.mode)
            if len(echelon(q,child)[0])!=len(child):
                continue
            chosen={}
            for label,cols in projections(q,child,args.rank+1,0):
                Q=echelon(q,cols.T)[0].T
                if 1<=Q.shape[1]<=min(args.rank,len(child)-1):
                    chosen.setdefault(Q.tobytes(),(label,Q))
            jobs=list(chosen.values())
            profiles,exact=batch_profiles(exe,q,child,[Q for _,Q in jobs])
            if exact is None:
                continue
            assert exact[0]>=parent["d"]-int(args.mode=="puncture")
            for (label,Q),entry in zip(jobs,profiles,strict=True):
                log=dict(parent=sha,label=label,position=pos,child_d=exact[0])
                previous=best.copy()
                evaluate(exe,q,child,Q,9,3,args.budget,floors,best,(file,index,sha),log,
                         entry,args.inner,allocator,args.sample)
                for key,c in best.items():
                    if previous.get(key) is not c:
                        lift(q,g,c,tr,keep,pos,args.mode)
                logs.append(log)
    tag="_".join(map(str,(q,*args.parent,args.mode,args.positions,args.rank,args.inner,
                         args.sample,args.budget,args.nodes,args.messages)))
    path=archive(HERE/f"edited_quotient_{tag}.json",dict(field=q,trials=logs,candidates=list(best.values())))
    print(path.name,len(logs),[(v["n"],v["k"],v["d"]) for v in best.values()],flush=True)


if __name__=="__main__":
    main()
