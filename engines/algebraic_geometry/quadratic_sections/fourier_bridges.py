"""Extend a near miss at another length, keeping checks that already cover most short words."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audit import HERE
from field_quotient import search_bank
from fourier_checks import native
from global_checks import columns
from projective_lines import archive,spectrum


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--q",type=int,required=True,choices=(2,3,4,5,7,8,9))
    p.add_argument("--solver",type=Path,required=True)
    p.add_argument("--parents",type=int,default=32)
    p.add_argument("--extensions",type=int,default=6)
    p.add_argument("--steps",type=int,default=20)
    p.add_argument("--messages",type=int,default=2500000)
    p.add_argument("--per-length",type=int,default=3)
    p.add_argument("--relax",action="store_true",help="Reoptimize existing checks while changing the length, including contractions")
    p.add_argument("--paired",action="store_true")
    args=p.parse_args()
    q,exe=args.q,args.solver.resolve()
    donors,floors=search_bank(q)
    lookup={sha256("".join(rows).encode()).hexdigest():(rows,file,index,parent)
            for rows,(file,index,parent) in donors.items() if q**parent["k"]<=args.messages}
    pool={}
    for src in sorted(HERE.glob("fourier_checks_*.json")):
        if not (src.name.startswith(f"fourier_checks_{q}_") or src.name.startswith(f"fourier_checks_resume_{q}_")):
            continue
        for i,t in enumerate(json.loads(src.read_text())["trials"]):
            if t["parent"] not in lookup or (not args.relax and not t["loss"]) or not t["steps"]:
                continue
            parent=lookup[t["parent"]][3]
            n=parent["n"]-len(t["drop"])+t["t"]
            k=parent["k"]
            plausible=[]
            shifts=range(-min(3,t["t"]-1),args.extensions+1) if args.relax else range(1,args.extensions+1)
            for s in shifts:
                if args.relax and not 1<=t["t"]+s<=12:
                    continue
                lower,upper=floors(n+s,k)
                attainable=t["base_minimum"]+t["t"]+s if args.relax else t["target"]-1+s
                if lower<upper and lower<attainable:
                    plausible.append(s)
            if not plausible:
                continue
            key=t["parent"],tuple(t["drop"]),tuple(sorted(t["checks"]))
            entry=(t["loss"],-len(plausible),src.name,i,n,k,t,plausible)
            if key not in pool or entry[:2]<pool[key][:2]:
                pool[key]=entry
    seen={}
    logs,best=[],{}
    for loss,_,source,ix,n,k,trial,allowed in sorted(pool.values(),key=lambda e:e[:4]):
        if seen.get((n,k),0)>=args.per_length:
            continue
        seen[n,k]=seen.get((n,k),0)+1
        rows,file,index,parent=lookup[trial["parent"]]
        g=np.array([list(map(int,s)) for s in rows],dtype=np.uint8)
        kept=np.delete(g,trial["drop"],axis=1)
        near_add=columns(q,k,trial["checks"])
        near=np.column_stack((kept,near_add))
        results=[]
        logs.append(dict(parent=trial["parent"],source=source,index=ix,loss=loss,n=n,k=k,extensions=results))
        md=None
        for size in allowed:
            nn=n+size
            lower,upper=floors(nn,k)
            goal=1+max(lower,best.get((nn,k),{}).get("d",0))
            if goal>upper or (not args.relax and md is not None and md+size<goal):
                continue
            seed=int(trial["parent"][:12],16)+ix
            if args.relax:
                t=trial["t"]+size
                rng=np.random.default_rng(seed+t)
                inherited=rng.permutation(trial["checks"]).tolist()
                initial=([0]*max(0,size)+inherited)[:t]
                md,count,done,newloss,w=native(exe,q,kept,t,goal,args.steps,seed,initial,True,args.paired)
                assert md==trial["base_minimum"]
            else:
                md,count,done,newloss,w=native(exe,q,near,size,goal,args.steps,seed,[],paired=args.paired)
                assert md<trial["target"]
            results.append(dict(size=size,target=goal,minimum=md,deficient_projective_words=count,
                                steps=done,loss=newloss,checks=w))
            if newloss:
                continue
            added=columns(q,k,w) if args.relax else np.column_stack((near_add,columns(q,k,w)))
            final=np.column_stack((kept,added))
            hist=spectrum(q,final)
            d=min(v for v in hist if v)
            assert d>=goal
            best[nn,k]=dict(n=nn,k=k,d=d,A_d=hist[d],spectrum=hist,guaranteed=d,floor=lower,
                            rows=["".join(map(str,row)) for row in final],file=file,index=index,
                            recipe=dict(parent_sha256=trial["parent"],drop=trial["drop"],columns=added.T.tolist(),
                                        near_source=source,near_index=ix))
        if len(logs)>=args.parents:
            break
    tag="_".join(map(str,(q,args.parents,args.extensions,args.steps,args.messages,args.per_length)))
    tag+=("_relax" if args.relax else "")+("_paired" if args.paired else "")
    path=archive(HERE/f"fourier_checks_bridge_{tag}.json",dict(field=q,trials=logs,candidates=list(best.values())))
    print(path.name,len(logs),sum(len(v["extensions"]) for v in logs),
          [(c["n"],c["k"],c["d"]) for c in best.values()],flush=True)


if __name__=="__main__":
    main()
