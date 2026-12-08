"""Find the best hyperplane subcode of each ternary parent, up to a specified cap."""
import argparse
from functools import cache
import json
from pathlib import Path
import subprocess

import numpy as np

from audit import HERE,ROOT
from ternary_completion import inputs
from ternary_completion_cells import certificate
from ternary_coset import kernel
from ternary_suffix import encode,profile


def native(exe,g,d,cap):
    k,n=g.shape
    data="\n".join([f"{n} {k} {d} {cap}",*map(encode,g)])+"\n"
    raw=subprocess.check_output([exe],input=data,text=True,stderr=subprocess.DEVNULL)
    return list(map(int,raw.split()))


def control(exe):
    rng=np.random.default_rng(798)
    for k,n in ((3,14),(4,17),(7,119)):
        g=rng.integers(0,3,size=(k,n),dtype=np.int32)
        msgs=np.array([[i//3**j%3 for j in range(k)] for i in range(1,3**k)])
        weights=np.count_nonzero(msgs@g%3,axis=1)
        d=int(weights.min())
        maxsub=max(int(weights[msgs@a%3==0].min()) for a in msgs)
        for cap in (d+1,maxsub+2):
            actual,best,a,_=native(exe,g,d,cap)
            assert (actual,best)==(d,min(maxsub,cap))
            if best>d:
                v=np.array([a//3**i%3 for i in range(k)])
                assert min(int(weights[msgs@v%3==0].min()),cap)==best


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--profile",type=Path,required=True)
    cli.add_argument("--drop",type=int,default=0,help="Try each suffix length from zero through this many deletions")
    cli.add_argument("--tail",type=int,default=12)
    cli.add_argument("--public",action="store_true")
    args=cli.parse_args()
    exe=args.solver.resolve()
    control(exe)
    records,bank=inputs(args.public)
    for i,c in enumerate(json.loads((HERE/"ternary_completion_cells.json").read_text())["cells"]):
        records.append((c["n"],c["k"],c["d"]))
        bank.setdefault(tuple(c["rows"]),("ternary_completion_cells.json",i,c))
    table={tuple(map(int,key.split(","))):v for key,v in json.loads((ROOT/"codetables_gf3.json").read_text()).items()}
    records.extend((n,k,v[0]) for (n,k),v in table.items())
    records.extend(tuple(map(int,line.split()[1:])) for line in (ROOT/"external_floors_expanded_2026-12-06.txt").read_text().splitlines()
                   if line.startswith("GF3 "))
    @cache
    def floor(n,k):
        return max(d-max(0,l-(j-k)-n) for l,j,d in records if j>=k)
    logs,cells=[],{}
    for rows,(file,index,c) in bank.items():
        n,k,d=c["n"],c["k"],c["d"]
        if not 2<=k<=15 or n>256:
            continue
        parent=np.array([list(map(int,s)) for s in rows],dtype=np.int32)
        for drop in range(min(args.drop,n-k)+1):
            l=n-drop
            jobs=[(t,floor(l+t,k)+1) for t in range(args.tail+1) if (l+t,k) in table and l+t<=256
                     and floor(l+t,k)<min(table[l+t,k][1],d+t)]
            subgoal=floor(l,k-1)+1 if (l,k-1) in table else 999
            # One more than the largest useful goal suffices for the sieve. A
            # returned winning witness receives a separate uncapped enumeration.
            cap=max([d+1,*(v+1 for _,v in jobs),*([subgoal+1] if subgoal<999 else [])])
            g=parent[:,:l]
            actual,best,packed,slices=native(exe,g,d-drop,cap)
            record=dict(file=file,index=index,n=n,k=k,drop=drop,expected_lower=d-drop,d=actual,
                        best_kernel_capped=best,cap=cap,slices=slices)
            logs.append(record)
            if actual<d-drop or not packed:
                continue
            if not (best>=subgoal or any(min(best,actual+t)>=need for t,need in jobs)):
                continue
            a=np.array([packed//3**j%3 for j in range(k)],dtype=np.int32)
            core,cost=profile(args.profile.resolve(),g,a[:,None])
            assert min(core,int(cost[0]))==actual and min(core,cap)==best
            record.update(column=packed,kernel=core,coset=int(cost[0]))
            attempts=[]
            if core>=subgoal:
                attempts.append((l,k-1,core,kernel(a[None,:])@g%3,"subcode",0))
            for t,need in jobs:
                dist=min(core,int(cost[0])+t)
                if dist>=need:
                    attempts.append((l+t,k,dist,np.column_stack((g,np.repeat(a[:,None],t,axis=1))),"suffix",t))
            for nn,kk,dd,mat,mode,t in attempts:
                if dd<=cells.get((nn,kk),{}).get("d",0):
                    continue
                cert=certificate(mat.astype(np.int8))
                assert cert["d"]==dd
                cells[nn,kk]=dict(**cert,file=file,index=index,floor=floor(nn,kk),guaranteed=dd,
                                  recipe=dict(drop=drop,mode=mode,column=packed,tail=t))
    name=f"ternary_blocking_{args.drop}_{args.tail}{'_public' if args.public else ''}.json"
    (HERE/name).write_text(json.dumps(dict(trials=logs,candidates=list(cells.values())),indent=1)+"\n")
    print(name,len(logs),[(n,k,c["d"]) for (n,k),c in sorted(cells.items())],flush=True)


if __name__=="__main__":
    main()
