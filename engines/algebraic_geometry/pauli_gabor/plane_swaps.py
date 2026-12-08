"""Search unrestricted quadric subsets, then verify occupancy and complete weight spectra."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from quadric_packing import HERE,floors,prepare,verify


def native(exe,inc,jobs):
    lines=[f"{inc.shape[1]} {len(inc)} {len(jobs)}"]
    for row in inc:
        points=np.flatnonzero(row).tolist()
        lines.append(" ".join(map(str,[len(points),*points])))
    lines.extend(" ".join(map(str,job)) for job in jobs)
    raw=subprocess.check_output([exe],input="\n".join(lines)+"\n",text=True,stderr=subprocess.DEVNULL)
    results=[]
    for line,(n,cap,_,_) in zip(raw.splitlines(),jobs,strict=True):
        excess,*points=map(int,line.split())
        count=inc[:,points].sum(axis=1)
        assert len(set(points))==n and np.maximum(count-cap,0).sum()==excess
        results.append((excess,points))
    return results


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--space",choices=["quadric","whole"],default="quadric")
    cli.add_argument("--steps",type=int,default=30000)
    cli.add_argument("--seeds",type=int,default=4)
    cli.add_argument("--caps",nargs="+",type=int,default=[5,6,7,8,9])
    args=cli.parse_args()
    exe=args.solver.resolve()
    # A cycle on six points can accommodate three independent points at cap one.
    cycle=np.eye(6,dtype=int)+np.roll(np.eye(6,dtype=int),1,axis=1)
    control=native(exe,cycle,[(3,1,1000,521),(4,1,1000,522)])
    assert [x[0] for x in control]==[0,2]
    points,inc,_=prepare(args.space)
    bounds=floors()
    log=[];cells={}
    for cap in args.caps:
        lengths=sorted(n for n,(lo,hi) in bounds.items() if n<len(points) and n<=130 and lo<n-cap<=hi)
        for n in lengths:
            jobs=[(n,cap,args.steps,11621+117*cap+941*n+i) for i in range(args.seeds)]
            answers=native(exe,inc,jobs)
            excess,ids=min(answers)
            log.append(dict(n=n,cap=cap,seeds=[job[-1] for job in jobs],excesses=[a[0] for a in answers],best_ids=ids))
            if excess: break
            cert=verify(points[ids])
            assert cert["d"]>=n-cap
            if n not in cells or cells[n]["d"]<cert["d"]:
                cells[n]=dict(**cert,floor=bounds[n][0],recipe=dict(cap=cap,point_ids=ids))
        print(args.space,"cap",cap,"last",log[-1]["n"] if log else None,
              "cells",[(n,v["d"]) for n,v in sorted(cells.items())],flush=True)
    tag="_".join(map(str,args.caps))
    path=HERE/f"swaps_{args.space}_{args.steps}_{args.seeds}_{tag}.json"
    path.write_text(json.dumps(dict(space=args.space,steps=args.steps,trials=log,
                                    cells=[cells[n] for n in sorted(cells)]),indent=1)+"\n")


if __name__=="__main__":
    main()
