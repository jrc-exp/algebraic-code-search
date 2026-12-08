"""Check exact exchange neighborhoods of near-quadric packings in the entire projective space."""
import argparse
from itertools import combinations
import json
from math import comb
from pathlib import Path
import subprocess

import numpy as np

from quadric_packing import HERE,floors,prepare,verify


def native(exe,inc,jobs):
    lines=[f"{inc.shape[1]} {len(inc)} {len(jobs)}"]
    for plane in inc:
        sites=np.flatnonzero(plane)
        lines.append(" ".join(map(str,[len(sites),*sites])))
    lines.extend(" ".join(map(str,[len(seed),cap,r,*seed])) for seed,cap,r in jobs)
    raw=subprocess.check_output([exe],input="\n".join(lines)+"\n",text=True,stderr=subprocess.DEVNULL)
    results=[]
    for line,(seed,cap,r) in zip(raw.splitlines(),jobs,strict=True):
        found,bases,nodes,*cols=map(int,line.split())
        result=dict(found=bool(found),bases=bases,insertion_nodes=nodes)
        if found:
            drop,add=cols[:r],cols[r:]
            assert len(drop)==len(add)==r and set(drop)<=set(seed) and not set(add)&set(seed)
            out=sorted((set(seed)-set(drop))|set(add))
            assert len(out)==len(seed) and np.max(inc[:,out].sum(axis=1))<=cap
            result.update(drop=drop,add=add)
        else:
            assert not cols and bases==comb(len(seed),r)
        results.append(result)
    return results


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--radius",type=int,default=3)
    cli.add_argument("source")
    args=cli.parse_args()
    exe=args.solver.resolve()
    inc=np.eye(8,dtype=int)+np.roll(np.eye(8,dtype=int),1,axis=1)
    sample=[([0,1,2,3],1,r) for r in (1,2,3)]
    checks=native(exe,inc,sample)
    assert [c["found"] for c in checks]==[
        any(np.max(inc[:,sorted((set(seed)-set(x))|set(y))].sum(axis=1))<=cap
            for x in combinations(seed,r) for y in combinations(set(range(8))-set(seed),r))
        for seed,cap,r in sample]
    p,inc,_=prepare("whole")
    original,_,_=prepare("quadric")
    mapping={tuple(point):i for i,point in enumerate(p)}
    bounds=floors()
    source=json.loads((HERE/args.source).read_text())
    trials=[];cells={}
    for initial in source["trials"]:
        seed=[mapping[tuple(original[j])] for j in initial["best_ids"]]
        cap=initial["cap"]
        while len(seed) in bounds:
            n=len(seed)
            if bounds[n][0]>=n-cap: break
            if np.max(inc[:,seed].sum(axis=1))<=cap:
                out=seed
            else:
                out=None
                for r in range(1,args.radius+1):
                    data=native(exe,inc,[(seed,cap,r)])[0]
                    trials.append(dict(seed=seed,n=n,cap=cap,r=r,**data))
                    if data["found"]:
                        out=sorted((set(seed)-set(data["drop"]))|set(data["add"]))
                        break
                if out is None: break
            cert=verify(p[out])
            assert cert["d"]>=n-cap
            if n not in cells or cells[n]["d"]<cert["d"]:
                cells[n]=dict(**cert,floor=bounds[n][0],recipe=dict(cap=cap,point_ids=out))
            occupied=inc[:,out].sum(axis=1)
            available=sorted(set(range(len(p)))-set(out))
            loss=inc[occupied>=cap][:,available].sum(axis=0)
            seed=out+[available[int(loss.argmin())]]
    path=HERE/f"repair_{Path(args.source).stem}_r{args.radius}.json"
    path.write_text(json.dumps(dict(source=args.source,max_radius=args.radius,trials=trials,
                                    cells=[cells[n] for n in sorted(cells)]),indent=1)+"\n")
    print(path.name,[(n,c["d"]) for n,c in sorted(cells.items())],flush=True)


if __name__=="__main__":
    main()
