"""Repair almost-valid parity-check sets by hitting every violated quadruple, then completing exactly."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import random
import subprocess

import numpy as np

from audit import HERE
from four_general import verify
from projective_lines import archive,field


def conflicts(q,r,pts):
    add,mul,_,inv=field(q)
    place=q**np.arange(r)
    vectors=(np.array(pts)[:,None]//place%q).astype(np.uint8)
    lines=defaultdict(list)
    for j in range(1,len(pts)):
        sums=add[vectors[j],mul[vectors[:j,None,:],np.arange(1,q)[None,:,None]]].reshape(-1,r)
        norm=mul[sums,inv[sums[np.arange(len(sums)),(sums!=0).argmax(axis=1)]][:,None]]
        for i,point in enumerate(norm@place):
            lines[int(point)].append((1<<j)|(1<<(i//(q-1))))
    assert set(pts).isdisjoint(lines)
    masks={a|b for pairs in lines.values() for a,b in combinations(pairs,2)}
    assert all(m.bit_count()==4 for m in masks)
    return sorted(masks)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("--solver",required=True,type=Path)
    p.add_argument("--sample",type=int,default=400)
    p.add_argument("--budget",type=int,default=50000)
    p.add_argument("--depth",type=int,nargs="+",default=[3,4,5,6,7])
    p.add_argument("--seed",type=int,default=924)
    a=p.parse_args()
    raw=json.loads(a.source.read_text())
    q,r,target=raw["field"],raw["rank"],raw["target"]
    add,mul,_,_=field(q)
    log=[]
    winner=[]
    for idx,t in sorted(enumerate(raw["trials"]),key=lambda v:v[1]["loss"]):
        pts=t["points"]
        edge=conflicts(q,r,pts)
        assert len(edge)==t["loss"] and len(pts)==target
        if not edge:
            continue
        for depth in a.depth:
            rng=random.Random(a.seed+idx*100+depth)
            selected=[]
            total=0
            for indices in combinations(range(target),depth):
                mask=sum(1<<i for i in indices)
                if all(mask&bad for bad in edge):
                    total+=1
                    if len(selected)<a.sample:
                        selected.append(mask)
                    else:
                        pos=rng.randrange(total)
                        if pos<a.sample:
                            selected[pos]=mask
            if not selected:
                continue
            rng.shuffle(selected)
            inp=[f"{q} {r} {a.budget} {target} 0 {len(pts)}"," ".join(map(str,add.flat)),
                 " ".join(map(str,mul.flat))," ".join(map(str,pts)),str(len(selected))," ".join(map(str,selected))]
            out=subprocess.check_output([a.solver.resolve(),"--fix-masks"],input="\n".join(inp)+"\n",text=True,
                                        stderr=subprocess.DEVNULL)
            tried,pools,nodes,limited,n,*winner=map(int,out.split())
            assert len(winner)==n
            log.append(dict(trial=idx,depth=depth,covers=total,sampled=len(selected),tried=tried,pools=pools,
                            nodes=nodes,limited=bool(limited),conflicting_quadruples=edge))
            if winner:
                assert n==target
                verify(q,r,winner)
                break
        if winner:
            break
    tag=f"{q}_{r}_{target}_{a.sample}_{a.budget}_{a.seed}_"+"_".join(map(str,a.depth))+"_"+a.source.stem
    path=archive(HERE/f"four_fix_masks_{tag}.json",dict(field=q,rank=r,target=target,source=a.source.name,
               seed=a.seed,trials=log,points=winner))
    print(path.name,len(log),sum(v["tried"] for v in log),len(winner),flush=True)


if __name__=="__main__":
    main()
