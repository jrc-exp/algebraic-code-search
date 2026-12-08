"""Replace all columns on an occupied ternary projective plane, wherever they occur."""
import argparse
from collections import defaultdict
from functools import cache,lru_cache
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from audit import HERE,ROOT
from ternary_completion import inputs
from ternary_completion_cells import certificate
from ternary_suffix import optimize,profile,projective


def key(v):
    nz=np.flatnonzero(v)
    return (v*int(v[nz[0]])%3).astype(np.uint8).tobytes() if len(nz) else None


def planes(g):
    # In a plane with four occupied points, either three are collinear or
    # two disjoint pairs meet at a third point. This avoids scanning all triples.
    groups=defaultdict(list)
    for j,v in enumerate(g.T):
        z=key(v)
        if z is not None:
            groups[z].append(j)
    points=sorted(pts[0] for pts in groups.values())
    centers=defaultdict(list)
    triples=set()
    for i,j in combinations(points,2):
        a,b=g[:,i],g[:,j]
        for v in ((a+b)%3,(a-b)%3):
            z=key(v)
            if z in groups:
                triples.update(tuple(sorted((i,j,c))) for c in points if c not in (i,j,groups[z][0]))
            for m,n in centers[z]:
                if len({i,j,m,n})==4:
                    triples.add(tuple(sorted((i,j,m))))
            centers[z].append((i,j))
    for group in groups.values():
        if len(group)>1:
            head=group[0]
            triples.update(tuple(sorted((head,i,j))) for i,j in combinations(points,2) if head not in (i,j))
    pg=projective(3)[0]
    seen=set()
    for basis in sorted(triples):
        q=g[:,basis]
        cols=pg@q.T%3
        directions=[key(v) for v in cols]
        if None in directions:
            continue
        coord=[groups.get(v,[]) for v in directions]
        occupied=tuple(sorted(j for part in coord for j in part))
        if len(occupied)<4 or occupied in seen:
            continue
        seen.add(occupied)
        yield basis,occupied,np.array(list(map(len,coord)),dtype=np.int32)


def sample(g,d,cap,window):
    def span(rows):
        out=np.zeros((1,g.shape[1]),dtype=np.int8)
        for v in rows:
            out=np.concatenate((out,(out+v)%3,(out+2*v)%3))
        return out
    cut=min(7,len(g))
    g=g.astype(np.int8)
    small=span(g[:cut])
    shells=defaultdict(list)
    counts=np.zeros(g.shape[1]+1,dtype=np.int64)
    for v in span(g[cut:]):
        block=(small+v)%3
        weights=np.count_nonzero(block,axis=1)
        bins=np.bincount(weights,minlength=len(counts))
        for w in range(d,min(d+window,g.shape[1])+1):
            free=cap-int(counts[w])
            if bins[w] and free>0:
                shells[w].append(block[np.flatnonzero(weights==w)[:free]])
        counts+=bins
    assert counts[0]==1 and int(np.flatnonzero(counts[1:])[0])+1==d
    blocks=[(w,np.concatenate(a)) for w,a in sorted(shells.items())]
    return (np.concatenate([a for _,a in blocks]),np.concatenate([np.full(len(a),w) for w,a in blocks]),
            min([w for w in range(d,min(d+window,g.shape[1])+1) if counts[w]>cap]+[d+window+1]))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--parent",nargs=2,type=int)
    cli.add_argument("--limit",type=int,default=300,help="Maximum number of dense planes per donor; zero is exhaustive")
    cli.add_argument("--seconds",type=float,default=0.5)
    cli.add_argument("--delta",type=int,default=6)
    cli.add_argument("--max-dimension",type=int,default=14)
    args=cli.parse_args()
    exe=args.solver.resolve()
    rng=np.random.default_rng(175)
    from ternary_coset import rref
    for _ in range(4):
        control=rng.integers(0,3,size=(4,12),dtype=np.int32)
        control[:,1]=control[:,0]
        expected=set()
        for basis in combinations(range(12),3):
            sub=control[:,basis].T
            if len(rref(sub)[0])==3:
                occupied=tuple(j for j,x in enumerate(control.T) if x.any() and len(rref(np.vstack((sub,x)))[0])==3)
                if len(occupied)>=4:
                    expected.add(occupied)
        assert expected=={pos for _,pos,_ in planes(control)}
    table={tuple(map(int,key.split(","))):v for key,v in json.loads((ROOT/"codetables_gf3.json").read_text()).items()}
    records,donors=inputs(True)
    records.extend((n,k,v[0]) for (n,k),v in table.items())
    records.extend(tuple(map(int,line.split()[1:])) for line in (ROOT/"external_floors_expanded_2026-12-06.txt").read_text().splitlines()
                   if line.startswith("GF3 "))
    for i,c in enumerate(json.loads((HERE/"ternary_completion_cells.json").read_text())["cells"]):
        records.append((c["n"],c["k"],c["d"]))
        donors.setdefault(tuple(c["rows"]),("ternary_completion_cells.json",i,c))
    @cache
    def floor(n,k):
        return max(d-max(0,l-(j-k)-n) for l,j,d in records if j>=k)
    pg,ids,hits=projective(3)
    lookup=np.zeros(27,dtype=np.int32)
    for i,(pt,id) in enumerate(zip(pg,ids,strict=True)):
        lookup[id]=lookup[int(((-pt)%3)@np.array([1,3,9]))]=i+1
    lines=(1-hits)
    @lru_cache(maxsize=8192)
    def solve(cost,core,t,d):
        return optimize(np.array(cost),core,3,t,d,args.seconds)
    def plausible(cost,core,t,d):
        needs=np.maximum(0,d-cost)
        return core>=d and needs.max()<=t and needs.sum()<=9*t and (lines@needs).max()<=3*t
    logs,cells=[],{}
    for rows,(file,index,parent) in donors.items():
        n,k,d=parent["n"],parent["k"],parent["d"]
        if not 4<=k<=args.max_dimension or n>240 or (args.parent and [n,k]!=args.parent):
            continue
        g=np.array([list(map(int,s)) for s in rows],dtype=np.int32)
        flats=sorted(planes(g),key=lambda x:(-len(x[1]),x[0]))
        selected=flats[:args.limit] if args.limit else flats
        if not selected:
            continue
        words,weights,complete=sample(g,d,1024,10)
        rec=dict(file=file,index=index,n=n,k=k,planes=len(flats),selected=len(selected),exact_profiles=0,
                 optimized=0,limited=0)
        logs.append(rec)
        for basis,occupied,multiplicities in selected:
            q=g[:,basis]
            b=len(occupied)
            labels=lookup[words[:,basis]@np.array([1,3,9])]
            estimates=np.full(14,n+1,dtype=np.int32)
            np.minimum.at(estimates,labels,weights)
            removed=hits@multiplicities
            costs=estimates[1:]-removed
            core=int(estimates[0])
            exact=bool(np.all(estimates<=complete))
            for t in range(max(0,b-args.delta),b+args.delta+1):
                length=n-b+t
                if (length,k) not in table or length>256:
                    continue
                target=max(floor(length,k),cells.get((length,k),{}).get("d",0))+1
                if target>table[length,k][1] or not plausible(costs,core,t,target):
                    continue
                if not exact:
                    core,old=profile(exe,g,q)
                    costs=old-removed
                    rec["exact_profiles"]+=1
                    exact=True
                    if not plausible(costs,core,t,target):
                        continue
                mult,status=solve(tuple(map(int,costs)),core,t,target)
                rec["optimized"]+=1
                rec["limited"]+=status in ("limited","incumbent")
                if mult is None:
                    continue
                add=np.repeat(q@pg.T%3,mult,axis=1)
                final=np.column_stack((np.delete(g,occupied,axis=1),add))
                cert=certificate(final.astype(np.int8))
                assert cert["d"]==min(core,int((costs+hits@mult).min())) and cert["d"]>=target
                cells[length,k]=dict(**cert,guaranteed=cert["d"],file=file,index=index,floor=floor(length,k),
                         recipe=dict(basis=basis,removed=occupied,old=multiplicities.tolist(),new=mult.tolist()))
    tag="_".join(map(str,args.parent)) if args.parent else "all"
    name=f"ternary_plane_{tag}_{args.limit}_{args.delta}_{args.max_dimension}_{args.seconds:g}.json"
    (HERE/name).write_text(json.dumps(dict(trials=logs,candidates=list(cells.values())),indent=1)+"\n")
    print(name,len(logs),[(n,k,c["d"]) for (n,k),c in sorted(cells.items())],flush=True)


if __name__=="__main__":
    main()
