"""Exact light-shell minima and projective substitutions on occupied three-dimensional spaces."""
import argparse
from collections import defaultdict
from functools import cache,lru_cache
from itertools import combinations
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp

from audit import HERE,ROOT
from projective_lines import archive,bank,field,matrix_product,native,nullspace,spectrum


@cache
def geometry(q):
    pts=[]
    for i in range(1,q**3):
        v=[i//q**j%q for j in range(3)]
        if next(x for x in v if x)==1:
            pts.append(v)
    pts=np.array(pts,dtype=np.uint8)
    hits=(matrix_product(q,pts,pts.T)!=0).astype(np.int32)
    return pts,hits


def layouts(q,g,limit,sparse):
    add,mul,_,inv=field(q)
    pg,_=geometry(q)
    def key(v):
        ix=np.flatnonzero(v)
        return mul[inv[v[ix[0]]],v].tobytes() if len(ix) else None
    groups=defaultdict(list)
    for j,col in enumerate(g.T):
        v=key(col)
        if v is not None:
            groups[v].append(j)
    points=sorted(v[0] for v in groups.values())
    triples=set()
    cross=defaultdict(list)
    for i,j in combinations(points,2):
        for s in range(1,q):
            v=key(add[g[:,i],mul[s,g[:,j]]])
            if v in groups:
                triples.update(tuple(sorted((i,j,z))) for z in points if z not in (i,j,groups[v][0]))
            for a,b in cross[v]:
                if len({i,j,a,b})==4:
                    triples.add(tuple(sorted((i,j,a))))
            cross[v].append((i,j))
    for v in groups.values():
        if len(v)>1:
            i=v[0]
            triples.update(tuple(sorted((i,j,z))) for j,z in combinations(points,2) if i not in (j,z))
    rng=np.random.default_rng(1327)
    extra={tuple(sorted(map(int,rng.choice(points,3,replace=False)))) for _ in range(sparse)} if len(points)>=3 else set()
    extra.update(combinations(points[-7:],3))
    seen=set()
    preferred,others=[],[]
    for basis in sorted(triples|extra):
        z=matrix_product(q,pg,g[:,basis].T)
        keys=[key(x) for x in z]
        if None in keys:
            continue
        loc=[groups.get(v,[]) for v in keys]
        ids=tuple(sorted(j for v in loc for j in v))
        if ids in seen:
            continue
        seen.add(ids)
        record=(basis,ids,tuple(map(len,loc)))
        (preferred if basis in extra else others).append(record)
    others.sort(key=lambda row:(-len(row[1]),row[0]))
    return preferred+(others[:limit] if limit else others),len(seen)


def optimal(q,c,core,t,d,seconds,hits=None,rank=3):
    if hits is None:
        _,hits=geometry(q)
    v=len(c)
    cap=min(core,int(c.min())+t)
    needs=np.maximum(0,d-c)
    if d>cap or needs.sum()>q**(rank-1)*t or ((1-hits)@needs).max()>q**(rank-2)*t:
        return None,"bound"
    allowed=np.all(hits[needs==t],axis=0) if t else np.ones(v,dtype=bool)
    size=int(allowed.sum())
    if not size:
        return None,"bound"
    mat=np.vstack((np.r_[np.ones(size),0],np.column_stack((hits[:,allowed],-np.ones(v)))))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="Unrecognized options detected.*")
        out=milp(np.r_[np.zeros(size),-1],integrality=np.ones(size+1),
             bounds=Bounds(np.r_[np.zeros(size),d],np.r_[np.full(size,t),cap]),
             constraints=LinearConstraint(mat,np.r_[t,-c],np.r_[t,np.full(v,np.inf)]),
             options=dict(time_limit=seconds,threads=1))
    if out.x is None:
        return None,"excluded" if out.status==2 else "limited"
    x=np.zeros(v,dtype=np.int32)
    x[allowed]=np.rint(out.x[:size]).astype(np.int32)
    assert x.sum()==t and (x>=0).all() and min(core,int((c+hits@x).min()))>=d
    return x,"optimal" if out.status==0 else "incumbent"


def control(exe):
    rng=np.random.default_rng(317)
    for q in (3,4,5,8):
        pg,hits=geometry(q)
        g=np.column_stack((np.eye(4,dtype=np.uint8),rng.integers(0,q,size=(4,11),dtype=np.uint8)))
        basis=(1,2,3)
        head,profiles=native(exe,q,g,np.full((3,257),1000),0,[basis])
        ms=np.array([[i//q**j%q for j in range(4)] for i in range(1,q**4)],dtype=np.uint8)
        ws=matrix_product(q,ms,g)
        w=np.count_nonzero(ws,axis=1)
        assert w.min()==head[0] and head[2]==1
        _,core,*c=profiles[0]
        assert w[(ws[:,basis]==0).all(axis=1)].min()==core
        _,mul,_,_=field(q)
        for v,dc in zip(pg,c,strict=True):
            mask=np.zeros(len(w),dtype=bool)
            for a in range(1,q):
                mask|=(ws[:,basis]==mul[a,v]).all(axis=1)
            assert w[mask].min()==dc
        cost=np.array(c)
        d=min(core,max(int((cost+hits[:,j]).min()) for j in range(len(pg))))
        x,status=optimal(q,cost,core,1,d,2)
        assert status=="optimal" and min(core,int((cost+hits@x).min()))==d


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--q",type=int,required=True,choices=(3,4,5,7,8))
    cli.add_argument("--parent",nargs=2,type=int)
    cli.add_argument("--limit",type=int,default=150)
    cli.add_argument("--sparse",type=int,default=35)
    cli.add_argument("--delta",type=int,default=7)
    cli.add_argument("--seconds",type=float,default=0.35)
    cli.add_argument("--messages",type=int,default=20000000)
    args=cli.parse_args()
    exe=args.solver.resolve()
    control(exe)
    q=args.q
    pg,hits=geometry(q)
    missing=[np.flatnonzero(hits[:,j]==0) for j in range(len(pg))]
    # For each surviving message on a restricted plane, choose a column
    # that vanishes on it without vanishing on that entire plane.
    representatives=[[next(j for j in missing[u] if j!=i) for u in line] for i,line in enumerate(missing)]
    table={tuple(map(int,key.split(","))):v for key,v in json.loads((ROOT/f"codetables_gf{q}.json").read_text()).items()}
    records,donors=bank(q)
    if q==3:
        for i,c in enumerate(json.loads((HERE/"ternary_completion_cells.json").read_text())["cells"]):
            records.append((c["n"],c["k"],c["d"]))
            donors.setdefault(tuple(c["rows"]),("ternary_completion_cells.json",i,c))
    records.extend(tuple(map(int,line.split()[1:])) for line in (ROOT/"external_floors_2026.txt").read_text().splitlines()
                   if line.startswith(f"GF{q} "))
    records.extend((n,k,v[0]) for (n,k),v in table.items())
    @cache
    def floor(n,k):
        return max((d-max(0,l-(j-k)-n) for l,j,d in records if j>=k),default=0)
    @lru_cache(maxsize=8192)
    def solve(c,core,t,d):
        return optimal(q,np.array(c),core,t,d,args.seconds)
    logs,cells=[],{}
    for rows,(file,index,parent) in donors.items():
        n,k=parent["n"],parent["k"]
        if k<=3 or n>244 or q**k>args.messages or (args.parent and [n,k]!=args.parent):
            continue
        g=np.array([list(map(int,s)) for s in rows],dtype=np.uint8)
        selected,available=layouts(q,g,args.limit,args.sparse)
        if not selected:
            continue
        head,data=native(exe,q,g,np.zeros((3,257),dtype=np.int32),args.delta,[r[0] for r in selected])
        rec=dict(file=file,index=index,n=n,k=k,exact=head[0],A_d=head[1],listed=available,selected=len(selected),
                 optimized=0,limited=0)
        logs.append(rec)
        if head[0]!=parent["d"] or isinstance(parent.get("A_d"),int) and head[1]!=parent["A_d"]:
            rec["parent_mismatch"]=True
            continue
        local={}
        def target(l,j):
            if (l,j) not in table or l>256:
                return 1000
            d=max(floor(l,j),cells.get((l,j),{}).get("d",0),local.get((l,j),(0,))[0])+1
            return d if d<=table[l,j][1] else 1000
        for (basis,occupied,mult),(_,core,*values) in zip(selected,data,strict=True):
            b=len(occupied)
            cost=np.array(values)-hits@np.array(mult)
            linecost=cost[np.array(missing)]
            for t in range(max(0,b-args.delta),b+args.delta+1):
                l=n-b+t
                d=target(l,k)
                if core>=d and int(cost.min())+t>=d:
                    counts,status=solve(tuple(map(int,cost)),core,t,d)
                    rec["optimized"]+=status!="bound"
                    rec["limited"]+=status in ("limited","incumbent")
                    if counts is not None:
                        dd=min(core,int((cost+hits@counts).min()))
                        local[l,k]=(dd,basis,occupied,-1,counts.tolist())
                d=target(l,k-1)
                if core<d:
                    continue
                ok=(linecost.min(axis=1)+t>=d)&(np.maximum(0,d-linecost).sum(axis=1)<=q*t)
                for i in np.flatnonzero(ok):
                    c=linecost[i]
                    dd=min(core,int(c.min())+t)
                    while np.maximum(0,dd-c).sum()>q*t:
                        dd-=1
                    if dd<target(l,k-1):
                        continue
                    counts=np.zeros(len(pg),dtype=np.int32)
                    left=t
                    for j,v in zip(representatives[i],c,strict=True):
                        counts[j]=min(left,t+int(v)-dd)
                        left-=int(counts[j])
                    assert left==0
                    local[l,k-1]=(dd,basis,occupied,int(i),counts.tolist())
        for (l,j),(dd,basis,occupied,cut,counts) in local.items():
            matrix=matrix_product(q,g[:,basis],pg.T)
            final=np.column_stack((np.delete(g,occupied,axis=1),np.repeat(matrix,counts,axis=1)))
            if cut>=0:
                final=matrix_product(q,nullspace(q,matrix[:,[cut]].T),final)
            hist=spectrum(q,final)
            assert final.shape==(j,l) and min(w for w in hist if w)==dd
            cells[l,j]=dict(n=l,k=j,d=dd,A_d=hist[dd],spectrum=hist,rows=["".join(map(str,v)) for v in final],
                       file=file,index=index,guaranteed=dd,floor=floor(l,j),
                       recipe=dict(basis=basis,removed=occupied,constraint=cut,counts=counts))
    tag="_".join(map(str,args.parent)) if args.parent else "all"
    name=f"projective_planes_{q}_{tag}_{args.limit}_{args.sparse}_{args.delta}_{args.messages}_{args.seconds:g}.json"
    name=archive(HERE/name,dict(field=q,trials=logs,candidates=list(cells.values()))).name
    print(name,len(logs),[(n,k,v["d"]) for (n,k),v in sorted(cells.items())],flush=True)


if __name__=="__main__":
    main()
