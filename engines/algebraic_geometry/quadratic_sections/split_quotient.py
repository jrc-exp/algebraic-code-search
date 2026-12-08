"""Replace columns in two disjoint small spaces, retaining the exact joint minimum profile."""
import argparse
from collections import Counter
from functools import cache
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np

from audit import HERE
from field_quotient import batch_profiles,echelon,points,projections,search_bank,space_bases
from incidence_allocate import Allocator
from projective_lines import archive,field,matrix_product,nullspace,spectrum


@cache
def labels(q,r):
    v=(np.arange(q**r)[:,None]//(q**np.arange(r))%q).astype(np.uint8)
    ids=np.zeros(len(v),dtype=np.int32)
    pts=points(q,r)[0]
    for scale in range(1,q):
        ids[field(q)[1][scale,pts]@(q**np.arange(r))]=np.arange(1,len(pts)+1)
    return v,ids


@cache
def incidence(q,s,z):
    a=np.vstack((np.zeros((1,len(points(q,s)[0])),dtype=np.int32),points(q,s)[1]))
    b=np.vstack((np.zeros((1,len(points(q,z)[0])),dtype=np.int32),points(q,z)[1]))
    return np.column_stack((np.repeat(a,len(b),axis=0),np.tile(b,(len(a),1))))


@cache
def selections(q,r,s):
    bases=space_bases(q,r,s,0)[0]
    pts=np.vstack((np.zeros((1,s),dtype=np.uint8),points(q,s)[0]))
    return [(b,labels(q,r)[1][matrix_product(q,pts,b)@(q**np.arange(r))]) for b in bases]


def pairs(q,g,limit):
    k,n=g.shape
    options={}
    for width in (2,3,4):
        for end in list(range(n,max(1,n-10),-1))+[n//2,n//3,2*n//3,width]:
            if end>=width:
                Q=echelon(q,g[:,end-width:end].T)[0].T
                if Q.shape[1]>=2:
                    options.setdefault(Q.tobytes(),(f"positions_{end-width}_{end}",Q))
    for label,cols in projections(q,g,4,0):
        if label.startswith("gram"):
            Q=echelon(q,cols.T)[0].T
            if 1<=Q.shape[1]<=4:
                options[Q.tobytes()]=(label,Q)
    occupancy={}
    for key,(_,block) in options.items():
        _,piv=echelon(q,block.T)
        inv=echelon(q,np.column_stack((block[piv],np.eye(len(piv),dtype=np.uint8))))[0][:,len(piv):]
        coeff=matrix_product(q,inv,g[piv])
        occupancy[key]=int(np.all(matrix_product(q,block,coeff)==g,axis=0).sum())
    jobs=[]
    for (a,A),(b,B) in combinations(options.values(),2):
        r=A.shape[1]+B.shape[1]
        if r>=k or q**r>100000:
            continue
        Q=np.column_stack((A,B))
        if len(echelon(q,Q.T)[0])!=r:
            continue
        # Prefer two contributing spaces, particularly Gram spaces and adjacent final blocks.
        closure=[occupancy[A.tobytes()],occupancy[B.tobytes()]]
        jobs.append(((-int("gram" in a+b),-min(closure),-sum(closure),-r),a,b,A,B))
    jobs.sort(key=lambda item:item[0])
    return jobs[:limit]


def grid(q,g,A,B,profile):
    Q=np.column_stack((A,B))
    r,z=A.shape[1],B.shape[1]
    _,piv=echelon(q,Q.T)
    sec=np.zeros((r+z,len(g)),dtype=np.uint8)
    sec[:,piv]=echelon(q,np.column_stack((Q[piv],np.eye(r+z,dtype=np.uint8))))[0][:,r+z:]
    c=matrix_product(q,sec,g)
    inside=(matrix_product(q,Q,c)==g).all(axis=0)&(~c[:r].any(axis=0)|~c[r:].any(axis=0))
    keep=np.flatnonzero(~inside)
    alpha=np.arange(q**(r+z))
    left,right=alpha%q**r,alpha//q**r
    u,iu=labels(q,r)
    v,iv=labels(q,z)
    costs=profile.copy()
    # Removed columns are pure, so the two weight corrections add exactly.
    costs-=np.count_nonzero(matrix_product(q,u,c[:r,inside]),axis=1)[left]
    costs-=np.count_nonzero(matrix_product(q,v,c[r:,inside]),axis=1)[right]
    h=np.full((1+int(iu.max()),1+int(iv.max())),g.shape[1]+1,dtype=np.int32)
    np.minimum.at(h,(iu[left],iv[right]),costs)
    return keep,sec,nullspace(q,Q.T),h


def restricted(q,g,A,B,profile,budget,loss,allocator,floors,source,best,limit):
    keep,sec,radical,h=grid(q,g,A,B,profile)
    r,z=A.shape[1],B.shape[1]
    k,n=g.shape
    stats=Counter()
    for s in range(max(1,r-loss),min(3,r)+1):
        for b in range(max(1,z-loss+r-s),min(3,z)+1):
            dim=k-r-z+s+b
            hits=incidence(q,s,b)
            for L,i in selections(q,r,s):
                for R,j in selections(q,z,b):
                    stats["profiles"]+=1
                    costs=h[np.ix_(i,j)]
                    for t in range(min(n-len(keep)+8,256-len(keep))+1):
                        length=len(keep)+t
                        floor,upper=floors(length,dim)
                        target=1+max(floor,best.get((length,dim),{}).get("d",0))
                        if target>min(upper,int(costs[0,0]),int(costs.min())+t):
                            continue
                        deficits=np.maximum(0,target-costs)
                        def need(v,dim):
                            hits_per=q**(dim-1)
                            return max(int(v.max()),(int(v.sum())+hits_per-1)//hits_per)
                        if need(deficits[1:,0],s)+need(deficits[0,1:],b)>t:
                            continue
                        stats["passed"]+=1
                        if stats["allocations"]>=budget:
                            stats["budget_skips"]+=1
                            continue
                        if len(hits[0])>1024:
                            raise ValueError("Too many allowed columns")
                        x,status,visited=allocator.solve(hits,costs.ravel(),t,target)
                        stats["allocations"]+=1
                        stats[status]+=1
                        stats["nodes"]+=visited
                        if x is None:
                            continue
                        tr=np.vstack((radical,matrix_product(q,L,sec[:r]),matrix_product(q,R,sec[r:])))
                        candidates=np.zeros((dim,len(x)),dtype=np.uint8)
                        split=len(points(q,s)[0])
                        candidates[-s-b:-b,:split]=points(q,s)[0].T
                        candidates[-b:,split:]=points(q,b)[0].T
                        added=np.repeat(candidates,x,axis=1)
                        final=np.column_stack((matrix_product(q,tr,g[:,keep]),added))
                        hist=spectrum(q,final)
                        d=min(w for w in hist if w)
                        assert d==min(costs.ravel()+hits@x) and d>=target
                        file,index,sha,label=source
                        best[length,dim]=dict(n=length,k=dim,d=d,A_d=hist[d],spectrum=hist,
                            rows=["".join(map(str,row)) for row in final],file=file,index=index,floor=floor,guaranteed=d,
                            recipe=dict(parent_sha256=sha,label=label,keep=keep.tolist(),transform=tr.tolist(),columns=added.T.tolist()))
                    if stats["profiles"]>=limit:
                        stats["profile_limit"]=1
                        return stats
    return stats


def control(exe,allocator):
    rng=np.random.default_rng(982)
    for q in (2,3,4):
        g=np.column_stack((np.eye(5,dtype=np.uint8),rng.integers(0,q,(5,9),dtype=np.uint8)))
        A,B=g[:,:2],g[:,2:4]
        profiles,_=batch_profiles(exe,q,g,[np.column_stack((A,B))])
        keep,_,__,h=grid(q,g,A,B,profiles[0][1])
        msgs=labels(q,5)[0][1:]
        i=labels(q,2)[1][msgs[:,:2]@(q**np.arange(2))]
        j=labels(q,2)[1][msgs[:,2:4]@(q**np.arange(2))]
        direct=np.full_like(h,g.shape[1]+1)
        np.minimum.at(direct,(i,j),np.count_nonzero(matrix_product(q,msgs,g[:,keep]),axis=1))
        assert np.array_equal(h,direct)
        hits=incidence(q,2,2)
        optimum=max(int(np.min(h.ravel()+hits[:,i]+hits[:,j])) for i in range(hits.shape[1]) for j in range(i+1))
        for goal in (optimum,optimum+1):
            x,_,__=allocator.solve(hits,h.ravel(),2,goal)
            assert (x is not None)==(goal==optimum)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--solver",type=Path,required=True)
    p.add_argument("--allocator",type=Path,required=True)
    p.add_argument("--q",type=int,required=True,choices=(2,3,4,5,7,8,9))
    p.add_argument("--parent",type=int,nargs=2,required=True)
    p.add_argument("--pairs",type=int,default=16)
    p.add_argument("--loss",type=int,default=2)
    p.add_argument("--budget",type=int,default=220)
    p.add_argument("--nodes",type=int,default=9000)
    p.add_argument("--profiles",type=int,default=2000)
    a=p.parse_args()
    q,exe=a.q,a.solver.resolve()
    allocator=Allocator(a.allocator,a.nodes)
    control(exe,allocator)
    donors,floors=search_bank(q)
    logs,best=[],{}
    for rows,(file,index,parent) in donors.items():
        if [parent["n"],parent["k"]]!=a.parent or q**parent["k"]>150000000:
            continue
        g=np.array([list(map(int,row)) for row in rows],dtype=np.uint8)
        sha=sha256("".join(rows).encode()).hexdigest()
        jobs=pairs(q,g,a.pairs)
        profiles,exact=batch_profiles(exe,q,g,[np.column_stack((A,B)) for _,__,___,A,B in jobs])
        if not exact or exact[0]!=parent["d"]:
            continue
        for (_,left,right,A,B),(_,profile) in zip(jobs,profiles,strict=True):
            label=left+"+"+right
            stats=restricted(q,g,A,B,profile,a.budget,a.loss,allocator,floors,(file,index,sha,label),best,a.profiles)
            logs.append(dict(parent=sha,left=left,right=right,ranks=[A.shape[1],B.shape[1]],counts=stats))
    tag="_".join(map(str,(q,*a.parent,a.pairs,a.loss,a.budget,a.nodes,a.profiles)))
    path=archive(HERE/f"split_quotient_{tag}.json",dict(field=q,trials=logs,candidates=list(best.values())))
    print(path.name,len(logs),[(c["n"],c["k"],c["d"]) for c in best.values()],flush=True)


if __name__=="__main__":
    main()
