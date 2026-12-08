"""Restrict and replace small coordinate spaces over finite fields, including Hermitian Gram spaces."""
import argparse
from collections import Counter
from functools import cache
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import subprocess

import numpy as np

from audit import HERE, ROOT
from projective_lines import archive,bank,field,field_table,matrix_product,nullspace,spectrum
from projective_planes import optimal


def echelon(q,a):
    add,mul,neg,inv=field(q)
    a=a.copy()
    piv=[]
    for j in range(a.shape[1]):
        r=len(piv)
        ix=np.flatnonzero(a[r:,j])
        if len(ix):
            a[[r,ix[0]+r]]=a[[ix[0]+r,r]]
            row=mul[a[r],inv[a[r,j]]]
            a=add[a,mul[neg[a[:,j,None]],row]]
            a[r]=row
            piv.append(j)
    return a[:len(piv)],piv


@cache
def points(q,s):
    ids=np.arange(1,q**s)
    v=(ids[:,None]//(q**np.arange(s)))%q
    keep=v[np.arange(len(v)),(v!=0).argmax(axis=1)]==1
    pts=v[keep].astype(np.uint8)
    return pts,(matrix_product(q,pts,pts.T)!=0).astype(np.int32)


def native_profile(exe,q,g,r):
    k,n=g.shape
    add,mul,_,_=field(q)
    text="\n".join([f"{q} {n} {k} 0"," ".join(map(str,add.flat))," ".join(map(str,mul.flat)),
                    "0 "*(3*257),*["".join(map(str,row)) for row in g],str(r)])+"\n"
    raw=subprocess.check_output([exe,"--quotient"],input=text,text=True,stderr=subprocess.DEVNULL)
    costs=np.fromstring(raw,dtype=np.int32,sep=" ")
    assert len(costs)==q**r
    return costs


def batch_profiles(exe,q,g,queries):
    if not queries:
        return [],None
    k,n=g.shape
    add,mul,_,_=field(q)
    lines=[f"{q} {n} {k} 0"," ".join(map(str,add.flat))," ".join(map(str,mul.flat)),
           "0 "*(3*257),*["".join(map(str,v)) for v in g],str(len(queries))]
    for Q in queries:
        lines.extend([str(Q.shape[1]),*["".join(map(str,v)) for v in Q]])
    raw=subprocess.check_output([exe,"--spaces"],input="\n".join(lines)+"\n",text=True,stderr=subprocess.DEVNULL)
    header,*rows=raw.splitlines()
    d,ad,count=map(int,header.split())
    assert len(rows)==count==len(queries)
    result=[]
    for line,Q in zip(rows,queries,strict=True):
        values=np.fromstring(line,dtype=np.int32,sep=" ")
        assert len(values)==q**Q.shape[1]+1
        result.append((int(values[0]),values[1:]))
    return result,(d,ad)


def control(exe):
    rng=np.random.default_rng(5782)
    for q in (2,3,4,5,7,8,9):
        k,r,n=4,2,17
        g=rng.integers(0,q,(k,n),dtype=np.uint8)
        msgs=(np.arange(1,q**k)[:,None]//(q**np.arange(k))%q).astype(np.uint8)
        bins=msgs[:,-r:]@(q**np.arange(r))
        weights=np.count_nonzero(matrix_product(q,msgs,g),axis=1)
        expected=np.full(q**r,n+1)
        np.minimum.at(expected,bins,weights)
        assert np.array_equal(expected,native_profile(exe,q,g,r))
        pts,hits=points(q,2)
        assert np.all(hits.sum(axis=1)==q) and len(pts)==q+1


def batch_control(exe):
    rng=np.random.default_rng(276541)
    for q in (2,3,4,5,7,8,9):
        g=np.column_stack((np.eye(5,dtype=np.uint8),rng.integers(0,q,(5,14),dtype=np.uint8)))
        queries=[g[:,[0,3]],g[:,[0,2,4]]]
        logs,exact=batch_profiles(exe,q,g,queries)
        for Q,(visited,c) in zip(queries,logs,strict=True):
            order=np.r_[np.flatnonzero(~Q.any(axis=1)),np.argmax(Q,axis=0)]
            expected=native_profile(exe,q,g[order],Q.shape[1])
            assert np.array_equal(c,expected) and visited>=1+(len(c)-1)//(q-1)
        h=spectrum(q,g)
        assert exact==(min(w for w in h if w),h[min(w for w in h if w)])


def rank_four_control():
    rng=np.random.default_rng(65797)
    for q in (2,3,4):
        _,hits=points(q,4)
        c=rng.integers(4,8,len(hits))
        expected=max(min(10,int((c+hits[:,i]+hits[:,j]).min()))
                     for i in range(len(hits)) for j in range(i+1))
        x,_=optimal(q,c,10,2,expected,2,hits,4)
        assert x is not None and min(10,int((c+hits@x).min()))==expected
        assert len(line_indices(q,4))==(q*q+1)*(q*q+q+1)


@cache
def space_bases(q,r,s,limit):
    """Index RREF cells by their pivot pattern and base-q free entries."""
    cells=[]
    total=0
    for piv in combinations(range(r),s):
        free=[(i,j) for i in range(s) for j in range(piv[i]+1,r) if j not in piv]
        size=q**len(free)
        cells.append((total,total+size,piv,free))
        total+=size
    if limit and limit<total:
        rng=np.random.default_rng(97109+q*1000+r*10+s)
        indices=np.sort(rng.choice(total,limit,replace=False))
    else:
        indices=np.arange(total)
    bases=np.zeros((len(indices),s,r),dtype=np.uint8)
    for lower,upper,piv,free in cells:
        a,b=np.searchsorted(indices,[lower,upper])
        rows=bases[a:b]
        k=indices[a:b]-lower
        rows[:,np.arange(s,dtype=int),list(piv)]=1
        for i,j in reversed(free):
            rows[:,i,j]=k%q
            k=k//q
    return bases,total


@cache
def subclasses(q,r,s,limit=0):
    pts,_=points(q,s)
    place=q**np.arange(r)
    bases=space_bases(q,r,s,limit)[0]
    # Evaluate all bases in one field matrix multiplication.
    block=bases.transpose(1,0,2).reshape(s,-1)
    return (matrix_product(q,pts,block).reshape(len(pts),len(bases),r)@place).T


@cache
def line_indices(q,r):
    pts,_=points(q,r)
    ids=np.zeros(q**r,dtype=np.int32)
    mul=field(q)[1]
    for scale in range(1,q):
        ids[mul[scale,pts]@(q**np.arange(r))]=np.arange(len(pts))
    return ids[subclasses(q,r,2)]


def projections(q,g,depth,random_count):
    conj=np.arange(q,dtype=np.uint8)
    mul=field(q)[1]
    if q in (4,9):
        conj=mul[conj,conj] if q==4 else mul[mul[conj,conj],conj]
    gram=matrix_product(q,g,conj[g].T)
    for drop in range(depth+1):
        j=g.shape[1]-drop
        yield f"last_{drop}",g[:,j:]
        yield f"gram_without_{drop}",matrix_product(q,g[:,:j],conj[g[:,:j]].T)
        yield f"gram_and_last_{drop}",np.column_stack((gram,g[:,j:]))
    rng=np.random.default_rng(80927)
    for j in range(random_count):
        ix=rng.choice(g.shape[1],size=min(g.shape[1],3+j%3),replace=False)
        yield "positions_"+"_".join(map(str,ix)),g[:,ix]


def evaluate(exe,q,g,Q,delta,loss,budget,floors,best,source,log,parent_profile=None,max_inner=3,allocator=None,space_limit=0):
    k,n=g.shape
    r=Q.shape[1]
    _,piv=echelon(q,Q.T)
    sec=np.zeros((r,k),dtype=np.uint8)
    sec[:,piv]=echelon(q,np.column_stack((Q[piv],np.eye(r,dtype=np.uint8))))[0][:,r:]
    assert np.array_equal(matrix_product(q,sec,Q),np.eye(r))
    inside=(matrix_product(q,Q,matrix_product(q,sec,g))==g).all(axis=0)
    keep=np.flatnonzero(~inside)
    if not len(keep):
        return
    radical=nullspace(q,Q.T)
    if parent_profile is None:
        base=matrix_product(q,np.vstack((radical,sec)),g[:,keep])
        costs=native_profile(exe,q,base,r)
    else:
        visited,costs=parent_profile
        alpha=(np.arange(q**r)[:,None]//(q**np.arange(r))%q).astype(np.uint8)
        coeff=matrix_product(q,sec,g[:,inside])
        costs=costs-np.count_nonzero(matrix_product(q,alpha,coeff),axis=1)
        assert np.all(costs>=0)
        log["parent_messages_visited"]=visited
    core=int(costs[0])
    counts=Counter()
    solves=0
    for s in range(max(0,r-loss),min(max_inner,r)+1):
        dim=k-r+s
        bases,total=space_bases(q,r,s,space_limit)
        counts["subspaces_available"]+=total
        counts["subspaces_selected"]+=len(bases)
        c=costs[subclasses(q,r,s,space_limit)] if s else np.empty((1,0),dtype=int)
        for t in range(min(n-len(keep)+delta,256-len(keep))+1):
            length=len(keep)+t
            floor,upper=floors(length,dim)
            target=max(floor,best.get((length,dim),{}).get("d",0))+1
            if target>min(core,upper) or (s==0 and t):
                continue
            if s:
                pts,hits=points(q,s)
                deficits=np.maximum(0,target-c)
                ok=(deficits.max(axis=1)<=t)&(deficits.sum(axis=1)<=q**(s-1)*t)
                if s>=3 and ok.any():
                    ok[ok]=np.max(deficits[ok]@(1-hits),axis=1)<=q**(s-2)*t
                if s==4 and q<=5 and ok.any():
                    lines=line_indices(q,s)
                    ok[ok]=deficits[ok][:,lines].sum(axis=2).max(axis=1)<=q*t
                trials=np.flatnonzero(ok)
            else:
                trials=[0]
            counts["past_incidence_bound"]+=len(trials)
            for i in trials:
                if not s:
                    x=np.zeros(0,dtype=int)
                    d=core
                elif not t:
                    d=min(core,int(c[i].min()))
                    x=np.zeros(len(pts),dtype=int)
                elif s<=2:
                    d=min(core,int(c[i].min())+t)
                    while d>=target and np.maximum(0,d-c[i]).sum()>q**(s-1)*t:
                        d-=1
                    if d<target:
                        continue
                    if s==1:
                        x=np.array([t])
                    else:
                        x=np.zeros(q+1,dtype=int)
                        for j,w in enumerate(c[i]):
                            x[np.argmin(hits[j])]=min(t-int(x.sum()),t+int(w)-d)
                        assert x.sum()==t
                    assert min(core,int((c[i]+hits@x).min()))==d
                else:
                    if solves>=budget:
                        counts["skipped_allocation_budget"]+=1
                        continue
                    if allocator is None:
                        x,status=optimal(q,c[i],core,t,target,.3,hits,s)
                    else:
                        x,status,visited=allocator.solve(hits,c[i],t,target)
                        counts["incidence_nodes"]+=visited
                    solves+=1
                    counts[status]+=1
                    if x is None:
                        continue
                    d=min(core,int((c[i]+hits@x).min()))
                if d<target:
                    continue
                tr=np.vstack((radical,matrix_product(q,bases[i],sec)))
                add=np.zeros((dim,t),dtype=np.uint8)
                if t:
                    add[-s:]=np.repeat(pts.T,x,axis=1)
                final=np.column_stack((matrix_product(q,tr,g[:,keep]),add))
                hist=spectrum(q,final)
                assert min(w for w in hist if w)==d
                best[length,dim]=dict(n=length,k=dim,d=d,A_d=hist[d],spectrum=hist,guaranteed=d,floor=floor,
                    rows=["".join(map(str,row)) for row in final],file=source[0],index=source[1],
                    recipe=dict(parent_sha256=source[2],label=log["label"],keep=keep.tolist(),transform=tr.tolist(),columns=add.T.tolist()))
                target=d+1
                if target>min(core,upper):
                    break
    log.update(rank=r,core=core,removed=n-len(keep),counts=dict(counts))
    log["milp_calls" if allocator is None else "native_allocation_calls"]=solves


def search_bank(q):
    records,donors=bank(q)
    if q==3:
        for i,c in enumerate(json.loads((HERE/"ternary_completion_cells.json").read_text())["cells"]):
            records.append((c["n"],c["k"],c["d"]))
            donors.setdefault(tuple(c["rows"]),("ternary_completion_cells.json",i,c))
    table=field_table(q)
    records.extend((n,k,v[0]) for (n,k),v in table.items())
    records.extend(tuple(map(int,s.split()[1:])) for s in (ROOT/"external_floors_2026.txt").read_text().splitlines() if s.startswith(f"GF{q} "))
    if q==2:
        records.extend([(n+1,k,d+1) for n,k,d in records if d%2])
    @cache
    def floors(n,k):
        if (n,k) not in table:
            return 1000,0
        return max(d-max(0,m-(j-k)-n) for m,j,d in records if j>=k),table[n,k][1]
    return donors,floors


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",required=True,type=Path)
    cli.add_argument("--q",required=True,type=int,choices=(2,3,4,5,7,8,9))
    cli.add_argument("--rank",type=int,default=4,choices=range(1,7))
    cli.add_argument("--messages",type=int,default=20000000)
    cli.add_argument("--parent",type=int,nargs=2)
    cli.add_argument("--depth",type=int,default=7)
    cli.add_argument("--random",type=int,default=0)
    cli.add_argument("--loss",type=int,default=2)
    cli.add_argument("--delta",type=int,default=10)
    cli.add_argument("--budget",type=int,default=40)
    cli.add_argument("--batch",action="store_true",help="Share one ordered parent weight enumeration across all quotients")
    cli.add_argument("--inner",type=int,choices=(3,4,5),default=3)
    cli.add_argument("--allocator",type=Path)
    cli.add_argument("--nodes",type=int,default=20000)
    cli.add_argument("--space-sample",type=int,default=0)
    args=cli.parse_args()
    q,exe=args.q,args.solver.resolve()
    control(exe)
    allocator=None
    if args.allocator:
        from incidence_allocate import Allocator
        if (q**args.inner-1)//(q-1)>1024:
            cli.error("Native allocator supports at most 1024 projective points per quotient")
        allocator=Allocator(args.allocator,args.nodes)
        allocator.control(points)
    if args.batch:
        batch_control(exe)
    if args.inner>=4:
        rank_four_control()
    donors,floors=search_bank(q)
    logs,best=[],{}
    for rows,(file,index,c) in donors.items():
        n,k=c["n"],c["k"]
        if n>256 or k<3 or q**k>args.messages or args.parent and [n,k]!=args.parent:
            continue
        g=np.array([list(map(int,row)) for row in rows],dtype=np.uint8)
        sha=sha256("".join(rows).encode()).hexdigest()
        seen=set()
        selected=[]
        for label,cols in projections(q,g,args.depth,args.random):
            Q=echelon(q,cols.T)[0].T
            if not 1<=Q.shape[1]<=min(k-1,args.rank) or Q.tobytes() in seen:
                continue
            seen.add(Q.tobytes())
            selected.append((label,Q))
        profiles,exact=batch_profiles(exe,q,g,[Q for _,Q in selected]) if args.batch else ([None]*len(selected),None)
        if exact and exact[0]!=c["d"]:
            logs.append(dict(parent=sha,declared=c["d"],measured=exact))
            continue
        for (label,Q),entry in zip(selected,profiles,strict=True):
            log=dict(parent=sha,n=n,k=k,label=label)
            evaluate(exe,q,g,Q,args.delta,args.loss,args.budget,floors,best,(file,index,sha),log,entry,args.inner,allocator,args.space_sample)
            logs.append(log)
    tag="_".join(map(str,args.parent)) if args.parent else "all"
    inner=f"_inner{args.inner}" if args.inner!=3 else ""
    detail=(f"_nodes{args.nodes}" if allocator else "")+(f"_sample{args.space_sample}" if args.space_sample else "")
    path=HERE/f"field_quotient_{q}_{tag}_{args.rank}_{args.loss}_{args.depth}_{args.delta}_{args.random}_{args.budget}_{args.messages}{inner}{detail}{'_batch' if args.batch else ''}.json"
    path=archive(path,dict(field=q,trials=logs,candidates=list(best.values())))
    print(path.name,len(logs),[(v["n"],v["k"],v["d"]) for v in best.values()],flush=True)


if __name__=="__main__":
    main()
