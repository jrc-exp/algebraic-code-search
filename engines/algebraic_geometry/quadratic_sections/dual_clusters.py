"""Locate dense coordinate spaces by intersecting supports of sparse dual checks."""
import argparse
from collections import Counter,defaultdict
from functools import cache
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from audit import HERE,ROOT
from field_quotient import batch_control,batch_profiles,control,echelon,evaluate,points
from projective_lines import archive,bank,field,field_table,matrix_product


def supports(q,g,probes,cap,rng):
    """Meet in the middle on scaled column sums. Every retained support is witnessed."""
    add,mul,_,inv=field(q)
    k,n=g.shape
    place=q**np.arange(k,dtype=np.int64)
    columns=g.T
    occupied=defaultdict(list)
    for i,v in enumerate(columns):
        nz=np.flatnonzero(v)
        if len(nz):
            occupied[int(mul[inv[v[nz[0]]],v]@place)].append(i)
    duplicates=[tuple(pair) for ids in occupied.values() for pair in combinations(ids,2)]
    ix=np.array(sorted(ids[0] for ids in occupied.values()))
    a,b=np.triu_indices(len(ix),1)
    pairs=np.column_stack((ix[a],ix[b]))
    if not len(pairs):
        return {2:duplicates},{}
    def index(keys,ids):
        perm=np.argsort(keys,kind="stable")
        return keys[perm],ids[perm]
    single=index(np.concatenate([mul[s,columns[ix]]@place for s in range(1,q)]),np.tile(ix,q-1)[:,None])
    psum=np.concatenate([add[mul[s,columns[pairs[:,0]]],mul[t,columns[pairs[:,1]]]]@place
                         for s in range(1,q) for t in range(1,q)])
    pair=index(psum,np.tile(pairs,((q-1)**2,1)))
    powers=1<<(9*np.arange(5,dtype=np.int64))
    found=defaultdict(list)
    clipped=0
    def lookup(keys,ids,ind):
        nonlocal clipped
        codes,table=ind
        lo=np.searchsorted(codes,keys)
        hi=np.searchsorted(codes,keys,side="right")
        count=hi-lo
        clipped+=int(np.maximum(0,count-12).sum())
        for j in range(min(12,int(count.max(initial=0)))):
            mask=count>j
            cols=np.sort(np.column_stack((ids[mask],table[lo[mask]+j])),axis=1)
            cols=cols[(np.diff(cols,axis=1)>0).all(axis=1)]
            if len(cols):
                size=cols.shape[1]
                found[size].append((cols+1)@powers[:size])
    for j in range(q-1):
        keys=psum[j*len(pairs):(j+1)*len(pairs)]
        lookup(keys,pairs,single)
        lookup(keys,pairs,pair)
    # Unrank a uniform sample of distinct (triple, two nonzero scalars) choices.
    m=len(ix)
    total=m*(m-1)*(m-2)//6*(q-1)**2
    selected=rng.choice(total,min(total,probes),replace=False)
    starts=np.cumsum([0]+[(m-i-1)*(m-i-2)//2 for i in range(m)])
    for chunk in range(0,len(selected),16384):
        ranks=selected[chunk:chunk+16384]
        tri,scale=np.divmod(ranks,(q-1)**2)
        first=np.searchsorted(starts,tri,side="right")-1
        rest=tri-starts[first]
        second=np.empty(len(tri),dtype=int)
        third=np.empty(len(tri),dtype=int)
        for i in np.unique(first):
            mask=first==i
            offsets=np.cumsum(np.r_[0,np.arange(m-i-2,0,-1)])
            step=np.searchsorted(offsets,rest[mask],side="right")-1
            second[mask]=i+1+step
            third[mask]=second[mask]+1+rest[mask]-offsets[step]
        cols=ix[np.column_stack((first,second,third))]
        s,t=np.divmod(scale,q-1)
        v=add[columns[cols[:,0]],add[mul[(1+s)[:,None],columns[cols[:,1]]],mul[(1+t)[:,None],columns[cols[:,2]]]]]
        lookup(v@place,cols,pair)
    kept={2:duplicates}
    sizes={2:len(duplicates)}
    for size,parts in found.items():
        unique=np.unique(np.concatenate(parts))
        sizes[size]=len(unique)
        chosen=rng.choice(unique,min(cap,len(unique)),replace=False)
        kept[size]=[tuple(map(int,row)) for row in ((chosen[:,None]//powers[:size])%512)-1]
    return kept,dict(distinct_supports=sizes,triple_probes=len(selected),possible_triples=total,clipped_matches=clipped)


def clusters(q,g,checks,rmax,limit,rng):
    pool=[a for values in checks.values() for a in values]
    rng.shuffle(pool)
    by_col=defaultdict(list)
    for i,ids in enumerate(pool):
        for j in ids:
            by_col[j].append(i)
    merged=set()
    for i,ids in enumerate(pool):
        others=list({z for j in ids for z in by_col[j] if z>i})
        rng.shuffle(others)
        kept=0
        for j in others:
            union=tuple(sorted(set(ids)|set(pool[j])))
            if 3<=len(union)<=rmax+2:
                merged.add(union)
                kept+=1
                if kept>=8:
                    break
    # Balance the number of single- and double-check spans that get full closure.
    candidates=[]
    for entries in (sorted(merged),pool):
        if len(entries)>limit:
            entries=[entries[i] for i in rng.choice(len(entries),limit,replace=False)]
        candidates.extend(entries)
    out=defaultdict(list)
    seen=set()
    for cols in candidates:
        basis,piv=echelon(q,g[:,cols].T)
        r=len(basis)
        if not 2<=r<=rmax or basis.tobytes() in seen:
            continue
        seen.add(basis.tobytes())
        # Each canonical basis has unit columns at its pivot positions.
        members=np.flatnonzero((matrix_product(q,g.T[:,piv],basis)==g.T).all(axis=1))
        out[r].append((len(members)-r,tuple(cols),basis.T.copy()))
    for entries in out.values():
        entries.sort(key=lambda row:-row[0])
    return out,len(merged)


def selftest():
    rng=np.random.default_rng(4102)
    for q in (2,3,4,5):
        g=rng.integers(0,q,(5,9),dtype=np.uint8)
        checks,_=supports(q,g,100000,100000,rng)
        for size,entries in checks.items():
            for ids in entries:
                assert len(set(ids))==size and len(echelon(q,g[:,ids].T)[0])<size
        # On a fixed full-support five-column circuit the triple/pair match must occur.
        eye=np.eye(4,dtype=np.uint8)
        h=np.column_stack((eye,np.ones(4,dtype=np.uint8)))
        chk,_=supports(q,h,100000,100000,rng)
        assert chk[5]==[(0,1,2,3,4)]


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--q",type=int,choices=(2,3,4,5,7,8,9),required=True)
    cli.add_argument("--parent",type=int,nargs=2)
    cli.add_argument("--messages",type=int,default=20000000)
    cli.add_argument("--rank",type=int,default=5,choices=range(3,7))
    cli.add_argument("--probes",type=int,default=200000)
    cli.add_argument("--pool",type=int,default=400)
    cli.add_argument("--flats",type=int,default=12)
    cli.add_argument("--budget",type=int,default=24)
    cli.add_argument("--batch",action="store_true")
    cli.add_argument("--inner",type=int,choices=(3,4,5),default=3)
    cli.add_argument("--allocator",type=Path)
    cli.add_argument("--nodes",type=int,default=10000)
    cli.add_argument("--space-sample",type=int,default=0)
    args=cli.parse_args()
    selftest()
    q,exe=args.q,args.solver.resolve()
    control(exe)
    if args.batch:
        batch_control(exe)
    allocator=None
    if args.allocator:
        from incidence_allocate import Allocator
        allocator=Allocator(args.allocator,args.nodes)
        allocator.control(points)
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
    best,logs={},[]
    for rows,(file,index,c) in donors.items():
        n,k=c["n"],c["k"]
        if n>256 or k<4 or q**k>args.messages or args.parent and [n,k]!=args.parent:
            continue
        g=np.array([list(map(int,row)) for row in rows],dtype=np.uint8)
        sha=sha256("".join(rows).encode()).hexdigest()
        rng=np.random.default_rng(int(sha[:16],16))
        checks,stat=supports(q,g,args.probes,args.pool,rng)
        flats,num=clusters(q,g,checks,min(args.rank,k-1),args.pool,rng)
        log=dict(parent=sha,n=n,k=k,unions=num,available={r:len(v) for r,v in flats.items()},trials=[],**stat)
        logs.append(log)
        selected=[v for entries in flats.values() for v in entries[:args.flats]]
        profiles,exact=batch_profiles(exe,q,g,[Q for _,_,Q in selected]) if args.batch else ([None]*len(selected),None)
        if exact and exact[0]!=c["d"]:
            log["parent_distance_mismatch"]=exact
            continue
        for (excess,ids,Q),entry in zip(selected,profiles,strict=True):
            rec=dict(label="dual_support_"+"_".join(map(str,ids)),excess=excess)
            log["trials"].append(rec)
            evaluate(exe,q,g,Q,10,2,args.budget,floors,best,(file,index,sha),rec,entry,args.inner,allocator,args.space_sample)
    tag="_".join(map(str,args.parent)) if args.parent else "all"
    settings=(f"_inner{args.inner}" if args.inner!=3 else "")+(f"_nodes{args.nodes}" if allocator else "")+(f"_sample{args.space_sample}" if args.space_sample else "")
    out=HERE/f"dual_clusters_{q}_{tag}_{args.rank}_{args.probes}_{args.pool}_{args.flats}_{args.budget}_{args.messages}{settings}{'_batch' if args.batch else ''}.json"
    out=archive(out,dict(field=q,trials=logs,candidates=list(best.values())))
    print(out.name,len(logs),[(v["n"],v["k"],v["d"]) for v in best.values()],flush=True)


if __name__=="__main__":
    main()
