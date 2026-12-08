"""Add periodic rows or one cyclic/negacyclic constituent to a ternary parent."""
import argparse
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from audit import HERE,ROOT
from ternary_completion import inputs
from ternary_completion_cells import certificate
from ternary_twist import field


def rref(a):
    a=np.array(a,dtype=np.int32).copy()%3
    r,piv=0,[]
    for col in range(a.shape[1]):
        nz=np.flatnonzero(a[r:,col])
        if not len(nz):
            continue
        i=r+nz[0]
        a[[r,i]]=a[[i,r]]
        row=a[r]*int(a[r,col])%3
        a=(a-a[:,col,None]*row)%3
        a[r]=row
        piv.append(col)
        r+=1
    return a[:r],piv


def kernel(a):
    red,piv=rref(a)
    free=[i for i in range(a.shape[1]) if i not in piv]
    rows=np.zeros((len(free),a.shape[1]),dtype=np.int32)
    for j,i in enumerate(free):
        rows[j,i]=1
        rows[j,piv]=(-red[:,i])%3
    return rows


def quotient(g,u,orthogonal):
    if orthogonal:
        u=kernel(g@u.T%3)@u%3
    red,piv=rref(g)
    return rref((u-u[:,piv]@red)%3)[0]


def families(width,blocks,n,degree):
    q,_,exp,_,_,tr=field(degree)
    ix=np.arange(width)
    def embed(local):
        rows=[]
        for i in range(blocks):
            for v in local:
                r=np.zeros(n,dtype=np.int32)
                r[i*width:(i+1)*width]=v
                rows.append(r)
        rows.extend(np.eye(n,dtype=np.int32)[width*blocks:])
        return np.array(rows)
    for p in (1,2,4,5,8,10):
        if width%p==0:
            yield f"period_{p}",embed([((ix%p)==j).astype(np.int32) for j in range(p)])
    for order in (width,2*width):
        if (q-1)%order:
            continue
        for e in range(1,order):
            if (order==2*width and e%2==0) or e!=min(e*3**i%order for i in range(degree)):
                continue
            local=[tr[exp[(a+ix*((q-1)//order)*e)%(q-1)]] for a in range(degree)]
            yield f"order_{order}_power_{e}",embed(local)


def bitplanes(row):
    planes=[sum((int(s)==c)<<i for i,s in enumerate(row)) for c in (1,2)]
    return " ".join(f"{(p>>(64*i))&((1<<64)-1):x}" for p in planes for i in range(2))


def coefficients(ix,dim,seed):
    mask=(1<<64)-1
    state=seed^(((ix+1)*0x9e3779b97f4a7c15)&mask)
    id=ix+1
    vals=[]
    for _ in range(dim):
        if seed:
            state^=state>>12
            state^=(state<<25)&mask
            state^=state>>27
            vals.append(((state*2685821657736338717)&mask)%3)
        else:
            vals.append(id%3)
            id//=3
    return np.array(vals)


def search(exe,g,basis,goal,budget,seed):
    total=3**len(basis)-1
    count=min(budget,total)
    seed=0 if total<=budget else seed
    header=f"{g.shape[1]} {len(g)} {len(basis)} {goal} {count} {seed}"
    lines=[header,*map(bitplanes,g),*map(bitplanes,basis)]
    raw=subprocess.check_output([exe],input="\n".join(lines)+"\n",text=True,stderr=subprocess.DEVNULL)
    pairs=list(map(int,raw.split()))
    return list(zip(pairs[::2],pairs[1::2],strict=True)),count,seed


def control(exe):
    rng=np.random.default_rng(165)
    n,k=24,4
    g=np.column_stack((np.eye(k,dtype=np.int32),rng.integers(0,3,size=(k,n-k))))
    u=rng.integers(0,3,size=(5,n))
    basis=quotient(g,u,False)
    span=np.zeros((1,n),dtype=np.int32)
    for row in g:
        span=np.concatenate((span,(span+row)%3,(span+2*row)%3))
    for budget in (1000,30):
        wins,count,seed=search(exe,g,basis,10,budget,891)
        expected=[]
        for i in range(count):
            c=coefficients(i,len(basis),seed)
            if not c.any() or (not seed and c[np.flatnonzero(c)[0]]!=1):
                continue
            d=int(np.count_nonzero(span!=(-c@basis)%3,axis=1).min())
            if d>=10:
                expected.append((i,d))
        assert wins==expected
    restricted=kernel(g@u.T%3)@u%3
    assert not (g@restricted.T%3).any()
    assert np.array_equal(quotient(g,u,True),quotient(g,restricted,False))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--source",default="ternary_completion_cells.json")
    cli.add_argument("--index",type=int)
    cli.add_argument("--width",type=int,default=40)
    cli.add_argument("--blocks",type=int,default=3)
    cli.add_argument("--degree",type=int,default=4)
    cli.add_argument("--budget",type=int,default=100000)
    cli.add_argument("--tail",type=int,default=12)
    cli.add_argument("--mode",choices=("orthogonal","free"),default="orthogonal")
    args=cli.parse_args()
    exe=args.solver.resolve()
    control(exe)
    path=HERE/args.source
    raw=json.loads(path.read_text())
    entries=raw if isinstance(raw,list) else raw["cells"]
    if args.index is None:
        args.index=next(i for i,c in enumerate(entries) if (c["n"],c["k"],c["d"])==(124,13,66)) if args.source=="ternary_completion_cells.json" else 0
    parent=entries[args.index]
    parent_hash=sha256("".join(parent["rows"]).encode()).hexdigest()
    g=np.array([list(map(int,s)) for s in parent["rows"]],dtype=np.int32)
    k,n=g.shape
    table={tuple(map(int,key.split(","))):v for key,v in json.loads((ROOT/"codetables_gf3.json").read_text()).items()}
    records,_=inputs()
    records.extend(tuple(map(int,line.split()[1:])) for line in (ROOT/"external_floors_expanded_2026-12-06.txt").read_text().splitlines()
                   if line.startswith("GF3 "))
    records.extend((n,k,v[0]) for (n,k),v in table.items())
    records.extend((c["n"],c["k"],c["d"]) for c in json.loads((HERE/"ternary_completion_cells.json").read_text())["cells"])
    @cache
    def floor(n,k):
        return max(d-max(0,l-(j-k)-n) for l,j,d in records if j>=k)
    jobs=[(t,floor(n+t,k+1)+1) for t in range(args.tail+1) if (n+t,k+1) in table and
          floor(n+t,k+1)<min(table[n+t,k+1][1],parent["d"])]
    goal=min((d-t for t,d in jobs),default=n+1)
    seen=set()
    logs,best=[],{}
    for label,u in families(args.width,args.blocks,n,args.degree):
        if not jobs:
            break
        basis=quotient(g,u,args.mode=="orthogonal")
        key=basis.tobytes()
        if not len(basis) or key in seen or len(basis)>63:
            continue
        seen.add(key)
        seed=int.from_bytes(sha256(key).digest()[:8],"little") or 1
        wins,count,seed=search(exe,g,basis,goal,args.budget,seed)
        logs.append(dict(family=label,dim=len(basis),tested=count,seed=seed,qualified=len(wins)))
        if not wins:
            continue
        i,coset=max(wins,key=lambda item:item[1])
        for t,d in jobs:
            dd=min(parent["d"],coset+t)
            if dd<d or (t in best and best[t]["d"]>=dd):
                continue
            row=coefficients(i,len(basis),seed)@basis%3
            final=np.vstack((np.pad(g,((0,0),(0,t))),np.r_[row,np.ones(t,dtype=np.int32)]))
            cert=certificate(final.astype(np.int8))
            assert cert["d"]==dd
            best[t]=dict(**cert,guaranteed=dd,floor=d-1,recipe=dict(family=label,seed=seed,sample=i,tail=t),
                         file=args.source,index=args.index)
    name=f"ternary_coset_{Path(args.source).stem}_{args.index}_{args.mode}_{args.budget}_{args.tail}.json"
    (HERE/name).write_text(json.dumps(dict(width=args.width,blocks=args.blocks,degree=args.degree,goal=goal,parent_sha256=parent_hash,
                         jobs=jobs,trials=logs,candidates=list(best.values())),indent=1)+"\n")
    print(name,len(logs),[(c["n"],c["k"],c["d"]) for c in best.values()],flush=True)


if __name__=="__main__":
    main()
