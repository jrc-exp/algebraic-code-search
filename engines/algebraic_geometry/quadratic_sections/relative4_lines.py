"""Choose the entire two-dimensional GF(4) sign space and an optimal short suffix."""
import argparse
from functools import cache
from itertools import combinations_with_replacement,product
import json
from pathlib import Path
import subprocess
import numpy as np

from audit import HERE
from relative4 import enumerate4,floor_table,generator,profiles
from relative4_signs import native
from relative4_tower import MULT
from run import EXP


def omega(x):
    lo=x&0x5555555555555555
    hi=(x>>1)&0x5555555555555555
    return hi|((lo^hi)<<1)


def norm(x):
    if not x:
        return 0
    shift=((x&-x).bit_length()-1)&~1
    a=(x>>shift)&3
    y=omega(x)
    return x if a==1 else x^y if a==2 else y


def lines(cost):
    keys=sorted(cost)
    for i,a in enumerate(keys):
        for j in range(i+1,len(keys)):
            b=keys[j]
            w=omega(b)
            rest=norm(a^b),norm(a^w),norm(a^w^b)
            if min(rest)>b and all(v in cost for v in rest):
                yield (a,b,*rest)


def distance(costs,core,t):
    d=min(core,min(costs)+t)
    while sum(max(0,d-c) for c in costs)>4*t:
        d-=1
    return d


def suffix(costs,d,t):
    # Labels are the five projective message directions (1,0), (0,1), (1,s).
    cols=[]
    for c,p in zip(costs,((0,1),(1,0),(1,1),(2,1),(3,1)),strict=True):
        n=min(t-len(cols),t+c-d)
        assert n>=0
        cols.extend([p]*n)
    assert len(cols)==t
    return cols


def targeted(exe,cost,core,jobs):
    data=[f"{len(cost)} {len(jobs)} {core}",*(f"{s} {v}" for s,v in cost.items()),
          *(f"{t} {d}" for t,d in jobs)]
    out=subprocess.check_output([exe],input="\n".join(data)+"\n",text=True,stderr=subprocess.DEVNULL)
    packed=list(map(int,out.split()))
    assert len(packed)==4*len(jobs)
    return [packed[i:i+4] for i in range(0,len(packed),4)]


def target_control(exe):
    rng=np.random.default_rng(194)
    for _ in range(6):
        cost={v:int(rng.integers(2,12)) for v in sorted({norm(i) for i in range(1,256)}) if rng.integers(5)}
        jobs=[(t,int(rng.integers(5,12))) for t in range(1,9)]
        all_lines=list(lines(cost))
        for (t,goal),(d,a,b,_) in zip(jobs,targeted(exe,cost,13,jobs),strict=True):
            best=max((distance([cost[s] for s in line],13,t) for line in all_lines),default=0)
            assert d==(best if best>=goal else 0)
            if d:
                assert d==distance([cost[s] for s in (a,b,norm(a^b),norm(a^omega(b)),norm(a^b^omega(b)))],13,t)


def control(exe):
    assert len(list(lines({norm(v):0 for v in range(1,64)})))==21
    rng=np.random.default_rng(174)
    data=np.stack([rng.multinomial(5,[.25]*4,size=16) for _ in range(4)],axis=1)
    cap=7
    status,_,*pairs=native(exe,[(data,cap)],100000,False,True)[0]
    actual=dict(zip(pairs[::2],pairs[1::2],strict=True))
    expected={}
    for v in product(range(4),repeat=4):
        zeros=int(sum(data[:,j,s] for j,s in enumerate(v)).max())
        if zeros<=cap:
            expected[sum(s<<(2*j) for j,s in enumerate(v))]=zeros
    assert status==0 and expected and actual==expected
    for t in range(6):
        for _ in range(12):
            costs=rng.integers(3,11,size=5).tolist()
            d=distance(costs,12,t)
            brute=max(min(12,min(c+t-pattern.count(i) for i,c in enumerate(costs)))
                      for pattern in combinations_with_replacement(range(5),t))
            assert d==brute
            cols=suffix(costs,d,t)
            msg=((1,0),(0,1),(1,1),(1,2),(1,3))
            assert min([12]+[c+sum(bool(MULT[a,x]^MULT[b,y]) for x,y in cols)
                              for c,(a,b) in zip(costs,msg,strict=True)])==d


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--source",required=True)
    cli.add_argument("--min-length",type=int,default=1)
    cli.add_argument("--max-length",type=int,default=119)
    cli.add_argument("--budget",type=int,default=1000000)
    cli.add_argument("--tail",type=int,default=12)
    cli.add_argument("--target-solver",type=Path,help="Use a native search pruned by the two highest coset minima")
    args=cli.parse_args()
    exe=args.solver.resolve()
    control(exe)
    target_exe=args.target_solver.resolve() if args.target_solver else None
    if target_exe:
        target_control(target_exe)
    source=json.loads((HERE/args.source).read_text())
    h=source["subgroup"]
    index=255//h
    table,prior=floor_table()
    name=f"relative4_lines_{h}_{args.min_length}_{args.max_length}_{args.tail}_{args.budget}{'_target' if target_exe else ''}.json"
    path=HERE/name
    if path.exists():
        new=json.loads(path.read_text())["prior_cells"]
    else:
        new=[(c["n"],c["k"],c["d"]) for c in json.loads((HERE/"relative4_cells.json").read_text())["cells"]]
    @cache
    def floor(n):
        return max(prior(n,10),max((d-max(0,l-(k-10)-n) for l,k,d in new if k>=10),default=0))
    top,logs={},[]
    for item in source["exponents"]:
        e=item["power"]
        group=[]
        for v in item["viable"]:
            n,core=v["n"],v["core"]
            if not args.min_length<=n<=args.max_length:
                continue
            jobs=[(t,floor(n+t)+1) for t in range(args.tail+1) if (n+t,10) in table and
                  floor(n+t)+1<=min(table[n+t,10][1],core)]
            if jobs:
                group.append((v,jobs,min(d-t for t,d in jobs)))
        if not group:
            continue
        profile=profiles(e,h)
        for begin in range(0,len(group),24):
            batch=group[begin:begin+24]
            cases=[]
            for v,_,goal in batch:
                slots=[j for j in range(index) if v["mask"]>>j&1]
                zero=np.zeros((1,len(slots),4),dtype=np.uint8)
                zero[:,:,0]=h
                cases.append((np.concatenate((zero,profile[:,slots,:])),v["n"]-goal))
            responses=native(exe,cases,args.budget,True,True)
            for (v,jobs,goal),(status,nodes,*pairs) in zip(batch,responses,strict=True):
                n,core,mask=v["n"],v["core"],v["mask"]
                cost={s:n-z for s,z in zip(pairs[::2],pairs[1::2],strict=True) if s}
                assert all(norm(s)==s and d>=goal for s,d in cost.items())
                number=0
                if target_exe:
                    filtered=[(t,max(d,top.get(n+t,{}).get("d",0)+1)) for t,d in jobs]
                    trials=targeted(target_exe,cost,core,filtered)
                    for (t,_),(d,a,b,_) in zip(filtered,trials,strict=True):
                        if d:
                            line=(a,b,norm(a^b),norm(a^omega(b)),norm(a^b^omega(b)))
                            costs=[cost[s] for s in line]
                            assert distance(costs,core,t)==d
                            top[n+t]=dict(d=d,power=e,mask=mask,basis=[a,b],costs=costs,tail=suffix(costs,d,t))
                    logs.append(dict(power=e,mask=mask,n=n,core=core,target=goal,limited=status<0,
                                     nodes=nodes,points=len(cost),pairs=sum(r[3] for r in trials)))
                    continue
                for line in lines(cost):
                    number+=1
                    costs=[cost[x] for x in line]
                    for t,desired in jobs:
                        length=n+t
                        if length in top:
                            desired=max(desired,top[length]["d"]+1)
                        if desired>core or min(costs)+t<desired or sum(max(0,desired-c) for c in costs)>4*t:
                            continue
                        d=distance(costs,core,t)
                        top[length]=dict(d=d,power=e,mask=mask,basis=list(line[:2]),costs=costs,
                                         tail=suffix(costs,d,t))
                logs.append(dict(power=e,mask=mask,n=n,core=core,target=goal,limited=status<0,
                                 nodes=nodes,points=len(cost),lines=number))
    cells=[]
    for n,recipe in sorted(top.items()):
        mask=recipe["mask"]
        slots=[j for j in range(index) if mask>>j&1]
        points=sorted((EXP[j+index*i],b) for b,j in enumerate(slots) for i in range(h))
        tail=recipe["tail"]
        rows=[r+[0]*len(tail) for r in generator(recipe["power"],h,mask)]
        rows.extend([((s>>(2*b))&3) for _,b in points]+[c[j] for c in tail] for j,s in enumerate(recipe["basis"]))
        cert=enumerate4(rows)
        assert (cert["n"],cert["k"],cert["d"])==(n,10,recipe["d"])
        cells.append(dict(**cert,recipe=recipe,floor=floor(n)))
    path.write_text(json.dumps(dict(source=args.source,prior_cells=new,tail=args.tail,budget=args.budget,
                                   domains=logs,cells=cells),indent=1)+"\n")
    print(name,len(logs),sum(r.get("lines",r.get("pairs",0)) for r in logs),[(c["n"],c["d"]) for c in cells],flush=True)


if __name__=="__main__":
    main()
