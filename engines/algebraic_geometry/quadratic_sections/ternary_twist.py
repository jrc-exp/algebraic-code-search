"""Test ternary three-circle trace codes with freely phased constituents and projective signs."""
import argparse
from functools import cache
from io import BytesIO
import json
from math import gcd
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from audit import HERE,ROOT
from relative4_twist import LABELS
from relative4_twist_sweep import representatives
from ternary_completion import inputs
from ternary_completion_cells import certificate


def digits(v):
    return np.array([(v>>(2*i))&3 for i in range(3)],dtype=np.int32)


def normalize(v):
    nz=np.flatnonzero(v)
    s=v*int(v[nz[0]])%3
    return sum(int(b)<<(2*i) for i,b in enumerate(s))


POINTS=[s for s in LABELS if max(digits(s))<3]
PLANES=[]
for a in POINTS:
    for b in POINTS:
        if a>=b:
            continue
        c=normalize((digits(a)+digits(b))%3)
        d=normalize((digits(a)-digits(b))%3)
        if min(c,d)>b:
            PLANES.append((a,b,c,d))
assert len(POINTS)==len(PLANES)==13


@cache
def field(m):
    q=3**m
    values=np.arange(q,dtype=np.int32)
    add=np.zeros((q,q),dtype=np.int32)
    for j in range(m):
        digit=values//3**j%3
        add+=((digit[:,None]+digit)%3)*3**j
    for modulus in range(1,q):
        if modulus%3==0:
            continue
        correction=[0,modulus,add[modulus,modulus]]
        exp=[]
        x=1
        while True:
            exp.append(x)
            x=add[(3*x)%q,correction[(3*x)//q]]
            if x==1:
                break
        if len(exp)==q-1:
            break
    assert len(set(exp))==q-1
    logs=np.zeros(q,dtype=np.int32)
    logs[exp]=np.arange(q-1)
    exp=np.array(exp,dtype=np.int32)
    tr=np.zeros(q,dtype=np.int32)
    for j in range(m):
        tr=add[tr,exp[(logs*3**j)%(q-1)]]
    tr[0]=0
    assert max(tr)==2
    mul=exp[(logs[:,None]+logs)%(q-1)]
    mul[0]=0
    mul[:,0]=0
    return q,modulus,exp,add,mul,tr


def matrix(m,h,e,slots,pair,basis,tail):
    q,_,exp,_,_,tr=field(m)
    ix=(q-1)//h
    points=sorted((exp[j+ix*i],j+ix*i,b) for b,j in enumerate(slots) for i in range(h))
    phase=[0,*pair]
    rows=[[tr[exp[(a+power*x+(phase[b] if r else 0))%(q-1)]] for _,x,b in points]+[0]*len(tail)
          for r,power in enumerate((1,e)) for a in range(m)]
    rows.extend([s>>(2*b)&3 for _,_,b in points]+[c[i] for c in tail] for i,s in enumerate(basis))
    return np.array(rows,dtype=np.int8)


def scores(exe,m,h,e,slots,p,goal):
    q,_,exp,add,mul,tr=field(m)
    ix=(q-1)//h
    a=np.r_[0,exp]
    u=np.r_[exp[:ix],0]
    size=len(a)*len(u)
    padded=(size+63)//64*64
    with TemporaryDirectory() as tmp:
        f=Path(tmp)/"profile.bin"
        with f.open("wb") as out:
            block=np.zeros((4,padded),dtype=np.uint8)
            for b,j in enumerate(slots):
                x=exp[j::ix]
                y=exp[(np.arange(j,q-1,ix)*e)%(q-1)]
                sym=tr[add[mul[u[:,None],x][:,None,:],mul[a[:,None],y][None,:,:]]]
                hits=np.stack([(sym==(-s)%3).sum(axis=-1,dtype=np.uint8) for s in range(3)])
                for phase in range(p if b else 1):
                    values=hits.copy()
                    values[:,:,1:]=np.roll(hits[:,:,1:],-phase,axis=2)
                    values[:,-1,0]=0
                    block[:3,:size]=values.reshape(3,-1)
                    out.write(block.tobytes())
        raw=subprocess.check_output([exe,f,str(padded),str(h),str(p),str(goal)],stderr=subprocess.DEVNULL)
    return np.loadtxt(BytesIO(raw),dtype=np.int16,ndmin=2) if raw else np.empty((0,24),dtype=np.int16)


def control(exe):
    m,h,e,slots=3,13,2,(0,0,1)
    data=scores(exe,m,h,e,slots,2,0)
    for vector in data:
        pair=vector[:2].tolist()
        g=matrix(m,h,e,slots,pair,[],[])
        span=np.zeros((1,g.shape[1]),dtype=np.int8)
        for row in g:
            span=np.concatenate((span,(span+row)%3,(span+2*row)%3))
        assert int(np.count_nonzero(span[1:],axis=1).min())==vector[2]
        for s in POINTS:
            offset=matrix(m,h,e,slots,pair,[s],[])[-1]
            assert int(np.count_nonzero(span!=(-offset)%3,axis=1).min())==vector[3+LABELS.index(s)]


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--degree",type=int,choices=(3,4,5,6),required=True)
    cli.add_argument("--subgroup",type=int,required=True)
    cli.add_argument("--phases",type=int)
    cli.add_argument("--tail",type=int,default=12)
    cli.add_argument("--positions",type=int,default=0,help="Limit the number of inequivalent triples")
    args=cli.parse_args()
    exe=args.solver.resolve()
    control(exe)
    m,h=args.degree,args.subgroup
    q,modulus,*_=field(m)
    p=args.phases or q-1
    assert 1<h<=63 and (q-1)%h==0 and 1<=p<q
    table={tuple(map(int,key.split(","))):v for key,v in json.loads((ROOT/"codetables_gf3.json").read_text()).items()}
    local,_=inputs()
    local.extend(tuple(map(int,line.split()[1:])) for line in (ROOT/"external_floors_expanded_2026-12-06.txt").read_text().splitlines()
                 if line.startswith("GF3 "))
    local.extend((n,k,v[0]) for (n,k),v in table.items())
    local.extend((c["n"],c["k"],c["d"]) for c in json.loads((HERE/"ternary_completion_cells.json").read_text())["cells"])
    def floor(n,k):
        return max(d-max(0,l-(j-k)-n) for l,j,d in local if j>=k)
    n=3*h
    jobs=[(r,t,floor(n+t,2*m+r)+1) for r in range(3) for t in range(args.tail+1 if r else 1)
          if (n+t,2*m+r) in table and floor(n+t,2*m+r)<table[n+t,2*m+r][1]]
    goal=min((j[2] for j in jobs),default=n+1)
    powers=[e for e in range(0 if m<=3 else 1,h) if e==min(e*3**i%h for i in range(m))]
    slots_all=list(representatives(gcd((q-1)//h,(q-1)//2),3))
    if args.positions:
        slots_all=slots_all[:args.positions]
    logs,best=[],{}
    for slots in slots_all:
        for e in powers:
            data=scores(exe,m,h,e,slots,p,goal) if goal<=n else []
            logs.append(dict(slots=slots,power=e,pairs=p*p if goal<=n else 0,survived=len(data)))
            if not len(data):
                continue
            for r,t,d in jobs:
                key=n+t,2*m+r
                if key in best:
                    d=max(d,best[key]["d"]+1)
                part=data[data[:,2]>=d]
                if not len(part):
                    continue
                for line in ([()] if r==0 else [(s,) for s in POINTS] if r==1 else PLANES):
                    costs=part[:,[3+LABELS.index(s) for s in line]]
                    ds=part[:,2].copy()
                    if r:
                        ds=np.minimum(ds,costs.min(axis=1)+t)
                    if r==2:
                        while True:
                            bad=np.maximum(0,ds[:,None]-costs).sum(axis=1)>3*t
                            if not bad.any():
                                break
                            ds[bad]-=1
                    i=int(np.argmax(ds))
                    dd=int(ds[i])
                    if dd<d:
                        continue
                    cols=[(1,)]*t if r==1 else []
                    if r==2:
                        for val,v in zip(costs[i],((0,1),(1,0),(1,2),(1,1)),strict=True):
                            cols.extend([v]*min(t-len(cols),t+int(val)-dd))
                    assert len(cols)==t
                    best[key]=dict(d=dd,power=e,slots=slots,phases=part[i,:2].tolist(),basis=line[:r],tail=cols)
                    d=dd+1
    candidates=[]
    for (n,k),b in best.items():
        g=matrix(m,h,b["power"],b["slots"],b["phases"],b["basis"],b["tail"])
        cert=certificate(g)
        assert (cert["n"],cert["k"],cert["d"])==(n,k,b["d"])
        candidates.append(dict(**cert,guaranteed=cert["d"],floor=floor(n,k),recipe=b,file="ternary_twist.py",index=len(candidates)))
    name=f"ternary_twist_{m}_{h}_{p}_{args.positions}_{args.tail}.json"
    (HERE/name).write_text(json.dumps(dict(degree=m,subgroup=h,modulus=modulus,phases=p,targets=jobs,
                        trials=logs,candidates=candidates),indent=1)+"\n")
    print(name,len(logs),[(c["n"],c["k"],c["d"]) for c in candidates],flush=True)


if __name__=="__main__":
    main()
