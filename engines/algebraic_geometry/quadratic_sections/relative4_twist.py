"""Break the common nonlinear coefficient on three circles using independent field phases."""
import argparse
import json
from functools import cache
from io import BytesIO
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from audit import HERE
from relative4 import enumerate4,floor_table
from relative4_lines import lines,norm,suffix
from relative4_checks import words


LABELS=[s for s in range(1,64) if norm(s)==s]
PLANES=list(lines(dict.fromkeys(LABELS)))
DEGREES={7:3,9:3,21:3,63:3,15:4,17:4,11:5,31:5,33:5}


@cache
def extension(h):
    degree=DEGREES[h]
    q=4**degree
    order=q-1
    modulus={3:0x43,4:0x11d,5:0x409}[degree]
    exp=[]
    x=1
    for _ in range(order):
        exp.append(x)
        x*=2
        if x>=q:
            x^=modulus
    assert len(set(exp))==order and x==1
    logs=np.zeros(q,dtype=np.int32)
    logs[exp]=np.arange(order)
    alphabet=[0,1,exp[order//3],exp[2*order//3]]
    field_exp=np.array(exp,dtype=np.uint16)
    tr=np.bitwise_xor.reduce([field_exp[logs*4**j%order] for j in range(degree)])
    tr[0]=0
    tr=np.array([alphabet.index(x) for x in tr],dtype=np.uint8)
    mul=field_exp[(logs[:,None]+logs)%order]
    mul[0]=0
    mul[:,0]=0
    return degree,order,exp,tr,mul


def matrix(e,h,slots,phases,signs=(),tail=()):
    degree,order,exp,tr,_=extension(h)
    index=order//h
    pts=sorted((exp[j+index*i],j+index*i,b) for b,j in enumerate(slots) for i in range(h))
    rows=[[int(tr[exp[(a+power*x+(phases[b] if r else 0))%order]]) for _,x,b in pts]+[0]*len(tail)
          for r,power in enumerate((1,e)) for a in range(degree)]
    return rows+[[s>>(2*b)&3 for _,_,b in pts]+[c[j] for c in tail] for j,s in enumerate(signs)]


def write_profiles(path,h,e,slots,p):
    _,order,exp,tr,mul=extension(h)
    index=order//h
    a=np.array([0,*exp],dtype=np.uint16)
    u=np.array([*exp[:index],0],dtype=np.uint16)
    with path.open("wb") as stream:
        for b,j in enumerate(slots):
            x=np.array(exp[j::index],dtype=np.uint16)
            y=np.array([exp[(e*(j+index*i))%order] for i in range(h)],dtype=np.uint16)
            symbol=tr[mul[u[:,None],x][:,None,:]^mul[a[:,None],y][None,:,:]]
            hits=np.stack([(symbol==s).sum(axis=-1,dtype=np.uint8) for s in range(4)])
            for phase in range(p if b else 1):
                phased=hits.copy()
                phased[:,:,1:]=np.roll(hits[:,:,1:],-phase,axis=2)
                # Zero message is accounted for separately for each nonzero sign.
                phased[:,-1,0]=0
                stream.write(phased.tobytes())
    return len(u)*len(a)


def scores(exe,h,e,slots,p,goal):
    with TemporaryDirectory() as tmp:
        data=Path(tmp)/"profiles.bin"
        m=write_profiles(data,h,e,slots,p)
        raw=subprocess.check_output([exe,data,str(m),str(h),str(p),str(goal)],stderr=subprocess.DEVNULL)
    return np.loadtxt(BytesIO(raw),dtype=np.int16,ndmin=2) if raw else np.empty((0,24),dtype=np.int16)


def control(exe,h,e,slots):
    native=scores(exe,h,e,slots,2,0)
    assert native.shape==(4,24) and len(PLANES)==21
    for row in (native[0],native[3]):
        pair=list(map(int,row[:2]))
        base=matrix(e,h,slots,[0,*pair])
        span=words(np.array(base,dtype=np.uint8))
        exact=[int(np.count_nonzero(span[1:],axis=1).min())]
        for sign in LABELS:
            offset=matrix(e,h,slots,[0,*pair],[sign])[-1]
            exact.append(int(np.count_nonzero(span^np.array(offset,dtype=np.uint8),axis=1).min()))
        assert list(row[2:])==exact


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",required=True,type=Path)
    cli.add_argument("--subgroup",choices=sorted(DEGREES),type=int,default=17)
    cli.add_argument("--power",type=int,default=3)
    cli.add_argument("--slots",nargs=3,type=int)
    cli.add_argument("--phases",type=int)
    cli.add_argument("--tail",type=int,default=12)
    cli.add_argument("--control",action="store_true")
    args=cli.parse_args()
    exe=args.solver.resolve()
    h,e=args.subgroup,args.power
    degree,order,*_=extension(h)
    base=2*degree
    slots=args.slots or ([0,5,10] if h==17 else [0,0,0])
    p=args.phases or order
    assert 1<=p<=order and sorted(slots)==slots and 0<=slots[0]<=slots[-1]<order//h
    if args.control:
        control(exe,h,e,slots)
    table,prior=floor_table()
    archive=json.loads((HERE/"relative4_cells.json").read_text())
    known=[(c["n"],c["k"],c["d"]) for c in archive["cells"]]
    @cache
    def floor(n,k):
        return max(prior(n,k),max((d-max(0,l-(j-k)-n) for l,j,d in known if j>=k),default=0))
    n=h*3
    jobs=[(k,t,floor(n+t,k)+1) for k in range(base,base+3) for t in range(args.tail+1 if k>base else 1)
          if (n+t,k) in table and floor(n+t,k)<table[n+t,k][1]]
    goal=min((d for k,t,d in jobs),default=n+1)
    data=scores(exe,h,e,slots,p,goal) if goal<=n else []
    cells=[]
    if len(data):
        core=data[:,2]
        for k,t,d in jobs:
            active=np.flatnonzero(core>=d)
            if not len(active):
                continue
            subset=data[active]
            best=None
            for line in ([()] if k==base else [(s,) for s in LABELS] if k==base+1 else PLANES):
                costs=subset[:,[3+LABELS.index(s) for s in line]]
                ds=subset[:,2].copy()
                if line:
                    ds=np.minimum(ds,costs.min(axis=1)+t)
                if k==base+2:
                    # Each suffix column misses one of five message directions.
                    for _ in range(t+1):
                        bad=(np.maximum(0,ds[:,None]-costs).sum(axis=1)>4*t)
                        if not bad.any():
                            break
                        ds[bad]-=1
                i=int(np.argmax(ds))
                dd=int(ds[i])
                if dd>=d and (best is None or dd>best[0]):
                    pair=list(map(int,subset[i,:2]))
                    cols=([(1,)]*t if k==base+1 else suffix(costs[i].tolist(),dd,t) if k==base+2 else [])
                    best=dd,pair,line[:k-base],cols
            if best:
                dd,pair,basis,cols=best
                cert=enumerate4(matrix(e,h,slots,[0,*pair],basis,cols))
                assert (cert["n"],cert["k"],cert["d"])==(n+t,k,dd)
                cells.append(dict(**cert,floor=d-1,recipe=dict(power=e,slots=slots,phase=[0,*pair],basis=basis,tail=cols)))
    name=f"relative4_twist_{h}_{e}_{'_'.join(map(str,slots))}_{p}_{args.tail}.json"
    (HERE/name).write_text(json.dumps(dict(subgroup=h,extension_degree=degree,power=e,slots=slots,phases=p,
        pairs=p*p if goal<=n else 0,tail=args.tail,
        prior_cells=known,jobs=jobs,min_core=goal,survived=len(data),cells=cells),indent=1)+"\n")
    print(name,len(data),[(c["n"],c["k"],c["d"]) for c in cells],flush=True)


if __name__=="__main__":
    main()
