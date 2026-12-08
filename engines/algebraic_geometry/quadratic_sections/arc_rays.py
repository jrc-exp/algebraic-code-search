"""Trace binary codes on seven-point rays over plane arcs in PG(2,8)."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from random import Random
import subprocess

from audit import HERE,enumerate_words
from domain_bank import baseline

EXP=[1]
for _ in range(510):
    x=EXP[-1]<<1
    EXP.append(x^(0x211 if x&512 else 0))
LOG={v:i for i,v in enumerate(EXP)}
assert len(LOG)==511
def mul(a,b): return EXP[(LOG[a]+LOG[b])%511] if a and b else 0
def tr(a):
    v=0
    for _ in range(9):
        v^=a
        a=mul(a,a)
    assert v in (0,1)
    return v
TRACE=[tr(x) for x in EXP]
alpha=next(EXP[73*j] for j in range(1,7) if EXP[(219*j)%511]==(EXP[73*j]^1))
EMBED=[(1 if i&1 else 0)^(alpha if i&2 else 0)^(mul(alpha,alpha) if i&4 else 0) for i in range(8)]
def mult8(a,b): return EMBED.index(mul(EMBED[a],EMBED[b]))


def shapes():
    xy=[(x,y) for x in range(8) for y in range(8)]
    def Q(x,y): return mult8(x,x)^mult8(x,y)^mult8(y,y)
    arc={v for v in xy if Q(*v)<4}
    assert len(arc)==28 and {v for v in xy if Q(*v)==0}=={(0,0)}
    lines=[{(x,y) for x,y in xy if y==mult8(m,x)^t} for m in range(8) for t in range(8)]
    lines += [{(x,y) for x,y in xy if x==t} for t in range(8)]
    assert {len(line&arc) for line in lines}=={0,4}
    secant=next(line for line in lines if len(line&arc)==4)
    external=next(line for line in lines if not line&arc)
    return {k:sorted(v) for k,v in dict(arc=arc,conics=arc-{(0,0)},two_conics={v for v in arc if Q(*v)<3},
                                        cut=arc-secant,secant=arc|secant,external=arc|external).items()}


def domain(axes,uv):
    a,b,c=axes
    return [LOG[mul(EMBED[u],a)^mul(EMBED[v],b)^c]%73 for u,v in uv]


def matrix(e,rays):
    return [sum(TRACE[(i%9+(1 if i<9 else e)*(v+73*j))%511]<<(7*h+j)
                for h,v in enumerate(rays) for j in range(7)) for i in range(18)]


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--charts",type=int,default=128)
    cli.add_argument("--slack",type=int,default=2)
    cli.add_argument("--powers",nargs="+",type=int)
    args=cli.parse_args()
    rng=Random(287531)
    forms=shapes()
    axes=[]
    for i in range(args.charts):
        while True:
            abc=(1,2,4) if i==0 else tuple(rng.randrange(1,512) for _ in range(3))
            a,b,c=abc
            linear={mul(u,a)^mul(v,b) for u in EMBED for v in EMBED}
            if len(linear)==64 and c not in linear: break
        axes.append(abc)
    grassl,floor=baseline()
    jobs=[]
    seen=set()
    for i,abc in enumerate(axes):
        for name,points in forms.items():
            rays=domain(abc,points)
            assert len(set(rays))==len(rays)
            mask=sum(1<<v for v in rays)
            if mask in seen: continue
            seen.add(mask)
            n=7*len(rays)
            cutoff=min(floor(n,k) for k in range(18,25))-args.slack
            jobs.append((i,name,mask,cutoff))
    powers=args.powers or [e for e in range(2,511) if e==min((e<<j)%511 for j in range(9))
                            and len({(e<<j)%511 for j in range(9)})==9]
    digest=hashlib.sha256()
    result=[];cells={}
    for e in powers:
        # Control domain requires a complete pass, independent of the empirical cutoff.
        mask=jobs[0][2]
        lines=[f"{e} {len(jobs)+1}",f"{mask&((1<<64)-1):x} {mask>>64:x} 0"]
        lines.extend(f"{m&((1<<64)-1):x} {m>>64:x} {cutoff}" for _,_,m,cutoff in jobs)
        raw=subprocess.check_output([args.solver.resolve()],input="\n".join(lines)+"\n",text=True,stderr=subprocess.DEVNULL)
        digest.update(raw.encode())
        control,*out=raw.splitlines()
        expected,*_=map(int,control.split())
        if e==powers[0]:
            m=matrix(e,domain(axes[0],forms["arc"]))
            assert enumerate_words(m,196)[0]["d"]==expected
        survivors=[];checks=0;hist=Counter()
        for (i,name,mask,cutoff),line in zip(jobs,out,strict=True):
            d,u,a,count,complete=map(int,line.split())
            checks+=count
            rays=domain(axes[i],forms[name])
            n=7*len(rays)
            # Check the actual message supplied by every rejection and every survivor.
            observed=sum((TRACE[(u+v+73*j)%511] if u!=511 else 0)^
                         (TRACE[(a+e*(v+73*j))%511] if a!=511 else 0) for v in rays for j in range(7))
            assert observed==d
            if d<cutoff: continue
            assert complete
            hist[name]+=1
            survivors.append([i,name,d])
            if d>floor(n,18) and (n not in cells or cells[n]["d"]<d):
                cert,_=enumerate_words(matrix(e,rays),n)
                assert cert["d"]==d
                cells[n]=dict(**cert,floor=floor(n,18),recipe=dict(power=e,chart=i,shape=name))
        result.append(dict(power=e,probes=checks,by_shape=hist,survivors=survivors))
    tag="_".join(map(str,powers)) if args.powers else "all"
    path=HERE/f"arc_rays_{args.charts}_{args.slack}_{tag}.json"
    report=dict(charts=axes,slack=args.slack,templates=len(jobs),shapes=forms,decisions_sha256=digest.hexdigest(),
                exponents=result,cells=[cells[n] for n in sorted(cells)])
    path.write_text(json.dumps(report,indent=1)+"\n")
    print(path.name,len(jobs),len(powers),sum(len(r["survivors"]) for r in result),"survivors",
          [(n,c["d"]) for n,c in sorted(cells.items())],flush=True)


if __name__=="__main__":
    main()
