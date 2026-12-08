"""Search sign functions on alternative orbit partitions of a multiplicative domain."""
import argparse
from collections import Counter
import json
from math import gcd
from pathlib import Path
import subprocess

from audit import HERE, enumerate_words
from compare import consequences
from domain_bank import baseline, rebuild
from extend import space
from run import EXP, lanes


def native(exe,rows,cases,shard=None):
    inp=[f"{len(rows)} {len(cases)}",*map(lanes,rows)]
    for orbits,goal,cap in cases:
        inp.extend([f"{len(orbits)} {goal} {cap}",*map(lanes,orbits)])
    command=[exe] if shard is None else [exe,*map(str,shard)]
    raw=subprocess.check_output(command,input="\n".join(inp)+"\n",text=True,stderr=subprocess.DEVNULL)
    out=[]
    for line in raw.splitlines():
        free,checks,core,left,found,*bits=line.split()
        out.append((int(free),int(checks),int(core),int(left),int(found),
                    sum(int(w,16)<<(64*j) for j,w in enumerate(bits))))
    assert len(out)==len(cases)
    return out


def control(exe):
    rows=[0x2a96,0x1629,0x4c65,0x4d32]
    orbits=[1<<j for j in range(11)]+[3<<11,3<<13]
    centers=space(orbits)
    code=space(rows)
    kernel=len(set(centers)&set(code))
    costs={w:min((w^v).bit_count() for v in code) for w in centers}
    core=min(v.bit_count() for v in code[1:])
    goals=(3,4,5,6,7)
    for goal,(free,_,d,_,found,center) in zip(goals,native(exe,rows,[(orbits,g,15) for g in goals]),strict=True):
        expected=sum(cost>=goal for cost in costs.values())//kernel if core>=goal else 0
        assert core==d and (1<<free)*kernel==len(centers) and expected==found
        assert not found or costs[center]>=goal
    partial=[native(exe,rows,[(orbits,4,15)],(2,i))[0] for i in range(4)]
    assert sum(r[4] for r in partial)==sum(cost>=4 for cost in costs.values())//kernel
    assert all(not r[4] or costs[r[5]]>=4 for r in partial)


def partitions(lo,hi,mask=14043):
    residues={i for i in range(15) if mask>>i&1}
    domain={i for i in range(255) if i%15 in residues}
    col={i:j for j,i in enumerate(sorted(domain,key=EXP.__getitem__))}
    def preserves(a,b):
        return {(a*x+b)%15 for x in residues}==residues
    period=next(d for d in range(1,16) if preserves(1,d))
    frob,offset=next((1<<s,d) for s in range(1,9) for d in range(15) if preserves(1<<s,d))
    rotations=[r for r in (0,51,15) if preserves(1,r)]
    seen=set()
    for a in range(1,255):
        if gcd(a,255)>1:
            continue
        shifts={b for b in range(255) if preserves(a,b)}
        while shifts:
            b=min(shifts)
            # Scalar multiplication and Frobenius preserve each monomial trace core.
            conj={b}
            queue=[b]
            for v in queue:
                for u in ((v+period*(1-a))%255,(frob*v+offset*(1-a))%255):
                    if u not in conj:
                        conj.add(u)
                        queue.append(u)
            shifts-=conj
            for rotation in rotations:
                unseen=set(domain)
                orbits=[]
                while unseen:
                    first=min(unseen)
                    orbit={first}
                    todo=[first]
                    for x in todo:
                        for y in ((a*x+b)%255,(x+rotation)%255):
                            if y not in orbit:
                                orbit.add(y)
                                todo.append(y)
                    unseen-=orbit
                    orbits.append(sum(1<<col[x] for x in orbit))
                key=tuple(sorted(orbits))
                if lo<=len(key)<=hi and key not in seen:
                    seen.add(key)
                    yield dict(multiplier=a,shift=b,rotation=rotation),key


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--powers",type=int,nargs="+",default=[3,9,39,111])
    cli.add_argument("--mask",type=int,default=14043)
    cli.add_argument("--min-orbits",type=int,default=1)
    cli.add_argument("--max-orbits",type=int,default=23)
    cli.add_argument("--cap",type=int,default=23)
    cli.add_argument("--tail-screen",type=int,default=0,help="optimize the admission target over these tail lengths")
    cli.add_argument("--family",choices=("semilinear","parallel","spread","norm"),default="semilinear")
    cli.add_argument("--fiber-dim",type=int,choices=(3,4,5),default=4)
    cli.add_argument("--charts",type=int,default=128)
    cli.add_argument("--start",type=int,default=0)
    cli.add_argument("--limit",type=int,default=0)
    args=cli.parse_args()
    exe=args.solver.resolve()
    control(exe)
    _,previous=baseline()
    new=[(c["n"],c["k"],c["d"]) for c in json.loads((HERE/"domains_cells.json").read_text())["cells"]]
    def floor(n,k):
        return max(previous(n,k),consequences(new,n,k))
    if args.family=="semilinear":
        candidates=partitions(args.min_orbits,args.max_orbits,args.mask)
        family_tag=""
    elif args.family=="norm":
        from additive_flats import norm_pencils
        candidates=norm_pencils(args.mask)
        family_tag="norm_"
    else:
        from additive_flats import parallel,spreads
        candidates=parallel(args.mask,args.fiber_dim) if args.family=="parallel" else spreads(args.mask,args.charts)
        size=args.fiber_dim if args.family=="parallel" else args.charts
        family_tag=f"{args.family}{size}_"
    catalog=list(candidates)
    if args.start or args.limit:
        catalog=catalog[args.start:args.start+args.limit if args.limit else None]
        family_tag+=f"{args.start}_{args.limit}_"
    length=17*args.mask.bit_count()
    for e in args.powers:
        _,rows=rebuild(e,args.mask,[])
        direct,_=enumerate_words(rows,length)
        if args.family=="norm" and args.mask==14043 and e==9 and catalog[0][0]["quadratic"]==catalog[0][0]["linear"]==0:
            recovery=native(exe,rows,[(catalog[0][1],68,args.cap)])[0]
            assert recovery[4] and enumerate_words([*rows,recovery[5]],length)[0]["d"]==68
        targets=[]
        for t in range(args.tail_screen+1):
            for parity in (False,True):
                bound=floor(length+t+int(parity),17)
                need=bound+1-int(parity and bound%2)
                if need<=direct["d"]:
                    targets.append(need-t)
        if not targets:
            continue
        target=max(1,min(targets))
        records,cells=[],{}
        for start in range(0,len(catalog),12):
            group=catalog[start:start+12]
            answers=native(exe,rows,[(orbits,target,args.cap) for _,orbits in group])
            for (recipe,orbits),(free,checks,core,left,found,center) in zip(group,answers,strict=True):
                record=dict(**recipe,orbits=len(orbits),free=free,core=core,checks=checks,remaining=left,
                            covered=core>=target and free<=args.cap,qualifying=found)
                if found:
                    record["center"]=hex(center)
                    candidate,_=enumerate_words([*rows,center],length)
                    assert candidate["d"]>=target
                    for t in range(core-candidate["d"]+1):
                        n=length+t
                        aug=[*rows,center|(((1<<t)-1)<<length)]
                        for parity in (False,True):
                            nn=n+int(parity)
                            matrix=[v|((v.bit_count()%2)<<n) for v in aug] if parity else aug
                            cert,_=enumerate_words(matrix,nn)
                            if cert["d"]>floor(nn,17) and (nn not in cells or cert["d"]>cells[nn]["d"]):
                                cells[nn]=dict(**cert,floor=floor(nn,17),recipe=dict(power=e,**recipe,
                                    center=hex(center),tail=t,parity=parity))
                records.append(record)
        tag="" if args.mask==14043 else f"m{args.mask}_"
        tail_tag=f"_t{args.tail_screen}" if args.tail_screen else ""
        name=f"orbit_cosets_{family_tag}{tag}{e}_{args.min_orbits}_{args.max_orbits}_{args.cap}{tail_tag}.json"
        (HERE/name).write_text(json.dumps(dict(power=e,mask=args.mask,target=target,cap=args.cap,
                 partitions=records,cells=[cells[j] for j in sorted(cells)]),indent=1)+"\n")
        print(name,Counter(r["free"] for r in records),[(j,c["d"]) for j,c in sorted(cells.items())],flush=True)


if __name__=="__main__":
    main()
