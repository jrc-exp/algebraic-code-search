"""Test two arbitrary appended columns, a hyperplane plus a column, and codimension two."""
import argparse
from collections import Counter
from functools import cache,lru_cache
from hashlib import sha256
import json
from itertools import combinations
from pathlib import Path
import random
import subprocess

from audit import HERE, enumerate_words
from compare import consequences
from domain_bank import baseline
from extend import space
from hyperplane_switch import candidates, restrict
from run import EXP,lanes


def apply(rows,n,mode,a,b):
    if mode==0:
        return n+2,[w|(((a>>j)&1)<<n)|(((b>>j)&1)<<(n+1)) for j,w in enumerate(rows)]
    if mode==1:
        return n+1,restrict([w|(((b>>j)&1)<<n) for j,w in enumerate(rows)],a,-1)
    joined=restrict([w|(((b>>j)&1)<<n) for j,w in enumerate(rows)],a,-1)
    projected=sum((w>>n)<<j for j,w in enumerate(joined))
    return n,restrict([w&((1<<n)-1) for w in joined],projected,-1)


def native(exe,cases,puncture=False):
    inp=[]
    for n,rows,goals,*rest in cases:
        inp.extend([f"{n} {len(rows)} "+" ".join(map(str,goals)),*map(lanes,rows)])
        if puncture:
            drops,=rest
            inp.append(str(len(drops)))
            inp.extend(f"{q[0]} {q[1] if len(q)>1 else -1}" for q in drops)
    raw=subprocess.check_output([exe,"--puncture"] if puncture else [exe],input="\n".join(inp)+"\n",text=True,stderr=subprocess.DEVNULL)
    results=[]
    for line in raw.splitlines():
        values=list(map(int,line.split()))
        width=6 if puncture else 4
        assert len(values)==3*width
        results.append([values[i:i+width] for i in (0,width,2*width)])
    assert len(results)==len(cases)
    return results,raw


def control(exe):
    rng=random.Random(17214)
    cases=[]
    for _ in range(8):
        rows=[(1<<j)|(rng.randrange(64)<<4) for j in range(4)]
        cases.extend((10,rows,[d]*3) for d in range(2,10))
    answers,_=native(exe,cases)
    for (n,rows,goals),trials in zip(cases,answers,strict=True):
        for mode,(status,a,b,_) in enumerate(trials):
            def allowed(x,y):
                return mode==0 or (x!=0 and (mode==1 or (y!=0 and y!=x)))
            def feasible(x,y):
                _,matrix=apply(rows,n,mode,x,y)
                return all(v.bit_count()>=goals[mode] for v in space(matrix)[1:])
            possible=any(feasible(x,y) for x in range(16) for y in range(16) if allowed(x,y))
            assert status==int(possible) and (not status or (allowed(a,b) and feasible(a,b)))


def remove(rows,drops):
    result=rows
    for j in sorted(drops,reverse=True):
        mask=(1<<j)-1
        result=[(v&mask)|((v>>1)&~mask) for v in result]
    return result


@lru_cache(maxsize=48)
def punctures(n,h,mask,r):
    if not mask:
        return list(combinations(range(n),r))
    index=255//h
    points=sorted((EXP[j],j) for j in range(255) if mask>>(j%index)&1)
    where={j:i for i,(_,j) in enumerate(points)}
    rotate=[where[(j+index)%255] for _,j in points]+list(range(len(points),n))
    seen=set()
    reps=[]
    for q in combinations(range(n),r):
        if q in seen:
            continue
        reps.append(q)
        while q not in seen:
            seen.add(q)
            q=tuple(sorted(rotate[j] for j in q))
    return reps


def puncture_control(exe,r):
    rows=[0b010111,0b110010,0b101100]
    ds=punctures(6,0,0,r)
    cases=[(6,rows,[goal]*3,ds) for goal in range(1,8)]
    answers,_=native(exe,cases,True)
    for (_,_,goals,_),trials in zip(cases,answers,strict=True):
        for mode,(status,a,b,_,ix,_) in enumerate(trials):
            def feasible(c,x,y):
                _,matrix=apply(remove(rows,c),6-r,mode,x,y)
                return min(v.bit_count() for v in space(matrix)[1:])>=goals[mode]
            exists=any(feasible(c,x,y) for c in ds for x in range(8) for y in range(8)
                       if mode==0 or (x and (mode==1 or (y and y!=x))))
            assert status==int(exists) and (not status or feasible(ds[ix],a,b))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--puncture",type=int,choices=(0,1,2),default=0)
    cli.add_argument("sources",nargs="+")
    args=cli.parse_args()
    exe=args.solver.resolve()
    control(exe)
    if args.puncture:
        puncture_control(exe,args.puncture)
    grassl,earlier=baseline()
    new=[(c["n"],c["k"],c["d"]) for c in json.loads((HERE/"domains_cells.json").read_text())["cells"]]
    @cache
    def floor(n,k):
        return max(earlier(n,k),consequences(new,n,k))
    @cache
    def goal(n,k):
        targets=[]
        for p in (0,1):
            pair=n+p,k
            if pair in grassl and floor(*pair)<grassl[pair][1]:
                targets.append(floor(*pair)+1-int(p and floor(*pair)%2))
        return min(targets,default=0)

    for name in args.sources:
        source=json.loads((HERE/name).read_text())
        queue,meta,cells=[],[],{}
        digest=sha256()
        counts=Counter()
        def flush():
            answers,raw=native(exe,queue,bool(args.puncture))
            digest.update(raw.encode())
            for (n,rows,_,*rest),recipe,trials in zip(queue,meta,answers,strict=True):
                for mode,(status,a,b,dirs,*detail) in enumerate(trials):
                    counts[f"mode_{mode}_directions"]+=dirs
                    if detail:
                        counts[f"mode_{mode}_punctures_tested"]+=detail[1]
                    counts[f"mode_{mode}_"+{-1:"skipped",0:"excluded",1:"found"}[status]]+=1
                    if status!=1:
                        continue
                    drops=rest[0][detail[0]] if detail else ()
                    nn,matrix=apply(remove(rows,drops),n-len(drops),mode,a,b)
                    for p in (False,True):
                        length=nn+int(p)
                        key=length,len(matrix)
                        if key not in grassl:
                            continue
                        final=[v|((v.bit_count()%2)<<nn) for v in matrix] if p else matrix
                        cert,_=enumerate_words(final,length)
                        if cert["d"]>floor(*key) and (key not in cells or cells[key]["d"]<cert["d"]):
                            cells[key]=dict(**cert,floor=floor(*key),recipe=dict(**recipe,mode=mode,a=a,b=b,parity=p,
                                                                                **({"punctures":drops} if drops else {})))
            queue.clear()
            meta.clear()
        for n,rows,recipe in candidates(source):
            k=len(rows)
            goals=[goal(n+2-i-args.puncture,k-i) for i in range(3)]
            if n>256 or not any(goals):
                counts["skipped_matrices"]+=1
                continue
            if args.puncture:
                mask=source["parents"][recipe["parent"]]["mask"] if "parent" in recipe else 0
                ds=punctures(n,source.get("subgroup",17),mask,args.puncture)
                queue.append((n,rows,goals,ds))
            else:
                queue.append((n,rows,goals))
            meta.append(recipe)
            if len(queue)==48:
                flush()
        if queue:
            flush()
        report=dict(source=name,counts=counts,decision_sha256=digest.hexdigest(),cells=[cells[key] for key in sorted(cells)])
        tag=f"p{args.puncture}_" if args.puncture else ""
        if tag:
            report["punctures"]=args.puncture
        path=HERE/f"two_checks_{tag}{Path(name).stem}.json"
        path.write_text(json.dumps(report,indent=1)+"\n")
        print(path.name,[(n,k,c["d"]) for (n,k),c in sorted(cells.items())],flush=True)


if __name__=="__main__":
    main()
