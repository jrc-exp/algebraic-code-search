"""Use nonlinear functions of four field bits to extend signed parents at other lengths."""
import argparse
from collections import defaultdict
from functools import cache
import json
from pathlib import Path
import random

from audit import HERE, enumerate_words
from compare import consequences
from domain_bank import baseline, rebuild
from orbit_cosets import control, native
from run import EXP, LOG


@cache
def partitions(mask,h,charts):
    xs=sorted(EXP[j] for j in range(255) if mask>>(j%(255//h))&1)
    def relative(x):
        return x^EXP[16*LOG[x]%255] if x else 0
    exponents=[e for e in range(1,255) if min((e<<j)%255 for j in range(8))==e]
    rng=random.Random(136170+mask)
    seen=set()
    recipes=[(e,0,0,0) for e in exponents]+[(e,rng.randrange(255),0,0) for e in exponents]
    for _ in range(charts):
        a,b=rng.sample(exponents,2)
        recipes.append((a,rng.randrange(255),b,rng.randrange(255)))
    out=[]
    for e,coef,f,coef2 in recipes:
        blocks=defaultdict(int)
        for j,x in enumerate(xs):
            y=EXP[(e*LOG[x]+coef)%255]
            if f:
                y^=EXP[(f*LOG[x]+coef2)%255]
            blocks[relative(y)] |= 1<<j
        axes=tuple(sorted(blocks.values()))
        if axes in seen:
            continue
        seen.add(axes)
        out.append(((e,coef,f,coef2),axes))
    return out


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--charts",type=int,default=24)
    cli.add_argument("--cap",type=int,default=22)
    cli.add_argument("sources",nargs="+")
    args=cli.parse_args()
    exe=args.solver.resolve()
    control(exe)
    grassl,earlier=baseline()
    new=[(c["n"],c["k"],c["d"]) for c in json.loads((HERE/"domains_cells.json").read_text())["cells"]]
    @cache
    def floor(n,k):
        return max(earlier(n,k),consequences(new,n,k))
    @cache
    def target(n,k,core):
        demands=[]
        for t in range(13):
            for p in (False,True):
                key=n+t+int(p),k
                if key not in grassl or floor(*key)>=grassl[key][1]:
                    continue
                need=floor(*key)+1-int(p and floor(*key)%2)
                if need<=core:
                    demands.append(need-t)
        return max(1,min(demands,default=999))
    for name in args.sources:
        source=json.loads((HERE/name).read_text())
        e,h=source["power"],source.get("subgroup",17)
        results,cells=[],{}
        for i,parent in enumerate(source["parents"]):
            k=17+parent["r"]
            if k==17:
                continue
            seen=set()
            for j,v in enumerate(parent["variants"]):
                n,core=v["n"],v["d"]
                goal=target(n,k,core)
                if goal>core or n>256:
                    continue
                mask=parent["mask"]
                nn,rows=rebuild(e,mask,parent["basis"],v["tail"],v["parity"],h)
                assert nn==n
                key=n,tuple(rows)
                if key in seen:
                    continue
                seen.add(key)
                extra=tuple(1<<z for z in range(h*mask.bit_count(),n))
                family=partitions(mask,h,args.charts)
                answers=native(exe,rows,[(o+extra,goal,args.cap) for _,o in family])
                record=dict(parent=i,variant=j,n=n,k=k,core=core,target=goal,partitions=len(family),
                            counted=0,skipped=0,qualifying=0)
                for (params,_),(free,_,d,_,found,center) in zip(family,answers,strict=True):
                    assert d==core
                    if free>args.cap:
                        record["skipped"]+=1
                        continue
                    record["counted"]+=1<<free
                    record["qualifying"]+=found
                    if not found:
                        continue
                    cert,_=enumerate_words([*rows,center],n)
                    assert cert["d"]>=goal
                    for t in range(core-cert["d"]+1):
                        aug=[*rows,center|(((1<<t)-1)<<n)]
                        for p in (False,True):
                            length=n+t+int(p)
                            key=length,k
                            if key not in grassl:
                                continue
                            matrix=[w|((w.bit_count()%2)<<(n+t)) for w in aug] if p else aug
                            final,_=enumerate_words(matrix,length)
                            if final["d"]>floor(*key) and (key not in cells or final["d"]>cells[key]["d"]):
                                cells[key]=dict(**final,floor=floor(*key),recipe=dict(source=name,parent=i,variant=j,
                                                   powers_coefficients=params,center=hex(center),tail=t,parity=p))
                results.append(record)
        path=HERE/f"bank_cosets_{Path(name).stem}_{args.charts}_{args.cap}.json"
        path.write_text(json.dumps(dict(source=name,charts=args.charts,cap=args.cap,results=results,
                               cells=[cells[key] for key in sorted(cells)]),indent=1)+"\n")
        print(path.name,len(results),[(n,k,c["d"]) for (n,k),c in sorted(cells.items())],flush=True)


if __name__=="__main__":
    main()
