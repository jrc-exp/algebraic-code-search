"""Try a partial circle, an arbitrary linear column, and parity on the broader signed-domain bank."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from active_minima import control,native
from audit import HERE,enumerate_words
from domain_bank import baseline,rebuild
from exchange_radius import replace
from partial_circle import compress
from run import EXP,LOG,trace
from functools import cache

TR=[trace(x,8) for x in EXP]
@cache
def term(coef,power,circle,phase,h):
    return sum(TR[(LOG[coef]+phase+power*(circle+(255//h)*i))%255]<<i for i in range(h))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--per-bin",type=int,default=4,help="parent cap per number of retained circles and rank, zero selects all")
    cli.add_argument("--phases",type=int,nargs="+",default=[0])
    cli.add_argument("source")
    args=cli.parse_args()
    exe=args.solver.resolve()
    control(exe)
    grassl,floor=baseline()
    bank=json.loads((HERE/args.source).read_text())
    e=bank["power"]
    h=bank.get("subgroup",17)
    families=defaultdict(list)
    for idx,parent in enumerate(bank["parents"]):
        if not parent["variants"] or (h==17 and e==127 and parent["mask"] in (7663,15855)): continue
        families[parent["mask"].bit_count(),parent["r"]].append(idx)
    selected=[]
    for options in families.values():
        def grade(i):
            p=bank["parents"][i]
            return max(v["margin"] for v in p["variants"]),p["costs"][0],min(p["costs"]),-i
        order=sorted(options,key=grade,reverse=True)
        selected.extend(order[:args.per_bin] if args.per_bin else order)
    cells={}
    digest=hashlib.sha256()
    pools_total=tested=passed=0
    for idx in selected:
        parent=bank["parents"][idx]
        mask,r=parent["mask"],parent["r"]
        k=16+r
        variants=parent["variants"]
        choices={0,max(range(len(variants)),key=lambda i:(variants[i]["margin"],variants[i]["d"])),
                   max(range(len(variants)),key=lambda i:(variants[i]["d"],variants[i]["margin"]))}
        for vi in sorted(choices):
            v=variants[vi]
            n,rows=rebuild(e,mask,parent["basis"],v["tail"],v["parity"],h)
            assert n==v["n"]
            if (n+1,k) not in grassl: continue
            def bound(length): return floor(length,k) if (length,k) in grassl else 1024
            f1=[bound(n+t+1) for t in range(h+1)]
            f2=[bound(n+t+2) for t in range(h+1)]
            for circle in range(255//h):
                if mask>>circle&1: continue
                for phase in args.phases:
                    core=[term(1<<(j%8),1 if j<8 else e,circle,0 if j<8 else phase,h) for j in range(16)]
                    pools=[core+[((1<<h)-1)*((s>>j)&1) for j in range(r)] for s in range(1<<r)]
                    results,raw=native(exe,rows,n,h,pools,f1,f2,True,include_base=True)
                    digest.update(raw.encode())
                    pools_total+=len(pools)
                    for sign,(pool,entries) in enumerate(zip(pools,results,strict=True)):
                        for t,(tried,feasible,dext,sext,c,d0,s0) in enumerate(entries):
                            tested+=tried;passed+=feasible
                            for add,d,s in [(False,d0,s0)]+([(True,dext+1,sext)] if feasible else []):
                                for parity in (0,1) if d%2 else (0,):
                                    length=n+t+int(add)+parity
                                    distance=d+parity
                                    key=length,k
                                    if distance<=bound(length) or (key in cells and cells[key]["d"]>=distance): continue
                                    ix=[j for j in range(h) if s>>j&1]
                                    matrix=[w|(compress(z,ix)<<n) for w,z in zip(rows,pool,strict=True)]
                                    if add: matrix=replace(matrix,[n+t],[c])
                                    if parity: matrix=[w|((w.bit_count()%2)<<(length-1)) for w in matrix]
                                    data,_=enumerate_words(matrix,length)
                                    assert data["d"]==distance and data["k"]==k
                                    recipe=dict(seed=idx,variant=vi,circle=circle,phase=phase,sign=sign,subset=s,
                                                column=c if add else None,parity=bool(parity))
                                    cells[key]=dict(**data,floor=bound(length),recipe=recipe)
    tag="_".join(map(str,args.phases))
    path=HERE/f"mined_{Path(args.source).stem}_{args.per_bin}_{tag}.json"
    report=dict(source=args.source,parent_indices=selected,per_bin=args.per_bin,phases=args.phases,
                pools=pools_total,tested_shapes=tested,feasible_shapes=passed,decision_sha256=digest.hexdigest(),
                cells=[cells[nk] for nk in sorted(cells)])
    path.write_text(json.dumps(report,indent=1)+"\n")
    print(path.name,len(selected),"parents",pools_total,"pools",[(n,k,c["d"]) for (n,k),c in sorted(cells.items())],flush=True)


if __name__=="__main__":
    main()
