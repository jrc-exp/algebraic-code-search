"""Search cyclic trace blocks with independent coefficient phases and binary sign tails."""
import argparse
import itertools
import json
from pathlib import Path
import subprocess

from audit import HERE,ROOT,enumerate_words
from compare import consequences,local_records
from extend import space


def field(degree,poly):
    q=1<<degree
    exp=[1]
    for _ in range(q-2):
        x=exp[-1]<<1
        exp.append(x ^ (poly if x & q else 0))
    assert len(set(exp))==q-1
    log={x:i for i,x in enumerate(exp)}
    def trace(x):
        acc=0
        for j in range(degree):
            acc ^= exp[(log[x]<<j)%(q-1)]
        assert acc in (0,1)
        return acc
    return exp,[trace(x) for x in exp]


def matrix(degree,h,power,alpha,beta,tr):
    period=(1<<degree)-1
    index=period//h
    rows=[]
    for i in range(2*degree):
        coef=alpha if i<degree else beta
        e=1 if i<degree else power
        rows.append(sum(tr[(i%degree+v+j*index*e)%period]<<(b*h+j)
                        for b,v in enumerate(coef) for j in range(h)))
    return rows


def native(exe,degree,h,requests):
    lines=[]
    for e,cases in requests.items():
        lines.append(f"{e} {len(cases)}")
        lines.extend(" ".join(map(str,case)) for case in cases)
    out=subprocess.check_output([str(exe),str(degree),str(h)],input="\n".join(lines)+"\n",text=True)
    it=iter(out.splitlines())
    label,poly=next(it).split()
    assert label=="field"
    results=[]
    for e,cases in requests.items():
        for case in cases:
            label,*fields=next(it).split()
            exponent,blocks,alpha,other,target,passed,num=map(int,fields)
            assert label=="case" and exponent==e and (blocks,alpha,other,target)==case
            frontier=[]
            for _ in range(num):
                b,c,*costs=map(int,next(it).split())
                assert len(costs)==1<<blocks and costs[0]>=target
                frontier.append(dict(beta=[0,b,c][:blocks],costs=costs))
            results.append(dict(e=e,alpha=[0,alpha,other][:blocks],target=target,passed=passed,frontier=frontier))
    assert next(it,None) is None
    return int(poly),results


def control(exe):
    poly,runs=native(exe,3,7,{3:[(2,0,0,1),(3,0,0,1)]})
    _,tr=field(3,poly)
    for run in runs:
        b=len(run["alpha"])
        blocks=[127<<(7*i) for i in range(b)]
        signs=space(blocks)
        all_costs=set()
        for rest in itertools.product(range(7),repeat=b-1):
            rows=matrix(3,7,3,run["alpha"],(0,*rest),tr)
            words=space(rows)
            ds=tuple(min((x^s).bit_count() for x in (words if s else words[1:])) for s in signs)
            if ds[0]>0:
                all_costs.add(ds)
        expected={p for p in all_costs if not any(q!=p and all(a>=b for a,b in zip(q,p)) for q in all_costs)}
        assert {tuple(r["costs"]) for r in run["frontier"]}==expected


def subspaces(b):
    for r in range(1,b+1):
        seen=set()
        for basis in itertools.combinations(range(1,1<<b),r):
            pts=space(basis)
            key=tuple(sorted(pts))
            if len(set(pts))==1<<r and key not in seen:
                seen.add(key)
                yield basis,pts


def new_floors():
    grassl={tuple(map(int,k.split(","))):v for k,v in json.loads((ROOT/"codetables_gf2.json").read_text()).items()}
    local=local_records()
    for name in ("matrices.json","extensions.json","inversion_cells.json"):
        for c in json.loads((HERE/name).read_text())["cells"]:
            local.append((c["n"],c["k"],c["d"]))
    for c in json.loads((HERE/"inversion_comparison.json").read_text())["cells"]:
        local.append((c["n"],c["k"],max(c["bounds"].values())))
    return grassl,local


def residue_classes(b,index,degree):
    classes=set()
    for rest in itertools.combinations_with_replacement(range(index),b-1):
        shape=(0,*rest)
        classes.add(min(tuple(sorted(((x-y)<<j)%index for x in shape))
                        for y in shape for j in range(degree)))
    return sorted(classes)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",required=True,type=Path)
    cli.add_argument("--degree",required=True,type=int)
    cli.add_argument("--order",required=True,type=int)
    cli.add_argument("--blocks",nargs="+",type=int,default=[2,3])
    cli.add_argument("--max-tail",type=int,default=7)
    args=cli.parse_args()
    exe=args.solver.resolve()
    control(exe)
    m,h=args.degree,args.order
    period=(1<<m)-1
    assert period%h==0 and 1<h<=127
    grassl,local=new_floors()
    cases=[]
    designs={}
    for b in args.blocks:
        choices=[]
        for basis,signs in [([], [0]),*subspaces(b)]:
            r=len(basis)
            for t in range(args.max_tail+1 if r else 1):
                n,k=b*h+t,2*m+r
                if (n,k) not in grassl:
                    continue
                goal=max(grassl[n,k][0],consequences(local,n,k))+1
                if goal>grassl[n,k][1] or (r and min(s.bit_count() for s in signs[1:])*h+t<goal):
                    continue
                choices.append((basis,signs,t,goal))
        if not choices:
            continue
        designs[b]=choices
        cutoff=min(row[-1] for row in choices)
        for shape in residue_classes(b,period//h,m):
            cases.append((b,shape[1],shape[-1] if b==3 else 0,cutoff))
    powers=[e for e in range(1,h) if e==min((e<<j)%h for j in range(m))
            and len({(e<<j)%h for j in range(m)})==m]
    poly,runs=native(exe,m,h,{e:cases for e in powers})
    _,tr=field(m,poly)
    best={}
    for run in runs:
        b=len(run["alpha"])
        for item in run["frontier"]:
            costs=item["costs"]
            for basis,signs,t,goal in designs[b]:
                n,k=b*h+t,2*m+len(basis)
                target=max(goal,best[(n,k)]["d"]+1 if (n,k) in best else 0)
                if costs[0]<target or any(costs[s]+t<target for s in signs[1:]):
                    continue
                for tail in itertools.combinations_with_replacement(range(1,1<<len(basis)),t):
                    d=min(costs[s]+sum((u & c).bit_count()%2 for c in tail) for u,s in enumerate(signs))
                    if d>=target:
                        best[n,k]=dict(e=run["e"],alpha=run["alpha"],beta=item["beta"],d=d,
                                       basis=basis,tail=tail,costs=costs,floor=goal-1)
                        target=d+1
                        if d==costs[0]:
                            break
    cells=[]
    for (n,k),recipe in sorted(best.items()):
        alpha=recipe["alpha"]
        rows=matrix(m,h,recipe["e"],alpha,recipe["beta"],tr)
        for j,s in enumerate(recipe["basis"]):
            block=sum(((1<<h)-1)<<(i*h) for i in range(len(alpha)) if s>>i&1)
            tail=sum(((c>>j)&1)<<(i+h*len(alpha)) for i,c in enumerate(recipe["tail"]))
            rows.append(block|tail)
        result,_=enumerate_words(rows,n)
        assert result["k"]==k and result["d"]==recipe["d"]
        cells.append(dict(**result,recipe=recipe))
    report=dict(degree=m,order=h,polynomial=poly,max_tail=args.max_tail,runs=runs,cells=cells)
    tag="_".join(map(str,args.blocks))
    (HERE/f"constituents_{m}_{h}_{tag}.json").write_text(json.dumps(report,indent=1)+"\n")
    print(len(runs),"phase families",sum(r["passed"] for r in runs),"above core threshold",
          [(c["n"],c["k"],c["d"]) for c in cells],flush=True)


if __name__=="__main__":
    main()
