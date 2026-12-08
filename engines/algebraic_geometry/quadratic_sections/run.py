"""Replay binary quadratic evaluation codes on finite-field lines and norm circles."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
from collections import Counter

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
ALL=(1<<256)-1


def multiply(a,b):
    out=0
    while b:
        if b&1:
            out^=a
        a<<=1
        if a&256:
            a^=0x11d
        b>>=1
    return out


EXP=[1]
for _ in range(254):
    EXP.append(multiply(EXP[-1],2))
assert len(set(EXP))==255 and multiply(EXP[-1],2)==1
LOG={x:i for i,x in enumerate(EXP)}


def trace(x,degree):
    value=0
    for _ in range(degree):
        value^=x
        x=multiply(x,x)
    if value not in (0,1):
        raise ValueError("coefficient outside trace field")
    return value


def generator(exponents,norm):
    rows=[]
    for exponent in (1,*exponents,*([17] if norm else [])):
        degree=4 if exponent==17 else 8
        coeff=[EXP[17*i] for i in range(4)] if degree==4 else [1<<i for i in range(8)]
        for a in coeff:
            row=sum(trace(EXP[(LOG[a]+exponent*j)%255],degree)<<x for j,x in enumerate(EXP))
            rows.append(row)
    return rows


def combine(rows,msg):
    w=0
    while msg:
        bit=msg&-msg
        w^=rows[bit.bit_length()-1]
        msg^=bit
    return w


def polar_rank(word):
    basis={}
    for i in range(8):
        row=0
        for j in range(8):
            x,y=1<<i,1<<j
            val=((word>>(x^y))^(word>>x)^(word>>y)^word)&1
            row|=val<<j
        while row and row.bit_length() in basis:
            row^=basis[row.bit_length()]
        if row:
            basis[row.bit_length()]=row
    return len(basis)


def domains(h,min_length=128):
    t=255//h
    orbit=[sum(1<<EXP[j] for j in range(i,255,t)) for i in range(t)]
    seen=set()
    for mask in range(1,1<<t):
        if mask in seen:
            continue
        todo=[mask]
        seen.add(mask)
        for m in todo:
            rotated=((m<<1)|(m>>(t-1)))&((1<<t)-1)
            squared=sum(((m>>i)&1)<<((2*i)%t) for i in range(t))
            for new in (rotated,squared):
                if new not in seen:
                    seen.add(new)
                    todo.append(new)
        for origin in (0,1):
            pts=combine(orbit,mask)|origin
            if pts.bit_count()>=min_length:
                yield mask,origin,pts,len(todo)


def lanes(word):
    return " ".join(f"{(word>>(64*i))&((1<<64)-1):016x}" for i in range(4))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    args=cli.parse_args()
    files=[ROOT/"codetables_gf2.json",ROOT/"external_floors_2026.txt",ROOT/"results/tier1_magma_independent.json"]
    floor={tuple(map(int,key.split(","))):bounds[0] for key,bounds in json.loads(files[0].read_text()).items()}
    outside=[tuple(map(int,line.split()[1:])) for line in files[1].read_text().splitlines() if line.startswith("GF2 ")]
    outside.extend((r["n"],r["k"],r["d"]) for r in json.loads(files[2].read_text()) if r["q"]==2)
    subsets={h:list(domains(h)) for h in (15,17)}
    cases_by_family=[]
    requests=[]
    control=None
    rank_hist=None
    for size in range(3):
        for powers in itertools.combinations((3,5,9),size):
            for norm in (False,True):
                if not powers and not norm:
                    continue
                rows=generator(powers,norm)
                if powers==(9,) and norm:
                    rank_hist=Counter(polar_rank(combine(rows[8:],u)) for u in range(1,1<<(len(rows)-8)))
                    assert min(rank_hist)==6 and max(rank_hist)==8
                for h,sets in subsets.items():
                    family=len(cases_by_family)
                    cases=[]
                    for mask,origin,domain,multiplicity in sets:
                        n=domain.bit_count()
                        for const in (0,1):
                            k=len(rows)+const
                            baseline=floor[n,k]
                            for nn,kk,dd in outside:
                                if kk>=k:
                                    baseline=max(baseline,dd-max(0,nn-n-(kk-k)))
                            cases.append((n,baseline,origin,const,domain,mask,multiplicity))
                    if powers==(9,) and norm and h==15:
                        control=family,len(cases)
                        cases.append((256,111,1,1,ALL,(1<<(255//h))-1,1))
                    linear=[0,*EXP[:255//h]]
                    request=[f"{family} {len(rows)} {len(cases)} {len(linear)}",*[lanes(w) for w in rows],
                             " ".join(map(str,linear))]
                    request.extend(f"{i} {n} {d} {o} {c} {lanes(dom)}" for i,(n,d,o,c,dom,_,_) in enumerate(cases))
                    requests.append("\n".join(request))
                    cases_by_family.append((h,powers,norm,rows,cases))
    result=subprocess.run([str(args.solver.resolve())],input="\n".join(requests)+"\n",text=True,
                          stdout=subprocess.PIPE,check=True,env={**os.environ,"OMP_WAIT_POLICY":"PASSIVE"})
    summaries=[Counter() for _ in cases_by_family]
    hits=[]
    lengths=set()
    checked_control=None
    seen=set()
    for line in result.stdout.splitlines():
        f,i,u,w,exhaustive=map(int,line.split())
        if (f,i) in seen:
            raise ValueError("duplicate case")
        seen.add((f,i))
        h,powers,norm,rows,cases=cases_by_family[f]
        n,d,origin,const,domain,mask,multiplicity=cases[i]
        basis=rows+([ALL] if const else [])
        assert 0<u<1<<len(basis)
        word=combine(basis,u)&domain
        assert word.bit_count()==w and (w>d)==bool(exhaustive)
        if (f,i)==control:
            assert w==112
            checked_control=dict(n=256,k=21,d=w,message=u,polar_rank_counts=dict(sorted(rank_hist.items())))
            continue
        lengths.add(n)
        summaries[f]["representatives"]+=1
        summaries[f]["labelled_choices"]+=multiplicity
        if exhaustive:
            hits.append(dict(h=h,powers=powers,norm=norm,mask=mask,origin=origin,constant=const,n=n,k=len(basis),
                             d=w,floor=d,message=u,rows=[format(r&domain,"064x") for r in basis]))
            summaries[f]["above_floor"]+=1
    assert len(seen)==sum(len(j[-1]) for j in cases_by_family) and checked_control
    data=dict(input_sha256={p.name:hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for p in files},
              witness_stream_sha256=hashlib.sha256(result.stdout.encode()).hexdigest(),lengths=sorted(lengths),
              control=checked_control,families=[dict(h=h,powers=p,norm=m,base_k=len(r),**summary)
                  for (h,p,m,r,_),summary in zip(cases_by_family,summaries)],hits=hits)
    (HERE/"results.json").write_text(json.dumps(data,indent=1)+"\n")
    print("representatives",sum(s["representatives"] for s in summaries),"labelled",sum(s["labelled_choices"] for s in summaries))
    print("control",checked_control,"hits",len(hits))
    print("cells",sorted(set((r["n"],r["k"],r["d"],r["floor"]) for r in hits)))


if __name__=="__main__":
    main()
