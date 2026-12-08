"""Complete the binary quadratic weight function modulo four after coordinate deletion."""
import argparse
from collections import Counter
from functools import cache
from itertools import combinations
import json
import random
import re
from pathlib import Path

from audit import HERE,ROOT,enumerate_words
from compare import consequences
from domain_bank import baseline
from two_checks import punctures,remove
from hyperplane_switch import candidates


def factor(gram):
    h=gram.copy()
    singles,pairs=[],[]
    while any(h):
        i=next((i for i,x in enumerate(h) if x>>i&1),None)
        if i is not None:
            v=h[i]
            singles.append(v)
            h=[x^(v if v>>j&1 else 0) for j,x in enumerate(h)]
        else:
            i=next(i for i,x in enumerate(h) if x)
            a=h[i]
            b=h[(a&-a).bit_length()-1]
            pairs.append((a,b))
            h=[x^(b if a>>j&1 else 0)^(a if b>>j&1 else 0) for j,x in enumerate(h)]
    if not pairs:
        return singles
    # The even subspace on 2s+1 coordinates carries s hyperbolic planes.
    # Its all-ones orthogonal complement can absorb one norm-one direction.
    s=len(pairs)
    block=[singles.pop() if singles else 0]*(2*s+1)
    for i,(a,b) in enumerate(pairs):
        block[2*i]^=a
        block[2*i+1]^=a^b
        block[2*s]^=b
        for j in range(2*i):
            block[j]^=b
    return singles+block


def preimages(cols,target):
    basis={}
    null=[0]
    for i,c in enumerate(cols):
        v=1<<i
        while c and c.bit_length() in basis:
            w,u=basis[c.bit_length()]
            c^=w
            v^=u
        if c:
            basis[c.bit_length()]=c,v
        else:
            null.extend([s^v for s in null])
    v=0
    while target:
        p=target.bit_length()
        if p not in basis:
            return []
        c,u=basis[p]
        target^=c
        v^=u
    return [s^v for s in null]


def completions(gram,weights):
    cols=factor(gram)
    total=[w+sum(c>>j&1 for c in cols) for j,w in enumerate(weights)]
    assert all(w%2==0 for w in total)
    residual=sum((w%4//2)<<j for j,w in enumerate(total))
    if not residual:
        return cols,None
    solutions=sorted(preimages(cols,residual),key=lambda w:w.bit_count()%4)
    full=[*cols,residual,residual]
    signed=None
    for v in solutions:
        if v.bit_count()%4 in (0,3):
            out=cols
            if v.bit_count()%4==3:
                v|=1<<len(cols)
                out=cols+[0]
            new=[c^(residual if v>>j&1 else 0) for j,c in enumerate(out)]
            if len(new)<len(full):
                full=new
        elif v.bit_count()%4==1:
            # An orthogonal transvection of weight 2 modulo 4 preserves all
            # weights modulo 4 and can move this preimage to one coordinate.
            if v.bit_count()==1:
                j=v.bit_length()-1
                new=cols[:j]+cols[j+1:]
            else:
                out=cols if v!=(1<<len(cols))-1 else [*cols,0]
                j=next(i for i in range(len(out)) if not (v>>i&1))
                w=v|(1<<j)
                diff=residual^out[j]
                new=[c^(diff if w>>i&1 else 0) for i,c in enumerate(out) if i!=j]
            if signed is None or len(new)<len(signed[0]):
                signed=new,residual
    return full,signed


def gram(rows):
    return [sum(((a&b).bit_count()%2)<<j for j,b in enumerate(rows)) for a in rows]


def append(rows,n,cols):
    return [w|sum((c>>j&1)<<(n+i) for i,c in enumerate(cols)) for j,w in enumerate(rows)]


def control():
    rng=random.Random(1347)
    for k in range(1,14):
        for _ in range(30):
            n=2*k+1
            g=[rng.randrange(1<<n) for _ in range(k)]
            c,signed=completions(gram(g),[w.bit_count() for w in g])
            result=append(g,n,c)
            assert not any(gram(result)) and all(w.bit_count()%4==0 for w in result)
            if signed:
                col,v=signed
                result=append(g,n,col)
                assert all(w.bit_count()%4==(v>>j&1) for j,w in enumerate(result))
                assert gram(result)==[v if v>>j&1 else 0 for j in range(k)]


def parents():
    seen=set()
    files=[*sorted(ROOT.glob("records*.json")),ROOT/"results/tier1_magma_independent.json"]
    for f in files:
        raw=json.loads(f.read_text(encoding="utf-8-sig"))
        if not isinstance(raw,list):
            continue
        for i,r in enumerate(raw):
            if not isinstance(r,dict):
                continue
            field=re.search(r"gf\(?(\d+)",str(r.get("field",f.stem)),re.I)
            if r.get("q",int(field[1]) if field else 2)!=2:
                continue
            rows=r.get("rows",r.get("rows_hex",[]))
            if not rows or len(rows)!=r.get("k") or not all(isinstance(s,str) and len(s)==r["n"] and set(s)<=set("01") for s in rows):
                continue
            key=tuple(rows)
            if key not in seen:
                seen.add(key)
                yield f.relative_to(ROOT).as_posix(),i,r,[int(s[::-1],2) for s in rows]


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cuts",type=int,choices=(0,1,2,3),default=1)
    cli.add_argument("--bank",help="Try signed orbit parents and all representatives of coordinate deletions")
    cli.add_argument("--residues",action="store_true",help="Also allow weights congruent to zero or one modulo four")
    args=cli.parse_args()
    control()
    table,prior=baseline()
    donors=list(parents())
    earlier=[(r["n"],r["k"],r["d"]) for _,_,r,_ in donors]
    @cache
    def floor(n,k):
        return max(prior(n,k),consequences(earlier,n,k))
    cells,logs={},[]
    if args.bank:
        src=json.loads((HERE/args.bank).read_text())
        donors=((args.bank,recipe,dict(n=n,k=len(g),d=src["parents"][recipe["parent"]]["variants"][recipe["variant"]]["d"]),g)
                for n,g,recipe in candidates(src))
    for name,ix,r,g in donors:
        n,k,d=r["n"],r["k"],r["d"]
        h=gram(g)
        original=[w.bit_count() for w in g]
        columns=[sum((w>>j&1)<<i for i,w in enumerate(g)) for j in range(n)]
        rank_lower=max(0,len(factor(h))-1)
        counts=Counter()
        for rad in range(args.cuts+1):
            bound=4*((d-rad+3)//4)
            allowed={t for t in range(k+5) if (n-rad+t,k) in table and
                     bound>floor(n-rad+t,k)}
            if not allowed or max(allowed)<rank_lower-rad-int(args.residues):
                continue
            drops=(punctures(n,src.get("subgroup",17),src["parents"][ix["parent"]]["mask"],rad)
                   if args.bank and rad else combinations(range(n),rad))
            for cut in drops:
                target=h.copy()
                weights=original.copy()
                for j in cut:
                    c=columns[j]
                    for i in range(k):
                        if c>>i&1:
                            target[i]^=c
                            weights[i]-=1
                full,signed=completions(target,weights)
                counts[rad,len(full)]+=1
                choices=[(full,0,bound)]
                if args.residues and signed:
                    rounded=next(w for w in range(d-rad,d-rad+4) if w%4 in (0,1))
                    choices.append((*signed,rounded))
                for add,v,expected in choices:
                    t=len(add)
                    if t not in allowed:
                        continue
                    length=n-rad+t
                    key=length,k
                    if expected<=max(floor(*key),cells.get(key,{}).get("d",0)):
                        continue
                    final=append(remove(g,cut),n-rad,add)
                    assert gram(final)==[v if v>>i&1 else 0 for i in range(k)]
                    assert all(w.bit_count()%4==(v>>i&1) for i,w in enumerate(final))
                    cert,_=enumerate_words(final,length)
                    assert cert["d"]>=expected
                    cells[key]=dict(**cert,floor=floor(*key),recipe=dict(file=name,index=ix,drop=cut,columns=add,
                                                                      residual=v))
        logs.append(dict(file=name,index=ix,n=n,k=k,d=d,attempts={f"{s}_{t}":v for (s,t),v in counts.items()}))
    suffix=f"_{Path(args.bank).stem}" if args.bank else ""
    path=HERE/f"doubly_even_{args.cuts}{suffix}{'_signed' if args.residues else ''}.json"
    path.write_text(json.dumps(dict(trials=logs,cells=list(cells.values())),indent=1)+"\n")
    print(path.name,len(logs),[(n,k,c["d"]) for (n,k),c in cells.items()],flush=True)


if __name__=="__main__":
    main()
