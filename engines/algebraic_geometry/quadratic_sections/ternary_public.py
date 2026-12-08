"""Collect a bounded sample of stored public generators near useful ternary residue gaps."""
import argparse
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
import re
import time
from urllib.error import URLError

from audit import HERE,ROOT
from compare import page
from ternary_completion import inputs


def qc_generator(block,degree,alphabet,q,n,k,d,exe,max_messages):
    import numpy as np
    from field_quotient import echelon,native_profile
    if not degree or n%degree or q**k>max_messages:
        return
    info=re.search(r"QuasiCyclicCode of length\s+(\d+)(?:\s+stacked to height\s+(\d+))?\s+with generating polynomials?\s*:\s*",block,re.I)
    if not info or int(info[1])!=n:
        return
    height=int(info[2] or 1)
    width=n//degree
    terms=r"(?:[0-9w]+(?:\^\d+)?(?:\s*\*\s*x(?:\^\d+)?)?|x(?:\^\d+)?)"
    poly=rf"{terms}(?:\s*\+\s*{terms})*"
    match=re.match(rf"{poly}(?:\s*,\s*{poly}){{{height*degree-1}}}(?!\s*[,\*\+])",block[info.end():],re.I)
    if not match:
        return
    coefficients=[]
    for expression in match[0].split(","):
        row=[0]*width
        for term in expression.replace(" ","").split("+"):
            a=re.fullmatch(r"(?:(.*?)\*)?x(?:\^(\d+))?",term)
            j=int(a[2] or 1) if a else 0
            c=(a[1] or "1") if a else term
            if c not in alphabet or j>=width or row[j]!=0:
                return
            row[j]=int(alphabet[c])
        coefficients.append(row)
    blocks=np.array(coefficients,dtype=np.uint8).reshape(height,degree,width)
    rows=np.concatenate([np.roll(blocks,j,axis=2).reshape(height,n) for j in range(width)])
    matrix=echelon(q,rows)[0]
    if len(matrix)!=k or int(native_profile(exe,q,matrix,1).min())!=d:
        return
    return ["".join(map(str,r)) for r in matrix],dict(type="quasicyclic",degree=degree,height=height,polynomials=match[0])


def extract(body,url,q=3,qc_solver=None,max_messages=25000000):
    field_text={4:r"(?:4|2\^2)",8:r"(?:8|2\^3)",9:r"(?:9|3\^2)"}.get(q,str(q))
    pattern=rf"\[\d+\]:\s*\[(\d+),\s*(\d+),\s*(\d+)\]\s*([^\[\]:]{{0,120}}?)Code over GF\({field_text}\)"
    alphabet={str(i):str(i) for i in range(q)}
    if q in (4,8,9):
        from field_chen import symbols
        alphabet={key:str(v) for key,v in symbols(q).items()}
    blocks=list(re.finditer(pattern,body,re.I))
    for i,b in enumerate(blocks):
        n,k,d=map(int,b.groups()[:3])
        if k<4 or q**(k-1)>max_messages or n>250:
            continue
        block=body[b.end():blocks[i+1].start() if i+1<len(blocks) else None]
        mark=re.search(r"Construction from a stored generator matrix:\s*",block,re.I)
        if not mark:
            degree=re.search(r"Quasi[- ]?cyclic of degree\s+(\d+)",b[4],re.I)
            if qc_solver and degree:
                got=qc_generator(block,int(degree[1]),alphabet,q,n,k,d,qc_solver,max_messages)
                if got:
                    rows,recipe=got
                    yield dict(n=n,k=k,d=d,url=url,credit="Quasicyclic generator polynomials published in Grassl's tables",
                               construction=recipe,sha256=sha256("".join(rows).encode()).hexdigest(),rows=rows)
            continue
        text=block[mark.end():]
        rows=[]
        for _ in range(k):
            row=re.match(r"\[\s*([\w\^]+(?:\s*,\s*[\w\^]+)*)\s*\]\s*",text)
            if not row:
                break
            values=[s.strip() for s in row[1].split(",")]
            if not all(s in alphabet for s in values):
                break
            rows.append("".join(alphabet[s] for s in values))
            text=text[row.end():]
        if len(rows)==k and all(len(row)==n for row in rows):
            yield dict(n=n,k=k,d=d,url=url,credit=block[:mark.start()].strip(),
                       sha256=sha256("".join(rows).encode()).hexdigest(),rows=rows)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pages",type=int,default=48)
    cli.add_argument("--q",type=int,choices=(2,3,4,5,7,8,9),default=3)
    cli.add_argument("--objective",choices=("divisibility","pencils"),default="divisibility")
    cli.add_argument("--spacing",type=float,default=1)
    cli.add_argument("--qc-solver",type=Path,help="Also reconstruct and exhaustively check published quasicyclic polynomials")
    cli.add_argument("--messages",type=int,default=25000000)
    cli.add_argument("--min-messages",type=int,default=0)
    cli.add_argument("--high-bank",action="store_true",help="Keep the higher-dimensional sample in a separate append-only donor list")
    args=cli.parse_args()
    q=args.q
    bankpath=HERE/("ternary_public_parents.json" if q==3 else f"public_parents_gf{q}.json")
    if args.high_bank:
        bankpath=HERE/f"public_high_gf{q}.json"
    bank=json.loads(bankpath.read_text()) if bankpath.exists() else dict(queries=[],parents=[])
    version=3 if args.qc_solver else 2
    done={tuple(query["cell"]) for query in bank["queries"] if "error" not in query and
          (query["parents"] or query.get("version",0)>=version)}
    hashes={p["sha256"] for p in bank["parents"]}
    from projective_lines import field_table
    table=field_table(q)
    if q==3:
        local,_=inputs()
    else:
        from projective_lines import bank as read_bank
        local,_=read_bank(q)
    local.extend(tuple(map(int,line.split()[1:])) for line in (ROOT/"external_floors_expanded_2026-12-06.txt").read_text().splitlines()
                 if line.startswith(f"GF{q} "))
    @cache
    def floor(n,k):
        return max(table[n,k][0],max((d-max(0,l-(j-k)-n) for l,j,d in local if j>=k),default=0))
    choices=[]
    for (n,k),(d,_) in table.items():
        if not 30<=n<=220 or k<5 or not args.min_messages<=q**k<=args.messages or (n,k) in done:
            continue
        # How many appended columns can the rounded guarantee afford?
        if args.objective=="divisibility":
            jobs=[(t-cut,3*((d-cut+2)//3)-floor(n-cut+t,k)) for cut in range(3) for t in range(1,8)
                  if 3*((d-cut+2)//3)>floor(n-cut+t,k)]
        else:
            jobs=[(d-floor(n+s,k-1)+s+1,s) for s in range(-3,5) if (n+s,k-1) in table
                  and floor(n+s,k-1)<table[n+s,k-1][1] and floor(n+s,k-1)<=d+max(s,0)]
        if jobs:
            slack=max(s for s,_ in jobs)
            tie=sha256(f"{n},{k}".encode()).hexdigest()
            choices.append((-slack,-len(jobs),tie,n,k))
    by_target=sorted(choices)
    if args.objective=="pencils":
        frequencies={}
        def diversify(row):
            kband=row[-1],row[-2]//30
            rank=frequencies.get(kband,0)
            frequencies[kband]=rank+1
            return rank,row
        by_target=[row for _,row in sorted(map(diversify,by_target))]
    by_target=by_target[:args.pages]
    for _,_,_,n,k in by_target:
        url=f"https://www.codetables.de/BKLC/BKLC.php?q={q}&n={n}&k={k}"
        record=dict(cell=[n,k],url=url,objective=args.objective,version=version)
        try:
            found=list(extract(page(url),url,q,args.qc_solver.resolve() if args.qc_solver else None,args.messages))
            record["parents"]=[p["sha256"] for p in found]
            for p in found:
                if p["sha256"] not in hashes:
                    hashes.add(p["sha256"])
                    bank["parents"].append(p)
        except (URLError,TimeoutError) as error:
            record["error"]=str(error)
        bank["queries"].append(record)
        temp=bankpath.with_suffix(".tmp")
        temp.write_text(json.dumps(bank,indent=1)+"\n")
        for attempt in range(10):
            try:
                temp.replace(bankpath)
                break
            except PermissionError:
                if attempt==9:
                    raise
                time.sleep(.15*(attempt+1))
        if "429" in record.get("error",""):
            break
        time.sleep(args.spacing)
    print(bankpath.name,len(bank["queries"]),len(bank["parents"]),flush=True)


if __name__=="__main__":
    main()
