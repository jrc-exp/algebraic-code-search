"""Reconstruct low-dimensional ternary QC/QT generators from Chen's public polynomial listings."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from audit import HERE
from compare import page
from ternary_coset import rref
from ternary_suffix import profile


def polynomial(s,m):
    s=s.strip().replace(" ","").lower()
    if re.fullmatch("[012]{"+str(m)+"}",s):
        return [int(v) for v in s]
    out=[0]*m
    for term in s.split("+"):
        part=re.fullmatch(r"(?:([12])\*)?x(?:\^(\d+))?|([012])",term)
        if not part:
            return None
        coef,power,const=part.groups()
        j=int(power or 1) if const is None else 0
        if j>=m:
            return None
        out[j]=(out[j]+int(const if const is not None else coef or 1))%3
    return out


def extract(raw,p,m):
    a=re.search(r"\ba\s*=\s*([12])\b",raw,re.I)
    twist=int(a[1]) if a else None
    if raw.upper().startswith("QC CODE"):
        twist=1
    patterns=(r"defining polynomials?\s*\[([^\]]+)\]",r"\[P\s*\|([^\]]+)\]",r"q\s*=\s*3\s*,\s*a\s*=\s*[12]\s*&\s*(.+)")
    pieces=next((a[1] for pat in patterns if (a:=re.search(pat,raw,re.I))),raw)
    parts=[s.strip() for s in re.split(r"\s*[,;&]\s*",pieces) if s.strip()]
    if len(parts)!=p:
        return None,twist
    polys=[polynomial(s,m) for s in parts]
    return (polys if all(v is not None for v in polys) else None),twist


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    args=cli.parse_args()
    exe=args.solver.resolve()
    url="http://databases.cs.hkr.se/qtcodes/searchqc2.php?q=3&n=&k=&p=&m=&author="
    directory=page(url)
    sections=re.split(r"(?=code\s+\d+\s+3-ary\s*\[)",directory,flags=re.I)[1:]
    assert len(sections)==int(re.search(r"(\d+) matches",directory)[1])
    parents,logs=[],[]
    seen=set()
    for entry in sections:
        a=re.search(r"code\s+(\d+)\s+3-ary\s*\[\s*(\d+),\s*(\d+),\s*(\d+)\s*\].*?p\s*=\s*(\d+)\s+and\s+m\s*=\s*(\d+)",entry,re.I)
        if not a:
            continue
        listing,n,k,d,p,m=map(int,a.groups())
        if not 2<=k<=15 or n>256 or n!=p*m:
            continue
        rec=dict(listing=listing,n=n,k=k,d=d)
        logs.append(rec)
        raw=re.search(r"Code construction info\s*:\s*(.*?)\s*Weight distribution\s*:",entry,re.I)
        if not raw:
            continue
        poly,twist=extract(raw[1],p,m)
        if poly is None:
            continue
        rec["trials"]=[]
        for shift in ([twist] if twist is not None else [1,2]):
            v=np.array(poly,dtype=np.int32)
            rows=[]
            for _ in range(m):
                rows.append(v.reshape(-1))
                v=np.roll(v,1,axis=1)
                v[:,0]=shift*v[:,0]%3
            g=rref(rows)[0]
            trial=dict(shift=shift,rank=len(g))
            rec["trials"].append(trial)
            if len(g)!=k:
                continue
            q=np.eye(k,dtype=np.int32)[:,:1]
            core,cost=profile(exe,g,q)
            actual=min(core,int(cost.min()))
            trial["distance"]=actual
            if actual!=d:
                continue
            strings=["".join(map(str,r)) for r in g]
            digest=sha256("".join(strings).encode()).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            ref=re.search(r"Reference\s*:\s*(.*)",entry,re.I)
            credit=(ref[1].split('"')[0].strip(' ,') if ref else "")
            parents.append(dict(n=n,k=k,d=d,url=url,listing=listing,credit=credit,p=p,m=m,shift=shift,
                         shift_given=twist is not None,blocks=["".join(map(str,v)) for v in poly],sha256=digest,rows=strings))
    path=HERE/"ternary_chen_parents.json"
    path.write_text(json.dumps(dict(url=url,listings=len(sections),trials=logs,parents=parents),indent=1)+"\n")
    print(path.name,len(logs),len(parents),flush=True)


if __name__=="__main__":
    main()
