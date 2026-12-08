"""Reconstruct and verify one-generator QC/QT parents from Chen's finite-field listings."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from audit import HERE
from compare import page
from field_quotient import echelon,native_profile
from projective_lines import field


def symbols(q):
    _,mul,_,_=field(q)
    alphabet={str(i):i for i in range(q if q in (2,3,5,7) else 3 if q==9 else 2)}
    if q in (4,8,9):
        a=3 if q==9 else 2
        x=1
        for j in range(q-1):
            for letter in ("a","w","f.1"):
                alphabet[f"{letter}^{j}"]=int(x)
                if j==1:
                    alphabet[letter]=int(x)
            x=mul[x,a]
        assert len({alphabet[f"a^{i}"] for i in range(q-1)})==q-1
    return alphabet


def parse_poly(s,m,q,alphabet):
    s=s.replace(" ","").lower()
    if re.fullmatch(rf"[0-{q-1}]{{{m}}}",s):
        return list(map(int,s))
    v=[0]*m
    for term in s.split("+"):
        part=re.fullmatch(r"(?:(.*?)\*)?x(?:\^(\d+))?",term)
        j=int(part[2] or 1) if part else 0
        c=(part[1] or "1") if part else term
        if c not in alphabet or j>=m or v[j]:
            return None
        v[j]=alphabet[c]
    return v


def extract(raw,p,m,q):
    raw=raw.lower()
    abc=symbols(q)
    a=re.search(r"\ba\s*=\s*([a-z.\d]+(?:\^\d+)?)\b",raw)
    twist=abc.get(a[1]) if a else None
    if raw.startswith("qc code"):
        twist=1
    patterns=(r"defining polynomials?\s*\[([^\]]+)\]",r"\[p\s*\|([^\]]+)\]",rf"q\s*=\s*{q}\s*,\s*a\s*=\s*[^&]+&\s*(.+)")
    pieces=next((a[1] for pat in patterns if (a:=re.search(pat,raw))),raw)
    parts=[s.strip() for s in re.split(r"\s*[,;&]\s*",pieces) if s.strip()]
    if len(parts)!=p:
        return None,twist
    polys=[parse_poly(s,m,q,abc) for s in parts]
    return (polys if all(v is not None for v in polys) else None),twist


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--q",type=int,required=True,choices=(2,4,5,7,8,9))
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--messages",type=int,default=20000000)
    args=cli.parse_args()
    q,exe=args.q,args.solver.resolve()
    _,mul,_,_=field(q)
    url=f"http://databases.cs.hkr.se/qtcodes/searchqc2.php?q={q}&n=&k=&p=&m=&author="
    directory=page(url)
    word="binary" if q==2 else f"{q}-ary"
    entries=re.split(rf"(?=code\s+\d+\s+{word}\s*\[)",directory,flags=re.I)[1:]
    assert len(entries)==int(re.search(r"(\d+) matches",directory)[1])
    parents,logs=[],[]
    seen=set()
    for entry in entries:
        a=re.search(rf"code\s+(\d+)\s+{word}\s*\[\s*(\d+),\s*(\d+),\s*(\d+)\s*\].*?p\s*=\s*(\d+)\s+and\s+m\s*=\s*(\d+)",entry,re.I)
        if not a:
            continue
        listing,n,k,d,p,m=map(int,a.groups())
        if n!=p*m or n>256 or k<3 or q**k>args.messages:
            continue
        rec=dict(listing=listing,n=n,k=k,d=d)
        logs.append(rec)
        raw=re.search(r"Code construction info\s*:\s*(.*?)\s*Weight distribution\s*:",entry,re.I)
        if not raw:
            continue
        polys,twist=extract(raw[1],p,m,q)
        if polys is None:
            continue
        rec["trials"]=[]
        for shift in ([twist] if twist else range(1,q)):
            block=np.array(polys,dtype=np.uint8)
            rows=[]
            for _ in range(m):
                rows.append(block.reshape(-1))
                block=np.roll(block,1,axis=1)
                block[:,0]=mul[shift,block[:,0]]
            g=echelon(q,np.array(rows))[0]
            trial=dict(shift=shift,rank=len(g))
            rec["trials"].append(trial)
            if len(g)!=k:
                continue
            actual=int(native_profile(exe,q,g,1).min())
            trial["d"]=actual
            if actual!=d:
                continue
            strings=["".join(map(str,v)) for v in g]
            sha=sha256("".join(strings).encode()).hexdigest()
            if sha in seen:
                continue
            seen.add(sha)
            ref=re.search(r"Reference\s*:\s*(.*)",entry,re.I)
            credit=ref[1].split("Submit")[0][:200].strip() if ref else "Chen QC/QT database"
            parents.append(dict(n=n,k=k,d=d,url=url,listing=listing,credit=credit,blocks=polys,shift=shift,
                                shift_given=twist is not None,construction_text=raw[1],sha256=sha,rows=strings))
    dest=HERE/f"chen_parents_gf{q}.json"
    # Preserve the order of any previously archived donors and their indices.
    if dest.exists():
        previous=json.loads(dest.read_text())["parents"]
        known={v["sha256"] for v in previous}
        parents=previous+[v for v in parents if v["sha256"] not in known]
    tmp=dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(url=url,listings=len(entries),trials=logs,parents=parents),indent=1)+"\n")
    tmp.replace(dest)
    print(dest.name,len(entries),len(logs),len(parents),flush=True)


if __name__=="__main__":
    main()
