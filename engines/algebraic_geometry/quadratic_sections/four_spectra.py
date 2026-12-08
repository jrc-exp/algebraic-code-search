"""Recover the full primal spectrum of a high-rate code from its small parity-check code."""
import argparse
from hashlib import sha256
import json
from math import comb
from pathlib import Path

from audit import HERE
from field_quotient import search_bank
from four_general import verify
from projective_lines import archive,spectrum


def macwilliams(q,n,rank,b):
    a=[]
    for j in range(n+1):
        numerator=0
        for w,count in b.items():
            krawtchouk=sum((-1)**s*(q-1)**(j-s)*comb(w,s)*comb(n-w,j-s)
                           for s in range(max(0,j+w-n),min(w,j)+1))
            numerator+=count*krawtchouk
        value,remainder=divmod(numerator,q**rank)
        assert not remainder and value>=0
        a.append(value)
    assert a[0]==1 and sum(a)==q**(n-rank)
    return {i:v for i,v in enumerate(a) if v}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--q",required=True,type=int)
    args=p.parse_args()
    q=args.q
    # [4,3,2] even-weight code and its [4,1,4] repetition dual.
    assert macwilliams(2,4,1,{0:1,4:1})=={0:1,2:6,4:1}
    _,bounds=search_bank(q)
    seen=set()
    codes=[]
    files=sorted([*HERE.glob(f"four_general_{q}_*.json"),*HERE.glob(f"four_orbits_{q}_*.json"),
                  *HERE.glob(f"four_exchange_{q}_*.json")])
    for path in files:
        src=json.loads(path.read_text())
        rank=src["rank"]
        if src.get("full_rank") is False:
            continue
        for x in src["trials"] if "trials" in src else [src.get("trial",src)]:
            pts=x["points"]
            if not pts or len(pts)<=rank:
                continue
            key=rank,tuple(sorted(pts))
            if key in seen:
                continue
            seen.add(key)
            h=verify(q,rank,pts)
            b=spectrum(q,h)
            assert sum(b.values())==q**rank
            n=len(pts)
            a=macwilliams(q,n,rank,b)
            assert macwilliams(q,n,n-rank,a)==b
            d=min(i for i in a if i)
            dh=min(i for i in b if i)
            assert d>=5
            rows=["".join(map(str,row)) for row in h]
            codes.append(dict(source=path.name,n=n,r=rank,d=d,dual_d=dh,
                              primal_bounds=bounds(n,n-rank),dual_bounds=bounds(n,rank),
                              generator_of_dual=rows,matrix_sha256=sha256("".join(rows).encode()).hexdigest(),
                              spectrum=a,dual_spectrum=b))
    output=archive(HERE/f"four_spectra_{q}.json",dict(field=q,codes=codes))
    print(output.name,len(codes),[(c["source"],c["d"],c["dual_d"]) for c in codes
                                  if c["d"]>c["primal_bounds"][0] or c["dual_d"]>c["dual_bounds"][0]],flush=True)


if __name__=="__main__":
    main()
