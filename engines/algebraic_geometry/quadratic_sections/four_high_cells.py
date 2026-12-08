"""Certify short redundancy-five codes over GF(7), GF(8) and GF(9) and their shortenings."""
import argparse
from hashlib import sha256
from itertools import combinations,product
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from audit import HERE,ROOT
from compare import page
from directory_bounds import possible
from four_general import verify
from four_spectra import macwilliams
from parent_archive import preserve_certificates
from projective_lines import bank,field,matrix_product,nullspace,spectrum


def rows(a):
    return ["".join(map(str,row)) for row in a]


def certify(q,checker,ids):
    n=len(ids)
    h=verify(q,5,ids)
    g=nullspace(q,h)
    assert len(g)==n-5 and not np.any(matrix_product(q,g,h.T))
    b=spectrum(q,h)
    a=macwilliams(q,n,5,b)
    assert min(j for j in a if j)==5 and macwilliams(q,n,n-5,a)==b
    add,_,_,_=field(q)
    # Test the decoder on every weight-0, 1 and 2 error around a nonzero codeword.
    expected=rows(g[:1])[0]
    words=[expected]
    for size in (1,2):
        for positions in combinations(range(n),size):
            for magnitudes in product(range(1,q),repeat=size):
                received=list(expected)
                for i,v in zip(positions,magnitudes,strict=True):
                    received[i]=str(add[int(received[i]),v])
                words.append("".join(received))
    inp="\n".join([str(n),*rows(h),*words])+"\n"
    banner,*decoded=subprocess.check_output([checker,str(q)],input=inp,text=True).splitlines()
    assert banner==f"GF{q} length {n} syndromes {len(words)} distance 5 minimum_words {a[5]}"
    assert decoded==[expected]*len(words)
    return dict(n=n,k=n-5,d=5,A_d=a[5],rows=rows(g),check_rows=rows(h),points=ids,
                spectrum=a,dual_spectrum=b,verified_decoder_inputs=len(words),certificate=banner,
                matrix_sha256=sha256("".join(rows(g)).encode()).hexdigest())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checker",type=Path,required=True)
    p.add_argument("source",type=Path)
    args=p.parse_args()
    src=json.loads(args.source.read_text())
    q=src["field"]
    assert q in (7,8,9) and src["rank"]==5
    ids=src["points"] if "points" in src else src["trial"]["points"]
    nmax=len(ids)
    assert nmax>7
    report=HERE/f"four_high_cells_{q}.json"
    prior=json.loads(report.read_text()) if report.exists() else {}
    old={c["n"]:c for c in prior.get("cells",[])}
    local,_=bank(q,exclude_provenance=report.name)
    local+= [tuple(map(int,s.split()[1:])) for s in (ROOT/"external_floors_2026.txt").read_text().splitlines() if s.startswith(f"GF{q} ")]
    snapshot={tuple(map(int,k.split(","))):v for k,v in json.loads((ROOT/f"codetables_gf{q}.json").read_text()).items()}
    directory=json.loads((HERE/f"directory_bounds_{q}.json").read_text())
    html=page(directory["url"])
    listings=[list(map(int,x)) for x in re.findall(rf"code\s+(\d+)\s+{q}-ary\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]",html,re.I)]
    assert len(listings)==int(re.search(r"(\d+) matches",html)[1])
    groups=dict(local=local,snapshot=[(n,k,v[0]) for (n,k),v in snapshot.items()],
                chen=[x[1:] for x in listings if possible(*x[1:])])
    by_length=dict(old)
    for n in range(12,nmax+1):
        k=n-5
        floors={key:max((d-max(0,m-(j-k)-n) for m,j,d in group if j>=k),default=0)
                for key,group in groups.items()}
        if max(floors.values())>=5:
            continue
        grassl=f"https://www.codetables.de/BKLC/BKLC.php?q={q}&n={n}&k={k}"
        mint=f"http://mint.sbg.ac.at/query.php?i=c&de=1&b={q}&s={n}&n={k}"
        g=page(grassl)
        lower=int(re.search(r"lower bound:\s*(\d+)",g)[1])
        upper=int(re.search(r"upper bound:\s*(\d+)",g)[1])
        ls=re.findall(rf"Linear \[{n},\s*{k},\s*(\d+)\s*\]-\s*Code over F {q}([^\[]*?)Linear OA",page(mint))
        floors.update(grassl_live=lower,mint_live=max(int(v) for v,desc in ls if "Upper bound" not in desc))
        c=certify(q,args.checker.resolve(),ids[:n])
        floor=max(floors.values())
        c.update(bounds=floors,improvement=5-floor,grassl_upper=upper,grassl_url=grassl,mint_url=mint,
                 source=args.source.name,dropped_trailing_columns=nmax-n)
        assert upper>=5
        # Keep the first independently certified matrix at each achieved distance.
        if n not in old or old[n]["source"]==args.source.name:
            by_length[n]=c
    cells=[by_length[n] for n in sorted(by_length)]
    banked=[]
    for c in cells:
        if c["improvement"]>0:
            lower=c["bounds"]["grassl_live"]
            banked.append(dict(q=q,field=f"GF({q})",n=c["n"],k=c["k"],d=5,A_d=c["A_d"],rows=c["rows"],
                               prev_live=lower,jump=5-lower,checked_floor=5-c["improvement"],checked_imp=c["improvement"],
                               distance_exact=True,magma_verified=False,
                               cert_label="Exhaustive C syndrome decoding and Python MacWilliams spectrum",
                               provenance=f"Orbit search in PG(4,{q}). See experiments/quadratic_sections/{report.name}.",
                               **{"class":"derived" if c["dropped_trailing_columns"] else "direct"}))
    sources=list(dict.fromkeys([*prior.get("sources_checked",[]),*(c["source"] for c in cells),args.source.name]))
    output=dict(field=q,source=cells[-1]["source"] if cells else args.source.name,sources_checked=sources,
                chen_url=directory["url"],chen_listings=len(listings),cells=cells)
    dashboard=ROOT/f"records_quadratic_gf{q}_geometry.json"
    preserve_certificates(dashboard,banked)
    for path,data in ((report,output),(dashboard,banked)):
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data,indent=1)+"\n")
        tmp.replace(path)
    print([(c["n"],c["k"],c["d"],c["A_d"],c["improvement"],c["bounds"]) for c in cells],flush=True)


if __name__=="__main__":
    main()
