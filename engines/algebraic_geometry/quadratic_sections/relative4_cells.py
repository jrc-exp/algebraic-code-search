"""Certify quaternary descendants and compare with the public and local bounds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from audit import HERE,ROOT
from compare import page
from relative4 import enumerate4,floor_table


def public(cell):
    n,k=cell["n"],cell["k"]
    grassl=f"https://www.codetables.de/BKLC/BKLC.php?q=4&n={n}&k={k}"
    mint=f"http://mint.sbg.ac.at/query.php?i=c&de=1&b=4&s={n}&n={k}"
    g=page(grassl)
    lower=int(re.search(r"lower bound:\s*(\d+)",g)[1])
    upper=int(re.search(r"upper bound:\s*(\d+)",g)[1])
    listed=re.findall(rf"Linear \[{n},\s*{k},\s*(\d+)\s*\]-\s*Code over F 4([^\[]*?)Linear OA",page(mint))
    other=max(int(v) for v,description in listed if "Upper bound" not in description)
    return dict(grassl_live=lower,mint_live=other,grassl_upper=upper,grassl_url=grassl,mint_url=mint)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checker",type=Path,required=True)
    cli.add_argument("--extend",action="store_true",help="Include sources in the existing comparison")
    cli.add_argument("sources",nargs="+")
    args=cli.parse_args()
    table,floor=floor_table()
    best={}
    out=HERE/"relative4_cells.json"
    sources=list(args.sources)
    if args.extend and out.exists():
        existing=json.loads(out.read_text())
        sources=list(dict.fromkeys([*existing.get("sources",[c["source"] for c in existing["cells"]]),*sources]))
    for name in sources:
        for i,parent in enumerate(json.loads((HERE/name).read_text())["cells"]):
            available={parent["k"]:[list(map(int,s)) for s in parent["rows"]]}
            for (n,k) in table:
                if k>parent["k"]:
                    continue
                length=parent["n"]-(parent["k"]-k)
                if parent["d"]-max(0,length-n)<=floor(n,k):
                    continue
                while min(available)>k:
                    dim=min(available)
                    old=available[dim]
                    col=next(j for j in range(len(old[0])) if any(r[j] for r in old))
                    ix=next(j for j,r in enumerate(old) if r[col])
                    pivot=old[ix]
                    mul=((0,0,0,0),(0,1,2,3),(0,2,3,1),(0,3,1,2))
                    shortened=[]
                    for j,r in enumerate(old):
                        if j==ix:
                            continue
                        scale=next(a for a in range(4) if mul[a][pivot[col]]==r[col])
                        shortened.append([v^mul[scale][w] for h,(v,w) in enumerate(zip(r,pivot)) if h!=col])
                    available[dim-1]=shortened
                rows=[r[:n]+[r[0]]*max(0,n-len(r)) for r in available[k]]
                cert=enumerate4(rows)
                key=n,k
                if key not in best or cert["d"]>best[key]["d"]:
                    best[key]=dict(**cert,source=name,index=i,shortened=parent["k"]-k,removed=max(0,length-n),
                                   repeated=max(0,n-length))
    cells=[best[key] for key in sorted(best)]
    with TemporaryDirectory() as tmp:
        src=Path(tmp)/"matrices.txt"
        lines=[]
        for c in cells:
            lines.extend([f"{c['n']} {c['k']} {c['d']} {c['A_d']}",*c["rows"]])
        src.write_text("\n".join(lines)+"\n",encoding="ascii")
        log=subprocess.check_output([args.checker.resolve(),src],text=True)
    assert f"ALL {len(cells)} GF(4) CODES INDEPENDENTLY VERIFIED" in log
    url="http://databases.cs.hkr.se/qtcodes/searchqc2.php?q=4&n=&k=&p=&m=&author="
    directory=page(url)
    chen=[tuple(map(int,v)) for v in re.findall(r"code\s+\d+\s+4-ary\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]",directory,re.I)]
    assert len(chen)==int(re.search(r"(\d+) matches",directory)[1])
    def derived(records,n,k):
        return max((d-max(0,nn-(kk-k)-n) for nn,kk,d in records if kk>=k),default=0)
    snapshot=[(n,k,v[0]) for (n,k),v in table.items()]
    with ThreadPoolExecutor(2) as pool:
        for c,item in zip(cells,pool.map(public,cells),strict=True):
            n,k=c["n"],c["k"]
            c["comparison"]=dict(**item,chen_with_derivations=derived(chen,n,k),local_and_external=floor(n,k),
                                 grassl_snapshot_with_derivations=derived(snapshot,n,k))
            c["improvement"]=c["d"]-max(c["comparison"][key] for key in (
                "grassl_live","mint_live","chen_with_derivations","local_and_external","grassl_snapshot_with_derivations"))
    out.write_text(json.dumps(dict(sources=sources,chen_url=url,chen_listings=len(chen),
        verification=log.splitlines(),cells=cells),indent=1)+"\n")
    catalog=[]
    for c in cells:
        if c["improvement"]<=0:
            continue
        parent=json.loads((HERE/c["source"]).read_text())["cells"][c["index"]]
        catalog.append(dict(field="GF(4)",q=4,n=c["n"],k=c["k"],d=c["d"],A_d=c["A_d"],rows=c["rows"],
                prev_live=c["comparison"]["grassl_live"],jump=c["d"]-c["comparison"]["grassl_live"],
                checked_floor=c["d"]-c["improvement"],checked_imp=c["improvement"],distance_exact=True,
                magma_verified=False,cert_label="Python and independent C exhaustive enumeration",
                provenance=f"Relative trace from GF(256) with circle signs; {c['shortened']} coordinates shortened, {c['removed']} final coordinates punctured "
                           f"and {c['repeated']} repeated. See experiments/quadratic_sections/relative4_cells.json.",
                parent=f"[{parent['n']},{parent['k']},{parent['d']}] over GF(4)",
                **{"class":"derived" if c["shortened"] or c["removed"] or c["repeated"] else "independent"}))
    (ROOT/"records_quadratic_gf4_relative_trace.json").write_text(json.dumps(catalog,indent=2)+"\n")
    print([(c["n"],c["k"],c["d"],c["A_d"],c["improvement"]) for c in cells],flush=True)


if __name__=="__main__":
    main()
