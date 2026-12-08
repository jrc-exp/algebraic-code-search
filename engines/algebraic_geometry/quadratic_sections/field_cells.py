"""Replay projective edits, verify their descendants and compare with field-specific tables."""
import argparse
from functools import cache
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from audit import HERE,ROOT
from compare import page
from projective_lines import bank,matrix_product,nullspace,reconstruct,spectrum
from parent_archive import ParentArchive,preserve_certificates
from directory_bounds import possible


def serialized(g):
    return ["".join(map(str,row)) for row in g]


def replay(q,source,c,parents):
    rec=c["recipe"]
    parent=parents.resolve(c["file"],c["index"],rec.get("parent_sha256"))
    g=np.array([list(map(int,s)) for s in parent.get("rows",parent.get("rows_hex",[]))],dtype=np.uint8)
    if source.startswith(("glue_search_","glue_descent_")):
        from glue_search import join
        right=parents.resolve(rec["right_file"],rec["right_index"],rec["right_sha256"])
        b=np.array([list(map(int,s)) for s in right["rows"]],dtype=np.uint8)
        g=join(q,g,b,rec["left_kernel"],rec["right_kernel"],np.array(rec["transform"],dtype=np.uint8))
    elif source.startswith(("global_checks_","fourier_checks_","rank_one_tail_")):
        g=np.column_stack((np.delete(g,rec["drop"],axis=1),np.array(rec["columns"],dtype=np.uint8).T))
    elif source.startswith(("field_quotient_","dual_clusters_","edited_quotient_","split_quotient_","expurgate_")):
        tr=np.array(rec["transform"],dtype=np.uint8)
        added=np.array(rec["columns"],dtype=np.uint8).reshape(-1,len(tr)).T
        g=np.column_stack((matrix_product(q,tr,g[:,rec["keep"]]),added))
    elif source.startswith(("projective_lines_","projective_shorten_")):
        if "mode" in rec:
            if rec["mode"]=="shorten":
                g=matrix_product(q,nullspace(q,g[:,[rec["position"]]].T),g)
            g=np.delete(g,rec["removed_parent_columns"],axis=1)
        g,removed=reconstruct(q,g,rec["native"]) if rec["native"] is not None else (g,[])
        assert removed==rec.get("removed_child_columns",rec.get("removed",[]))
    elif source.startswith("projective_planes_"):
        from projective_planes import geometry
        matrix=matrix_product(q,g[:,rec["basis"]],geometry(q)[0].T)
        g=np.column_stack((np.delete(g,rec["removed"],axis=1),np.repeat(matrix,rec["counts"],axis=1)))
        if rec["constraint"]>=0:
            g=matrix_product(q,nullspace(q,matrix[:,[rec["constraint"]]].T),g)
    else:
        raise ValueError(source)
    assert serialized(g)==c["rows"]
    return g,parent


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--q",type=int,required=True)
    cli.add_argument("--checker",type=Path,required=True)
    cli.add_argument("--extend",action="store_true")
    cli.add_argument("sources",nargs="+")
    args=cli.parse_args()
    q=args.q
    parents=ParentArchive(q)
    out=HERE/f"field_cells_{q}.json"
    sources=args.sources
    if args.extend and out.exists():
        sources=list(dict.fromkeys([*json.loads(out.read_text())["sources"],*sources]))
    table={tuple(map(int,key.split(","))):v for key,v in json.loads((ROOT/f"codetables_gf{q}.json").read_text()).items()}
    local,_=bank(q,exclude_provenance=out.name)
    local.extend(tuple(map(int,s.split()[1:])) for s in (ROOT/"external_floors_2026.txt").read_text().splitlines() if s.startswith(f"GF{q} "))
    snapshot=[(n,k,v[0]) for (n,k),v in table.items()]
    url=f"http://databases.cs.hkr.se/qtcodes/searchqc2.php?q={q}&n=&k=&p=&m=&author="
    text=page(url)
    word="binary" if q==2 else f"{q}-ary"
    chen=[tuple(map(int,v)) for v in re.findall(rf"code\s+\d+\s+{word}\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]",text,re.I)]
    assert len(chen)==int(re.search(r"(\d+) matches",text)[1])
    groups=dict(local=local,snapshot=snapshot,chen=[v for v in chen if possible(*v)])
    if q==2:
        for records in groups.values():
            records.extend([(l+1,j,d+1) for l,j,d in records if d%2])
    @cache
    def bounds(n,k):
        return {key:max((d-max(0,l-(j-k)-n) for l,j,d in records if j>=k),default=0) for key,records in groups.items()}
    best={}
    screened=[]
    for source in sources:
        for i,c in enumerate(json.loads((HERE/source).read_text())["candidates"]):
            base,parent=replay(q,source,c,parents)
            exact=spectrum(q,base)
            assert exact=={int(w):v for w,v in c["spectrum"].items()} and min(w for w in exact if w)==c["d"]
            screened.append(dict(source=source,index=i,n=c["n"],k=c["k"],d=c["d"],bounds=bounds(c["n"],c["k"])))
            for parity in range(1+int(q==2 and c["d"]%2)):
                head=np.column_stack((base,base.sum(axis=1)%2)).astype(np.uint8) if parity else base
                mats={len(head):head}
                for (n,k) in table:
                    if k>len(head):
                        continue
                    length=head.shape[1]-(len(head)-k)
                    guaranteed=c["d"]+parity-max(0,length-n)
                    if guaranteed<=max([table[n,k][0],*bounds(n,k).values(),best.get((n,k),{}).get("d",0)]):
                        continue
                    while min(mats)>k:
                        j=min(mats)
                        g=mats[j]
                        col=int(np.flatnonzero(g.any(axis=0))[0])
                        rows=nullspace(q,g[:,[col]].T)
                        mats[j-1]=matrix_product(q,rows,np.delete(g,col,axis=1))
                    final=mats[k][:,:n]
                    if n>length:
                        final=np.column_stack((final,np.repeat(final[:,:1],n-length,axis=1)))
                    hist=spectrum(q,final)
                    d=min(w for w in hist if w)
                    assert d>=guaranteed
                    best[n,k]=dict(n=n,k=k,d=d,A_d=hist[d],rows=serialized(final),spectrum=hist,
                        source=source,index=i,donor=c["file"],donor_index=c["index"],
                        donor_nkd=[parent[v] for v in ("n","k","d")],
                        credit=parent.get("credit",parent.get("provenance")),donor_url=parent.get("url"),
                        parity=parity,shortened=len(head)-k,punctured=max(0,length-n),repeated=max(0,n-length))
    cells=[best[key] for key in sorted(best)]
    with TemporaryDirectory() as tmp:
        f=Path(tmp)/"verify.txt"
        lines=[]
        for c in cells:
            if q==5 and (c["n"]>136 or c["k"]>16):
                raise ValueError("GF(5) witness exceeds the independent C verifier's matrix capacity")
            lines.extend([f"{c['n']} {c['k']} {c['d']} {c['A_d']}",*c["rows"]])
        f.write_text("\n".join(lines)+"\n",encoding="ascii")
        command=[args.checker.resolve(),*([str(q)] if q in (7,8,9) else []),f]
        log=subprocess.check_output(command,text=True).replace(str(f),"witness.txt")
    if q==5:
        assert f"{len(cells)} codes checked, 0 MISMATCHES." in log and log.count("VERIFIED GF(5)")==len(cells)
    else:
        assert f"ALL {len(cells)} " in log and "VERIFIED" in log
    dashboard=[]
    for c in cells:
        n,k,d=c["n"],c["k"],c["d"]
        grassl=f"https://www.codetables.de/BKLC/BKLC.php?q={q}&n={n}&k={k}"
        mint=f"http://mint.sbg.ac.at/query.php?i=c&de=1&b={q}&s={n}&n={k}"
        g=page(grassl)
        lower=int(re.search(r"lower bound:\s*(\d+)",g)[1])
        upper=int(re.search(r"upper bound:\s*(\d+)",g)[1])
        listings=re.findall(rf"Linear \[{n},\s*{k},\s*(\d+)\s*\]-\s*Code over F {q}([^\[]*?)Linear OA",page(mint))
        mint_lower=max(int(v) for v,desc in listings if "Upper bound" not in desc)
        checks=dict(**bounds(n,k),grassl_live=lower,mint_live=mint_lower)
        floor=max(checks.values())
        c.update(bounds=checks,improvement=d-floor,grassl_upper=upper,grassl_url=grassl,mint_url=mint)
        if d>floor:
            dashboard.append(dict(q=q,field=f"GF({q})",n=n,k=k,d=d,A_d=c["A_d"],rows=c["rows"],
                prev_live=lower,jump=d-lower,checked_floor=floor,checked_imp=d-floor,distance_exact=True,
                magma_verified=False,cert_label="Python and independent C exhaustive enumeration",
                provenance=f"Projective edit from {c['donor']} entry {c['donor_index']}. See experiments/quadratic_sections/{out.name}.",
                **{"class":"derived"}))
    parents.save()
    for path,data in [(out,dict(sources=sources,chen_url=url,chen_listings=len(chen),verification=log.splitlines(),cells=cells,screened=screened)),
                      (ROOT/f"records_quadratic_gf{q}_projective.json",dashboard)]:
        if data is dashboard:
            preserve_certificates(path,dashboard)
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data,indent=1)+"\n")
        tmp.replace(path)
    print([(c["n"],c["k"],c["d"],c["A_d"],c["improvement"]) for c in cells],flush=True)


if __name__=="__main__":
    main()
