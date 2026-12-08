"""Enumerate and compare ternary Gram completions and their elementary descendants."""
import argparse
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from audit import HERE,ROOT
from compare import page
from ternary_completion import inputs
from parent_archive import ParentArchive,preserve_certificates
from directory_bounds import possible


def certificate(g):
    def span(rows):
        a=np.zeros((1,g.shape[1]),dtype=np.int8)
        for row in rows:
            a=np.concatenate((a,(a+row)%3,(a+2*row)%3))
        return a
    k,n=g.shape
    part=min(k,8)
    a=span(g[:part])
    hist=np.zeros(n+1,dtype=np.int64)
    for b in span(g[part:]):
        # For addition in GF(3), a+b vanishes precisely when a=-b.
        hist+=np.bincount(np.count_nonzero(a!=(-b)%3,axis=1),minlength=n+1)
    assert hist[0]==1 and hist.sum()==3**k
    d=int(np.flatnonzero(hist[1:])[0])+1
    return dict(n=n,k=k,d=d,A_d=int(hist[d]),rows=["".join(map(str,r)) for r in g],
                spectrum={i:int(h) for i,h in enumerate(hist) if h})


def replay(source,c,parents):
    """Rebuild supported ternary edits from the original parent matrix."""
    file=Path(c["file"])
    path=ROOT/file if (ROOT/file).exists() else HERE/file
    expected=c.get("recipe",{}).get("parent_sha256")
    if (not path.exists() and expected not in parents.rows) or source.startswith(("ternary_twist_","ternary_residual_","ternary_coset_",
                                               "ternary_blocking_","ternary_plane_","ternary_flats_")):
        return None
    from hashlib import sha256
    donor=parents.resolve(file,c["index"],expected)
    g=np.array([list(map(int,r)) for r in donor["rows"]],dtype=np.int8)
    if source.startswith(("projective_lines_","projective_shorten_")):
        from projective_lines import matrix_product,nullspace,reconstruct
        rec=c["recipe"]
        u=g.astype(np.uint8)
        if source.startswith("projective_shorten_"):
            j=rec["position"]
            if rec["mode"]=="shorten":
                u=matrix_product(3,nullspace(3,u[:,[j]].T),u)
            u=np.delete(u,rec["removed_parent_columns"],axis=1)
        final,removed=reconstruct(3,u,rec["native"]) if rec["native"] is not None else (u,[])
        assert removed==rec.get("removed_child_columns",rec.get("removed",[]))
        recipe=dict(operation=source.split("_3_")[0],edit=rec)
    elif source.startswith(("glue_search_","glue_descent_")):
        from glue_search import join
        rec=c["recipe"]
        right=parents.resolve(rec["right_file"],rec["right_index"],rec["right_sha256"])
        b=np.array([list(map(int,s)) for s in right["rows"]],dtype=np.uint8)
        final=join(3,g.astype(np.uint8),b,rec["left_kernel"],rec["right_kernel"],np.array(rec["transform"],dtype=np.uint8))
        recipe=dict(operation="glued message quotients",edit=rec)
    elif source.startswith(("global_checks_","fourier_checks_","rank_one_tail_")):
        rec=c["recipe"]
        final=np.column_stack((np.delete(g,rec["drop"],axis=1),np.array(rec["columns"],dtype=np.int8).T))
        recipe=dict(operation="unrestricted linear checks after puncturing",edit=rec)
    elif source.startswith(("ternary_quotient_","dual_clusters_","field_quotient_","edited_quotient_","split_quotient_","expurgate_")):
        rec=c["recipe"]
        mat=np.array(rec["transform"],dtype=np.int32)
        add=np.array(rec["columns"],dtype=np.int32).reshape(-1,len(mat)).T
        final=np.column_stack((mat@g[:,rec["keep"]]%3,add))
        recipe=dict(operation="quotient subspace and tail redesign",edit=rec)
    elif source.startswith(("ternary_suffix_","ternary_neighbors_")):
        rec=c["recipe"]
        drop=rec["drop"]
        final=np.column_stack((g[:,:g.shape[1]-drop],np.array(rec["columns"],dtype=np.int8).reshape(-1,len(g)).T))
        recipe=dict(drop_final=drop,added=rec["columns"],projection=rec["projection"])
    elif source.startswith("ternary_completion_"):
        cut=c["cut"]
        drop=[] if cut==-1 else [cut] if isinstance(cut,int) else cut
        final=np.column_stack((np.delete(g,drop,axis=1),np.array(c["added"],dtype=np.int8).reshape(-1,len(g)).T))
        recipe=dict(drop=drop,added=c["added"],residual_square=c.get("residual_square"))
    else:
        return None
    assert ["".join(map(str,r)) for r in final]==c["rows"]
    return dict(parent_n=donor["n"],parent_k=donor["k"],parent_d=donor["d"],
                parent_sha256=sha256("".join(donor["rows"]).encode()).hexdigest(),**recipe)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checker",required=True,type=Path)
    cli.add_argument("--extend",action="store_true")
    cli.add_argument("sources",nargs="+")
    args=cli.parse_args()
    parents=ParentArchive(3)
    table={tuple(map(int,key.split(","))):v for key,v in json.loads((ROOT/"codetables_gf3.json").read_text()).items()}
    local,_=inputs(public=True)
    local.extend(tuple(map(int,line.split()[1:])) for line in (ROOT/"external_floors_expanded_2026-12-06.txt").read_text().splitlines()
                 if line.startswith("GF3 "))
    snapshot=[(n,k,v[0]) for (n,k),v in table.items()]
    url="http://databases.cs.hkr.se/qtcodes/searchqc2.php?q=3&n=&k=&p=&m=&author="
    chen_text=page(url)
    chen=[tuple(map(int,m)) for m in re.findall(r"code\s+\d+\s+3-ary\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]",chen_text,re.I)]
    assert len(chen)==int(re.search(r"(\d+) matches",chen_text)[1])
    chen_count=len(chen)
    chen=[row for row in chen if possible(*row)]
    def bound(bank,n,k):
        return max((d-max(0,l-(j-k)-n) for l,j,d in bank if j>=k),default=0)
    best={}
    out=HERE/"ternary_completion_cells.json"
    sources=list(args.sources)
    if args.extend and out.exists():
        sources=list(dict.fromkeys([*json.loads(out.read_text())["sources"],*sources]))
    for source in sources:
        for ix,parent in enumerate(json.loads((HERE/source).read_text())["candidates"]):
            replayed=replay(source,parent,parents)
            g=np.array([list(map(int,s)) for s in parent["rows"]],dtype=np.int8)
            exact=certificate(g)
            assert exact["d"]>=parent["guaranteed"]
            mats={len(g):g}
            for (n,k) in table:
                if k>len(g):
                    continue
                length=g.shape[1]-(len(g)-k)
                d=exact["d"]-max(0,length-n)
                if d<=table[n,k][0] or d<=max(bound(local,n,k),bound(chen,n,k),bound(snapshot,n,k)):
                    continue
                while min(mats)>k:
                    dim=min(mats)
                    prev=mats[dim]
                    i,j=np.argwhere(prev!=0)[0]
                    new=(prev-(prev[:,j]*prev[i,j])[:,None]*prev[i])%3
                    mats[dim-1]=np.delete(np.delete(new,i,axis=0),j,axis=1)
                block=mats[k][:,:n]
                if n>length:
                    block=np.column_stack((block,np.repeat(block[:,:1],n-length,axis=1)))
                c=exact if k==len(g) and n==g.shape[1] else certificate(block)
                if (n,k) not in best or c["d"]>best[n,k]["d"]:
                    best[n,k]=dict(**c,source=source,index=ix,parent_file=parent["file"],parent_index=parent["index"],
                      shortened=len(g)-k,punctured=max(0,length-n),repeated=max(0,n-length),replay=replayed)
    cells=[best[key] for key in sorted(best)]
    with TemporaryDirectory() as tmp:
        file=Path(tmp)/"ternary.txt"
        lines=[]
        for c in cells:
            lines.extend([f"{c['n']} {c['k']} {c['d']} {c['A_d']}",*c["rows"]])
        file.write_text("\n".join(lines)+"\n",encoding="ascii")
        log=subprocess.check_output([args.checker.resolve(),file],text=True)
    assert f"ALL {len(cells)} GF(3) CODES INDEPENDENTLY VERIFIED" in log
    dashboard=[]
    for c in cells:
        n,k,d=c["n"],c["k"],c["d"]
        grassl=f"https://www.codetables.de/BKLC/BKLC.php?q=3&n={n}&k={k}"
        mint=f"http://mint.sbg.ac.at/query.php?i=c&de=1&b=3&s={n}&n={k}"
        body=page(grassl)
        lower=int(re.search(r"lower bound:\s*(\d+)",body)[1])
        upper=int(re.search(r"upper bound:\s*(\d+)",body)[1])
        listings=re.findall(rf"Linear \[{n},\s*{k},\s*(\d+)\s*\]-\s*Code over F 3([^\[]*?)Linear OA",page(mint))
        ml=max(int(v) for v,desc in listings if "Upper bound" not in desc)
        bounds=dict(grassl_live=lower,mint_live=ml,chen_with_derivations=bound(chen,n,k),
                    local_with_derivations=bound(local,n,k),grassl_snapshot_with_derivations=bound(snapshot,n,k))
        c.update(bounds=bounds,improvement=d-max(bounds.values()),grassl_upper=upper,grassl_url=grassl,mint_url=mint)
        if c["improvement"]>0:
            methods={"ternary_suffix_":"projective quotient suffix","ternary_coset_":"constituent coset extension",
                     "ternary_blocking_":"hyperplane or repeated-check extension","ternary_residual_":"residual code",
                     "ternary_twist_":"three-circle trace construction","ternary_flats_":"shortening and Gram completion",
                     "ternary_plane_":"projective plane replacement","projective_lines_":"projective line replacement",
                     "projective_shorten_":"coordinate restriction followed by projective line replacement",
                     "projective_planes_":"projective plane replacement",
                     "ternary_neighbors_":"replacement using an adjacent projective plane",
                     "ternary_quotient_":"quotient subspace restriction and replacement",
                     "field_quotient_":"quotient subspace restriction and replacement",
                     "edited_quotient_":"coordinate edit followed by quotient replacement",
                     "split_quotient_":"joint replacement in two disjoint coordinate spaces",
                     "expurgate_":"short-message removal from an edited parent",
                     "dual_clusters_":"quotient replacement on sparse dual-check supports",
                     "global_checks_":"unrestricted linear checks after puncturing",
                     "rank_one_tail_":"rank-one update of multiple check columns",
                     "fourier_checks_":"Fourier optimization of appended linear checks",
                     "glue_search_":"glued message quotients","glue_descent_":"glued message quotients"}
            method=next((v for prefix,v in methods.items() if c["source"].startswith(prefix)),"ternary Gram completion")
            evidence=""
            if c["parent_file"].endswith(("ternary_chen_parents.json","ternary_public_parents.json","public_high_gf3.json")):
                record=json.loads((ROOT/c["parent_file"]).read_text())["parents"][c["parent_index"]]
                c["parent_credit"]=record["credit"]
                c["parent_url"]=record["url"]
                evidence=f" {record['credit']}. {record['url']}."
            dashboard.append(dict(q=3,field="GF(3)",n=n,k=k,d=d,A_d=c["A_d"],rows=c["rows"],
                 prev_live=lower,jump=d-lower,checked_floor=max(bounds.values()),checked_imp=c["improvement"],
                 distance_exact=True,magma_verified=False,cert_label="Python and independent C exhaustive enumeration",
                 provenance=f"{method.capitalize()} from {c['parent_file']} entry {c['parent_index']}.{evidence} See experiments/quadratic_sections/ternary_completion_cells.json.",
                 **{"class":"derived"}))
    parents.save()
    for path,data,indent in ((out,dict(sources=sources,chen_url=url,chen_listings=chen_count,
                                      verification=log.splitlines(),cells=cells),1),
                             (ROOT/"records_quadratic_gf3_completion.json",dashboard,2)):
        if data is dashboard:
            preserve_certificates(path,dashboard)
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data,indent=indent)+"\n")
        tmp.replace(path)
    print([(c["n"],c["k"],c["d"],c["A_d"],c["improvement"]) for c in cells],flush=True)


if __name__=="__main__":
    main()
