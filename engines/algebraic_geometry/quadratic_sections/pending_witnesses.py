"""Find unbanked direct candidates above the current propagated lower bounds."""
import argparse
from datetime import datetime,timedelta
import json

from audit import HERE
from field_quotient import search_bank


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hours",type=float,default=6)
    p.add_argument("--fields",type=int,nargs="+",default=[2,3,4,5,7,8,9])
    a=p.parse_args()
    start=(datetime.now()-timedelta(hours=a.hours)).timestamp()
    prefixes=("global_checks_","fourier_checks_","rank_one_tail_","projective_lines_","projective_shorten_",
              "projective_planes_","expurgate_","field_quotient_","split_quotient_","edited_quotient_","dual_clusters_")
    grouped={}
    for path in HERE.glob("*.json"):
        if not path.name.startswith(prefixes) or path.stat().st_mtime<start:
            continue
        src=json.loads(path.read_text())
        q=src.get("field")
        if q not in a.fields:
            continue
        for c in src.get("candidates",[]):
            key=q,c["n"],c["k"]
            if key not in grouped or c["d"]>grouped[key][0]:
                grouped[key]=c["d"],path.name
    for q in a.fields:
        cells=[(n,k,d,source) for (field,n,k),(d,source) in grouped.items() if field==q]
        if not cells:
            continue
        _,bounds=search_bank(q)
        for n,k,d,source in sorted(cells):
            if d>bounds(n,k)[0]:
                print(q,n,k,d,source,flush=True)


if __name__=="__main__":
    main()
