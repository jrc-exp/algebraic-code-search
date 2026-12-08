"""Distinguish distance-optimal matrices by spectrum and count three-error miscorrections."""
import argparse
import json
from math import comb
from pathlib import Path

from audit import HERE
from four_general import verify
from four_high_cells import certify
from projective_lines import archive,spectrum


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--q",required=True,type=int,choices=(7,8,9))
    p.add_argument("--length",required=True,type=int)
    p.add_argument("--checker",required=True,type=Path)
    a=p.parse_args()
    q,n=a.q,a.length
    seen=set()
    groups={}
    for prefix in ("four_general","four_orbits","four_exchange","orbit_packing","four_repair","four_fix_masks","four_graphs"):
        for path in sorted(HERE.glob(f"{prefix}_{q}_*.json")):
            data=json.loads(path.read_text())
            if data["rank"]!=5 or data.get("full_rank") is False:
                continue
            cases=[data.get("trial",data),*data.get("trials",[])]
            for trial in cases:
                pts=trial.get("points",[])
                key=tuple(sorted(pts))
                if len(pts)!=n or key in seen or trial.get("loss",0):
                    continue
                h=verify(q,5,pts)
                seen.add(key)
                signature=tuple(spectrum(q,h).items())
                if signature not in groups:
                    c=certify(q,a.checker.resolve(),pts)
                    # Each miscorrected triple lies at distance two from one weight-five
                    # codeword. The two supports must be disjoint to attain weight five.
                    c.update(miscorrected_weight_three=10*c["A_d"],source=path.name)
                    groups[signature]=c
    codes=sorted(groups.values(),key=lambda c:(c["A_d"],c["matrix_sha256"]))
    total=comb(n,3)*(q-1)**3
    assert all(c["miscorrected_weight_three"]<=total for c in codes)
    out=archive(HERE/f"four_classes_{q}_{n}.json",dict(field=q,n=n,k=n-5,distinct_point_sets=len(seen),
              distinct_spectra=len(codes),weight_three_errors=total,representatives=codes))
    print(out.name,len(seen),len(codes),[c["A_d"] for c in codes],total,flush=True)


if __name__=="__main__":
    main()
