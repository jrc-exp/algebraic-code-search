"""Index each improved parameter cell once, using the certificates stored in Git."""
from collections import Counter
from hashlib import sha256
import json

from audit import HERE,ROOT


def main():
    best={}
    def record(q,path,i,c,d,ad,floor,comparison):
        if d<=floor:
            return
        key=q,c["n"],c["k"]
        rows=c["rows"]
        assert len(rows)==key[2] and all(len(row)==key[1] for row in rows)
        if key in best and best[key]["d"]>=d:
            return
        best[key]=dict(q=q,n=key[1],k=key[2],d=d,A_d=ad,checked_floor=floor,
                       matrix_sha256=sha256("".join(rows).encode()).hexdigest(),
                       witness=path.relative_to(ROOT).as_posix(),entry=i,
                       comparison=comparison.relative_to(ROOT).as_posix())
    pairs=[("comparison","matrices"),("extension_comparison","extensions"),
           *((f"{name}_comparison",f"{name}_cells") for name in ("inversion","partial","neighborhood","domains"))]
    for cmp,mat in pairs:
        path=HERE/f"{mat}.json"
        comparison=HERE/f"{cmp}.json"
        bounds={(v["n"],v["k"],v["d"]):v["d"]-v["improvement"] for v in json.loads(comparison.read_text())["cells"]}
        for i,c in enumerate(json.loads(path.read_text())["cells"]):
            key=c["n"],c["k"],c["d"]
            if key in bounds:
                record(2,path,i,c,c["d"],c["A_d"],bounds[key],comparison)
    for name,q in (("relative4_cells",4),("ternary_completion_cells",3),
                   *((f"four_high_cells_{q}",q) for q in (7,8,9)),
                   *((f"field_cells_{q}",q) for q in (2,4,5,7,8,9))):
        path=HERE/f"{name}.json"
        if path.exists():
            for i,c in enumerate(json.loads(path.read_text())["cells"]):
                record(q,path,i,c,c["d"],c["A_d"],c["d"]-c["improvement"],path)
    for name,floor in (("cells","comparison_floor"),("phase_cells","previous_floor")):
        path=ROOT/"experiments/gabor8"/f"{name}.json"
        raw=json.loads(path.read_text())
        for i,c in enumerate(raw if isinstance(raw,list) else raw["cells"]):
            record(8,path,i,c,c["distance"],c["minimum_words"],c[floor],path)
    counts=dict(sorted(Counter(q for q,_,__ in best).items()))
    out=dict(distinct_cells=len(best),counts_by_field=counts,cells=[best[k] for k in sorted(best)])
    (HERE/"campaign_index.json").write_text(json.dumps(out,indent=1)+"\n")
    print(len(best),counts)


if __name__=="__main__":
    main()
