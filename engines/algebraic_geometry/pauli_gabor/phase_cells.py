"""Rebuild phase recipes, derive table entries, and check entire spectra in native code."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from phase_plates import HERE, MUL, comparison, digest, plate
from verify import columns, enumerate_words


def rebuild(spinning,rest,entry):
    axes = [j for j in range(7) if entry["mask"]>>j&1]
    first = MUL[np.asarray(columns(spinning)).T,plate(entry["plate"])[:,None]]
    matrix = np.column_stack([first,*[np.asarray(columns(s)).T for s in rest],np.eye(7,dtype=int)[:,axes]])
    rows = ["".join(map(str,row)) for row in matrix]
    if rows!=entry["rows"]:
        raise ValueError("stored matrix differs from its phase recipe")
    recipe = dict(spinning=spinning,complete_windows=rest,axis_mask=entry["mask"],plate=entry["plate"])
    return dict(n=entry["n"],k=7,rows=rows,recipe=recipe,distance=entry["distance"],
                minimum_words=entry["minimum_words"],weight_enumerator=entry["weight_enumerator"])


def check_native(exe,codes):
    request = "".join(str(c["n"])+"\n"+"\n".join(c["rows"])+"\n" for c in codes)
    lines = subprocess.run([str(exe.resolve())],input=request,text=True,capture_output=True,check=True).stdout.splitlines()
    if len(lines)!=len(codes):
        raise ValueError("incomplete native output")
    for c,line in zip(codes,lines):
        counts = list(map(int,line.split()))
        stored = {int(k):v for k,v in c["weight_enumerator"].items()}
        spectrum = {k:v for k,v in enumerate(counts) if v}
        d = min(k for k in spectrum if k)
        if (spectrum!=stored or counts[0]!=1 or sum(counts)!=8**7 or
                d!=c["distance"] or counts[d]!=c["minimum_words"]):
            raise ValueError(f"raw GF(8) spectrum mismatch at length {c['n']}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checker",required=True,type=Path)
    args = cli.parse_args()
    _,_,original,floor = comparison()
    pilot_file,complete_file = HERE/"phase_plates.json",HERE/"phase_census.json"
    pilot,complete = [json.loads(p.read_text()) for p in (pilot_file,complete_file)]
    parents = [rebuild(job["spinning"],job["rest"],r) for job in pilot["jobs"] for r in job["outcomes"] if r["passing"]]
    for r in complete["winners"].values():
        parents.append(rebuild(r["spinning"],r["chirp_seeds"],r))
    check_native(args.checker,original+parents)
    cells = []
    for n,target in floor.items():
        # Prefer a direct recipe on a tie. Pick a definite representative so
        # every result replays without a search or a random shortening choice.
        guaranteed = lambda p:p["distance"]-max(0,p["n"]-n)
        parent = max(parents,key=lambda p:(guaranteed(p),p["n"]==n,-abs(p["n"]-n)))
        if guaranteed(parent)<=target:
            continue
        rows = [s[:n]+s[0]*max(0,n-len(s)) for s in parent["rows"]]
        checked = enumerate_words([list(map(int,s)) for s in rows])
        if checked["distance"]<guaranteed(parent):
            raise ValueError("derived distance below construction bound")
        cells.append(dict(n=n,k=7,previous_floor=target,parent_n=parent["n"],parent_recipe=parent["recipe"],
                          rows=rows,**checked))
    check_native(args.checker,cells)
    report = dict(input_sha256={p.name:digest(p) for p in (pilot_file,complete_file)},
                  native_messages_per_matrix=8**7,cells=cells)
    (HERE/"phase_cells.json").write_text(json.dumps(report,indent=1)+"\n")
    print("Phase improvements",[(c["n"],c["distance"],c["parent_n"]) for c in cells])
    print("Distinct cells including original 17",len({c["n"] for c in cells+original}))


if __name__=="__main__":
    main()
