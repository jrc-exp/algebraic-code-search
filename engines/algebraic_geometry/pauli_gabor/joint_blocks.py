"""Exhaust all unordered pairs of new seven-frequency blocks on saved parents."""
import argparse
import hashlib
import json
import math
import os
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from partial_blocks import MUL, points
from verify import POWERS, enumerate_words

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RADIX = 8**np.arange(7)
PHASE = np.asarray(POWERS)[np.outer(np.arange(7),np.arange(7))%7]


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def orbit(seed):
    ray = np.asarray([(seed >> (3*j)) & 7 for j in range(7)])
    shifts = MUL[PHASE,ray]
    return shifts[:1] if np.count_nonzero(ray)==1 else shifts


def parent_blocks(rows):
    grouped = Counter()
    for column in zip(*rows):
        ray = np.array(list(map(int,column)))
        pivot = np.flatnonzero(ray)[-1]
        normalized = MUL[ray,POWERS[-POWERS.index(ray[pivot])%7]]
        factors = np.asarray(POWERS)[np.outer(np.arange(7),np.arange(7)-pivot)%7]
        grouped[int((MUL[factors,normalized] @ RADIX).min())] += 1
    if any(size!=len(orbit(seed)) for seed,size in grouped.items()):
        raise ValueError("incomplete orbit in input matrix")
    return sorted(grouped)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    args = cli.parse_args()
    inputs = [HERE/"verified.json", HERE/"cells.json", ROOT/"codetables_gf8.json",
              ROOT/"external_floors_expanded_2026-12-06.txt"]
    bank,cells,table = (json.loads(path.read_text()) for path in inputs[:3])
    floor = {n:table[f"{n},7"][0] for n in range(7,131)}
    for line in inputs[3].read_text().splitlines():
        q,n,k,d = line.split()
        if (q,k)==("GF8","7"):
            floor[int(n)] = max(floor[int(n)],int(d))
    for c in cells:
        floor[c["n"]] = max(floor[c["n"]],c["distance"])
    seeds = list(map(int,points() @ RADIX))
    index = {s:i for i,s in enumerate(seeds)}
    jobs = []
    for parent in bank:
        n = parent["n"]
        if n<49:
            continue
        targets = [floor[n+14-7*r]+1 if n+14-7*r in floor else 0 for r in range(3)]
        jobs.append(dict(n=n,parent_seeds=parent["seeds"],blocks=parent_blocks(parent["rows"]),targets=targets))
    # Withhold two blocks of the verified [98,7,76]. The completion search
    # must recover at least one distance-76 solution on this 84-column core.
    parent = next(c for c in cells if c["n"]==98)
    blocks = parent_blocks(parent["rows"])
    jobs.append(dict(n=84,parent_seeds=parent["parent_seeds"],blocks=blocks[2:],
                     targets=[76,0,0],withheld=blocks[:2]))
    request = [str(len(seeds)), " ".join(map(str,seeds))]
    for label,job in enumerate(jobs):
        values = [label,len(job["blocks"]),*job["targets"],*(index[s] for s in job["blocks"])]
        request.append(" ".join(map(str,values)))
    process = subprocess.run([str(args.solver.resolve())],input="\n".join(request)+"\n",text=True,
                             stdout=subprocess.PIPE,check=True,env={**os.environ,"OMP_WAIT_POLICY":"PASSIVE"})
    decisions = process.stdout.splitlines()
    stats,recipes = {},{}
    for line in decisions:
        label,i,j,target,available,witness,eligible,hits,a,b = map(int,line.split())
        job = jobs[label]
        removed = [x for x in (i,j) if x>=0]
        n = job["n"]+14-7*len(removed)
        key = label,len(removed)
        summary = stats.setdefault(key,dict(parent_index=label,removed=len(removed),n=n,target=target,
                                            cores=0,pairs=0,core_bound_rejections=0,
                                            fewer_than_two_eligible=0,qualifying_pairs=0))
        summary["cores"] += 1
        summary["pairs"] += math.comb(available,2)
        summary["core_bound_rejections"] += witness>=0
        summary["fewer_than_two_eligible"] += witness<0 and eligible<2
        summary["qualifying_pairs"] += hits
        if hits:
            new_blocks = [s for s in job["blocks"] if s not in removed]+[a,b]
            rows = np.concatenate([orbit(s) for s in new_blocks]).T.tolist()
            checked = enumerate_words(rows)
            if len(rows[0])!=n or checked["distance"]<target:
                raise ValueError("native result failed independent verification")
            if "withheld" in job:
                assert hits!=1 or {a,b}==set(job["withheld"])
            else:
                if n not in recipes or checked["distance"]>recipes[n]["distance"]:
                    recipes[n] = dict(n=n,k=7,parent_index=label,removed=removed,added=[a,b],
                                      rows=["".join(map(str,row)) for row in rows],**checked)
    for label,job in enumerate(jobs):
        free = sum(len(orbit(s))==7 for s in job["blocks"])
        for r,target in enumerate(job["targets"]):
            if target and stats[label,r]["cores"]!=math.comb(free,r):
                raise ValueError("missing cores")
    assert stats[len(jobs)-1,0]["qualifying_pairs"]>0
    report = dict(inputs={str(p.relative_to(ROOT).as_posix()):digest(p) for p in inputs},
                  sha256_encoding="file bytes with CRLF normalized to LF",jobs=jobs,
                  decisions_sha256=hashlib.sha256(("\n".join(decisions)+"\n").encode()).hexdigest(),
                  summaries=list(stats.values()),above_floor_representatives=list(recipes.values()))
    (HERE/"joint_blocks.json").write_text(json.dumps(report,indent=1)+"\n")
    print("Research cases exclude the positive control")
    research = [s for s in stats.values() if s["parent_index"]<len(jobs)-1]
    for field in ("cores","pairs","core_bound_rejections","fewer_than_two_eligible","qualifying_pairs"):
        print(field,sum(s[field] for s in research))
    print("Verified representatives",[(n,r["distance"]) for n,r in sorted(recipes.items())])
    print("Positive control",stats[len(jobs)-1,0])


if __name__=="__main__":
    main()
