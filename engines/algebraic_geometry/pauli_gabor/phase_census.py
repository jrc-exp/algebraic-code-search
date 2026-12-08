"""All single full windows with a phase plate, complete chirp bases and partial axes."""
import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from phase_plates import HERE, MUL, POW, RADIX, PhaseSearch, comparison, digest, rotate


def full_window_classes(search):
    points = search.rays
    shifted = [search.owner[np.roll(points,t,axis=1) @ RADIX] for t in range(7)]
    first = np.min(shifted,axis=0)
    heads,counts = np.unique(first,return_counts=True)
    full = heads[(counts==7) & (np.count_nonzero(points[heads],axis=1)>1)]
    assert len(full)==6113
    # Diagonal chirp normalizes the shifts, dilation permutes the coordinate
    # axes, and Frobenius squares coefficients. Each maps the whole family to
    # itself and preserves Hamming weight.
    j = np.arange(7)
    images = [MUL[points,POW[j*j%7]],points[:,(3*j)%7],MUL[points,points]]
    permutations = [first[search.owner[v @ RADIX]] for v in images]
    seen = set()
    classes = []
    for root in full:
        if root in seen:
            continue
        queue = [root]
        seen.add(root)
        for i in queue:
            for p in permutations:
                dest = p[i]
                if dest not in seen:
                    seen.add(dest)
                    queue.append(dest)
        classes.append((int(search.ids[root]),len(queue)))
    assert seen==set(full)
    return classes


def setup(floors):
    global search, floor
    search = PhaseSearch()
    floor = floors


def worker(job):
    seed,class_size = job
    j = np.arange(7)
    chirps = [int(POW[(a*j*j)%7] @ RADIX) for a in range(7)]
    checksum = hashlib.sha256()
    passing = cases = 0
    winners = {}
    for mask in range(128):
        # Multiplication by a quadratic phase translates all chirp slopes.
        # Its effect on the spinning window can be absorbed into the plate.
        if mask!=min(rotate(mask,r) for r in range(7)):
            continue
        rest = tuple(s for i,s in enumerate(chirps) if mask>>i&1)
        for entry in search.run(seed,rest,floor):
            cases += 7**5
            passing += entry["passing"]
            summary = [mask,entry["mask"],entry["passing"],entry.get("distance"),entry.get("best_count")]
            checksum.update((json.dumps(summary,separators=(",",":"))+"\n").encode())
            n = entry["n"]
            if entry["passing"] and (n not in winners or entry["distance"]>winners[n]["distance"]):
                winners[n] = dict(spinning=seed,chirp_mask=mask,chirp_seeds=rest,**entry)
    # Avoid retaining a growing collection of 42,805-vector weight arrays
    # across different windows assigned to the same worker.
    search.block_cache.pop(seed,None)
    return dict(seed=seed,class_size=class_size,cases=cases,passing=passing,
                decisions_sha256=checksum.hexdigest()),winners


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=min(16,os.cpu_count() or 1))
    args = cli.parse_args()
    inputs,_,_,floors = comparison()
    jobs = full_window_classes(PhaseSearch())
    print(f"{len(jobs)} window classes, {args.workers} workers",flush=True)
    report = dict(inputs={p.name:digest(p) for p in inputs[1:]},window_classes=[],winners={})
    with ProcessPoolExecutor(args.workers,initializer=setup,initargs=(floors,)) as pool:
        for index,(stats,found) in enumerate(pool.map(worker,jobs),1):
            report["window_classes"].append(stats)
            for n,r in found.items():
                if n not in report["winners"] or r["distance"]>report["winners"][n]["distance"]:
                    report["winners"][n] = r
            if index%10==0:
                print(index,"classes checked",sorted((n,r["distance"]) for n,r in report["winners"].items()),flush=True)
    (HERE/"phase_census.json").write_text(json.dumps(report,indent=1)+"\n")
    print("Verified",sorted((n,r["distance"]) for n,r in report["winners"].items()))
