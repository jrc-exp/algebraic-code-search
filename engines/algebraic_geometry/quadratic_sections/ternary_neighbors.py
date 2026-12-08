"""Replace one check direction of a projective plane by every ambient direction."""
import argparse
from collections import Counter
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from audit import HERE, ROOT
from projective_lines import bank
from projective_planes import optimal
from ternary_completion_cells import certificate
from ternary_coset import kernel, rref
from ternary_suffix import encode, projective


def inverse(a):
    return rref(np.column_stack((a, np.eye(len(a), dtype=np.int32))))[0][:, len(a):]


def transform(q):
    _, piv = rref(q.T)
    section = np.zeros((2, len(q)), dtype=np.int32)
    section[:, piv] = inverse(q[piv])
    change = np.vstack((kernel(q.T), section))
    assert np.array_equal((change @ q % 3)[-2:], np.eye(2))
    return change


def enumerate_profiles(exe, base, minimum):
    k, n = base.shape
    data = "\n".join([f"{n} {k} {minimum}", *map(encode, base)]) + "\n"
    output = subprocess.check_output([exe], input=data, text=True).splitlines()
    rejected, count = map(int, output[0].split())
    classes = [list(map(int, row.split())) for row in output[1:]]
    assert len(classes) == count and all(len(row) == 16 for row in classes)
    assert sum(row[1] for row in classes) + rejected == (3**(k-2)-1)//2
    return rejected, classes


def digits(value, width):
    return np.array([value//3**i % 3 for i in range(width)], dtype=np.int32)


def control(exe):
    rng = np.random.default_rng(82375)
    for k, n in [(5, 13), (6, 139)]:
        g = rng.integers(0, 3, (k, n), dtype=np.int32)
        msgs = np.array([digits(i, k) for i in range(1, 3**k)])
        wt = np.count_nonzero(msgs @ g % 3, axis=1)
        _, ids, _ = projective(3)
        truth = {}
        for gid in projective(k-2)[1]:
            z = msgs[:, :-2] @ digits(gid, k-2) % 3
            bins = msgs[:, -2] + 3*msgs[:, -1] + 9*z
            truth[int(gid)] = tuple(int(wt[bins == i].min()) for i in np.r_[0, ids])
        for goal in (0, int(np.median([c[0] for c in truth.values()]))+1):
            rejected, classes = enumerate_profiles(exe, g, goal)
            assert rejected == sum(c[0] < goal for c in truth.values())
            assert {tuple(c): m for _, m, *c in classes} == Counter(c for c in truth.values() if c[0] >= goal)
            assert all(truth[gid] == tuple(c) for gid, _, *c in classes)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver", type=Path, required=True)
    cli.add_argument("--parent-file", default="ternary_public_parents.json")
    cli.add_argument("--index", type=int, default=0)
    cli.add_argument("--drop", type=int, default=4)
    cli.add_argument("--tail", type=int, default=15)
    cli.add_argument("--seconds", type=float, default=.25)
    args = cli.parse_args()
    exe = args.solver.resolve()
    control(exe)
    path = HERE / args.parent_file
    if not path.exists():
        path = ROOT / args.parent_file
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    entries = data if isinstance(data, list) else data.get("parents", data.get("cells"))
    parent = entries[args.index]
    rows = parent["rows"]
    g = np.array([list(map(int, row)) for row in rows], dtype=np.int32)
    k, n = g.shape
    length = n-args.drop
    base = g[:, :length]
    q = rref(g[:, length:].T)[0].T
    if q.shape[1] != 3 or len(rref(base)[0]) != k:
        print(f"Skipped [{n},{k}] drop {args.drop}, removed rank {q.shape[1]}", flush=True)
        return
    records, _ = bank(3)
    table = {tuple(map(int, key.split(","))): v for key, v in json.loads((ROOT/"codetables_gf3.json").read_text()).items()}
    records.extend((n, k, v[0]) for (n, k), v in table.items())
    records.extend((c["n"], c["k"], c["d"]) for c in json.loads((HERE/"ternary_completion_cells.json").read_text())["cells"])
    records.extend(tuple(map(int, s.split()[1:])) for s in (ROOT/"external_floors_expanded_2026-12-06.txt").read_text().splitlines() if s.startswith("GF3 "))
    def floor(n):
        return max(d-max(0, m-(j-k)-n) for m, j, d in records if j >= k)
    jobs = [(t, floor(length+t)+1) for t in range(args.tail+1) if (length+t, k) in table and floor(length+t) < table[length+t, k][1]]
    if not jobs:
        return
    pts, _, hits = projective(3)
    @cache
    def allocate(cost, t, goal):
        return optimal(3, np.array(cost[1:]), cost[0], t, goal, args.seconds)
    stats, best = [], {}
    sha = sha256("".join(rows).encode()).hexdigest()
    for normal in pts:
        anchor = q @ kernel(normal[None, :]).T % 3
        change = transform(anchor)
        undo = inverse(change)
        rejected, profiles = enumerate_profiles(exe, change @ base % 3, min(d for t, d in jobs))
        counts = Counter()
        for gid, multiplicity, *cost in profiles:
            core, c = cost[0], np.array(cost[1:])
            for t, target in jobs:
                goal = max(target, best.get(t, {}).get("d", 0)+1)
                if core < goal or c.min()+t < goal:
                    counts["bound"] += multiplicity
                    continue
                mult, status = allocate(tuple(cost), t, goal)
                counts[status] += multiplicity
                if mult is None:
                    continue
                third = undo @ np.r_[digits(gid, k-2), 0, 0] % 3
                directions = np.column_stack((anchor, third))
                add = np.repeat(directions @ pts.T % 3, mult, axis=1)
                cert = certificate(np.column_stack((base, add)).astype(np.int8))
                assert cert["d"] == min(core, int((c+hits @ mult).min())) and cert["d"] >= goal
                best[t] = dict(**cert, guaranteed=cert["d"], floor=target-1, file=str(path.relative_to(ROOT)).replace("\\","/"),
                               index=args.index, recipe=dict(drop=args.drop, projection="adjacent projective plane",
                               normal=normal.tolist(), gamma=gid, columns=add.T.tolist(), parent_sha256=sha))
        stats.append(dict(normal=normal.tolist(), rejected_by_kernel=rejected, profiles=len(profiles), trials=dict(counts)))
    name = f"ternary_neighbors_{sha[:12]}_{args.drop}_{args.tail}_{args.seconds:g}.json"
    (HERE/name).write_text(json.dumps(dict(sha256=sha, jobs=jobs, anchors=stats, candidates=list(best.values())), indent=1)+"\n")
    print(name, [(c["n"], k, c["d"]) for c in best.values()], flush=True)


if __name__ == "__main__":
    main()
