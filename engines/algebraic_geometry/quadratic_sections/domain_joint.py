"""Choose the sign subspace and suffix together for every retained multiplicative domain."""
import argparse
from array import array
from collections import Counter
from functools import cache
import hashlib
import json
from pathlib import Path
import struct

from audit import HERE, enumerate_words
from circle_outer import translate_tables
from compare import consequences
from domain_bank import baseline, rebuild
from joint_signs import batch_search, control
from run import EXP, domains


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", required=True, type=Path)
    parser.add_argument("--cost-solver", required=True, type=Path)
    parser.add_argument("--power", required=True, type=int)
    parser.add_argument("--subgroup", type=int, choices=(15, 17), default=17)
    parser.add_argument("--rank", type=int, choices=range(1, 7), default=3)
    parser.add_argument("--tail", type=int, default=9)
    parser.add_argument("--budget", type=int, default=50000)
    args = parser.parse_args()
    solver = args.solver.resolve()
    control(solver)
    grassl, earlier = baseline()
    additions = [(c["n"], c["k"], c["d"]) for c in
                 json.loads((HERE / "domains_cells.json").read_text())["cells"]]

    @cache
    def floor(n, k):
        return max(earlier(n, k), consequences(additions, n, k))

    h = args.subgroup
    index = 255 // h
    masks = [m for m, origin, _, _ in domains(h) if not origin]
    circles = [sum(1 << EXP[j + index*i] for i in range(h)) for j in range(index)]
    requests = {}
    for b in {m.bit_count() for m in masks}:
        jobs = []
        for r in range(1, min(args.rank, b) + 1):
            for t in range(args.tail + 1):
                n, k = h*b + t, 16+r
                goals = []
                if (n, k) in grassl and floor(n, k) < grassl[n, k][1]:
                    goals.append(floor(n, k) + 1)
                if (n+1, k) in grassl and floor(n+1, k) < grassl[n+1, k][1]:
                    # Even extension sends integer d to the least even integer >= d.
                    goals.append(floor(n+1, k) + 1 - floor(n+1, k) % 2)
                if goals and h * grassl[b, r][1] + t >= min(goals):
                    jobs.append((r, t, min(goals)))
        requests[b] = jobs
    cutoffs = {b: min((d for _, _, d in jobs), default=256) for b, jobs in requests.items()}
    tables = translate_tables(args.power, args.cost_solver.resolve(), masks, circles, cutoffs)
    offset = 0
    counts = Counter()
    limited, cells, cases, metadata = [], {}, [], []

    def flush():
        for (mask, jobs), results in zip(metadata, batch_search(solver, cases, args.budget), strict=True):
            for (r, t, goal), (status, probes, patterns, hit) in zip(jobs, results, strict=True):
                counts[{-1: "limited", 0: "excluded", 1: "witnesses"}[status]] += 1
                counts["probes"] += probes
                counts["patterns"] += patterns
                if status < 0:
                    limited.append([mask, r, t, goal])
                if not hit:
                    continue
                for parity in (False, True):
                    n = h*mask.bit_count() + t + int(parity)
                    k = 16 + r
                    d = hit["d"] + int(parity and hit["d"] % 2)
                    if (n, k) not in grassl or d <= floor(n, k):
                        continue
                    if (n, k) in cells and cells[n, k]["d"] >= d:
                        continue
                    recipe = dict(power=args.power, subgroup=h, mask=mask, basis=hit["basis"],
                                  tail=hit["tail"], parity=parity)
                    length, rows = rebuild(args.power, mask, hit["basis"], hit["tail"], parity, h)
                    cert, _ = enumerate_words(rows, length)
                    assert (length, cert["k"], cert["d"]) == (n, k, d)
                    cells[n, k] = dict(**cert, recipe=recipe, floor=floor(n, k))
        metadata.clear()
        cases.clear()

    for mask in masks:
        b = mask.bit_count()
        size, = struct.unpack_from("<I", tables, offset)
        offset += 4
        table = array("H")
        table.frombytes(tables[offset:offset + 2*size])
        offset += 2*size
        cutoff = cutoffs[b]
        if table[0] < cutoff or not requests[b]:
            counts["core_screened"] += len(requests[b])
            continue
        assert size == 1 << b
        best = sorted(table[1:], reverse=True)[:(1 << args.rank)-1]
        jobs = []
        for r, t, d in requests[b]:
            v = best[:(1 << r)-1]
            # Each nonzero suffix column lifts exactly half the 2**r messages.
            if table[0] < d or v[-1] + t < d or sum(max(0, d-x) for x in v) > t*(1 << (r-1)):
                counts["cost_screened"] += 1
            else:
                jobs.append((r, t, d))
        if jobs:
            metadata.append((mask, jobs))
            cases.append((table, jobs))
        if len(cases) == 12:
            flush()
    if cases:
        flush()
    assert offset == len(tables)
    name = f"domain_joint_{h}_{args.power}_{args.rank}_{args.tail}_{args.budget}.json"
    report = dict(power=args.power, subgroup=h, rank=args.rank, tail=args.tail, budget=args.budget,
                  domains=len(masks), table_sha256=hashlib.sha256(tables).hexdigest(),
                  counts=counts, limited=limited, cells=[cells[k] for k in sorted(cells)])
    (HERE / name).write_text(json.dumps(report, indent=1) + "\n")
    print(name, counts, [(n, k, c["d"]) for (n, k), c in sorted(cells.items())], flush=True)


if __name__ == "__main__":
    main()
