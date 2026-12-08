"""Test equivariant trace binomials and the best single sign on each orbit domain."""
import argparse
from array import array
from collections import Counter
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np

from audit import HERE, enumerate_words
from circle_outer import cost_tables_from_weights
from compare import consequences
from domain_bank import baseline
from run import EXP, LOG, domains, multiply, trace


def block_weights(h, e):
    index = 255 // h
    tr = np.array([trace(x, 8) for x in range(256)], dtype=np.uint8)
    mul = np.array([[multiply(a, x) for x in range(256)] for a in range(256)], dtype=np.uint8)
    block = np.zeros((256, 256), dtype=np.uint8)
    for j in range(0, 255, index):
        block += tr[mul[EXP[j]], None] ^ tr[mul[EXP[e*j % 255]]][None, :]
    # Nonzero linear coefficient modulo the h-circle action, plus all pure f words.
    u = np.repeat(EXP[:index], 256).tolist() + [0]*255
    a = list(range(256))*index + list(range(1, 256))
    return block, mul[:, u], mul[:, a]


def field_value(j, e, f, beta):
    return EXP[e*j % 255] ^ multiply(beta, EXP[f*j % 255])


def matrix(h, mask, e, f, beta, sign=None, tail=0, parity=False):
    index = 255 // h
    indices = [j for j in range(index) if mask >> j & 1]
    points = sorted((EXP[j+index*i], s) for s, j in enumerate(indices) for i in range(h))
    n = len(points)
    rows = []
    for values in ([x for x, _ in points], [field_value(LOG[x], e, f, beta) for x, _ in points]):
        for b in range(8):
            rows.append(sum(trace(multiply(1 << b, x), 8) << i for i, x in enumerate(values)))
    if sign is not None:
        rows.append(sum(((sign >> s) & 1) << i for i, (_, s) in enumerate(points))
                    | (((1 << tail)-1) << n))
        n += tail
    if parity:
        rows = [w | ((w.bit_count() % 2) << n) for w in rows]
        n += 1
    return n, rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cost-solver", required=True, type=Path)
    cli.add_argument("--subgroup", type=int, choices=(15, 17), default=17)
    cli.add_argument("--powers", type=int, nargs=2, default=[9, 111])
    cli.add_argument("--start", type=int, default=0, help="integer field element, inclusive")
    cli.add_argument("--stop", type=int, default=256, help="integer field element, exclusive")
    cli.add_argument("--tail", type=int, default=12)
    args = cli.parse_args()
    e, f = args.powers
    h = args.subgroup
    assert 1 < e < f < 255 and (e-f) % h == 0 and 0 <= args.start < args.stop <= 256
    index = 255 // h
    masks = [m for m, origin, _, _ in domains(h) if not origin]
    grassl, previous = baseline()
    new = [(c["n"], c["k"], c["d"]) for c in json.loads((HERE / "domains_cells.json").read_text())["cells"]]

    @cache
    def floor(n, k):
        return max(previous(n, k), consequences(new, n, k))

    @cache
    def requests(n):
        jobs = []
        for k in (16, 17):
            for t in range(1 if k == 16 else args.tail+1):
                for parity in (False, True):
                    key = n+t+int(parity), k
                    if key in grassl and floor(*key) < grassl[key][1]:
                        goal = floor(*key) + 1 - int(parity and floor(*key) % 2)
                        jobs.append((k, t, parity, goal))
        return jobs

    cutoffs = {b: min((q[-1] for q in requests(b*h)), default=256) for b in {m.bit_count() for m in masks}}
    block, umul, amul = block_weights(h, e)
    linear = [umul[EXP[j]] for j in range(index)]
    weights = np.empty((len(linear[0]), index), dtype=np.uint8)
    counts, best, controls = Counter(), {}, []
    digest = sha256()
    for beta in range(args.start, args.stop):
        for j in range(index):
            weights[:, j] = block[linear[j], amul[field_value(j, e, f, beta)]]
        tables = cost_tables_from_weights(args.cost_solver.resolve(), masks, h, cutoffs, weights.tobytes())
        digest.update(tables)
        offset = 0
        for mask in masks:
            b = mask.bit_count()
            n0 = h*b
            size, = struct.unpack_from("<I", tables, offset)
            offset += 4
            values = array("H")
            values.frombytes(tables[offset:offset + 2*size])
            offset += 2*size
            core = values[0]
            # Direct all-message check even when the fast core filter rejects the domain.
            if beta == args.start and mask == masks[len(masks)//2]:
                n, rows = matrix(h, mask, e, f, beta)
                cert, _ = enumerate_words(rows, n)
                assert cert["d"] == core
                controls.append(dict(beta=beta, mask=mask, n=n, d=core))
            if size == 1:
                counts["core_screened"] += 1
                continue
            counts["full_profiles"] += 1
            sign = max(range(1, size), key=values.__getitem__)
            if beta == 0 and h == 17 and e == 9 and mask == 14043:
                assert core == 72 and values[sign] == 68
            for k, t, parity, goal in requests(n0):
                raw = core if k == 16 else min(core, values[sign] + t)
                if raw < goal:
                    continue
                d = raw + int(parity and raw % 2)
                key = n0+t+int(parity), k
                if key in best and best[key]["d"] >= d:
                    continue
                n, rows = matrix(h, mask, e, f, beta, sign if k == 17 else None, t, parity)
                cert, _ = enumerate_words(rows, n)
                assert (n, cert["k"], cert["d"]) == (*key, d) and d > floor(*key)
                recipe = dict(powers=[e, f], beta=beta, subgroup=h, mask=mask,
                              sign=sign if k == 17 else None, tail=t, parity=parity)
                best[key] = dict(**cert, floor=floor(*key), recipe=recipe)
        assert offset == len(tables)
    name = f"binomial_{h}_{e}_{f}_{args.start}_{args.stop}_{args.tail}.json"
    (HERE/name).write_text(json.dumps(dict(powers=[e, f], subgroup=h, beta_range=[args.start,args.stop],
        max_tail=args.tail, domains=len(masks), counts=counts, controls=controls,
        profiles_sha256=digest.hexdigest(), cells=[best[key] for key in sorted(best)]), indent=1)+"\n")
    print(name, counts, [(n,k,c["d"]) for (n,k),c in sorted(best.items())], flush=True)


if __name__ == "__main__":
    main()
