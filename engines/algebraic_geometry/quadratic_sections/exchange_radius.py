"""Search unrestricted one- to three-column replacements and rank-one trades on four or five."""
import argparse
from itertools import combinations, combinations_with_replacement
import json
from math import comb
from pathlib import Path
from random import Random
import subprocess

from audit import HERE, enumerate_words, reconstruct


def replace(rows, ix, columns):
    out = list(rows)
    for pos, col in zip(ix, columns, strict=True):
        for i in range(len(out)):
            out[i] = (out[i] & ~(1 << pos)) | (((col >> i) & 1) << pos)
    return out


def search(exe, rows, n, goal, r, cap, budget=0):
    parts = [f"{len(rows)} {n} {goal} {r} {cap} {budget}"]
    parts.extend(" ".join(f"{(w >> shift) & (2**64-1):x}" for shift in (0, 64, 128, 192)) for w in rows)
    proc = subprocess.run([exe], input="\n".join(parts)+"\n", text=True, capture_output=True, check=True)
    values = list(map(int, proc.stdout.split()))
    if r >= 4:
        leaves, feasible, direction, *positions = values
        assert 0 <= feasible <= leaves <= comb(n,r)
        result = dict(supports=comb(n,r), tested_after_minimum_filter=leaves, feasible=feasible)
        if feasible:
            assert len(positions) == r
            mask = sum(1 << i for i in positions)
            matrix = [w ^ (mask if direction >> j & 1 else 0) for j,w in enumerate(rows)]
            data, _ = enumerate_words(matrix,n)
            assert data["d"] >= goal
            result.update(positions=positions, direction=direction, matrix=data)
        return result
    assert len(values) == 5+2*r and sum(values[:5]) == comb(n, r)
    result = dict(zip(("too_light", "inconsistent", "no_translation", "feasible", "unsearched"), values[:5]))
    if result["feasible"]:
        positions, columns = values[5::2], values[6::2]
        data, _ = enumerate_words(replace(rows, positions, columns), n)
        assert data["d"] >= goal
        result.update(positions=positions, columns=columns, matrix=data)
    return result


def control(exe):
    rng = Random(127291)
    for k, n in ((3, 6), (4, 7)):
        rows = [(rng.randrange(1 << (n-k)) << k) | (1 << i) for i in range(k)]
        d = enumerate_words(rows, n)[0]["d"]
        for goal in (d, d+1, d+2):
            for r in (1, 2, 3):
                count = 0
                for ix in combinations(range(n), r):
                    for cols in combinations_with_replacement(range(1 << k), r):
                        new = replace(rows, ix, cols)
                        word = 0
                        for j in range(1, 1 << k):
                            word ^= new[(j & -j).bit_length()-1]
                            if word.bit_count() < goal:
                                break
                        else:
                            count += 1
                            break
                answer = search(exe, rows, n, goal, r, k)
                assert answer["unsearched"] == 0 and answer["feasible"] == count
                if r == 3:
                    result = search(exe, rows, n, goal, r, 0, 100000)
                    assert result["unsearched"] == 0 and result["feasible"] == count
                    result = search(exe, rows, n, goal, r, 0, -1)
                    assert result["unsearched"] == 0 and result["feasible"] == count
            for r in (4,5):
                count = 0
                for ix in combinations(range(n), r):
                    mask = sum(1 << j for j in ix)
                    for direction in range(1 << k):
                        new = [w ^ (mask if direction >> i & 1 else 0) for i,w in enumerate(rows)]
                        words = [0]
                        for row in new:
                            words += [v ^ row for v in words]
                        if min(w.bit_count() for w in words[1:]) >= goal:
                            count += 1
                            break
                assert search(exe, rows, n, goal, r, 0)["feasible"] == count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", type=Path, required=True)
    parser.add_argument("--power", type=int, choices=(3, 9), default=9)
    parser.add_argument("--radius", type=int, choices=range(1,6), required=True)
    parser.add_argument("--triple-cap", type=int, default=5, help="maximum nullity for triple enumeration")
    parser.add_argument("--branch-budget", type=int, default=0, help="nodes per high-nullity triple, or -1 for exact pair splitting")
    parser.add_argument("--control", action="store_true")
    args = parser.parse_args()
    exe = args.solver.resolve()
    if args.control:
        control(exe)
    seed = next(x for x in json.loads((HERE/"fourier_tail_24.json").read_text()) if x["power"] == args.power)
    rows, _ = reconstruct(args.power, False)
    rows = replace(rows, range(204, 208), seed["columns"])
    data, _ = enumerate_words(rows, 208)
    assert (data["d"], data["A_d"]) == (82, seed["best_within_target"])
    result = search(exe, rows, 208, 83, args.radius, args.triple_cap, args.branch_budget)
    report = dict(power=args.power, radius=args.radius, triple_cap=args.triple_cap, target=83,
                  seed_columns=seed["columns"], seed_minimum_words=data["A_d"], result=result)
    suffix = ""
    if args.branch_budget:
        report["branch_budget"] = args.branch_budget
        suffix = f"_b{args.branch_budget}"
    if args.radius>=4:
        report.pop("triple_cap")
        report["move"] = "add one common binary column to every position of the support"
        path = HERE/f"rank_one_trade_{args.power}_{args.radius}.json"
    else:
        path = HERE/f"exchange_radius_{args.power}_{args.radius}_{args.triple_cap}{suffix}.json"
    path.write_text(json.dumps(report, indent=1)+"\n")
    print(path.name, {k:v for k,v in result.items() if k != "matrix"}, flush=True)


if __name__ == "__main__":
    main()
