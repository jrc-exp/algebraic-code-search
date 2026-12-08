"""Replay exact four-check extension bounds from the minimum-word message sets."""
import argparse
import json
from pathlib import Path
import random
import subprocess

from audit import HERE, enumerate_words, reconstruct
from run import EXP, multiply


def maps(e):
    norm_powers = [EXP[17*i] for i in range(4)]
    subfield = [0]
    for v in norm_powers:
        subfield += [x ^ v for x in subfield]
    basis = []
    for square in (False, True):
        row = []
        for i in range(20):
            if i < 16:
                offset = i // 8 * 8
                x = 1 << (i % 8)
                power = 1 if offset == 0 else e
                value = (multiply(multiply(x, x), EXP[-power]) if square
                         else multiply(x, EXP[(5*power) % 255]))
                row.append(value << offset)
            else:
                x = norm_powers[i-16]
                value = multiply(multiply(x, x), EXP[-17]) if square else multiply(x, EXP[85])
                row.append(subfield.index(value) << 16)
        basis.append(row)
    return basis


def solve(exe, bits, minimum, symmetries, target):
    data = [bits, len(minimum), len(symmetries), target, *minimum]
    for mat in symmetries:
        data.extend(mat)
    answer = subprocess.check_output([str(exe)], input=" ".join(map(str, data)), text=True)
    eligible, roots, planes, triples, best, *columns = map(int, answer.split())
    assert len(columns) == 4
    if best >= 0:
        assert sum(all((m & c).bit_count() % 2 == 0 for c in columns) for m in minimum) == best
    return dict(target=target, eligible_first_checks=eligible, first_check_orbits=roots,
                rank_two_nodes=planes, rank_three_nodes=triples, best_within_target=best,
                columns=columns if best >= 0 else [])


def controls(exe):
    # In six bits, four independent checks have a two-dimensional kernel.
    rng = random.Random(413)
    for n in (4, 18, 55, 60, 63):
        minimum = set(rng.sample(range(1, 64), n))
        best = min(sum(z in minimum for z in (x, y, x ^ y))
                   for x in range(1, 64) for y in range(1, x))
        for t in sorted({max(0, best-1), best}):
            r = solve(exe, 6, minimum, [], t)
            assert r["best_within_target"] == (best if best <= t else -1)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver", required=True, type=Path)
    cli.add_argument("--target", default=0, type=int)
    args = cli.parse_args()
    exe = args.solver.resolve()
    controls(exe)
    report = []
    for e in (3, 9):
        _, messages = enumerate_words(reconstruct(e, False)[0], 204)
        result = solve(exe, 20, messages, maps(e), args.target)
        result.update(power=e, minimum_words=len(messages))
        report.append(result)
        print(result, flush=True)
    (HERE / f"fourier_tail_{args.target}.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
