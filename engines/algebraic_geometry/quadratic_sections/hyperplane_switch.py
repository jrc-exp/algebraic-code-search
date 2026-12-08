"""Search every binary hyperplane subcode before or after any one puncture."""
import argparse
from collections import Counter
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from audit import HERE, enumerate_words
from compare import consequences
from domain_bank import baseline, rebuild
from run import lanes


def restrict(rows, normal, coord):
    pivot = (normal & -normal).bit_length()-1
    assert 0 <= pivot < len(rows)
    restricted = [v ^ (rows[pivot] if normal >> j & 1 else 0)
                  for j, v in enumerate(rows) if j != pivot]
    if coord >= 0:
        bit = 1 << coord
        restricted = [(v & (bit-1)) | ((v >> 1) & -bit) for v in restricted]
    return restricted


def native(exe, cases):
    lines = []
    for n, rows, d, p in cases:
        lines.extend([f"{n} {len(rows)} {d} {p}", *map(lanes, rows)])
    raw = subprocess.check_output([exe], input="\n".join(lines)+"\n", text=True, stderr=subprocess.DEVNULL)
    return [tuple(map(int, line.split())) for line in raw.splitlines()], raw


def control(exe):
    rows = [43, 38, 28]
    goals = range(1, 7)
    answers, _ = native(exe, [(6, rows, d, d) for d in goals])
    for d, (a, b, j, count) in zip(goals, answers, strict=True):
        feasible = {}
        for coord in range(-1, 6):
            feasible[coord] = [normal for normal in range(1, 8)
                               if enumerate_words(restrict(rows, normal, coord), 6-int(coord >= 0))[0]["d"] >= d]
        assert bool(a) == bool(feasible[-1]) and (not a or a in feasible[-1])
        assert sum(bool(feasible[c]) for c in range(6)) == count
        assert bool(count) == bool(b) and (not b or b in feasible[j])


def candidates(source):
    if "parents" not in source:
        for i, c in enumerate(source["cells"]):
            yield c["n"], [int(s[::-1], 2) for s in c["rows"]], dict(cell=i)
        return
    e, h = source["power"], source.get("subgroup", 17)
    for i, parent in enumerate(source["parents"]):
        n, base = rebuild(e, parent["mask"], parent["basis"], h=h)
        seen = set()
        for j, variant in enumerate(parent["variants"]):
            tail = variant["tail"]
            length = n + len(tail)
            rows = base[:16] + [v | (sum(((c >> s) & 1) << t for t, c in enumerate(tail)) << n)
                               for s, v in enumerate(base[16:])]
            if variant["parity"]:
                rows = [v | ((v.bit_count() % 2) << length) for v in rows]
                length += 1
            assert length == variant["n"]
            key = length, tuple(rows)
            if key not in seen:
                seen.add(key)
                yield length, rows, dict(parent=i, variant=j)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver", required=True, type=Path)
    cli.add_argument("sources", nargs="+")
    args = cli.parse_args()
    solver = args.solver.resolve()
    control(solver)
    grassl, earlier = baseline()
    new = [(c["n"], c["k"], c["d"]) for c in json.loads((HERE/"domains_cells.json").read_text())["cells"]]

    @cache
    def floor(n, k):
        return max(earlier(n, k), consequences(new, n, k))

    @cache
    def goal(n, k):
        goals = []
        for parity in (False, True):
            key = n+int(parity), k
            if key in grassl and floor(*key) < grassl[key][1]:
                goals.append(floor(*key) + 1 - int(parity and floor(*key) % 2))
        return min(goals, default=0)

    for name in args.sources:
        cases, recipes, best = [], [], {}
        counts = Counter()
        digest = sha256()

        def flush():
            answers, raw = native(solver, cases)
            digest.update(raw.encode())
            for (n, rows, _, _), recipe, (a,b,j,count) in zip(cases, recipes, answers, strict=True):
                counts["matrices"] += 1
                counts["positive_direct"] += bool(a)
                counts["positive_punctures"] += count
                for coord, normal in ((-1,a), (j,b)):
                    if not normal:
                        continue
                    length = n-int(coord>=0)
                    reduced = restrict(rows, normal, coord)
                    for parity in (False, True):
                        nn = length+int(parity)
                        key = nn, len(reduced)
                        if key not in grassl:
                            continue
                        variant = [v | ((v.bit_count()%2) << length) for v in reduced] if parity else reduced
                        cert, _ = enumerate_words(variant, nn)
                        if cert["d"] <= floor(*key) or (key in best and cert["d"] <= best[key]["d"]):
                            continue
                        best[key] = dict(**cert, floor=floor(*key), recipe=dict(**recipe, normal=normal,
                                                                               puncture=coord, parity=parity))
            cases.clear()
            recipes.clear()

        for n, rows, recipe in candidates(json.loads((HERE/name).read_text())):
            k = len(rows)-1
            if n>256 or not (goal(n,k) or goal(n-1,k)):
                counts["skipped"] += 1
                continue
            cases.append((n,rows,goal(n,k),goal(n-1,k)))
            recipes.append(recipe)
            if len(cases) == 64:
                flush()
        if cases:
            flush()
        path = HERE/f"hyperplanes_{Path(name).stem}.json"
        path.write_text(json.dumps(dict(source=name,counts=counts,decisions_sha256=digest.hexdigest(),
                                        cells=[best[key] for key in sorted(best)]),indent=1)+"\n")
        print(path.name, counts, [(n,k,c["d"]) for (n,k),c in sorted(best.items())], flush=True)


if __name__ == "__main__":
    main()
