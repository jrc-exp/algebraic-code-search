"""Checkpoint independent per-block coefficient searches and verify class representatives."""
import argparse
import json
from pathlib import Path
import subprocess
import time

from audit import HERE, enumerate_words
from run import EXP, trace


def matrix(e, phase, step):
    rows = []
    for k in range(20):
        coefficient = k % 8 if k < 16 else 17*(k-16)
        row = 0
        for j in range(4):
            a, c = (0,0) if not j else phase[2*j-2:2*j]
            for i in range(51):
                x = j + 5*i
                if k < 8:
                    power = coefficient + x
                elif k < 16:
                    power = coefficient + e*x + step*a
                else:
                    power = coefficient + 17*(x+c)
                row |= trace(EXP[power%255], 8 if k < 16 else 4) << (51*j+i)
        rows.append(row)
    return rows


def checkpoint(path, data):
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    for attempt in range(12):
        try:
            partial.replace(path)
            return
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(min(0.05 * 2**attempt, 1))


def stream(solver, e, end):
    path = HERE / f"block_full_{e}.json"
    shards = json.loads(path.read_text()) if path.exists() else []
    assert all(s["index"] == i for i,s in enumerate(shards))
    start = len(shards)
    if start >= end:
        return shards
    hits = []
    with subprocess.Popen([str(solver), str(e), str(start), str(end)],
                          text=True, stdout=subprocess.PIPE) as proc:
        for line in proc.stdout:
            kind, *fields = line.split()
            power, *nums = map(int, fields)
            assert power == e
            if kind == "hit":
                d, ad, count, *phase = nums
                assert len(phase) == 6 and phase[0] == len(shards) and count > 0
                hits.append([d, ad, count, phase])
            else:
                assert kind == "done"
                index, passed = nums
                assert index == len(shards) and 0 <= passed <= 255**2
                shards.append(dict(index=index, admissible_quadratic_pairs=passed, hits=hits))
                checkpoint(path, shards)
                if index % 32 == 0 or any(h[0] > 82 for h in hits):
                    print("exponent", e, "shard", index, "distance classes", [h[:3] for h in hits], flush=True)
                hits = []
        if proc.wait():
            raise RuntimeError("native phase search failed")
    assert len(shards) == end and not hits
    return shards


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver", required=True, type=Path)
    cli.add_argument("--full", type=int, nargs="+")
    cli.add_argument("--end", type=int, default=255)
    args = cli.parse_args()
    solver = args.solver.resolve()
    classes = {}
    if args.full:
        assert 0 < args.end <= 255
        for e in args.full:
            for shard in stream(solver, e, args.end):
                for d, ad, n, phase in shard["hits"]:
                    entry = classes.setdefault((e,d,ad), [0,phase])
                    entry[0] += n
                    entry[1] = min(entry[1], phase)
        name = "block_verified_full_" + "_".join(map(str,args.full)) + ".json"
        step = 1
    else:
        step = 17
        raw = subprocess.check_output([str(solver)],text=True)
        for line in raw.splitlines():
            e, d, ad, n, *phase = map(int, line.split())
            classes[e,d,ad] = [n,phase]
        name = "block_verified.json"
    checked = []
    for (e,d,ad), (n,phase) in sorted(classes.items()):
        report, _ = enumerate_words(matrix(e, phase, step), 204)
        assert report["d"] == d and report["A_d"] == ad
        checked.append(dict(power=e, phase=phase, labelled=n, **report))
    (HERE / name).write_text(json.dumps(checked, indent=1) + "\n")
    print("verified", [(c["power"], c["d"], c["A_d"], c["labelled"]) for c in checked], flush=True)


if __name__ == "__main__":
    main()
