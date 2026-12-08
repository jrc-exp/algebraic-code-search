"""Rebuild Gabor generator matrices and enumerate their row spaces without symmetry."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Powers of x modulo x^3+x+1. Multiplication uses log addition, independently
# of the polynomial-shift arithmetic in the search program.
POWERS = (1, 2, 4, 3, 6, 7, 5)


def times(a, b):
    if a and b:
        return POWERS[(POWERS.index(a) + POWERS.index(b)) % 7]
    return 0


def columns(seed):
    window = [(seed // 8**i) % 8 for i in range(7)]
    points = set()
    for shift in range(7):
        for frequency in range(7):
            col = [times(window[(i-shift) % 7], POWERS[i*frequency % 7]) for i in range(7)]
            pivot = next(x for x in col if x)
            reciprocal = POWERS[-POWERS.index(pivot) % 7]
            points.add(tuple(times(x, reciprocal) for x in col))
    return sorted(points)


def enumerate_words(matrix):
    n = len(matrix[0])
    lane = (1 << n) - 1
    # Store the three bit planes in a single Python integer. XOR adds whole
    # rows and OR across planes tests all coordinates for zero in parallel.
    multiples = []
    for row in matrix:
        scalings = []
        for s in range(8):
            symbols = [times(x,s) for x in row]
            scalings.append(sum(((x >> b) & 1) << (b*n+i)
                                for i,x in enumerate(symbols) for b in range(3)))
        multiples.append(scalings)
    spectrum = [0]*(n+1)
    spectrum[0] = 1
    best, witness = n+1, 0
    lower_rows = [0]
    for pivot, scalings in enumerate(multiples):
        for i, low in enumerate(lower_rows):
            word = low ^ scalings[1]
            wt = ((word | (word >> n) | (word >> (2*n))) & lane).bit_count()
            spectrum[wt] += 7
            if wt < best:
                best, witness = wt, 8**pivot+i
        if pivot+1 < len(matrix):
            lower_rows = [low ^ s for s in scalings for low in lower_rows]
    if spectrum[0] != 1 or sum(spectrum) != 8**len(matrix):
        raise ValueError("rank or enumerator failure")
    message = [(witness // 8**i) % 8 for i in range(len(matrix))]
    word = [0]*n
    for scalar, row in zip(message,matrix):
        word = [old ^ times(scalar,x) for old,x in zip(word,row)]
    assert sum(x != 0 for x in word) == best
    return dict(distance=best, minimum_words=spectrum[best], message=message,
                attaining_word=word, weight_enumerator={i:x for i,x in enumerate(spectrum) if x})


def main():
    output = []
    with (HERE / "census.csv").open() as source:
        for entry in csv.DictReader(source):
            seeds = [int(x) for x in [entry["window1"],entry["window2"],
                                        *entry["short_seeds"].split()] if int(x)]
            points = [col for seed in seeds for col in columns(seed)]
            if len(points) != int(entry["length"]) or len(set(points)) != len(points):
                raise ValueError("invalid column set")
            matrix = list(map(list,zip(*points)))
            checked = enumerate_words(matrix)
            if checked["distance"] != int(entry["distance"]):
                raise ValueError(f"distance mismatch for {seeds}")
            output.append(dict(n=len(points),k=len(matrix),seeds=seeds,
                               rows=["".join(map(str,r)) for r in matrix],**checked))
    (HERE / "verified.json").write_text(json.dumps(output,indent=1)+"\n", encoding="ascii")
    print(f"Verified {len(output)} generators by direct row-space enumeration.")
    root = HERE.parents[1]
    grassl = json.loads((root / "codetables_gf8.json").read_text())
    external = {}
    for line in (root / "external_floors_expanded_2026-12-06.txt").read_text().splitlines():
        q, n, k, d = line.split()
        if q == "GF8" and k == "7":
            external[int(n)] = int(d)

    # Take the best direct generator at each length. Puncture at the right
    # edge or repeat its first coordinate, then verify the actual word counts.
    parents = [r for r in output if r["distance"] >
               max(grassl[f"{r['n']},7"][0],external.get(r["n"],0))]
    best = {n:max((r for r in parents if r["n"] == n),key=lambda r:r["distance"])
            for n in {r["n"] for r in parents}}
    cells = []
    for n in range(7,131):
        floor = max(grassl[f"{n},7"][0],external.get(n,0))
        parent = max(best.values(),key=lambda r:r["distance"]-max(0,r["n"]-n))
        if parent["distance"]-max(0,parent["n"]-n) <= floor:
            continue
        rows = [row[:n] + row[0]*max(0,n-len(row)) for row in parent["rows"]]
        checked = enumerate_words([list(map(int,row)) for row in rows])
        assert checked["distance"] > floor
        cells.append(dict(n=n,k=7,parent_n=parent["n"],parent_seeds=parent["seeds"],
                          grassl=grassl[f"{n},7"][0],comparison_floor=floor,rows=rows,**checked))
    (HERE / "cells.json").write_text(json.dumps(cells,indent=1)+"\n",encoding="ascii")
    print(f"Verified {len(cells)} above-floor cells including the direct parents.")


if __name__ == "__main__":
    main()
