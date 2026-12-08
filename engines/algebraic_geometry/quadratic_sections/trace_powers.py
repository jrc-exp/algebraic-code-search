"""Search every 8- and 4-dimensional monomial trace pair on the 204-point domain."""
import argparse
import json
from pathlib import Path
import subprocess

from audit import HERE, enumerate_words
from run import EXP, LOG, combine, lanes, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", required=True, type=Path)
    args = parser.parse_args()
    orbits = {}
    for exponent in range(1, 255):
        orbit = {(exponent << j) % 255 for j in range(8)}
        if exponent == min(orbit):
            orbits[exponent] = len(orbit)
    # For an orbit of degree d, x^e lies in the subfield of size 2^d.
    cached = {}
    points = [x for x in range(1, 256) if LOG[x] % 5 != 4]
    domain = sum(1 << x for x in points)
    for e, degree in orbits.items():
        if degree in (4, 8):
            step = 255 // ((1 << degree) - 1)
            cached[e] = [sum(trace(EXP[(step*i + e*j) % 255], degree) << x for j, x in enumerate(EXP))
                         for i in range(degree)]
    families = [(e, f) for e in orbits if e != 1 and orbits[e] == 8 for f in orbits if orbits[f] == 4]
    requests = []
    for i, (e, f) in enumerate(families):
        rows = cached[1] + cached[e] + cached[f]
        requests.append("\n".join([f"{i} 20 1 6", *map(lanes, rows),
                                   " ".join(map(str, [0, *EXP[:5]])), f"0 204 81 0 0 {lanes(domain)}"]))
    answers = subprocess.run([str(args.solver.resolve())], input="\n".join(requests) + "\n",
                             text=True, check=True, stdout=subprocess.PIPE)
    witnesses = {}
    hits = []
    for line in answers.stdout.splitlines():
        i, case, msg, weight, exact = map(int, line.split())
        assert case == 0 and i not in witnesses and msg > 0
        e, f = families[i]
        rows = cached[1] + cached[e] + cached[f]
        assert (combine(rows, msg) & domain).bit_count() == weight and (weight > 81) == bool(exact)
        witnesses[i] = [e, f, msg, weight]
        if exact:
            matrix = [sum(((w >> x) & 1) << j for j, x in enumerate(points)) for w in rows]
            data, _ = enumerate_words(matrix, 204)
            assert data["d"] == weight
            hits.append(dict(powers=[e, f], **data))
    assert len(witnesses) == len(families)
    result = dict(threshold=82, cases=list(witnesses.values()), hits=hits)
    (HERE / "trace_powers.json").write_text(json.dumps(result, indent=1) + "\n")
    print(len(families), [(h["powers"], h["d"], h["A_d"]) for h in hits])


if __name__ == "__main__":
    main()
