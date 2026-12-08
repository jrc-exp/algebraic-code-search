"""Optimize short sign-code tails for the inversion parents and verify their descendants."""
import argparse
import itertools
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from audit import HERE, ROOT, enumerate_words, shorten
from compare import consequences, local_records
from extend import space


def parent_variants(c):
    rows = [int(s[::-1], 2) for s in c["rows"]]
    base, shifts = space(rows[:16]), space(rows[16:])
    costs = [min((x ^ y).bit_count() for x in (base if y else base[1:])) for y in shifts]
    r = len(rows)-16
    for t in range(1 << r):
        best = -1
        tail = ()
        for cols in itertools.combinations_with_replacement(range(1, 1 << r), t):
            d = min(cost + sum((v & s).bit_count() % 2 for v in cols) for s, cost in enumerate(costs))
            if d > best:
                best, tail = d, cols
            if d == costs[0]:
                break
        matrix = rows[:16] + [w | (sum(((v >> j) & 1) << i for i,v in enumerate(tail)) << c["n"])
                              for j,w in enumerate(rows[16:])]
        recipe = dict(parent=[c["n"],c["k"],c["d"]],coset_distances=costs,tail=tail,parity=False)
        yield (c["n"]+t, c["k"], best, matrix, recipe)
        if best % 2:
            n = c["n"]+t
            yield (n+1, c["k"], best+1, [w | ((w.bit_count()%2)<<n) for w in matrix],
                   dict(recipe,parity=True))
        if best == costs[0]:
            return
    raise ValueError("simplex suffix did not reach the core distance")


def certify(seeds, checker, earlier, output):
    grassl = {tuple(map(int,k.split(","))):v[0] for k,v in json.loads((ROOT/"codetables_gf2.json").read_text()).items()}
    previous = set()
    local = local_records()
    for name in earlier:
        for c in json.loads((HERE/name).read_text())["cells"]:
            local.append((c["n"],c["k"],c["d"]))
            previous.add((c["n"],c["k"]))
    cells = []
    for (n,k), published in sorted(grassl.items()):
        eligible = [s for s in seeds if s[1] >= k]
        if not eligible:
            continue
        def guarantee(s):
            return s[2] - max(0,s[0]-(s[1]-k)-n)
        s = max(eligible,key=lambda s:(guarantee(s),-abs(n-s[0]),s[1]==k))
        d = guarantee(s)
        if d <= published or d <= consequences(local,n,k):
            continue
        length, dimension, _, rows, recipe = s
        for _ in range(dimension-k):
            rows = shorten(rows)
            length -= 1
        repeats = max(0,n-length)
        matrix = [(w & ((1<<n)-1)) | (((1<<repeats)-1)*(w&1)<<length) for w in rows]
        data, _ = enumerate_words(matrix,n)
        assert data["d"] >= d
        cells.append(dict(**data, construction=recipe, shorten=dimension-k, puncture=max(0,length-n),
                          repeat=repeats, earlier_cell=(n,k) in previous))
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"rows.txt"
        lines = []
        for c in cells:
            lines += [f"{c['n']} {c['k']} {c['d']} {c['A_d']}",*c["rows"]]
        path.write_text("\n".join(lines)+"\n",encoding="ascii")
        checked=subprocess.check_output([str(checker.resolve()),str(path)],text=True)
        assert f"ALL {len(cells)} CODES INDEPENDENTLY VERIFIED" in checked
    data = dict(seeds=[dict(n=n,k=k,d=d,**recipe) for n,k,d,_,recipe in seeds], cells=cells,
                independent_verification=checked.strip().splitlines())
    (HERE/output).write_text(json.dumps(data,indent=1)+"\n")
    print([(c["n"],c["k"],c["d"]) for c in cells],flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checker",type=Path,required=True)
    args = cli.parse_args()
    parents = json.loads((HERE/"outer_127.json").read_text())["cells"]
    seeds = [v for c in parents for v in parent_variants(c)]
    certify(seeds,args.checker,("matrices.json","extensions.json"),"inversion_cells.json")


if __name__=="__main__":
    main()
