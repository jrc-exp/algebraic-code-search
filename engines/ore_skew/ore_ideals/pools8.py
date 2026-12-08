"""pools8.py -- pool files for deep8.exe (skew-cyclic codes over GF(8), deep sampling).

  pools8.py pools n k out.txt [extra=3] [seed=1] [full=99] [maxcombos=12]
      One block per type combination of total dimension k: rank <= 1 in every component, rank two only
      in components of degree <= full, never rank three (a whole component contains light cyclic words).
      Each part holds J = 3*rank + extra generators d*q_j of ideals of that type, all with the same d.
      deep8 (mix mode) takes a random central combination of them, which reaches every ideal of the type.
  pools8.py rows n out.txt digits
      rows of the left ideal R*g (reduced echelon form) for a generator printed by deep8
  pools8.py info nlo nhi klo khi [full=99]
      number of type combinations per (n, k)
"""
import itertools
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import skewq  # noqa: E402


def types_for(comps, k, full):
    e = comps[0].e
    per = []
    for c in comps:
        opts = [(a1, a2, 0) for a1 in range(e, -1, -1) for a2 in range(a1, -1, -1) if a2 == 0 or c.deg <= full]
        if os.environ.get('POOLS8_RANK3'):
            # rank three as well (needed for rates above 2/3).  A component used in full contains the words of a
            # cyclic code of length n/3 spread over one residue class mod 3, so this only suits small distances.
            opts += [(a1, a2, a3) for a1 in range(e, -1, -1) for a2 in range(a1, -1, -1) for a3 in range(a2, 0, -1)
                     if c.deg <= full]
        per.append([(t, c.deg * sum(t)) for t in opts])
    out = []

    def rec(i, left, acc):
        if i == len(per):
            if left == 0:
                out.append(tuple(acc))
            return
        for t, d in per[i]:
            if d <= left:
                rec(i + 1, left - d, acc + [t])
    rec(0, k, [])
    return out


def degree_types(q, n, k, full):
    """Same count without building the components (degrees only)."""
    e, degs = skewq.factor_degrees(q, n)

    class C:
        pass
    comps = []
    for d in degs:
        c = C()
        c.deg, c.e = d, e
        comps.append(c)
    return e, degs, types_for(comps, k, full)


def base_and_pool(F, c, t, rng, n, count):
    d = np.zeros(n, np.uint8)
    for a, gj in zip(t, c.g):
        if a:
            d ^= F.mul(c.upow[c.e - a], gj)
    want = c.deg * sum(t)
    out, tries = [], 0
    while len(out) < count and tries < 40 * count:
        tries += 1
        q = np.array([rng.randrange(F.q) for _ in range(n)], np.uint8)
        h = F.mul(d, q)
        if len(F.left_ideal(h)) == want:
            out.append(h)
    return out


def digits(v):
    return ''.join(map(str, v))


def cmd_pools(argv):
    n, k, out = int(argv[0]), int(argv[1]), argv[2]
    extra = int(argv[3]) if len(argv) > 3 else 3
    seed = int(argv[4]) if len(argv) > 4 else 1
    full = int(argv[5]) if len(argv) > 5 else 99
    maxcombos = int(argv[6]) if len(argv) > 6 else 12
    rng = random.Random(seed)
    F = skewq.Field(8)
    comps = skewq.setup(F, n, rng)
    combos = types_for(comps, k, full)
    if len(combos) > maxcombos:
        # keep the combinations nearest to "free" (exponents 0 or e); see skew9.py
        e = comps[0].e
        def defect(combo):
            return sum(c.deg * sum(min(a, e - a) for a in t) for c, t in zip(comps, combo))
        rng.shuffle(combos)
        combos.sort(key=defect)
        combos = combos[:maxcombos]
    cache, blocks = {}, []
    for combo in combos:
        used = [(ci, t) for ci, t in enumerate(combo) if any(t)]
        for ci, t in used:
            if (ci, t) not in cache:
                rank = sum(1 for a in t if a)
                cache[(ci, t)] = base_and_pool(F, comps[ci], t, rng, n, 3 * rank + extra)
        if all(cache[(ci, t)] for ci, t in used):
            blocks.append(used)
    nl = chr(10)
    with open(out, 'w') as fh:
        fh.write(f'{n} {k} {len(blocks)}' + nl)
        for used in blocks:
            fh.write(f'combo {len(used)} ' + ';'.join(f'{comps[ci].deg}:{t[0]}{t[1]}{t[2]}' for ci, t in used) + nl)
            for ci, t in used:
                gens = cache[(ci, t)]
                fh.write(f'{len(gens)}' + nl)
                for h in gens:
                    fh.write(digits(h) + nl)
    print(f'n={n} k={k}: components (degree, e) = {[(c.deg, c.e) for c in comps]}; {len(blocks)} type combinations -> {out}', flush=True)


def cmd_rows(argv):
    n, out, g = int(argv[0]), argv[1], argv[2]
    F = skewq.Field(8)
    rows = F.left_ideal(np.array([int(ch) for ch in g], np.uint8))
    assert len(g) == n
    skewq.write_rows(out, rows)
    print(f'{len(rows)} rows of length {n} -> {out}')


def cmd_info(argv):
    nlo, nhi, klo, khi = map(int, argv[:4])
    full = int(argv[4]) if len(argv) > 4 else 99
    for n in range(nlo, nhi + 1):
        if n % 3:
            continue
        line = []
        for k in range(klo, khi + 1):
            e, degs, combos = degree_types(8, n, k, full)
            if combos:
                line.append(f'{k}:{len(combos)}')
        e, degs = skewq.factor_degrees(8, n)
        print(f'n={n} e={e} degrees={degs}: ' + ' '.join(line))


if __name__ == '__main__':
    {'pools': cmd_pools, 'rows': cmd_rows, 'info': cmd_info}[sys.argv[1]](sys.argv[2:])
