#!/usr/bin/env python3
"""
Abelian-code probe: ideals of F_q[G] for G = C_a1 x C_a2 (x C_a3), a1 | a2 | a3, gcd(|G|, q) = 1.

Why: Yu, Chen et al. (arXiv 2608.18664) took ternary and quaternary records from ideals of
F_3[C13 x C13] (n=169) and a group of order 75 over GF(4), dimensions 15-24. Those are two groups.
Every ideal is a sum of minimal ideals, one per orbit of q on the character group, so for a small
dimension k the ideals of one group are a finite list. This enumerates them.

For each group and each k:
  1. list the q-orbits on characters (sizes = dimensions of the minimal ideals);
  2. list every orbit subset of total size k, up to the automorphisms of G that are cheap to
     write down (unit scalings of each factor and transvections between factors);
  3. build each code from traces, compute the exact minimum distance, compare with the floors;
  4. Construction X on nested pairs S < T that differ by one orbit, as a lower bound only
     (flagged "X-bound": needs a real matrix and a check before it counts).

Floors: Grassl tables and the current public comparison in external_floors_2026.txt.
Run from the repo root:
    python abelian_probe.py --q 3 --nmin 100 --out <folder>
    python abelian_probe.py --q 3 --group 13,13 --kmin 12 --kmax 16 --out <folder>
"""
import argparse
import itertools
import json
import math
import os
import random
import time

import numpy as np

import uplift_scan as us

NMAX = {3: 243, 4: 256, 5: 130, 7: 100}


class Field:
    """GF(p^m): exp table of coefficient vectors for a primitive element."""

    def __init__(self, p, m):
        self.p, self.m, self.Q = p, m, p ** m
        Q = self.Q
        for low in range(1, Q):
            red = [(low // p ** i) % p for i in range(m)]
            if red[0] == 0:
                continue
            v = [1] + [0] * (m - 1) if m > 1 else [1]
            table = []
            ok = True
            for step in range(Q - 1):
                table.append(v)
                top = v[-1]
                v = [(a + top * b) % p for a, b in zip([0] + v[:-1], red)]
                if v[0] == 1 and not any(v[1:]) and step < Q - 2:
                    ok = False
                    break
            if ok and v[0] == 1 and not any(v[1:]):
                self.exp = np.array(table, dtype=np.int64)
                return
        raise RuntimeError("no primitive polynomial found")

    def code(self, vecs):
        return (vecs * (self.p ** np.arange(self.m))).sum(axis=-1)


def order(a, q):
    t, x = 1, q % a
    while x != 1:
        x = x * q % a
        t += 1
    return t


def units(a):
    return [u for u in range(2, a) if math.gcd(u, a) == 1]


class Group:
    def __init__(self, q, factors):
        self.q, self.a = q, list(factors)
        self.n = int(np.prod(self.a))
        self.E = self.a[-1]
        p = next(pp for pp in (2, 3, 5, 7) if q % pp == 0)
        e = round(math.log(q, p))
        self.t = order(self.E, q) if self.E > 1 else 1
        self.F = Field(p, e * self.t)
        Q = self.F.Q
        # symbol of each subfield element
        self.sym = np.full(Q, 255, dtype=np.uint8)
        self.sym[0] = 0
        g = (Q - 1) // (q - 1)
        if e == 1:
            for j in range(1, q):
                self.sym[j] = j
        else:  # q = 4: 1, w, w^2 -> 1, 2, 3 (matches uplift_scan.MUL4)
            for j in range(q - 1):
                self.sym[int(self.F.code(self.F.exp[j * g]))] = j + 1
        self.chars = np.array(list(itertools.product(*[range(a) for a in self.a])), dtype=np.int64)
        self.index = {tuple(c): i for i, c in enumerate(self.chars)}
        orb = -np.ones(self.n, dtype=np.int64)
        self.reps, self.sizes = [], []
        for i in range(self.n):
            if orb[i] >= 0:
                continue
            c, size = self.chars[i].copy(), 0
            while orb[self.index[tuple(c)]] < 0:
                orb[self.index[tuple(c)]] = len(self.reps)
                c = (c * q) % self.a
                size += 1
            self.reps.append(i)
            self.sizes.append(size)
        self.orb = orb
        self.blocks = {}
        # automorphism generators as permutations of the orbits
        gens = []
        r = len(self.a)
        for l in range(r):
            for u in units(self.a[l]):
                def f(c, l=l, u=u):
                    c = c.copy(); c[l] = c[l] * u % self.a[l]; return c
                gens.append(f)
            for j in range(r):
                if j != l:
                    mult = self.a[l] // math.gcd(self.a[l], self.a[j])
                    def f(c, l=l, j=j, mult=mult):
                        c = c.copy(); c[l] = (c[l] + mult * c[j]) % self.a[l]; return c
                    gens.append(f)
        perms = set()
        for f in gens:
            perm = tuple(int(orb[self.index[tuple(f(self.chars[rep]))]]) for rep in self.reps)
            if perm != tuple(range(len(self.reps))):
                perms.add(perm)
        self.perms = [np.array(pm) for pm in perms]

    def block(self, o):
        """d x n generator of the minimal ideal of orbit o (d = orbit size)."""
        if o in self.blocks:
            return self.blocks[o]
        q, Q, d = self.q, self.F.Q, self.sizes[o]
        i = self.chars[self.reps[o]]
        cx = (self.chars * (i * (self.E // np.array(self.a)))).sum(axis=1) % self.E  # exponent of zeta at each x
        base = cx * ((Q - 1) // self.E)
        step = (Q - 1) // (q ** d - 1)
        rows = np.zeros((d, self.n), dtype=np.uint8)
        for s in range(d):
            ex = (base + s * step) % (Q - 1)
            acc = np.zeros((self.n, self.F.m), dtype=np.int64)
            for u in range(d):
                acc += self.F.exp[(ex * pow(q, u, Q - 1)) % (Q - 1)]
            symbols = self.sym[self.F.code(acc % self.F.p)]
            assert symbols.max() < 255, "trace left the base field"
            rows[s] = symbols
        self.blocks[o] = rows
        return rows

    def matrix(self, subset):
        return np.vstack([self.block(o) for o in subset])


def subsets_of_dim(sizes, k, limit):
    """All orbit subsets of total size k (None if more than limit)."""
    order_ = sorted(range(len(sizes)), key=lambda o: (sizes[o], o))
    ways = [1] + [0] * k
    for o in order_:
        for s in range(k, sizes[o] - 1, -1):
            ways[s] += ways[s - sizes[o]]
    if ways[k] == 0:
        return [], 0
    if ways[k] > limit:
        return None, ways[k]
    out = []

    def rec(pos, left, cur):
        if left == 0:
            out.append(tuple(sorted(cur)))
            return
        for p in range(pos, len(order_)):
            sz = sizes[order_[p]]
            if sz <= left:
                cur.append(order_[p])
                rec(p + 1, left - sz, cur)
                cur.pop()

    rec(0, k, [])
    return out, ways[k]


def classes(G, subs):
    """Union-find over the automorphism generators; returns {subset: root} and the roots."""
    idx = {s: i for i, s in enumerate(subs)}
    parent = list(range(len(subs)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for s, i in idx.items():
        arr = np.array(s)
        for pm in G.perms:
            j = idx[tuple(sorted(pm[arr].tolist()))]
            a, b = find(i), find(j)
            if a != b:
                parent[max(a, b)] = min(a, b)
    root = {s: subs[find(i)] for s, i in idx.items()}
    return root, sorted(set(root.values()))


def load_floors():
    floor = us.load_tables()
    grassl = {}
    for q in us.QS:
        for key, v in json.load(open(f"codetables_gf{q}.json", encoding="utf-8")).items():
            n, k = map(int, key.split(","))
            grassl[(q, n, k)] = v[0]
    name = "external_floors_2026.txt"
    if os.path.exists(name):
        for line in open(name):
            p = line.split()
            key = (int(p[0][2:]), int(p[1]), int(p[2]))
            if key in floor:
                floor[key] = max(floor[key], int(p[3]))
    return floor, grassl


def group_list(q, nmin, nmax, qmax):
    p = next(pp for pp in (2, 3, 5, 7) if q % pp == 0)
    out = []
    for a2 in range(2, nmax + 1):
        if a2 % p == 0:
            continue
        for a1 in range(2, a2 + 1):
            if a2 % a1:
                continue
            if nmin <= a1 * a2 <= nmax:
                out.append((a1, a2))
            for a0 in range(2, a1 + 1):
                if a1 % a0 == 0 and nmin <= a0 * a1 * a2 <= nmax:
                    out.append((a0, a1, a2))
    out = [g for g in out if q ** order(g[-1], q) <= qmax]
    return sorted(out, key=lambda g: (int(np.prod(g)), g))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", type=int, required=True)
    ap.add_argument("--group", action="append", default=[], help="a1,a2[,a3]; repeatable. Default: all in range")
    ap.add_argument("--nmin", type=int, default=60)
    ap.add_argument("--nmax", type=int, default=0)
    ap.add_argument("--kmin", type=int, default=6)
    ap.add_argument("--kmax", type=int, default=0)
    ap.add_argument("--max-size", type=float, default=5e7, help="skip k with q^k above this")
    ap.add_argument("--subset-limit", type=int, default=400_000, help="enumerate all subsets up to this many, else sample")
    ap.add_argument("--cap", type=int, default=300, help="classes evaluated per (group, k)")
    ap.add_argument("--k-seconds", type=float, default=240, help="time budget per (group, k)")
    ap.add_argument("--field-max", type=int, default=70_000, help="largest splitting field q^t handled")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    q = args.q
    rng = random.Random(1)
    floor, grassl = load_floors()
    kmax = args.kmax or int(math.log(args.max_size, q))
    groups = [tuple(int(x) for x in g.split(",")) for g in args.group] or \
        group_list(q, args.nmin, args.nmax or NMAX[q], args.field_max)
    os.makedirs(args.out, exist_ok=True)
    kept = []  # hits and ties with their matrices
    print(f"GF({q}): {len(groups)} groups, k = {args.kmin}..{kmax}", flush=True)
    for factors in groups:
        t0 = time.time()
        G = Group(q, factors)
        n = G.n
        hist = {}
        for s in G.sizes:
            hist[s] = hist.get(s, 0) + 1
        name = "x".join(map(str, factors))
        print(f"\n== C{name}  n={n}  orbits by size {dict(sorted(hist.items()))}  "
              f"automorphism generators {len(G.perms)}  ({time.time() - t0:.1f}s)", flush=True)
        dval, rootmap = {}, {}
        for k in range(args.kmin, kmax + 1):
            if (q, n, k) not in floor:
                continue
            subs, total = subsets_of_dim(G.sizes, k, args.subset_limit)
            if total == 0:
                continue
            if subs is None:
                order_ = list(range(len(G.sizes)))
                seen = set()
                for _ in range(args.cap * 40):
                    rng.shuffle(order_)
                    cur, left = [], k
                    for o in order_:
                        if G.sizes[o] <= left:
                            cur.append(o); left -= G.sizes[o]
                    if left == 0:
                        seen.add(tuple(sorted(cur)))
                    if len(seen) >= args.cap:
                        break
                reps, exhaustive, ncls = sorted(seen), False, None
            else:
                root, reps = classes(G, subs)
                rootmap[k] = root
                ncls, exhaustive = len(reps), len(reps) <= args.cap
                if not exhaustive:
                    reps = rng.sample(reps, args.cap)
            tk = time.time()
            best, nbest, done = 0, 0, 0
            for S in reps:
                if time.time() - tk > args.k_seconds:
                    exhaustive = False
                    break
                M = G.matrix(S)
                d, idx, w = us.low_weight_words(q, M, slack=0)
                done += 1
                dval[(k, S)] = d
                if d > best:
                    best, nbest = d, 0
                if d == best:
                    nbest += 1
                fl = floor[(q, n, k)]
                if d >= fl:
                    ad = int((w == d).sum()) * (q - 1)
                    kind = "HIT" if d > fl else "tie"
                    kept.append({"q": q, "n": n, "k": k, "d": d, "A_d": ad, "kind": kind, "floor": fl,
                                 "grassl": grassl[(q, n, k)], "rows": us.rows_str(M),
                                 "desc": f"abelian code in F_{q}[C{name}], orbits {list(S)}"})
                    if kind == "HIT":
                        print(f"   *** HIT [{n},{k},{d}]_{q} floor {fl} (Grassl {grassl[(q, n, k)]}) A_d={ad} orbits {list(S)}", flush=True)
            fl = floor[(q, n, k)]
            scope = "all" if exhaustive else "part"
            flag = "  <-- HIT" if best > fl else ("  tie" if best == fl else "")
            print(f"   k={k:2d}: {total} subsets, {ncls if ncls is not None else '?'} classes, {done} computed ({scope}) "
                  f"| best d={best} x{nbest} | floor {fl} | {time.time() - tk:.0f}s{flag}", flush=True)
        # Construction X bounds on pairs that differ by one orbit
        for (K, T), d2 in dval.items():
            for o in T:
                r = G.sizes[o]
                S = tuple(x for x in T if x != o)
                Sr = rootmap.get(K - r, {}).get(S)
                d1 = dval.get((K - r, Sr)) if Sr is not None else None
                if d1 is None or d1 <= d2:
                    continue
                for tl in range(r, r + 40):
                    delta = grassl.get((q, tl, r))
                    if delta is None:
                        break
                    dx = min(d1, d2 + delta)
                    fl = floor.get((q, n + tl, K))
                    if fl is not None and dx > fl:
                        print(f"   *** X-bound [{n + tl},{K},>={dx}]_{q} floor {fl}: big {list(T)} d={d2}, "
                              f"small {list(Sr)} d={d1}, tail [{tl},{r},{delta}]", flush=True)
                        kept.append({"q": q, "n": n + tl, "k": K, "d": dx, "kind": "X-bound", "floor": fl,
                                     "desc": f"Construction X in F_{q}[C{name}]: big {list(T)}, small class {list(Sr)}, removed orbit {o}, tail [{tl},{r},{delta}]"})
                    if d2 + delta >= d1:
                        break
        json.dump(kept, open(os.path.join(args.out, f"abelian_kept_gf{q}.json"), "w"), indent=0)
    hits = [r for r in kept if r["kind"] != "tie"]
    print(f"\nGF({q}) done: {len(hits)} hits or X-bounds, {sum(r['kind'] == 'tie' for r in kept)} ties kept", flush=True)


if __name__ == "__main__":
    main()
