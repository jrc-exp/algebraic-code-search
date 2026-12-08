"""Skew-cyclic codes over GF(9): left ideals of R = GF(9)[x; a -> a^3]/(x^n - 1), n = 2*n'.

GF(9) = GF(3)[t]/(t^2 - t - 1); the element c0 + c1*t is the digit c0 + 3*c1 (the convention of the first
session's checkers fable_rows_check_gf9 / fable_rows_check_gf9_b, which prove the distances).
The centre of R is GF(3)[y]/(y^n' - 1), y = x^2.  Write n' = e*M with e a power of 3 and 3 not dividing M;
then y^n' - 1 = prod f_i^e and R = prod R_i, R_i ~ M_2(GF(3^deg f_i)[u]/(u^e)).  A left ideal of R_i has a
type (a_1 >= a_2), 0 <= a_j <= e, and adds deg(f_i)*(a_1 + a_2) to the dimension.  Two orthogonal rank-one
idempotents g_1, g_2 of each R_i come from a singular element a + t*x (norm equation N(t) = N(a)/y, as in
skewq.py), and   left ideal of type (a_1, a_2) = R * (u^(e-a_1) g_1 + u^(e-a_2) g_2) * unit.
Every code is closed under c -> (c_{n-1}^3, c_0^3, ..., c_{n-2}^3), which moves supports one place round.

usage:
  skew9.py info nlo nhi klo khi          components and reachable dimensions per length
  skew9.py pools n k out.txt [size=200] [seed=1] [full=1] [maxcombos=12]
        writes, for every type combination of dimension k (rank two only in components of degree <= full;
        a random maxcombos of them if there are more), pools of generators per component for deep9.exe
  skew9.py rows n out.txt digits          rows file (reduced echelon form) of the left ideal R*g, g = digits
  skew9.py selftest [seed]                brute-force checks of the construction on short lengths
"""
import itertools
import json
import math
import os
import random
import sys

import numpy as np

from make_jobs import berlekamp, pdivmod, pmul, psub

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


class Field9:
    q, m, p = 9, 2, 3

    def __init__(self):
        def mul(a, b):
            a0, a1, b0, b1 = a % 3, a // 3, b % 3, b // 3
            return (a0 * b0 + a1 * b1) % 3 + 3 * ((a0 * b1 + a1 * b0 + a1 * b1) % 3)  # t^2 = t + 1

        def add(a, b):
            return (a % 3 + b % 3) % 3 + 3 * ((a // 3 + b // 3) % 3)

        self.MUL = np.array([[mul(a, b) for b in range(9)] for a in range(9)], np.uint8)
        self.ADD = np.array([[add(a, b) for b in range(9)] for a in range(9)], np.uint8)
        self.NEG = np.array([next(b for b in range(9) if add(a, b) == 0) for a in range(9)], np.uint8)
        self.INV = np.array([0] + [next(b for b in range(1, 9) if mul(a, b) == 1) for a in range(1, 9)], np.uint8)
        self.FR = np.array([mul(a, mul(a, a)) for a in range(9)], np.uint8)  # Frobenius a -> a^3
        assert np.array_equal(self.FR[self.FR], np.arange(9))
        self.TH = [np.arange(9, dtype=np.uint8), self.FR]

    def add(self, a, b):
        return self.ADD[a, b]

    def sub(self, a, b):
        return self.ADD[a, self.NEG[b]]

    def mul(self, a, b):
        """Product in R: (sum a_i x^i)(sum b_j x^j) with x*c = c^3*x."""
        c = np.zeros(len(a), np.uint8)
        for i in np.nonzero(a)[0]:
            c = self.ADD[c, self.MUL[a[i]][np.roll(self.TH[i % 2][b], i)]]
        return c

    def power(self, a, e):
        r = None
        while e:
            if e & 1:
                r = a if r is None else self.mul(r, a)
            e >>= 1
            if e:
                a = self.mul(a, a)
        return r

    def rref(self, mat):
        mat = mat.copy()
        r = 0
        for c in range(mat.shape[1]):
            if r == mat.shape[0]:
                break
            nz = np.nonzero(mat[r:, c])[0]
            if len(nz) == 0:
                continue
            p = r + nz[0]
            if p != r:
                mat[[r, p]] = mat[[p, r]]
            mat[r] = self.MUL[self.INV[mat[r, c]]][mat[r]]
            f = mat[:, c].copy()
            f[r] = 0
            rows = np.nonzero(f)[0]
            if len(rows):
                mat[rows] = self.ADD[mat[rows], self.MUL[self.NEG[f[rows]][:, None], mat[r][None, :]]]
            r += 1
        return mat[:r]

    def shift(self, c):
        return np.roll(self.FR[c], 1)

    def shifts(self, g, k):
        rows = np.zeros((k, len(g)), np.uint8)
        cur = g
        for t in range(k):
            rows[t] = cur
            cur = self.shift(cur)
        return rows

    def left_ideal(self, g):
        return self.rref(self.shifts(g, len(g)))

    def central(self, poly, n):
        c = np.zeros(n, np.uint8)
        for j, v in enumerate(poly):
            c[(2 * j) % n] = (c[(2 * j) % n] + v) % 3
        return c


def pinv(a, f):
    """Inverse of a modulo f over GF(3)."""
    r0, r1, s0, s1 = f, pdivmod(a, f, 3)[1], [], [1]
    while r1:
        q, r2 = pdivmod(r0, r1, 3)
        r0, r1, s0, s1 = r1, r2, s1, psub(s0, pmul(q, s1, 3), 3)
    assert len(r0) == 1
    return pdivmod(pmul(s0, [pow(r0[0], -1, 3)], 3), f, 3)[1]


def split_length(n):
    assert n % 2 == 0
    np_ = n // 2
    e = 1
    while np_ % (3 * e) == 0:
        e *= 3
    return np_, e, np_ // e


class Component:
    pass


def setup(F, n, rng):
    np_, e, M = split_length(n)
    whole = [2] + [0] * (np_ - 1) + [1]  # y^n' - 1
    X = np.zeros(n, np.uint8)
    X[1] = 1
    comps = []
    for f in berlekamp([2] + [0] * (M - 1) + [1], 3):
        Fe = [1]
        for _ in range(e):
            Fe = pmul(Fe, f, 3)
        H = pdivmod(whole, Fe, 3)[0]
        eps_poly = pdivmod(pmul(H, pinv(H, Fe), 3), whole, 3)[1]
        c = Component()
        c.f, c.deg, c.e = f, len(f) - 1, e
        c.eps = F.central(eps_poly, n)
        assert np.array_equal(F.mul(c.eps, c.eps), c.eps)
        c.u = F.mul(F.central(f, n), c.eps)
        Q = 3 ** c.deg
        c.Q = Q
        c.N = 3 * (Q * Q - 1)
        yinv = F.mul(F.central([0] * (np_ - 1) + [1], n), c.eps)
        Mp = Q - 1
        while Mp % 2 == 0:
            Mp //= 2
        E = pow(2, -1, Mp) if Mp > 1 else 0

        def pw(a, ex, c=c):
            return F.power(a, ex) if ex else c.eps

        def stable(r, c=c):
            f1 = F.power(F.power(r, c.N), c.e)
            assert np.array_equal(F.mul(f1, f1), f1)
            return f1

        def rank(g, c=c):
            d = len(F.left_ideal(g))
            assert d % (c.deg * c.e) == 0, (d, c.deg, c.e)
            return d // (c.deg * c.e)

        def rand_L(c=c):
            s = np.zeros(n, np.uint8)
            s[::2] = [rng.randrange(9) for _ in range(np_)]
            s = F.mul(s, c.eps)
            nrm = F.mul(s, F.FR[s])  # s * tau(s); s is a polynomial in y, so tau acts on coefficients only
            if not np.array_equal(pw(nrm, (Q - 1) * c.e), c.eps):
                return None
            return s, nrm

        def rank_one(c=c):
            while True:
                a, s = rand_L(), rand_L()
                if a is None or s is None:
                    continue
                # reduced norm of a + t*x is N(a) - N(t)*y; want N(t) = N(a)/y mod u, t = s*w, w^2 = N(a)/(y*N(s))
                z = F.mul(F.mul(a[1], yinv), pw(s[1], (Q - 1) * c.e - 1))
                if not np.array_equal(pw(z, Mp * c.e), c.eps):
                    continue
                t = F.mul(s[0], pw(z, E))
                P = stable(F.add(a[0], F.mul(t, X)))
                if not P.any() or rank(P) != 1:
                    continue
                g = F.sub(c.eps, P)
                if rank(g) == 1:
                    return g

        g1 = rank_one()
        c.g = [g1, F.sub(c.eps, g1)]
        assert not F.mul(c.g[0], c.g[1]).any() and not F.mul(c.g[1], c.g[0]).any()
        assert all(rank(g) == 1 for g in c.g)
        c.upow = [c.eps]
        for _ in range(e):
            c.upow.append(F.mul(c.upow[-1], c.u))
        assert not c.upow[e].any() and (e == 1 or c.upow[e - 1].any())
        comps.append(c)
    total = np.zeros(n, np.uint8)
    for c in comps:
        total = F.add(total, c.eps)
    one = np.zeros(n, np.uint8)
    one[0] = 1
    assert np.array_equal(total, one)
    return comps


def type_dim(c, t):
    return c.deg * sum(t)


def generator(F, c, t, rng, n):
    """A generator of a random left ideal of type t in component c (None if the random unit failed)."""
    d = np.zeros(n, np.uint8)
    for a, gj in zip(t, c.g):
        if a:
            d = F.add(d, F.mul(c.upow[c.e - a], gj))
    q = np.array([rng.randrange(9) for _ in range(n)], np.uint8)
    h = F.mul(d, q)
    return h


def pool(F, c, t, rng, n, size):
    """Up to `size` generators of pairwise different left ideals of type t in component c."""
    want = type_dim(c, t)
    seen, out, tries, stale = set(), [], 0, 0
    while len(out) < size and tries < 30 * size and stale < 150:  # stale: the type has few ideals, all found
        tries += 1
        h = generator(F, c, t, rng, n)
        J = F.left_ideal(h)
        if len(J) != want:
            continue
        key = J.tobytes()
        if key in seen and size > 16:   # small pools feed the central mixing, which needs no distinct ideals
            stale += 1
            continue
        stale = 0
        seen.add(key)
        out.append(h)
    return out


def types_for(comps, k, full):
    """Type combinations of total dimension k; rank two (a_2 > 0) only in components of degree <= full."""
    e = comps[0].e
    per = []
    for c in comps:
        opts = [(a1, a2) for a1 in range(e, -1, -1) for a2 in range(a1, -1, -1) if a2 == 0 or c.deg <= full]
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


def digits(v):
    return ''.join(map(str, v))


def write_rows(path, rows):
    with open(path, 'w') as fh:
        fh.write('\n'.join(digits(r) for r in rows) + '\n')


def cmd_info(argv):
    nlo, nhi, klo, khi = map(int, argv[:4])
    for n in range(nlo, nhi + 1, 2):
        np_, e, M = split_length(n)
        degs = sorted(len(f) - 1 for f in berlekamp([2] + [0] * (M - 1) + [1], 3))
        sums = {0}
        for d in degs:
            sums = {s + d * a for s in sums for a in range(e + 1) if s + d * a <= khi}
        print(f'n={n} e={e} degrees={degs} rank-one dimensions={sorted(s for s in sums if s >= klo)}')


def cmd_pools(argv):
    n, k, out = int(argv[0]), int(argv[1]), argv[2]
    size = int(argv[3]) if len(argv) > 3 else 200
    seed = int(argv[4]) if len(argv) > 4 else 1
    full = int(argv[5]) if len(argv) > 5 else 1
    maxcombos = int(argv[6]) if len(argv) > 6 else 12
    part = argv[7] if len(argv) > 7 else 'all'
    rng = random.Random(seed)
    F = Field9()
    comps = setup(F, n, rng)
    if part == 'plus':
        # keep the components that divide x^(n/2) + 1: a left ideal inside them is {(-c | c)}, the doubling
        # of a skew-NEGAcyclic code of length n/2 (so its distance is exactly twice that code's)
        assert n % 4 == 0
        xh = np.zeros(n, np.uint8)
        xh[n // 2] = 1
        comps = [c for c in comps if not F.add(F.mul(xh, c.eps), c.eps).any()]
    combos = types_for(comps, k, full)
    if len(combos) > maxcombos:
        # keep the combinations nearest to "free of rank one in every component" (exponents 0 or e, no whole
        # component): measured on n = 36 and 54, only those reach the table value
        e = comps[0].e
        def defect(combo):
            return sum(c.deg * (sum(min(a, e - a) for a in t) + (3 * e if t[1] == e else 0)) for c, t in zip(comps, combo))
        rng.shuffle(combos)
        combos.sort(key=defect)
        combos = combos[:maxcombos]
    print(f'n={n} k={k}: components (degree, e) = {[(c.deg, c.e) for c in comps]}; {len(combos)} type combinations', flush=True)
    cache = {}
    with open(out, 'w') as fh:
        fh.write(f'{n} {k} {len(combos)}\n')
        for combo in combos:
            used = [(ci, t) for ci, t in enumerate(combo) if any(t)]
            fh.write(f'combo {len(used)} ' + ';'.join(f'{comps[ci].deg}:{t[0]}{t[1]}' for ci, t in used) + '\n')
            for ci, t in used:
                if (ci, t) not in cache:
                    cache[(ci, t)] = pool(F, comps[ci], t, rng, n, size)
                gens = cache[(ci, t)]
                fh.write(f'{len(gens)}\n')
                for h in gens:
                    fh.write(digits(h) + '\n')
    print(f'wrote {out}: pools ' + ', '.join(f'deg{comps[ci].deg}{t}x{len(v)}' for (ci, t), v in sorted(cache.items())), flush=True)


def cmd_rows(argv):
    n, out, g = int(argv[0]), argv[1], argv[2]
    F = Field9()
    v = np.array([int(ch) for ch in g], np.uint8)
    assert len(v) == n
    rows = F.left_ideal(v)
    write_rows(out, rows)
    k = len(rows)
    lead = [int(np.nonzero(r)[0][0]) for r in rows]
    print(f'[{n},{k}] rows -> {out}; first k positions are an information set: {lead == list(range(k))}')


def cmd_selftest(argv):
    seed = int(argv[0]) if argv else 1
    rng = random.Random(seed)
    F = Field9()
    checked = 0
    for n in (4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 26, 36):
        comps = setup(F, n, rng)
        np_, e, M = split_length(n)
        assert sum(2 * c.deg * c.e for c in comps) == n
        for trial in range(6):
            combo = tuple(rng.choice([(a1, a2) for a1 in range(e + 1) for a2 in range(a1 + 1)]) for _ in comps)
            k = sum(type_dim(c, t) for c, t in zip(comps, combo))
            if k == 0 or k == n:
                continue
            g = np.zeros(n, np.uint8)
            ok = True
            for c, t in zip(comps, combo):
                if any(t):
                    for _ in range(200):
                        h = generator(F, c, t, rng, n)
                        if len(F.left_ideal(h)) == type_dim(c, t):
                            break
                    else:
                        ok = False
                    g = F.add(g, h)
            assert ok
            J = F.left_ideal(g)
            assert len(J) == k, (n, combo, len(J), k)
            S = F.shifts(g, k)  # the first k twisted shifts of a generator are a basis
            assert len(F.rref(S)) == k
            for r in J:  # closure under the twisted shift
                assert len(F.rref(np.vstack([J, F.shift(r)[None, :]]))) == k
            checked += 1
    print(f'selftest ok: {checked} ideals at 12 lengths have the predicted dimension, a shift basis and twisted-shift closure')


if __name__ == '__main__':
    {'info': cmd_info, 'pools': cmd_pools, 'rows': cmd_rows, 'selftest': cmd_selftest}[sys.argv[1]](sys.argv[2:])
