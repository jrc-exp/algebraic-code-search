"""Skew-cyclic codes over GF(4) or GF(8) at any length n = m*n' (m = 2 for GF(4), m = 3 for GF(8)).

The same construction as skew_rr.py, with the field as a parameter.
R = GF(q)[x; a -> a^2]/(x^n - 1), q = 2^m.  Its centre is GF(2)[y]/(y^n' - 1), y = x^m.  Write n' = e*M with
M odd and e a power of 2; then y^n' - 1 = prod f_i^e over the irreducible factors f_i of y^M - 1, and
    R = prod R_i,   R_i = R/(f_i^e) ~ M_m(A_i),   A_i = GF(2^deg f_i)[u]/(u^e).
A left ideal of R_i is a submodule of A_i^m; it has a type (a_1 >= ... >= a_m), 0 <= a_j <= e, and adds
deg(f_i)*(a_1 + ... + a_m) to the dimension.  Orthogonal primitive idempotents g_1..g_m of each R_i are found
from singular elements a + t*x (a norm equation, see setup), and
    left ideal of type (a_1..a_m)  =  R * (sum_j u^(e-a_j) g_j) * unit.
Every code is closed under the twisted shift c -> (c_{n-1}^2, c_0^2, ..., c_{n-2}^2), which moves supports
one place round, so the staircase provers (stair4/skew_verify4, stair8/skew_verify2) apply.

usage:
  skewq.py info q nlo nhi klo khi
      per length: component degrees, multiplicity e, and the dimensions in [klo,khi] reachable with rank
      at most one in every component (the good types)
  skewq.py sample q n k trials rounds seed [rmax=1] [keep=3] [target=table+1] [probe=0] [prefix=sq]
      samples codes of dimension k, estimates the distance by staged ISD (an UPPER bound), writes the best
      to <prefix><q>_<n>_<k>_<i>.txt
  skewq.py map q nlo nhi klo khi trials rounds seed [gain=1]
      for every length and reachable dimension: sample `trials` codes of rank <= 1 types, report cells
      whose staged estimate is at least table + gain, and keep the best code of each such cell
"""
import itertools
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile

import numpy as np

from make_jobs import berlekamp, pdivmod, pmul, padd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


class Field:
    def __init__(self, q):
        self.q = q
        self.m = {4: 2, 8: 3}[q]
        red = {4: 0b111, 8: 0b1011}[q]
        m = self.m
        self.MUL = np.zeros((q, q), np.uint8)
        for a in range(q):
            for b in range(q):
                r = 0
                for i in range(m):
                    if (b >> i) & 1:
                        r ^= a << i
                for s in range(2 * m - 2, m - 1, -1):
                    if (r >> s) & 1:
                        r ^= red << (s - m)
                self.MUL[a, b] = r
        self.INV = np.zeros(q, np.uint8)
        for a in range(1, q):
            for b in range(1, q):
                if self.MUL[a, b] == 1:
                    self.INV[a] = b
        self.SQ = np.array([self.MUL[a, a] for a in range(q)], np.uint8)
        self.TH = [np.arange(q, dtype=np.uint8)]
        for _ in range(m - 1):
            self.TH.append(self.SQ[self.TH[-1]])
        assert np.array_equal(self.SQ[self.TH[-1]], self.TH[0])

    def mul(self, a, b):
        """Product in R: (sum a_i x^i)(sum b_j x^j) with x*c = c^2*x."""
        c = np.zeros(len(a), np.uint8)
        for i in np.nonzero(a)[0]:
            c ^= self.MUL[a[i]][np.roll(self.TH[i % self.m][b], i)]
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
                mat[rows] ^= self.MUL[f[rows][:, None], mat[r][None, :]]
            r += 1
        return mat[:r]

    def left_ideal(self, g):
        """Basis of R*g: the span of g, x*g, x^2*g, ... (x*c is the twisted shift of c)."""
        n = len(g)
        rows = np.zeros((n, n), np.uint8)
        cur = g
        for t in range(n):
            rows[t] = cur
            cur = np.roll(self.SQ[cur], 1)
        return self.rref(rows)

    def central(self, poly, n):
        c = np.zeros(n, np.uint8)
        for j, v in enumerate(poly):
            if v & 1:
                c[(self.m * j) % n] ^= 1
        return c


def pinv(a, f):
    r0, r1, s0, s1 = f, pdivmod(a, f, 2)[1], [], [1]
    while r1:
        q, r2 = pdivmod(r0, r1, 2)
        r0, r1, s0, s1 = r1, r2, s1, padd(s0, pmul(q, s1, 2), 2)
    assert r0 == [1]
    return pdivmod(s0, f, 2)[1]


def split_length(q, n):
    m = {4: 2, 8: 3}[q]
    assert n % m == 0
    np_ = n // m
    e = 1
    while np_ % (2 * e) == 0:
        e *= 2
    return m, np_, e, np_ // e


def factor_degrees(q, n):
    m, np_, e, M = split_length(q, n)
    return e, sorted(len(f) - 1 for f in berlekamp([1] + [0] * (M - 1) + [1], 2))


class Component:
    pass


def setup(F, n, rng):
    """Per component: the central idempotent eps, the uniformiser u = f(y), and m orthogonal rank-one
    idempotents g_1..g_m with sum eps.

    A rank-one idempotent is built directly rather than by luck.  R_i is the cyclic algebra (L/K, tau, y)
    with L = GF(q)[y]/(f^e) and tau = Frobenius on the coefficients, and the reduced norm of a + t*x
    (a, t in L) is N(a) + N(t)*y, N(t) = t*tau(t)*...; so a + t*x is singular modulo u exactly when
    N(t) = N(a)/y there.  Such a t is s*w with s random in L and w in the centre a root of
    w^m = N(a)/(y*N(s)).  Its reduced trace is Tr(a), nonzero in general, so a stable power of a + t*x is
    an idempotent P of rank m-1, and eps - P has rank one.  (A random element is singular with probability
    about 2^-deg f, which is why luck fails for components of large degree.)"""
    m, np_, e, M = split_length(F.q, n)
    whole = [1] + [0] * (np_ - 1) + [1]
    X = np.zeros(n, np.uint8)
    X[1] = 1
    two_t = 1
    while two_t < e:
        two_t *= 2
    comps = []
    for f in berlekamp([1] + [0] * (M - 1) + [1], 2):
        Fe = [1]
        for _ in range(e):
            Fe = pmul(Fe, f, 2)
        H = pdivmod(whole, Fe, 2)[0]
        eps_poly = pdivmod(pmul(H, pinv(H, Fe), 2), whole, 2)[1]
        c = Component()
        c.deg, c.e = len(f) - 1, e
        c.eps = F.central(eps_poly, n)
        c.u = F.mul(F.central(f, n), c.eps)
        Q = 2 ** c.deg
        c.N = 4 * math.lcm(*[Q ** j - 1 for j in range(1, m + 1)])
        yinv = F.mul(F.central([0] * (np_ - 1) + [1], n), c.eps)
        Mp = Q - 1
        while Mp % m == 0:
            Mp //= m
        E = pow(m, -1, Mp) if Mp > 1 else 0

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
            """A random unit of L = GF(q)[y]/(f^e) and its norm, or None."""
            s = np.zeros(n, np.uint8)
            s[::m] = [rng.randrange(F.q) for _ in range(np_)]
            s = F.mul(s, c.eps)
            nrm = s
            conj = s
            for _ in range(m - 1):
                conj = F.SQ[conj]
                nrm = F.mul(nrm, conj)
            if not np.array_equal(pw(nrm, (Q - 1) * two_t), c.eps):
                return None
            return s, nrm

        def rank_one(c=c):
            while True:
                a, s = rand_L(), rand_L()
                if a is None or s is None:
                    continue
                # want N(t) = N(a)/y modulo u, t = s*w with w central: w^m = N(a)/(y*N(s))
                z = F.mul(F.mul(a[1], yinv), pw(s[1], (Q - 1) * two_t - 1))
                if not np.array_equal(pw(z, Mp * two_t), c.eps):
                    continue  # no m-th root of the wanted kind; draw again
                t = F.mul(s[0], pw(z, E))
                P = stable(a[0] ^ F.mul(t, X))  # a + t*x: reduced norm N(a) + N(t)*y = 0 mod u, trace Tr(a)
                if not P.any() or rank(P) != m - 1:
                    continue
                g = c.eps ^ P
                if rank(g) == 1:
                    return g

        g1 = rank_one()
        c.g = [g1]
        rest, rk = c.eps ^ g1, m - 1
        while rk > 1:
            other = rank_one()
            f1 = F.mul(F.mul(rest, other), rest)
            if not f1.any():
                continue
            f1 = stable(f1)
            if f1.any() and rank(f1) == 1:
                c.g.append(f1)
                rest, rk = rest ^ f1, rk - 1
        c.g.append(rest)
        assert np.array_equal(np.bitwise_xor.reduce(np.array(c.g), axis=0), c.eps)
        for a, b in itertools.permutations(c.g, 2):
            assert not F.mul(a, b).any()
        assert all(rank(g) == 1 for g in c.g)
        c.upow = [c.eps]
        for _ in range(e):
            c.upow.append(F.mul(c.upow[-1], c.u))
        assert not c.upow[e].any() and (e == 1 or c.upow[e - 1].any())
        comps.append(c)
    return comps


def types_for(degs, e, m, k, rmax):
    """All choices of one type per component with total dimension k and at most rmax nonzero parts each."""
    per = []
    for deg in degs:
        opts = [t for t in itertools.product(range(e, -1, -1), repeat=m)
                if all(t[i] >= t[i + 1] for i in range(m - 1)) and sum(1 for a in t if a) <= rmax]
        per.append([(t, deg * sum(t)) for t in opts])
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


def sample(F, comps, types, n, rng):
    g = np.zeros(n, np.uint8)
    for c, t in zip(comps, types):
        if not any(t):
            continue
        d = np.zeros(n, np.uint8)
        for a, gj in zip(t, c.g):
            if a:
                d ^= F.mul(c.upow[c.e - a], gj)
        q = np.array([rng.randrange(F.q) for _ in range(n)], np.uint8)
        g ^= F.mul(d, q)
    return F.left_ideal(g)


def write_rows(path, rows):
    with open(path, 'w') as fh:
        fh.write('\n'.join(''.join(map(str, r)) for r in rows) + '\n')


def estimate(q, rows, rounds, seed, tag):
    tmp = os.path.join(tempfile.gettempdir(), f'_sq_tmp_{tag}_{os.getpid()}.txt')  # not in the synced folder
    write_rows(tmp, rows)
    out = subprocess.run([os.path.join(HERE, f'isd{q}.exe'), tmp, str(rounds), str(seed)], capture_output=True, text=True).stdout
    try:
        os.remove(tmp)
    except OSError:
        pass
    return int(re.search(r'lightest=(\d+)', out).group(1))


def staged(q, rows, rounds, target, rng, tag):
    d = estimate(q, rows, rounds, rng.randrange(1, 10 ** 6), tag)
    for factor in (10, 60):
        if d >= target:
            d = min(d, estimate(q, rows, factor * rounds, rng.randrange(1, 10 ** 6), tag))
    return d


def low_priority():
    if os.name == 'nt':  # a search, not a proof: run below normal priority (the estimator inherits it)
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)


def reachable(q, n, klo, khi):
    """Dimensions in [klo,khi] with a type combination of rank <= 1 in every component."""
    m = {4: 2, 8: 3}[q]
    e, degs = factor_degrees(q, n)
    sums = {0}
    for deg in degs:
        sums = {s + deg * a for s in sums for a in range(e + 1) if s + deg * a <= khi}
    return e, degs, sorted(s for s in sums if s >= klo)


def cmd_info(argv):
    q, nlo, nhi, klo, khi = map(int, argv[:5])
    m = {4: 2, 8: 3}[q]
    for n in range(nlo, nhi + 1):
        if n % m:
            continue
        e, degs, ks = reachable(q, n, klo, khi)
        print(f'n={n} e={e} degrees={degs} k={ks}')


def cmd_sample(argv):
    q, n, k, trials, rounds, seed = map(int, argv[:6])
    rmax = int(argv[6]) if len(argv) > 6 else 1
    keep = int(argv[7]) if len(argv) > 7 else 3
    table = json.load(open(os.path.join(ROOT, f'codetables_gf{q}.json')))
    tab = table[f'{n},{k}'][0]
    target = int(argv[8]) if len(argv) > 8 and int(argv[8]) else tab + 1
    probe = int(argv[9]) if len(argv) > 9 else 0
    prefix = argv[10] if len(argv) > 10 else 'sq'
    rng = random.Random(seed)
    F = Field(q)
    comps = setup(F, n, rng)
    print(f'GF({q}) n={n} k={k} table {tab}: components (degree, multiplicity) = {[(c.deg, c.e) for c in comps]}', flush=True)
    combos = types_for([c.deg for c in comps], comps[0].e, F.m, k, rmax)
    print(f'{len(combos)} type combinations', flush=True)
    tag = f'{q}_{n}_{k}_{seed}'
    best = []
    if probe and len(combos) > 4:
        score = []
        for types in combos:
            ds = []
            for _ in range(probe):
                rows = sample(F, comps, types, n, rng)
                if len(rows) == k:
                    ds.append(estimate(q, rows, rounds, rng.randrange(1, 10 ** 6), tag))
            ds.sort(reverse=True)
            score.append((ds[:3], types))
        score.sort(reverse=True)
        print('probe: ' + '; '.join(f'{t} {d}' for d, t in score[:8]), flush=True)
        combos = [t for d, t in score[:4]]
    for types in combos:
        hist = {}
        for _ in range(trials):
            for _attempt in range(30):
                rows = sample(F, comps, types, n, rng)
                if len(rows) == k:
                    break
            else:
                continue
            d = staged(q, rows, rounds, target, rng, tag)
            hist[d] = hist.get(d, 0) + 1
            best.append((d, types, rows))
            best.sort(key=lambda b: -b[0])
            del best[keep:]
        print(f'  {types}: ' + ' '.join(f'{d}x{c}' for d, c in sorted(hist.items(), reverse=True)), flush=True)
    for i, (d, types, rows) in enumerate(best):
        path = os.path.join(HERE, f'{prefix}{q}_{n}_{k}_{i}.txt')
        write_rows(path, rows)
        print(f'best {i}: estimate {d} (table {tab}, {d - tab:+d}) types {types} -> {os.path.basename(path)}')


def cmd_map(argv):
    q, nlo, nhi, klo, khi, trials, rounds, seed = map(int, argv[:8])
    gain = int(argv[8]) if len(argv) > 8 else 1
    table = json.load(open(os.path.join(ROOT, f'codetables_gf{q}.json')))
    F = Field(q)
    rng = random.Random(seed)
    for n in range(nlo, nhi + 1):
        if n % F.m:
            continue
        e, degs, ks = reachable(q, n, klo, khi)
        ks = [k for k in ks if f'{n},{k}' in table]
        if not ks:
            continue
        comps = setup(F, n, rng)
        cdegs = [c.deg for c in comps]
        line = []
        for k in ks:
            tab = table[f'{n},{k}'][0]
            combos = types_for(cdegs, e, F.m, k, 1)
            best, brows = -1, None
            for t in range(trials):
                types = combos[rng.randrange(len(combos))]
                rows = sample(F, comps, types, n, rng)
                if len(rows) != k:
                    continue
                d = staged(q, rows, rounds, tab + gain, rng, f'map{q}_{n}_{k}_{seed}')
                if d > best:
                    best, brows = d, rows
            if best >= tab + gain:
                write_rows(os.path.join(HERE, f'mp{q}_{n}_{k}.txt'), brows)
            line.append(f'{k}:{best}({best - tab:+d})')
        print(f'n={n} e={e} deg={degs}: ' + ' '.join(line), flush=True)


if __name__ == '__main__':
    low_priority()
    {'info': cmd_info, 'sample': cmd_sample, 'map': cmd_map}[sys.argv[1]](sys.argv[2:])
