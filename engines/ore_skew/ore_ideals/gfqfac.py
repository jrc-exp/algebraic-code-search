"""Factorisation of x^m - 1 over GF(8) and GF(9), for the ordinary quasi-cyclic search (pqc.py with PQC_GFQ=1).

    factors(q, m) -> (e, [f_1, .., f_r])     x^m - 1 = (f_1 * .. * f_r)^e, e the largest power of the characteristic
                                             dividing m, the f_i distinct monic irreducibles over GF(q), each a list
                                             of field digits, low degree first (digits as in skewq.Field(8) / skew9.Field9)

Method: factor x^m' - 1 (m' = m / e) over the prime field with make_jobs.berlekamp, then split every factor over
GF(q) by equal-degree factorisation.  A prime-field irreducible of degree d splits over GF(p^s) into gcd(d, s)
factors of degree d / gcd(d, s).  GF(9): gcd(r^((9^t - 1)/2) - 1, f) for random r; GF(8): gcd(Tr(r), f) with the
trace of GF(8^t) over GF(2), r with GF(8) coefficients.

Checked on return: the product of the factors is x^m' - 1, and the number of factors of each degree equals the
number of q-cyclotomic cosets modulo m' of that size.

usage: gfqfac.py selftest
"""
import random
import sys

from make_jobs import berlekamp

_F = {}


def field(q):
    if q not in _F:
        if q == 8:
            import skewq
            Fq = skewq.Field(8)
            mul = [[int(Fq.MUL[a][b]) for b in range(8)] for a in range(8)]
            add = [[a ^ b for b in range(8)] for a in range(8)]
        else:
            import skew9
            Fq = skew9.Field9()
            mul = [[int(Fq.MUL[a][b]) for b in range(9)] for a in range(9)]
            add = [[int(Fq.ADD[a][b]) for b in range(9)] for a in range(9)]
        neg = [next(b for b in range(q) if add[a][b] == 0) for a in range(q)]
        inv = [0] + [next(b for b in range(1, q) if mul[a][b] == 1) for a in range(1, q)]
        _F[q] = (mul, add, neg, inv)
    return _F[q]


def trim(a):
    while a and a[-1] == 0:
        a = a[:-1]
    return a


def padd(q, a, b):
    add = field(q)[1]
    n = max(len(a), len(b))
    a, b = a + [0] * (n - len(a)), b + [0] * (n - len(b))
    return trim([add[x][y] for x, y in zip(a, b)])


def pneg(q, a):
    neg = field(q)[2]
    return [neg[x] for x in a]


def pmul(q, a, b):
    mul, add = field(q)[:2]
    if not a or not b:
        return []
    c = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            row = mul[x]
            for j, y in enumerate(b):
                if y:
                    c[i + j] = add[c[i + j]][row[y]]
    return trim(c)


def pdivmod(q, a, b):
    mul, add, neg, inv = field(q)
    a, b = trim(list(a)), trim(list(b))
    assert b
    quo = [0] * max(0, len(a) - len(b) + 1)
    lead = inv[b[-1]]
    while len(a) >= len(b):
        c = mul[a[-1]][lead]
        s = len(a) - len(b)
        quo[s] = c
        nc = neg[c]
        for j, y in enumerate(b):
            a[s + j] = add[a[s + j]][mul[nc][y]]
        a = trim(a)
    return trim(quo), a


def pmod(q, a, b):
    return pdivmod(q, a, b)[1]


def monic(q, a):
    mul, inv = field(q)[0], field(q)[3]
    return [mul[inv[a[-1]]][x] for x in a] if a else a


def pgcd(q, a, b):
    a, b = trim(list(a)), trim(list(b))
    while b:
        a, b = b, pmod(q, a, b)
    return monic(q, a)


def ppow(q, a, n, f):
    r, a = [1], pmod(q, a, f)
    while n:
        if n & 1:
            r = pmod(q, pmul(q, r, a), f)
        a = pmod(q, pmul(q, a, a), f)
        n >>= 1
    return r


def split(q, f, t, rng):
    """All monic irreducible factors of f over GF(q), f squarefree with every irreducible factor of degree t."""
    f = monic(q, trim(list(f)))
    d = len(f) - 1
    if d == t:
        return [f]
    while True:
        r = trim([rng.randrange(q) for _ in range(d)])
        if len(r) < 2:
            continue
        if q % 2:
            h = padd(q, ppow(q, r, (q ** t - 1) // 2, f), pneg(q, [1]))
        else:
            # trace of GF(q^t) over GF(2): r + r^2 + r^4 + .. , (3 * t terms for q = 8)
            h, cur = [], pmod(q, r, f)
            for _ in range(3 * t):
                h = padd(q, h, cur)
                cur = pmod(q, pmul(q, cur, cur), f)
        g = pgcd(q, h, f) if h else []
        if g and 0 < len(g) - 1 < d:
            return split(q, g, t, rng) + split(q, pdivmod(q, f, g)[0], t, rng)


def factors(q, m, seed=1):
    p, s = (2, 3) if q == 8 else (3, 2)
    e, mp = 1, m
    while mp % p == 0:
        mp //= p
        e *= p
    rng = random.Random(seed * 1000003 + m)
    out = []
    for f in berlekamp([p - 1] + [0] * (mp - 1) + [1], p):          # x^mp - 1 over the prime field, low degree first
        d = len(f) - 1
        g = 1
        for c in range(1, s + 1):
            if d % c == 0 and s % c == 0:
                g = c
        out += split(q, list(f), d // g, rng)
    # checks
    prod = [1]
    for f in out:
        prod = pmul(q, prod, f)
    want = [field(q)[2][1]] + [0] * (mp - 1) + [1]
    assert prod == want, 'product of the factors is not x^m - 1'
    seen, sizes = set(), []
    for i in range(mp):
        if i not in seen:
            c, j = 0, i
            while j not in seen:
                seen.add(j)
                j = j * q % mp
                c += 1
            sizes.append(c)
    assert sorted(sizes) == sorted(len(f) - 1 for f in out), 'degrees do not match the cyclotomic cosets'
    return e, out


def factors_const(q, m, lam, seed=1):
    """x^m - lam = (f_1 * .. * f_r)^e over GF(q), lam a nonzero field digit: the same output as factors().
    x^m - lam = (x^m' - mu)^e with mu^e = lam; x^m' - mu is squarefree and is factored by distinct-degree and then
    equal-degree factorisation over GF(q).  Checked on return: the product of the factors is x^m' - mu."""
    mul, add, neg, inv = field(q)
    p = 2 if q == 8 else 3
    e, mp = 1, m
    while mp % p == 0:
        mp //= p
        e *= p

    def power(a, n):
        r = 1
        for _ in range(n):
            r = mul[r][a]
        return r
    mu = next(a for a in range(1, q) if power(a, e) == lam)
    f = [neg[mu]] + [0] * (mp - 1) + [1]
    whole = list(f)
    rng = random.Random(seed * 1000003 + m * 16 + lam)
    out, d = [], 0
    x = [0, 1]
    h = pmod(q, x, f)
    while len(f) - 1 >= 2 * (d + 1):
        d += 1
        h = ppow(q, h, q, f)
        g = pgcd(q, padd(q, h, pneg(q, x)), f)
        if len(g) - 1 > 0:
            out += split(q, g, d, rng)
            f = pdivmod(q, f, g)[0]
            h = pmod(q, h, f) if len(f) > 1 else []
    if len(f) > 1:
        out.append(monic(q, f))
    prod = [1]
    for g in out:
        prod = pmul(q, prod, g)
    assert prod == whole, 'product of the factors is not x^m - mu'
    return e, out


if __name__ == '__main__':
    assert sys.argv[1] == 'selftest'
    for q in (8, 9):
        for m in range(1, 41):
            assert sorted(map(tuple, factors_const(q, m, 1)[1])) == sorted(map(tuple, factors(q, m)[1])), (q, m)
            for lam in range(2, q):
                e, fs = factors_const(q, m, lam)
                assert e * sum(len(f) - 1 for f in fs) == m
        print(f'GF({q}): x^m - lam factored for m = 1..40 and every lam; lam = 1 agrees with the coset method')
    for q in (8, 9):
        for m in list(range(1, 66)):
            e, fs = factors(q, m)
            assert e * sum(len(f) - 1 for f in fs) == m
        print(f'GF({q}): x^m - 1 factored for m = 1..65, products and coset degrees check')
    e, fs = factors(9, 35)
    print('GF(9), m = 35:', sorted(len(f) - 1 for f in fs), '| GF(8), m = 21:', sorted(len(f) - 1 for f in factors(8, 21)[1]))
