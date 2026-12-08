"""Audit the Tier-2 files: does each stored matrix match what its provenance label says?

Checks made (others are counted as 'not checked'):
  A. '<kind> code NAME [n,k,d]_q ... itself'
       skew-cyclic        : closed under the Frobenius-twisted rotation by one
       skew-negacyclic    : closed under  c -> (-th(c_{n-1}), th(c_0), ...)
       skew quasi-cyclic / quasi-cyclic (index l): closed under rotation by l, twisted or plain
  B. 'From the <kind> code NAME [n,k,d]_q in <file>: <recipe>' where the recipe is exactly one of
       shorten on coordinates a..b (zero-based) | delete coordinates a..b | append m zero column(s)
     and NAME has an 'itself' record in the same file: apply the recipe to the parent's stored
     matrix and compare row spaces.
  C. every record: rank = k, row length = n, sha256 of the rows as stored.

usage: audit_labels.py <repo_root>
"""
import hashlib
import json
import re
import sys

import numpy as np


class Field:
    def __init__(self, q):
        self.q = q
        if q == 8:
            def mul(a, b):
                r = 0
                for i in range(3):
                    if (b >> i) & 1:
                        r ^= a << i
                if r & 16:
                    r ^= 22
                if r & 8:
                    r ^= 11
                return r

            def add(a, b):
                return a ^ b
            self.p = 2
        elif q == 9:
            # GF(3)[t]/(t^2 + 2t + 2): t^2 = t + 1, digit = c0 + 3*c1
            def mul(a, b):
                a0, a1, b0, b1 = a % 3, a // 3, b % 3, b // 3
                c0 = a0 * b0 + a1 * b1
                c1 = a0 * b1 + a1 * b0 + a1 * b1
                return c0 % 3 + 3 * (c1 % 3)

            def add(a, b):
                return (a % 3 + b % 3) % 3 + 3 * ((a // 3 + b // 3) % 3)
            self.p = 3
        else:
            raise ValueError(q)
        self.M = np.array([[mul(a, b) for b in range(q)] for a in range(q)], dtype=np.uint8)
        self.A = np.array([[add(a, b) for b in range(q)] for a in range(q)], dtype=np.uint8)
        self.NEG = np.array([next(b for b in range(q) if add(a, b) == 0) for a in range(q)], dtype=np.uint8)
        self.INV = np.zeros(q, dtype=np.uint8)
        for a in range(1, q):
            self.INV[a] = next(b for b in range(1, q) if mul(a, b) == 1)
        fr = np.arange(q, dtype=np.uint8)
        for _ in range(self.p - 1):
            fr = self.M[fr, np.arange(q)]
        self.FROB = fr                                   # x -> x^p

    def axpy(self, a, x, y):
        """y - a*x"""
        return self.A[y, self.NEG[self.M[a][x]]]

    def rref(self, G):
        G = np.array(G, dtype=np.uint8).copy()
        pivs, r = [], 0
        if G.size == 0:
            return G[:0], pivs
        for c in range(G.shape[1]):
            nz = np.nonzero(G[r:, c])[0]
            if len(nz) == 0:
                continue
            p = r + nz[0]
            G[[r, p]] = G[[p, r]]
            G[r] = self.M[self.INV[G[r, c]]][G[r]]
            for i in range(G.shape[0]):
                if i != r and G[i, c]:
                    G[i] = self.axpy(G[i, c], G[r], G[i])
            pivs.append(c)
            r += 1
            if r == G.shape[0]:
                break
        return G[:r], pivs

    def in_span(self, E, pivs, v):
        v = v.copy()
        for row, c in zip(E, pivs):
            if v[c]:
                v = self.axpy(v[c], row, v)
        return not v.any()

    def same(self, X, Y):
        EX, px = self.rref(X)
        EY, py = self.rref(Y)
        return EX.shape == EY.shape and px == py and np.array_equal(EX, EY)

    def frob(self, v, e):
        for _ in range(e):
            v = self.FROB[v]
        return v


def shorten(F, G, coords):
    n = G.shape[1]
    rest = [j for j in range(n) if j not in coords]
    E, pivs = F.rref(G[:, list(coords) + rest])
    t = len(coords)
    rows = [row[t:] for row, p in zip(E, pivs) if p >= t]
    return np.array(rows, dtype=np.uint8).reshape(-1, len(rest))


RX_SELF = re.compile(r'^The (skew-cyclic|skew-negacyclic|skew quasi-cyclic|quasi-cyclic) code (\S+) \[(\d+),(\d+),(\d+)\]_\d(?: \(index (\d+)\))? itself')
RX_ANY_SELF = re.compile(r'^The (.+?) code (\S+) \[(\d+),(\d+),(\d+)\]_\d(?: \(index (\d+)\))? itself')
RX_FROM = re.compile(r'^From the (.+?) code (\S+) \[(\d+),(\d+),(\d+)\]_\d(?: \(index (\d+)\))? in (\S+): (.+)$')
RX_SHORT = re.compile(r'^shorten on coordinates (\d+)\.\.(\d+) \(zero-based\)\.?$')
RX_DEL = re.compile(r'^delete coordinates (\d+)\.\.(\d+)\.?$')
RX_PAD = re.compile(r'^append (\d+) zero columns?\.?$')


def audit(root, fname, q):
    F = Field(q)
    recs = json.load(open(root + '/submissions/tier2_custom_verified/' + fname, encoding='utf-8'))
    mats = [np.array([[int(ch) for ch in row] for row in r['rows']], dtype=np.uint8) for r in recs]
    print(f'##### {fname}: {len(recs)} records')
    bad_shape = bad_hash = 0
    for r, G in zip(recs, mats):
        if G.shape != (r['k'], r['n']) or len(F.rref(G)[0]) != r['k']:
            bad_shape += 1
        # same convention as verifiers/verify_submissions.py
        norm = '\n'.join(s.strip() for s in r['rows'])
        h = hashlib.sha256(f"{q}|{r['n']}|{r['k']}|\n{norm}".encode('utf-8')).hexdigest()
        if r.get('matrix_sha256') and h != r['matrix_sha256']:
            bad_hash += 1
    print(f'C. shape or rank wrong: {bad_shape};  stored matrix_sha256 differs from the recomputed one: {bad_hash}')

    parents = {}
    for i, r in enumerate(recs):
        m = RX_ANY_SELF.match(r['provenance'])
        if m:
            parents[m.group(2)] = i

    ok = fail = 0
    fails = []
    for i, (r, G) in enumerate(zip(recs, mats)):
        m = RX_SELF.match(r['provenance'])
        if not m:
            continue
        kind, name, idx = m.group(1), m.group(2), m.group(6)
        E, pivs = F.rref(G)
        if kind == 'skew-cyclic':
            good = all(F.in_span(E, pivs, F.frob(np.roll(row, 1), 1)) for row in G)
        elif kind == 'skew-negacyclic':
            def f(row):
                v = F.frob(np.roll(row, 1), 1)
                v[0] = F.NEG[v[0]]
                return v
            good = all(F.in_span(E, pivs, f(row)) for row in G)
        else:
            l = int(idx)
            good = any(all(F.in_span(E, pivs, F.frob(np.roll(row, l), e)) for row in G) for e in range(3 if q == 8 else 2))
        if good:
            ok += 1
        else:
            fail += 1
            fails.append((r['n'], r['k'], r['d'], kind, name, r['source_file'], r.get('subtier', 'Tier 1')[:7]))
    print(f'A. "itself" records with a symmetry named in the label: {ok + fail} checked, {ok} have it, {fail} do not')
    for t in fails:
        print('     MISMATCH', t)

    ok = fail = noparent = unparsed = 0
    fails = []
    kinds = {}
    for i, (r, G) in enumerate(zip(recs, mats)):
        m = RX_FROM.match(r['provenance'])
        if not m:
            continue
        kind, name, recipe = m.group(1), m.group(2), m.group(8)
        if name not in parents:
            noparent += 1
            continue
        P = mats[parents[name]]
        n = P.shape[1]
        ms, md, mp = RX_SHORT.match(recipe), RX_DEL.match(recipe), RX_PAD.match(recipe)
        if ms:
            a, b = int(ms.group(1)), int(ms.group(2))
            X = shorten(F, P, list(range(a, b + 1)))
        elif md:
            a, b = int(md.group(1)), int(md.group(2))
            X = np.delete(P, list(range(a, b + 1)), axis=1)
        elif mp:
            X = np.hstack([P, np.zeros((len(P), int(mp.group(1))), dtype=np.uint8)])
        else:
            unparsed += 1
            continue
        good = X.shape[1] == G.shape[1] and F.same(X, G)
        kinds.setdefault(kind, [0, 0])[0 if good else 1] += 1
        if good:
            ok += 1
        else:
            fail += 1
            fails.append((r['n'], r['k'], r['d'], name, recipe[:40], r['source_file'], r.get('subtier', 'Tier 1')[:7]))
    print(f'B. derived records: {ok + fail} checked against the parent stored in this file, {ok} match, {fail} do not;'
          f' parent not in file: {noparent}; recipe not parsed: {unparsed}')
    print('   by parent kind (match, mismatch):', kinds)
    for t in fails[:60]:
        print('     MISMATCH', t)
    if len(fails) > 60:
        print('     ...', len(fails) - 60, 'more')
    return fails


def main():
    root = sys.argv[1]
    audit(root, 'tier2_gf8_777.json', 8)
    print()
    audit(root, 'tier2_gf9_137.json', 9)


if __name__ == '__main__':
    main()
