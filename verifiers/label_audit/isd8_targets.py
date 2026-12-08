"""Lee-Brickell search (sums of at most two systematic rows) for words lighter than the claimed d,
on named Tier-2 GF(8) records, each with a random code of the same size as a control.
Finding a lighter word disproves the record as stored.  Finding none proves nothing.

usage: isd8_targets.py <repo_root> <iterations> <seed> n,k,d [n,k,d ...]
"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from gf8lin import M, INV  # noqa: E402

MC = M[1:8]


def systematic(G, perm):
    A = G[:, perm].copy()
    k, n = A.shape
    r = 0
    for c in range(n):
        nz = np.nonzero(A[r:, c])[0]
        if len(nz) == 0:
            continue
        p = r + nz[0]
        if p != r:
            A[[r, p]] = A[[p, r]]
        A[r] = M[INV[A[r, c]]][A[r]]
        f = A[:, c].copy()
        f[r] = 0
        A ^= M[f[:, None], A[r][None, :]]
        r += 1
        if r == k:
            break
    return A


def search(G, iters, rng, d):
    k, n = G.shape
    best = n + 1
    seen = {}
    for it in range(iters):
        perm = rng.permutation(n)
        A = systematic(G, perm)
        S = MC[:, A]
        for i in range(-1, k - 1):
            W = A if i < 0 else (A[i][None, None, :] ^ S[:, i + 1:, :]).reshape(-1, n)
            wt = np.count_nonzero(W, axis=1)
            m = int(wt.min())
            best = min(best, m)
            for idx in np.nonzero(wt <= d)[0]:
                v = np.empty(n, dtype=np.uint8)
                v[perm] = W[idx]
                v = M[INV[v[np.nonzero(v)[0][0]]]][v]
                seen.setdefault(int(wt[idx]), set()).add(v.tobytes())
    return best, {w: len(s) for w, s in sorted(seen.items())}


def main():
    root, iters, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    rng = np.random.default_rng(seed)
    recs = json.load(open(root + '/submissions/tier2_custom_verified/tier2_gf8_777.json', encoding='utf-8'))
    for spec in sys.argv[4:]:
        n, k, d = map(int, spec.split(','))
        r = next(r for r in recs if (r['n'], r['k'], r['d']) == (n, k, d))
        G = np.array([[int(ch) for ch in row] for row in r['rows']], dtype=np.uint8)
        t = time.time()
        best, counts = search(G, iters, rng, d)
        tag = 'LIGHTER WORD FOUND' if best < d else 'no word lighter than d'
        print(f'stored [{n},{k},{d}]: lightest {best}  {tag}  words by weight {counts}  [{time.time() - t:.0f} s]', flush=True)
        R = np.hstack([np.eye(k, dtype=np.uint8), rng.integers(0, 8, size=(k, n - k), dtype=np.uint8)])
        best, counts = search(R, iters, rng, d)
        print(f'   random [{n},{k}] control: lightest {best}  words by weight {counts}', flush=True)


main()
