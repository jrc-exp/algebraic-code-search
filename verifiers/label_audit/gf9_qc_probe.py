"""The three GF(9) 'skew quasi-cyclic ... itself' records that are not closed under rotation by their
index: test rotation by s with the wrapped entries multiplied by a constant lam (a quasi-twisted /
negacyclic-type symmetry), for every s, every lam and both Frobenius powers; also block layouts.
usage: gf9_qc_probe.py <repo_root>
"""
import json
import sys

import numpy as np

sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import audit_labels as A  # noqa: E402


def main():
    root = sys.argv[1]
    F = A.Field(9)
    recs = json.load(open(root + '/submissions/tier2_custom_verified/tier2_gf9_137.json', encoding='utf-8'))
    for key in ((100, 12, 68), (100, 14, 65), (112, 14, 75)):
        r = next(r for r in recs if (r['n'], r['k'], r['d']) == key and ' itself' in r['provenance'])
        G = np.array([[int(ch) for ch in row] for row in r['rows']], dtype=np.uint8)
        k, n = G.shape
        E, pivs = F.rref(G)
        print(key, r['provenance'][:80])
        print('   row0', r['rows'][0])
        print('   row1', r['rows'][1])
        found = []
        for s in range(1, n):
            for e in range(2):
                for lam in range(1, 9):
                    def f(row, s=s, e=e, lam=lam):
                        v = F.frob(np.roll(row, s), e)
                        v[:s] = F.M[lam][v[:s]]
                        return v
                    if F.in_span(E, pivs, f(G[0])) and all(F.in_span(E, pivs, f(row)) for row in G):
                        found.append((s, 3 ** e, lam))
        print('   whole-word maps (step, power, lam):', found[:12] if found else 'NONE')
        found = []
        for l in range(2, n):
            if n % l:
                continue
            m = n // l
            for e in range(2):
                for lam in range(1, 9):
                    def f(row, l=l, m=m, e=e, lam=lam):
                        B = np.roll(row.reshape(l, m), 1, axis=1)
                        B = F.frob(B, e)
                        B[:, 0] = F.M[lam][B[:, 0]]
                        return B.reshape(-1)
                    if F.in_span(E, pivs, f(G[0])) and all(F.in_span(E, pivs, f(row)) for row in G):
                        found.append((l, m, 3 ** e, lam))
        print('   blockwise maps (blocks, block length, power, lam):', found[:12] if found else 'NONE')


main()
