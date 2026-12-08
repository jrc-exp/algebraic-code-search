"""For the records whose stored matrix has no known justification, test the code the label NAMES.

For each target (n, k, d) in Tier 2 GF(8):
  - parse the parent tag out of the label,
  - find the stored record whose label says it is that parent "itself",
  - test whether that stored parent is closed under the twisted rotation (skew-cyclic),
  - apply the label's recipe to the stored parent and compare with the stored matrix.

usage: python -I unresolved_parents.py <repo root> n,k,d [n,k,d ...]
"""
import json
import re
import sys

import numpy as np

sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import audit_labels as A  # noqa: E402


def main():
    root = sys.argv[1]
    targets = [tuple(int(x) for x in a.split(',')) for a in sys.argv[2:]]
    F = A.Field(8)
    recs = json.load(open(root + '/submissions/tier2_custom_verified/tier2_gf8_777.json', encoding='utf-8'))
    mats = [np.array([[int(ch) for ch in row] for row in r['rows']], dtype=np.uint8) for r in recs]
    for (n, k, d) in targets:
        idx = [i for i, r in enumerate(recs) if (r['n'], r['k'], r['d']) == (n, k, d)]
        for i in idx:
            lab = recs[i]['provenance']
            m = re.search(r'code (\S+) \[(\d+),(\d+),(\d+)\]_8', lab)
            print('target', (n, k, d), 'index', i, '|', lab[:120])
            if not m:
                print('   no parent tag parsed')
                continue
            tag = m.group(1)
            par = [j for j, r in enumerate(recs) if (tag + ' [') in r['provenance'] and 'itself' in r['provenance']]
            print('   parent tag', tag, 'stored as "itself" at indices', par)
            for j in par:
                P = mats[j]
                E, pivs = F.rref(P)
                closed = all(F.in_span(E, pivs, F.frob(np.roll(row, 1), 1)) for row in P)
                print('   parent', (recs[j]['n'], recs[j]['k'], recs[j]['d']), 'rank', len(pivs),
                      'closed under twisted rotation:', closed, '| subtier', recs[j]['subtier'][:8])
                ms = re.search(r'shorten on coordinates (\d+)\.\.(\d+)', lab)
                mp = re.search(r'append (\d+) zero column', lab)
                if ms:
                    X = A.shorten(F, P, list(range(int(ms.group(1)), int(ms.group(2)) + 1)))
                    print('   recipe applied to stored parent gives', X.shape, 'same space as stored matrix:',
                          F.same(X, mats[i]))
                elif mp:
                    X = np.hstack([P, np.zeros((len(P), int(mp.group(1))), dtype=np.uint8)])
                    print('   recipe applied to stored parent gives', X.shape, 'same space as stored matrix:',
                          F.same(X, mats[i]))


if __name__ == '__main__':
    main()
