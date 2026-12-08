"""Split the stored [78,24,36]_8 matrix (labelled 'skew-cyclic S78_24' but in fact a Construction X
code) into its parts, check the Construction X shape, and write the two cyclic components.

  rows 0..20 : 21 plain shifts of g, zero on the last 5 columns        -> C2 = cyclic [73,21]
  rows 21..23: 3 plain shifts of h, with a [5,3] tail on the last 5    -> C1 = C2 + <these> = cyclic [73,24]
Construction X: d >= min(d(C2), d(C1) + d(tail)).

usage: x78_components.py <repo_root> <out_dir>
"""
import itertools
import json
import sys

import numpy as np

sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from gf8lin import M, rref, in_span, closed  # noqa: E402


def main():
    root, out = sys.argv[1], sys.argv[2]
    recs = json.load(open(root + '/submissions/tier2_custom_verified/tier2_gf8_777.json', encoding='utf-8'))
    r = next(r for r in recs if (r['n'], r['k'], r['d']) == (78, 24, 36))
    G = np.array([[int(ch) for ch in row] for row in r['rows']], dtype=np.uint8)
    core, tail = G[:, :73], G[:, 73:]
    print('rows 0..20 have a zero tail:', not tail[:21].any())
    A = tail[21:]
    print('tail rows:', [''.join(map(str, a)) for a in A])
    wmin = 99
    for coef in itertools.product(range(8), repeat=3):
        if any(coef):
            v = np.zeros(5, dtype=np.uint8)
            for c, a in zip(coef, A):
                v ^= M[c][a]
            wmin = min(wmin, int(np.count_nonzero(v)))
    print('minimum distance of the [5,3] tail code (all 511 nonzero words):', wmin)
    C2, C1 = core[:21], core
    for name, C in (('C2 [73,21]', C2), ('C1 [73,24]', C1)):
        E, pivs = rref(C)
        print(name, 'rank', len(E), ' closed under plain rotation:',
              closed(E, pivs, C, lambda row: np.roll(row, 1)),
              ' under twisted rotation:', closed(E, pivs, C, lambda row: M[np.roll(row, 1), np.roll(row, 1)]))
    E1, p1 = rref(C1)
    print('C2 inside C1:', all(in_span(E1, p1, row) for row in C2))
    for name, C in (('c73_21.txt', C2), ('c73_24.txt', C1)):
        open(out + '/' + name, 'w', newline='\n').write('\n'.join(''.join(map(str, row)) for row in C) + '\n')
        print('wrote', out + '/' + name)


main()
