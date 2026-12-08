"""Second pass over the derived Tier-2 records whose stored matrix is not the stated recipe applied
to the parent stored in the same file.  Looser tests, to separate 'same code, recipe worded
differently' from 'a different code':

  shorten m coords : stored rows, with m zero columns re-inserted at ANY contiguous position, lie in
                     the parent (also after applying a power of Frobenius to every entry)
  delete m coords  : stored equals the parent punctured on ANY contiguous window (same, with Frobenius)
  append m zeros   : stored has m all-zero columns, and without them equals the parent
Writes the list of records that fail every test to <out_json>.

usage: audit_labels2.py <repo_root> <out_json>
"""
import json
import sys

import numpy as np

sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import audit_labels as A  # noqa: E402  (its main() is guarded below)


def loose(F, recipe, P, G, npow):
    n = P.shape[1]
    EP, pp = F.rref(P)
    ms, md, mp = A.RX_SHORT.match(recipe), A.RX_DEL.match(recipe), A.RX_PAD.match(recipe)
    if ms:
        m = int(ms.group(2)) - int(ms.group(1)) + 1
        if G.shape[1] != n - m:
            return 'length does not fit'
        for e in range(npow):
            H = np.array([F.frob(row, e) for row in G])
            for j in range(n - m + 1):
                X = np.hstack([H[:, :j], np.zeros((len(H), m), dtype=np.uint8), H[:, j:]])
                if all(F.in_span(EP, pp, v) for v in X):
                    return f'same code: shortened on {j}..{j + m - 1}' + (f', entries raised to p^{e}' if e else '')
        return None
    if md:
        m = int(md.group(2)) - int(md.group(1)) + 1
        if G.shape[1] != n - m:
            return 'length does not fit'
        for e in range(npow):
            H = np.array([F.frob(row, e) for row in G])
            for j in range(n - m + 1):
                if F.same(np.delete(P, list(range(j, j + m)), axis=1), H):
                    return f'same code: punctured on {j}..{j + m - 1}' + (f', entries raised to p^{e}' if e else '')
        return None
    if mp:
        m = int(mp.group(1))
        zc = [j for j in range(G.shape[1]) if not G[:, j].any()]
        if len(zc) == m and F.same(np.delete(G, zc, axis=1), P):
            return f'same code: zero columns at {zc}'
        return None
    return 'recipe not parsed'


def main():
    root, out = sys.argv[1], sys.argv[2]
    report = []
    for fname, q in (('tier2_gf8_777.json', 8), ('tier2_gf9_137.json', 9)):
        F = A.Field(q)
        recs = json.load(open(root + '/submissions/tier2_custom_verified/' + fname, encoding='utf-8'))
        mats = [np.array([[int(ch) for ch in row] for row in r['rows']], dtype=np.uint8) for r in recs]
        parents = {}
        for i, r in enumerate(recs):
            m = A.RX_ANY_SELF.match(r['provenance'])
            if m:
                parents[m.group(2)] = i
        same = diff = 0
        for i, (r, G) in enumerate(zip(recs, mats)):
            m = A.RX_FROM.match(r['provenance'])
            if not m or m.group(2) not in parents:
                continue
            recipe = m.group(8)
            if not (A.RX_SHORT.match(recipe) or A.RX_DEL.match(recipe) or A.RX_PAD.match(recipe)):
                continue
            P = mats[parents[m.group(2)]]
            ms, md, mp = A.RX_SHORT.match(recipe), A.RX_DEL.match(recipe), A.RX_PAD.match(recipe)
            if ms:
                X = A.shorten(F, P, list(range(int(ms.group(1)), int(ms.group(2)) + 1)))
            elif md:
                X = np.delete(P, list(range(int(md.group(1)), int(md.group(2)) + 1)), axis=1)
            else:
                X = np.hstack([P, np.zeros((len(P), int(mp.group(1))), dtype=np.uint8)])
            if X.shape[1] == G.shape[1] and F.same(X, G):
                continue
            verdict = loose(F, recipe, P, G, 3 if q == 8 else 2)
            if verdict and verdict.startswith('same code'):
                same += 1
            else:
                diff += 1
                report.append({'file': fname, 'index': i, 'n': r['n'], 'k': r['k'], 'd': r['d'],
                               'parent': m.group(2), 'recipe': recipe, 'source_file': r['source_file'],
                               'subtier': r['subtier'], 'why': verdict or 'no placement of the recipe reproduces the stored code'})
        print(f'{fname}: of the derived records that failed the strict test, {same} are the same code under a'
              f' looser reading, {diff} are a different code')
    json.dump(report, open(out, 'w'), indent=1)
    print('wrote', out, len(report), 'records')


if __name__ == '__main__':
    main()
