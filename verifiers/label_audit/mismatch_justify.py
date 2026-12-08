"""Can every Tier-2 record whose stored matrix does not match its label still be justified from
other stored records by a standard rule?

A record m = [n,k,d] is justified by a record j = [n2,k2,d2] when the stored matrices satisfy one of
  sub   : n2 = n,     k2 > k,      d2 >= d      and  m is a subcode of j
  short : n2 = n + t, k2 = k + t,  d2 >= d      and  m is j shortened on t contiguous coordinates
  punct : n2 = n + t, k2 = k,      d2 >= d + t  and  m is j punctured on t contiguous coordinates
  pad   : n2 = n - t, k2 = k,      d2 >= d      and  m with t columns removed is j (any appended columns)
(entries of m may be raised to a power of Frobenius, which changes no weight), and j is itself
either a record whose matrix matches its own label or a justified record.  Chains must end outside
the mismatched set, so two mismatched records cannot justify each other.

usage: mismatch_justify.py <repo_root> <mismatch_json> <out_json>
"""
import itertools
import json
import sys

import numpy as np

sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import audit_labels as A  # noqa: E402

SELF_BAD = {
    # skew-cyclic 'itself' records without the twisted rotation, then Construction X 'itself'
    # records in which audit_xshape.py finds no core-plus-tail shape
    'tier2_gf8_777.json': [(78, 24, 36), (81, 25, 37), (84, 25, 39), (81, 28, 34),
                           (106, 16, 65), (86, 23, 42), (85, 24, 40), (86, 24, 41), (87, 24, 42), (128, 24, 70),
                           (86, 25, 40), (82, 26, 37), (85, 26, 39), (94, 26, 45), (85, 27, 38), (87, 27, 39),
                           (94, 27, 44), (85, 28, 37), (109, 28, 52), (91, 30, 39), (92, 30, 40), (87, 31, 35),
                           (88, 31, 36), (94, 31, 40), (92, 32, 37), (92, 34, 35), (82, 49, 19), (79, 53, 15),
                           (83, 56, 15)],
    # the three GF(9) records flagged by audit_labels.py turned out to have their symmetry with a
    # sign (gf9_qc_probe.py), so nothing is listed here
    'tier2_gf9_137.json': [],
}


def edges(F, npow, recs, mats, rr, i):
    r, G = recs[i], mats[i]
    k, n = G.shape
    d = r['d']
    out = []
    for e in range(npow):
        H = np.array([F.frob(row, e) for row in G])
        for j, (r2, P) in enumerate(zip(recs, mats)):
            if j == i:
                continue
            k2, n2 = P.shape
            d2 = r2['d']
            EP, pp = rr[j]
            if n2 == n and k2 > k and d2 >= d:
                if all(F.in_span(EP, pp, v) for v in H):
                    out.append(('sub', j))
            t = n2 - n
            if 1 <= t <= 6 and k2 == k + t and d2 >= d:
                for s in range(n + 1):
                    X = np.hstack([H[:, :s], np.zeros((k, t), dtype=np.uint8), H[:, s:]])
                    if all(F.in_span(EP, pp, v) for v in X):
                        out.append(('short', j))
                        break
            if 1 <= t <= 6 and k2 == k and d2 >= d + t:
                for s in range(n + 1):
                    if F.same(np.delete(P, list(range(s, s + t)), axis=1), H):
                        out.append(('punct', j))
                        break
            t = n - n2
            if 1 <= t <= 3 and k2 == k and d2 >= d:
                for cols in itertools.combinations(range(n), t) if t == 1 else [tuple(range(s, s + t)) for s in range(n - t + 1)]:
                    if F.same(np.delete(H, list(cols), axis=1), P):
                        out.append(('pad', j))
                        break
    return sorted(set(out))


def main():
    root, src, out = sys.argv[1], sys.argv[2], sys.argv[3]
    todo = json.load(open(src, encoding='utf-8'))
    final = []
    for fname, q in (('tier2_gf8_777.json', 8), ('tier2_gf9_137.json', 9)):
        F = A.Field(q)
        npow = 3 if q == 8 else 2
        recs = json.load(open(root + '/submissions/tier2_custom_verified/' + fname, encoding='utf-8'))
        mats = [np.array([[int(ch) for ch in row] for row in r['rows']], dtype=np.uint8) for r in recs]
        rr = [F.rref(G) for G in mats]
        bad = {t['index']: 'derived' for t in todo if t['file'] == fname}
        for key in SELF_BAD[fname]:
            for i, r in enumerate(recs):
                if (r['n'], r['k'], r['d']) == key and ' itself' in r['provenance']:
                    bad[i] = 'itself'
        E = {i: edges(F, npow, recs, mats, rr, i) for i in bad}
        just = {}
        changed = True
        while changed:
            changed = False
            for i in bad:
                if i in just:
                    continue
                for kind, j in E[i]:
                    if j not in bad or j in just:
                        just[i] = (kind, j)
                        changed = True
                        break
        print(f'##### {fname}: {len(bad)} records with a matrix that does not match its label;'
              f' {len(just)} justified from other stored records, {len(bad) - len(just)} not')
        for i in sorted(bad, key=lambda i: (recs[i]['n'], recs[i]['k'])):
            r = recs[i]
            row = {'file': fname, 'index': i, 'n': r['n'], 'k': r['k'], 'd': r['d'], 'label': r['provenance'],
                   'kind': bad[i], 'subtier': r['subtier'], 'source_file': r['source_file']}
            if i in just:
                kind, j = just[i]
                p = recs[j]
                row['justified_by'] = {'rule': kind, 'index': j, 'n': p['n'], 'k': p['k'], 'd': p['d'],
                                       'label': p['provenance'], 'via_mismatched_record': j in bad}
            else:
                row['justified_by'] = None
                print(f'   NOT JUSTIFIED [{r["n"]},{r["k"]},{r["d"]}] ({bad[i]}) {r["provenance"][:90]}'
                      f'   candidate edges: {[(kind, recs[j]["n"], recs[j]["k"], recs[j]["d"]) for kind, j in E[i]]}')
            final.append(row)
    json.dump(final, open(out, 'w'), indent=1)
    print('wrote', out)


main()
