"""Assemble submissions/tier2_custom_verified/label_audit.json from the output of mismatch_justify.py.

Every record listed is a Tier-2 record whose stored matrix is NOT the code its provenance label
describes.  Each gets one status:

  justified          the stored matrix follows from another stored record by a standard rule
                     (subcode, shortening, puncturing, appended columns), and that record's matrix
                     matches its own label or is itself justified (chains end outside this list)
  proved_directly    the stored matrix was identified and its distance proved again (one record)
  matrix_unverified  no relation of the stored matrix to a proved code is known.  The cell value
                     still follows from the code the label names; 'replacement_rows' is that code,
                     computed by applying the label's recipe to the parent stored in the same file.

The notes on the lighter-word search and on the direct proof are observations from runs made on
2026-12-08; the commands are in verifiers/label_audit/README.md.

usage: build_label_audit.py <repo_root> <justified_json from mismatch_justify.py> <out_json>
"""
import json
import re
import sys

import numpy as np

sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import audit_labels as A  # noqa: E402

# Lee-Brickell search, 60,000 rounds, seed 11 (isd8_targets.py).  It can find a lighter word; finding
# none proves nothing.  'control' is a random code of the same length and dimension, same effort.
ISD = {
    (83, 25, 38): {'lightest_found': 38, 'words_at_d': 50, 'control_lightest': 36},
    (82, 25, 37): {'lightest_found': 37, 'words_at_d': 32, 'control_lightest': 34},
    (79, 38, 24): {'lightest_found': 24, 'words_at_d': 30, 'control_lightest': 23},
    (78, 37, 24): {'lightest_found': 24, 'words_at_d': 17, 'control_lightest': 23},
}

PROOF_78_24_36 = {
    'what_the_matrix_is': 'Construction X on two plain cyclic codes of length 73 over GF(8): rows 0..20 span '
                          'C2 = [73,21] with a zero tail, rows 21..23 extend it to C1 = [73,24] and carry the '
                          'tail rows 11111, 12345, 14567 (a [5,3,3] code).  C2 is contained in C1.',
    'bound': 'd >= min(d(C2), d(C1) + 3) = min(36, 33 + 3) = 36',
    'runs': [
        'stair8 c73_21.txt 35 <threads> 3 20 0  ->  no nonzero word of weight <= 35 (5,302,186,881 words listed)',
        'stair8 c73_24.txt 32 <threads> 3 20 0  ->  no nonzero word of weight <= 32 (30,669,395,465 words listed)',
    ],
    'upper_bound': 'the lighter-word search found words of weight 36, so d = 36',
    'how_to_repeat': 'x78_components.py writes c73_21.txt and c73_24.txt; stair8.cpp is in verifiers/skew_provers/',
}


def rows_of(X):
    return [''.join(str(int(v)) for v in row) for row in X]


def main():
    root, src, out = sys.argv[1], sys.argv[2], sys.argv[3]
    just = json.load(open(src, encoding='utf-8'))
    files = {'tier2_gf8_777.json': 8, 'tier2_gf9_137.json': 9}
    recs = {f: json.load(open(root + '/submissions/tier2_custom_verified/' + f, encoding='utf-8')) for f in files}
    mats = {f: [np.array([[int(ch) for ch in row] for row in r['rows']], dtype=np.uint8) for r in recs[f]]
            for f in files}
    bad_index = {(t['file'], t['index']) for t in just}
    records = []
    for t in just:
        f, i = t['file'], t['index']
        q = files[f]
        F = A.Field(q)
        r = recs[f][i]
        key = (r['n'], r['k'], r['d'])
        row = {'file': f, 'index': i, 'cell': f"[{r['n']},{r['k']},{r['d']}]_{q}", 'n': r['n'], 'k': r['k'],
               'd': r['d'], 'label': t['label'], 'label_kind': t['kind'], 'subtier': t['subtier'],
               'source_file': t['source_file'], 'matrix_sha256': r['matrix_sha256']}
        if t['justified_by']:
            row['status'] = 'justified'
            row['justified_by'] = t['justified_by']
        elif (f, key) == ('tier2_gf8_777.json', (78, 24, 36)):
            row['status'] = 'proved_directly'
            row['proof'] = PROOF_78_24_36
        else:
            row['status'] = 'matrix_unverified'
            m = re.search(r'code (\S+) \[(\d+),(\d+),(\d+)\]_\d', t['label'])
            tag = m.group(1)
            par = [j for j, p in enumerate(recs[f]) if (tag + ' [') in p['provenance'] and ' itself' in p['provenance']]
            assert len(par) == 1, (key, tag, par)
            j = par[0]
            P = mats[f][j]
            E, pivs = F.rref(P)
            closed = all(F.in_span(E, pivs, F.frob(np.roll(v, 1), 1)) for v in P)
            ms = re.search(r'shorten on coordinates (\d+)\.\.(\d+)', t['label'])
            mp = re.search(r'append (\d+) zero column', t['label'])
            if ms:
                X = A.shorten(F, P, list(range(int(ms.group(1)), int(ms.group(2)) + 1)))
                rule = f"shorten the stored parent on coordinates {ms.group(1)}..{ms.group(2)}"
            else:
                X = np.hstack([P, np.zeros((len(P), int(mp.group(1))), dtype=np.uint8)])
                rule = f"append {mp.group(1)} zero column(s) to the stored parent"
            assert X.shape == (r['k'], r['n']) and len(F.rref(X)[1]) == r['k'], (key, X.shape)
            assert not F.same(X, mats[f][i])
            p = recs[f][j]
            row['cell_supported_by'] = {
                'rule': rule, 'parent_index': j, 'parent_cell': f"[{p['n']},{p['k']},{p['d']}]_{q}",
                'parent_label': p['provenance'],
                'parent_matrix_is_skew_cyclic': bool(closed),
                'parent_in_this_audit_list': (f, j) in bad_index,
            }
            row['replacement_rows'] = rows_of(X)
            row['lighter_word_search_on_stored_matrix'] = ISD[key]
        records.append(row)

    def count(f, status=None):
        return sum(1 for x in records if x['file'] == f and (status is None or x['status'] == status))

    summary = {f: {'records_in_file': len(recs[f]), 'label_does_not_match_matrix': count(f),
                   'justified': count(f, 'justified'), 'proved_directly': count(f, 'proved_directly'),
                   'matrix_unverified': count(f, 'matrix_unverified'),
                   'of_these_flagged_tier_2A': sum(1 for x in records if x['file'] == f and 'Tier 2A' in x['subtier'])}
               for f in files}
    doc = {
        'title': 'Tier-2 label audit: records whose stored matrix is not the code named in the label',
        'date': '2026-12-08',
        'read_first': 'submissions/tier2_custom_verified/LABEL_AUDIT.md',
        'summary': summary,
        'rules': {
            'sub': 'same length, larger dimension: the stored matrix spans a subcode of the justifying record',
            'short': 'the stored matrix is the justifying record shortened on t contiguous coordinates',
            'punct': 'the stored matrix is the justifying record punctured on t contiguous coordinates; its d is at least t larger',
            'pad': 'the stored matrix with t columns removed is the justifying record',
            'note': 'entries may be raised to a power of Frobenius, which changes no weight',
        },
        'records': records,
    }
    json.dump(doc, open(out, 'w', encoding='utf-8', newline='\n'), indent=1)
    print('wrote', out, len(records), 'records')
    for f in files:
        print(' ', f, summary[f])


if __name__ == '__main__':
    main()
