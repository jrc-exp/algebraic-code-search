"""Store codewords of weight exactly d found by isd_sweep.py, after checking each one.

A word is stored only if it is a codeword of the record's stored matrix and has weight d.  Then
'distance_exact' is true for that record: d is a lower bound by the record's evidence and an upper
bound by the word.  The script stops with an error if a search result holds a codeword LIGHTER than
d, because that would disprove the record.

It can be run again whenever new search results exist.  It changes nothing else in a record.

usage: add_words.py <repo_root> plan|apply <isd_sweep.json> [more.json ...]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_labels as A  # noqa: E402
import check_basis as C  # noqa: E402


def main():
    root, mode = sys.argv[1], sys.argv[2]
    found = {}
    for f in sys.argv[3:]:
        for x in json.load(open(f, encoding='utf-8')):
            if x.get('word'):
                found.setdefault((x['file'], x['index']), []).append(x['word'])
    bad = 0
    for fname, q in C.FILES:
        F = A.Field(q)
        path = root + '/submissions/tier2_custom_verified/' + fname
        recs = C.load(path)
        added = have = 0
        for i, r in enumerate(recs):
            E, piv = F.rref(C.mat(r))
            for w in found.get((fname, i), []):
                if len(w) != r['n'] or not w.isdigit():
                    continue
                v = np.array([int(ch) for ch in w], dtype=np.uint8)
                if int(v.max()) >= q or not F.in_span(E, piv, v):
                    continue                      # a word of another matrix (an earlier state of the file)
                wt = int(np.count_nonzero(v))
                if 0 < wt < r['d']:
                    print(f"   LIGHTER WORD: [{r['n']},{r['k']},{r['d']}]_{q} has a codeword of weight {wt}: {w}")
                    bad += 1
                elif wt == r['d'] and not r.get('attaining_word'):
                    r['attaining_word'], r['distance_exact'] = w, True
                    added += 1
            have += bool(r.get('attaining_word'))
        print(f'##### {fname}: words added: {added}; records with a stored word of weight d: {have} of {len(recs)}')
        if mode == 'apply' and not bad and added:
            C.dump(path, recs)
    print('LIGHTER WORDS:', bad, '' if mode == 'apply' else '(plan only: nothing written)')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
