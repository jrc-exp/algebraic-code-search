"""Lee-Brickell search (sums of at most two systematic rows) on EVERY Tier-2 stored matrix.

Two uses:
  * falsification: a word lighter than the stated d would disprove the record as stored;
  * upper bound:   a word of weight exactly d shows the stated d is the exact minimum distance,
                   given the lower bound.
Finding no lighter word proves nothing.

For each record the search runs at least MIN_ROUNDS rounds and then stops as soon as a word of
weight <= d is known, or after CAP seconds.  With <audit_json> given, the 'replacement_rows' of
that file are searched in place of the stored rows of those records.

usage: isd_sweep.py <repo_root> <out_json> [workers=6] [cap_seconds=25] [min_rounds=300] [audit_json|-] [missing]
       with a seventh argument 'missing', only the records without a stored word of weight d are searched
"""
import json
import multiprocessing as mp
import sys
import time

import numpy as np

sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import audit_labels as A  # noqa: E402

FILES = (('tier2_gf8_777.json', 8), ('tier2_gf9_137.json', 9))
_F = {}


def field(q):
    if q not in _F:
        _F[q] = A.Field(q)
    return _F[q]


def systematic(F, G, perm):
    X = G[:, perm].copy()
    k, n = X.shape
    r = 0
    for c in range(n):
        nz = np.nonzero(X[r:, c])[0]
        if len(nz) == 0:
            continue
        p = r + nz[0]
        if p != r:
            X[[r, p]] = X[[p, r]]
        X[r] = F.M[F.INV[X[r, c]]][X[r]]
        f = X[:, c].copy()
        f[r] = 0
        X = F.A[X, F.NEG[F.M[f[:, None], X[r][None, :]]]]
        r += 1
        if r == k:
            break
    return X


def search(q, rows, d, have_word, cap, min_rounds, seed):
    F = field(q)
    G = np.array([[int(ch) for ch in row] for row in rows], dtype=np.uint8)
    k, n = G.shape
    rng = np.random.default_rng(seed)
    MC = F.M[1:q]
    best, word, rounds, t0 = n + 1, None, 0, time.time()
    while True:
        perm = rng.permutation(n)
        X = systematic(F, G, perm)
        S = MC[:, X]
        for i in range(-1, k - 1):
            W = X if i < 0 else F.A[X[i][None, None, :], S[:, i + 1:, :]].reshape(-1, n)
            wt = np.count_nonzero(W, axis=1)
            j = int(wt.argmin())
            if int(wt[j]) < best:
                best = int(wt[j])
                v = np.empty(n, dtype=np.uint8)
                v[perm] = W[j]
                v = F.M[F.INV[v[np.nonzero(v)[0][0]]]][v]
                word = ''.join(str(int(x)) for x in v)
        rounds += 1
        if rounds >= min_rounds and (best <= d or have_word or time.time() - t0 > cap):
            break
    return best, word, rounds, round(time.time() - t0, 1)


def job(args):
    fname, idx, q, n, k, d, rows, have_word, cap, min_rounds, tag = args
    best, word, rounds, secs = search(q, rows, d, have_word, cap, min_rounds, 1000 * q + idx)
    return {'file': fname, 'index': idx, 'n': n, 'k': k, 'd': d, 'matrix': tag, 'lightest_found': best,
            'word': word, 'rounds': rounds, 'seconds': secs}


def main():
    root, out = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    cap = float(sys.argv[4]) if len(sys.argv) > 4 else 25.0
    min_rounds = int(sys.argv[5]) if len(sys.argv) > 5 else 300
    repl = {}
    missing_only = len(sys.argv) > 7 and sys.argv[7] == 'missing'
    if len(sys.argv) > 6 and sys.argv[6] != '-':
        for t in json.load(open(sys.argv[6], encoding='utf-8'))['records']:
            if 'replacement_rows' in t:
                repl[(t['file'], t['index'])] = t['replacement_rows']
    jobs = []
    for fname, q in FILES:
        recs = json.load(open(root + '/submissions/tier2_custom_verified/' + fname, encoding='utf-8'))
        F = field(q)
        for i, r in enumerate(recs):
            rows, tag = r['rows'], 'stored'
            if (fname, i) in repl:
                rows, tag = repl[(fname, i)], 'replacement'
            w = r.get('attaining_word')
            have = False
            if tag == 'stored' and isinstance(w, str) and len(w) == r['n']:
                v = np.array([int(ch) for ch in w], dtype=np.uint8)
                G = np.array([[int(ch) for ch in row] for row in rows], dtype=np.uint8)
                E, piv = F.rref(G)
                have = F.in_span(E, piv, v) and int(np.count_nonzero(v)) == r['d']
            if missing_only and have:
                continue
            jobs.append((fname, i, q, r['n'], r['k'], r['d'], rows, have, cap, min_rounds, tag))
    print(len(jobs), 'matrices;', sum(1 for j in jobs if j[7]), 'already have a stored word of weight d', flush=True)
    res, t0 = [], time.time()
    with mp.Pool(workers) as pool:
        for x in pool.imap_unordered(job, jobs, chunksize=4):
            res.append(x)
            if x['lightest_found'] < x['d']:
                print('LIGHTER WORD:', x['file'], x['index'], (x['n'], x['k'], x['d']), 'found', x['lightest_found'], flush=True)
            if len(res) % 100 == 0:
                print(len(res), 'done', round(time.time() - t0), 's', flush=True)
    res.sort(key=lambda x: (x['file'], x['index']))
    json.dump(res, open(out, 'w', encoding='utf-8', newline='\n'), indent=0)
    lighter = [x for x in res if x['lightest_found'] < x['d']]
    exact = [x for x in res if x['lightest_found'] == x['d']]
    print('done:', len(res), 'matrices;', len(lighter), 'with a word lighter than d;', len(exact),
          'with a word of weight exactly d found;', len(res) - len(lighter) - len(exact), 'with only heavier words found')


if __name__ == '__main__':
    main()
