"""Candidate search in a family wider than the skew-cyclic codes: one-generator skew quasi-cyclic codes over GF(8).

usage: sqc8.py cells.txt seconds seed [index=2] [vet=30000]          (cells: lines "n k")

For index l and n = l*m (3 | m, k <= m) a code of the family is
      C(I, q) = { (a, a*q_1, .., a*q_{l-1}) : a in I },    I a left ideal of R_m = GF(8)[x; a -> a^2]/(x^m - 1),
with q_b in R_m.  It is closed under the skew shift applied to all l blocks at once.  Interleaving the blocks
turns that into the l-th power of the skew shift of length n, so for l = 2 these are codes closed under the
double shift but not under the single one.  deep8q.exe samples them (ideal types from pools8.py, fresh random
q_b for every sample) with the same staged estimator as deep8.

What comes out are ESTIMATES (the lightest word an information-set search finds), not proofs.  The GPU prover
checks closure under the single skew shift before it starts and prunes with it, so these codes cannot go through
the queue as it stands.  Survivors are written to gf8/q8_<n>_<k>_<i>.txt (blocks interleaved, so that the code is
closed under the Frobenius-twisted rotation by l places) and listed in gf8/candidates_sqc.jsonl,
a file the feeder does not read.  Env: SQC8_CLAIM (lanes sharing a cell list).
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

import cand8
import pools8
import skewq
import xnest

HERE, G, F, TABLE = cand8.HERE, cand8.G, cand8.F, cand8.TABLE
EXE = os.path.join(HERE, 'deep8r.exe')      # deep8q.cpp, index up to 8


def digits(s):
    return np.array([int(ch) for ch in s], np.uint8)


def rows_of(g, qs):
    """Rows with the blocks INTERLEAVED: position l*i + b holds coefficient i of block b (block 0 = a, block b =
    a*q_b).  In this layout the code is closed under c_j -> frob(c_{j-l}), the form stair8q.exe checks."""
    I = F.left_ideal(g)
    blocks = [I] + [np.array([F.mul(r, q) for r in I], np.uint8) for q in qs]
    out = np.zeros((len(I), len(blocks) * I.shape[1]), np.uint8)
    for b, B in enumerate(blocks):
        out[:, b::len(blocks)] = B
    return out


def main():
    cells = [tuple(map(int, l.split())) for l in open(sys.argv[1]) if l.strip()]
    seconds, seed = float(sys.argv[2]), int(sys.argv[3])
    idx = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    vet = int(sys.argv[5]) if len(sys.argv) > 5 else 30000
    claim = os.environ.get('SQC8_CLAIM')
    if claim:
        os.makedirs(os.path.join(G, 'claims'), exist_ok=True)
    for n, k in cells:
        m = n // idx
        if n % idx or m % 3 or k > m or m > 64 or f'{n},{k}' not in TABLE:
            continue
        if claim:
            try:
                os.close(os.open(os.path.join(G, 'claims', f'{claim}_{idx}_{n}_{k}'), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                continue
        tab = TABLE[f'{n},{k}'][0]
        best = xnest.best_map().get((n, k), tab)
        on_file = 0
        cpath = os.path.join(G, 'candidates_sqc.jsonl')
        for line in open(cpath) if os.path.exists(cpath) else []:
            try:
                c = json.loads(line)
            except ValueError:
                continue
            if (c['n'], c['k']) == (n, k):
                on_file = max(on_file, c['estimate'])
        target = max(best, on_file) + 1
        # ideals of rank three (whole components) are needed for k > 2m/3; the light words they hold are harmless
        # here, because the other blocks a*q_b of such a word are not light
        r3 = 3 * k > 2 * m
        if r3:
            os.environ['POOLS8_RANK3'] = '1'
        else:
            os.environ.pop('POOLS8_RANK3', None)
        pool = os.path.join(G, f'poolq_{m}_{k}{"_r3" if r3 else ""}.txt')
        if not os.path.exists(pool):
            mine = pool + f'.{os.getpid()}'
            try:
                pools8.cmd_pools([str(m), str(k), mine])
                os.replace(mine, pool)
            except (SystemExit, OSError):
                pass
        head = f'[{n},{k}] index {idx} table {tab} best {best}'
        if not os.path.exists(pool) or os.path.getsize(pool) < 20:
            print(time.strftime('%H:%M:%S ') + head + ': no type combination', flush=True)
            continue
        hist = []
        staged = None
        while True:
            out = subprocess.run([EXE, 'sample', pool, str(target), str(seconds), str(seed + 1000 * target), '30', '300',
                                  '3000', '-1', '3', '1', str(idx)], capture_output=True, text=True).stdout
            done = [l for l in out.splitlines() if l.startswith('DONE')]
            samples = done[0].split('samples=')[1].split()[0] if done else '?'
            good = None
            for l in out.splitlines():
                if not l.startswith('HIT'):
                    continue
                f = dict(t.split('=') for t in l.split()[1:])
                g, qs = digits(f['g']), [digits(t) for t in f['q'].split(',')]
                assert ''.join(map(str, F.mul(g, qs[0]))) == f['p'], 'product convention differs from deep8q'
                rows = rows_of(g, qs)
                assert len(rows) == k and len(F.rref(rows)) == k
                est = min(int(f['best']), xnest.isd(rows, vet, seed + 77))
                if est >= target and (good is None or est > good[0]):
                    good = (est, rows, f)
            hits = sum(1 for l in out.splitlines() if l.startswith('HIT'))
            hist.append(f'{target}:{hits}/{samples}')
            if good is None:
                break
            staged = good
            target = good[0] + 1
        if staged is None:
            print(time.strftime('%H:%M:%S ') + head + f': nothing at {target} ({" ".join(hist)})', flush=True)
            continue
        est, rows, f = staged
        i = 0
        while os.path.exists(os.path.join(G, f'q8_{n}_{k}_{i}.txt')):
            i += 1
        name = f'q8_{n}_{k}_{i}.txt'
        skewq.write_rows(os.path.join(G, name), rows)
        cand8.append(cpath, json.dumps({'n': n, 'k': k, 'estimate': est, 'table': tab, 'base': best, 'rows': f'gf8/{name}',
                                        'index': idx, 'm': m, 'g': f['g'], 'q': f['q'], 'kind': 'skew quasi-cyclic, one generator'}))
        print(time.strftime('%H:%M:%S ') + head + f': staged {name} at estimate {est} (+{est - tab} on the table, '
              f'+{est - best} on best; {" ".join(hist)})', flush=True)


if __name__ == '__main__':
    main()
