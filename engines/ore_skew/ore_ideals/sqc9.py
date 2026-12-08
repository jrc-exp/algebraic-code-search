"""Candidate search over GF(9) in a family wider than the skew-cyclic codes: one-generator skew quasi-cyclic codes.
GF(9) version of sqc8.py.

usage: sqc9.py cells.txt seconds seed [index=2] [vet=30000]          (cells: lines "n k")

For index l and n = l*m (m even, k <= m) a code of the family is
      C(I, q) = { (a, a*q_1, .., a*q_{l-1}) : a in I },    I a left ideal of R_m = GF(9)[x; a -> a^3]/(x^m - 1),
with q_b in R_m.  It is closed under the skew shift applied to all l blocks at once.  deep9q.exe samples them
(ideal types from skew9.py, fresh random q_b for every sample) with the staged estimator of deep9c.

What comes out are ESTIMATES (the lightest word an information-set search finds), not proofs.  Survivors are
written to gf9/q9_<n>_<k>_<i>.txt with the blocks interleaved (position l*i + b = coefficient i of block b), so
that the code is closed under the Frobenius-twisted rotation by l places, the form stair9q.exe and
skew_verify9q.exe check, and listed in gf9/candidates_sqc.jsonl (a file no GPU feeder reads).
Env: SQC9_CLAIM (lanes sharing a cell list).
"""
import contextlib
import io
import json
import os
import random
import subprocess
import sys
import time

import numpy as np

import skew9
import xnest9

HERE, G, F, TABLE = xnest9.HERE, xnest9.G, xnest9.F, xnest9.TABLE
EXE = os.path.join(HERE, 'deep9q.exe')


def digits(s):
    return np.array([int(ch) for ch in s], np.uint8)


def rows_of(g, qs):
    """Rows with the blocks INTERLEAVED: position l*i + b holds coefficient i of block b (block 0 = a, block b =
    a*q_b).  In this layout the code is closed under c_j -> frob(c_{j-l})."""
    I = F.left_ideal(g)
    blocks = [I] + [np.array([F.mul(r, q) for r in I], np.uint8) for q in qs]
    out = np.zeros((len(I), len(blocks) * I.shape[1]), np.uint8)
    for b, B in enumerate(blocks):
        out[:, b::len(blocks)] = B
    return out


def get_pool(m, k, seed):
    """Pool file of ideal types of dimension k in R_m (rank two allowed in components of degree <= full, the
    smallest full that gives a combination).  None if R_m has no left ideal of dimension k."""
    for full in (1, 2, 4, 99):
        pool = os.path.join(G, f'poolq_{m}_{k}_f{full}.txt')
        if os.path.exists(pool) and os.path.getsize(pool) > 20:
            return pool
    comps = skew9.setup(F, m, random.Random(m))
    for full in (1, 2, 4, 99):
        if not skew9.types_for(comps, k, full):
            continue
        pool = os.path.join(G, f'poolq_{m}_{k}_f{full}.txt')
        mine = pool + f'.{os.getpid()}'
        with contextlib.redirect_stdout(io.StringIO()):
            skew9.cmd_pools([str(m), str(k), mine, '8', str(seed), str(full), '60'])
        try:
            os.replace(mine, pool)
        except OSError:
            pass
        return pool if os.path.exists(pool) else None
    return None


def main():
    cells = [tuple(map(int, l.split()[:2])) for l in open(sys.argv[1]) if l.strip()]
    seconds, seed = float(sys.argv[2]), int(sys.argv[3])
    idx = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    vet = int(sys.argv[5]) if len(sys.argv) > 5 else 30000
    claim = os.environ.get('SQC9_CLAIM')
    if claim:
        os.makedirs(os.path.join(G, 'claims'), exist_ok=True)
    env = dict(os.environ)          # the sampler runs below normal priority (its default), so proofs and other agents go first
    env.pop('DEEP9_NORMAL', None)
    for n, k in cells:
        m = n // idx
        if n % idx or m % 2 or k > m or n > 128 or f'{n},{k}' not in TABLE:
            continue
        if claim:
            try:
                os.close(os.open(os.path.join(G, 'claims', f'{claim}_{idx}_{n}_{k}'), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                continue
        tab = TABLE[f'{n},{k}'][0]
        best = xnest9.best_map().get((n, k), tab)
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
        head = f'[{n},{k}] index {idx} table {tab} best {best}'
        pool = get_pool(m, k, seed)
        if pool is None:
            print(time.strftime('%H:%M:%S ') + head + ': no type combination', flush=True)
            continue
        hist = []
        staged = None
        while True:
            out = subprocess.run([EXE, 'sample', pool, str(target), str(seconds), str(seed + 1000 * target), '30', '300',
                                  '3000', '-1', '3', '1', '0', str(idx)], capture_output=True, text=True, env=env).stdout
            done = [l for l in out.splitlines() if l.startswith('DONE')]
            samples = done[0].split('samples=')[1].split()[0] if done else '?'
            good = None
            for l in out.splitlines():
                if not l.startswith('HIT'):
                    continue
                f = dict(t.split('=') for t in l.split()[1:])
                g, qs = digits(f['g']), [digits(t) for t in f['q'].split(',')] if 'q' in f else []          # index 1: the skew-cyclic code R*g itself
                assert not qs or ''.join(map(str, F.mul(g, qs[0]))) == f['p'], 'product convention differs from deep9q'
                rows = rows_of(g, qs)
                assert len(rows) == k and len(F.rref(rows)) == k
                est = min(int(f['best']), xnest9.isd(rows, vet, seed + 77))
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
        while os.path.exists(os.path.join(G, f'q9_{n}_{k}_{i}.txt')):
            i += 1
        name = f'q9_{n}_{k}_{i}.txt'
        skew9.write_rows(os.path.join(G, name), rows)
        xnest9.append(cpath, json.dumps({'q': 9, 'n': n, 'k': k, 'estimate': est, 'table': tab, 'base': best, 'rows': f'gf9/{name}',
                                         'index': idx, 'm': m, 'g': f['g'], 'q_blocks': f.get('q', ''),
                                         'kind': 'skew quasi-cyclic, one generator' if idx > 1 else 'skew-cyclic'}))
        print(time.strftime('%H:%M:%S ') + head + f': staged {name} at estimate {est} (+{est - tab} on the table, '
              f'+{est - best} on best; {" ".join(hist)})', flush=True)


if __name__ == '__main__':
    main()
