"""Candidate search over GF(9) among one-generator skew quasi-NEGAcyclic codes (blocks modulo x^h + 1).
Sister of sqc9.py (blocks modulo x^h - 1).

usage: sqn9.py cells.txt seconds seed [index=2] [vet=30000]          (cells: lines "n k")

For index l and n = l*h with h a multiple of 4 and k <= h, a code of the family is
      C(I, q) = { (a, a*q_1, .., a*q_(l-1)) : a in I },    I a left ideal of S_h = GF(9)[x; a -> a^3]/(x^h + 1),
with q_b in S_h.  x^h + 1 is central (h even, -1 fixed by the Frobenius map), so S_h is a ring and a*q_b is well
defined.  When h/2 is odd the substitution x -> c*x with c a non-square (c^4 = -1) turns x^h + 1 into x^h - 1,
so that case is the sqc9.py family again and is skipped here; for h a multiple of 4 the two families differ.

S_h is realised inside R_2h = GF(9)[x; a -> a^3]/(x^2h - 1) as the product of the components that divide
x^h + 1: their elements are (-c | c), and c -> (-c | c) is the ring isomorphism.  So skew9.py's ideal types of
R_2h restricted to those components (pools "plus") give the ideals, and deep9n.exe (fold = 1, index l) samples
(I, q) with the staged estimator on the halves.

What comes out are ESTIMATES (the lightest word an information-set search finds), not proofs.  Survivors are
written to gf9/nq9_<n>_<k>_<i>.txt with the blocks interleaved (position l*i + b = coefficient i of block b):
the code is closed under  s_j = frob(c_(j-l)),  times -1 on the l places that wrapped round, which is what
stair9q.exe and skew_verify9q.exe check when called with lam = 2.  They are listed in gf9/candidates_sqc.jsonl
with "lam": 2, which sqc_prove.py passes on.   Env: SQN9_CLAIM (lanes sharing a cell list).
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
EXE = os.path.join(HERE, 'deep9n.exe')


def digits(s):
    return np.array([int(ch) for ch in s], np.uint8)


def rows_of(g, qs):
    """Rows of the code of length l*h: for a basis of I = R_2h*g (rows (-c | c)) the halves c of a and of a*q_b,
    INTERLEAVED (position l*i + b holds coefficient i of block b)."""
    I = F.left_ideal(g)
    h = I.shape[1] // 2
    blocks = [I] + [np.array([F.mul(r, q) for r in I], np.uint8) for q in qs]
    out = np.zeros((len(I), len(blocks) * h), np.uint8)
    for b, B in enumerate(blocks):
        assert not F.ADD[B[:, :h], B[:, h:]].any(), 'a block is not of the form (-c | c)'
        out[:, b::len(blocks)] = B[:, h:]
    return out


def consta_closed(rows, l):
    """Is the row space closed under s_j = frob(c_(j-l)), times -1 on the wrapped places?"""
    k = len(rows)
    for r in rows:
        s = np.roll(F.FR[r], l)
        s[:l] = F.MUL[2][s[:l]]
        if len(F.rref(np.vstack([rows, s[None, :]]))) != k:
            return False
    return True


def plus_components(n2):
    comps = skew9.setup(F, n2, random.Random(n2))
    xh = np.zeros(n2, np.uint8)
    xh[n2 // 2] = 1
    return [c for c in comps if not F.add(F.mul(xh, c.eps), c.eps).any()]


def get_pool(h, k, seed):
    """Pool file of ideal types of dimension k in S_h (as ideals of R_2h in the components dividing x^h + 1; rank
    two allowed in components of degree <= full, the smallest full that gives a combination).  None if there is
    no left ideal of dimension k."""
    for full in (1, 2, 4, 99):
        pool = os.path.join(G, f'pooln_{h}_{k}_f{full}.txt')
        if os.path.exists(pool) and os.path.getsize(pool) > 20:
            return pool
    comps = plus_components(2 * h)
    for full in (1, 2, 4, 99):
        if not skew9.types_for(comps, k, full):
            continue
        pool = os.path.join(G, f'pooln_{h}_{k}_f{full}.txt')
        mine = pool + f'.{os.getpid()}'
        with contextlib.redirect_stdout(io.StringIO()):
            skew9.cmd_pools([str(2 * h), str(k), mine, '8', str(seed), str(full), '60', 'plus'])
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
    claim = os.environ.get('SQN9_CLAIM')
    if claim:
        os.makedirs(os.path.join(G, 'claims'), exist_ok=True)
    env = dict(os.environ)          # the sampler runs below normal priority (its default), so proofs and other agents go first
    env.pop('DEEP9_NORMAL', None)
    for n, k in cells:
        h = n // idx
        if n % idx or h % 4 or k > h or h > 64 or f'{n},{k}' not in TABLE:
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
        head = f'[{n},{k}] negacyclic index {idx} table {tab} best {best}'
        pool = get_pool(h, k, seed)
        if pool is None:
            print(time.strftime('%H:%M:%S ') + head + ': no type combination', flush=True)
            continue
        hist = []
        staged = None
        while True:
            out = subprocess.run([EXE, 'sample', pool, str(target), str(seconds), str(seed + 1000 * target), '30', '300',
                                  '3000', '-1', '3', '1', '1', str(idx)], capture_output=True, text=True, env=env).stdout
            done = [l for l in out.splitlines() if l.startswith('DONE')]
            samples = done[0].split('samples=')[1].split()[0] if done else '?'
            good = None
            for l in out.splitlines():
                if not l.startswith('HIT'):
                    continue
                f = dict(t.split('=') for t in l.split()[1:])
                g = digits(f['g'])
                qs = [digits(t) for t in f['q'].split(',')] if 'q' in f else []
                if qs:
                    assert ''.join(map(str, F.mul(g, qs[0]))) == f['p'], 'product convention differs from deep9n'
                rows = rows_of(g, qs)
                assert len(rows) == k and len(F.rref(rows)) == k and consta_closed(rows, idx)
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
        while os.path.exists(os.path.join(G, f'nq9_{n}_{k}_{i}.txt')):
            i += 1
        name = f'nq9_{n}_{k}_{i}.txt'
        skew9.write_rows(os.path.join(G, name), rows)
        xnest9.append(cpath, json.dumps({'q': 9, 'n': n, 'k': k, 'estimate': est, 'table': tab, 'base': best, 'rows': f'gf9/{name}',
                                         'index': idx, 'm': h, 'lam': 2, 'g': f['g'], 'q_blocks': f.get('q', ''),
                                         'kind': 'skew quasi-negacyclic, one generator'}))
        print(time.strftime('%H:%M:%S ') + head + f': staged {name} at estimate {est} (+{est - tab} on the table, '
              f'+{est - best} on best; {" ".join(hist)})', flush=True)


if __name__ == '__main__':
    main()
