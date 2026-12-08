"""Construction X from nested pairs built on purpose around the proved skew-cyclic GF(8) parents.

usage: xnest.py [maxdeg=3] [vet=30000] [only=<parent name substring>]

For every proved skew-cyclic parent P = [n, k, dP] (parents_skew_gf8.json and parents_skew_gf8_gpu.json):
  up   : supercodes S = P + J, J a minimal left ideal of a component of degree <= maxdeg (gap m = its degree),
         and one level further (S + J', total gap <= 3).  Pair P < S, P proved, S needs a proof.
  down : subcodes P' = P * (1 - eps_c), dropping what P has in a small component.  Pair P' < P, P' needs a proof.
Value of a nested pair small = [n, k2, d2] < big = [n, k1, d1], gap m = k1 - k2, with a Reed-Solomon tail
[D, m, D - m + 1], m <= D <= 8:        [n + D, k1, min(d2, d1 + D - m + 1)]
(and the new code alone is [n, k1, d1] or [n, k2, d2]).  A pair is kept when that would beat the best lower
bound on file.  Distances of new codes are ISD estimates (UPPER bounds), staged 40 / 400 / 4000 rounds and
then `vet` rounds; a survivor is written to gf8/c8_<n>_<k>_x<i>.txt and appended to gf8/candidates.jsonl
(feeder8.py puts it on the GPU queue), and the pair goes to gf8/xpairs.jsonl.
"""
import glob
import json
import os
import random
import re
import subprocess
import sys
import time

import numpy as np

import cand8
import skewq
import xmoves

HERE, ROOT, G, F = cand8.HERE, cand8.ROOT, cand8.G, cand8.F
NL = chr(10)
EXE = os.path.join(HERE, 'deep8b.exe')
TABLE = cand8.TABLE


def log(msg):
    line = time.strftime('%H:%M:%S ') + msg
    print(line, flush=True)
    cand8.append(os.path.join(G, 'xnest.log'), line)


def best_map():
    best = cand8.best_now()
    files = glob.glob(os.path.join(ROOT, 'records_*gf8*.json'))
    files += [os.path.join(HERE, f) for f in ('records_skew_gf8.json', 'records_skew_gf8_gpu.json')]
    for path in files:
        try:
            data = json.load(open(path))
        except (OSError, ValueError):
            continue
        for r in data if isinstance(data, list) else []:
            if isinstance(r, dict) and all(x in r for x in ('n', 'k', 'd')) and r.get('q', 8) == 8:
                key = (r['n'], r['k'])
                if key in best and isinstance(r['d'], int):
                    best[key] = max(best[key], r['d'])
    changed = True
    while changed:
        changed = False
        for (n, k), d in list(best.items()):
            for key, v in (((n, k - 1), d), ((n - 1, k - 1), d), ((n - 1, k), d - 1), ((n + 1, k), d)):
                if key in best and best[key] < v:
                    best[key] = v
                    changed = True
    return best


def isd(rows, rounds, seed):
    tmp = os.path.join(G, f'_xn_{os.getpid()}.txt')
    skewq.write_rows(tmp, rows)
    out = subprocess.run([EXE, 'isd', tmp, str(rounds), str(seed), '3'], capture_output=True, text=True,
                         env=dict(os.environ, DEEP8_NORMAL='1')).stdout
    for _ in range(6):          # the file can be held for a moment by a sync or scan process
        try:
            os.remove(tmp)
            break
        except PermissionError:
            time.sleep(0.5)
    return int(re.search(r'lightest=(\d+)', out).group(1))


def staged(rows, need, rng, stages=(40, 400, 4000)):
    """ISD estimate, stopping as soon as it drops below `need`.  Returns the last estimate."""
    est = None
    for rounds in stages:
        est = isd(rows, rounds, rng.randrange(1, 10 ** 6))
        if est < need:
            return est
    return est


def x_options(best, n, k1, m, d2, d1):
    """Cells [n + D, k1, d] that Construction X on small (d2) < big (d1), gap m, would improve."""
    out = []
    for D in range(m, 9):
        key = (n + D, k1)
        if key in best:
            d = min(d2, d1 + D - m + 1)
            if d > best[key]:
                out.append({'D': D, 'n': n + D, 'k': k1, 'd': d, 'best': best[key], 'table': TABLE[f'{n + D},{k1}'][0]})
    return out


def minimal_ideals(c, n, rng, cap):
    """Distinct minimal left ideals of one component (all of them when there are at most `cap`)."""
    Q = 2 ** c.deg
    total = Q * Q + Q + 1
    base = F.mul(c.upow[c.e - 1], c.g[0])
    seen, tries = {}, 0
    while len(seen) < min(total, cap) and tries < 40 * min(total, cap):
        tries += 1
        q = np.array([rng.randrange(8) for _ in range(n)], np.uint8)
        J = F.left_ideal(F.mul(base, q))
        if len(J) == c.deg:
            seen.setdefault(J.tobytes(), J)
    return list(seen.values())


def main():
    maxdeg = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    vet = int(sys.argv[2]) if len(sys.argv) > 2 else 30000
    only = sys.argv[3] if len(sys.argv) > 3 else ''
    dry = len(sys.argv) > 4 and sys.argv[4] == 'dry'
    rng = random.Random(8128 + int(os.environ.get('XNEST_SEED', '0')))
    steps = bool(os.environ.get('XNEST_STEPS'))     # also the single steps of xmoves.py (one layer up or down)
    claim = os.environ.get('XNEST_CLAIM')           # lanes sharing the parent list: first to reach a parent takes it
    best = best_map()
    parents = []
    for f in ('parents_skew_gf8.json', 'parents_skew_gf8_gpu.json'):
        for p in json.load(open(os.path.join(HERE, f))):
            if p['kind'] == 'skew-cyclic' and only in p['name']:
                parents.append(p)
    parents.sort(key=lambda p: (p['n'], p['k']))
    done = set()
    dpath = os.path.join(G, 'xnest_done.txt')
    if os.path.exists(dpath):
        done = set(open(dpath).read().split())
    dbase = os.path.join(G, 'xnest_done_steps.txt')          # single steps in components of degree <= 3
    done_base = set(open(dbase).read().split()) if os.path.exists(dbase) else set()
    dpath2 = dbase if maxdeg <= 3 else os.path.join(G, f'xnest_done_steps{maxdeg}.txt')
    done2 = set(open(dpath2).read().split()) if os.path.exists(dpath2) else set()
    comps_of, ideals_of = {}, {}
    for p in parents:
        old_done = p['name'] in done
        if (p['name'] in done2) if steps else old_done:
            continue
        if claim:
            try:
                os.close(os.open(os.path.join(G, 'claims', f'{claim}_{p["name"]}'), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                continue
        n, k, dP = p['n'], p['k'], p['d']
        if n not in comps_of:
            comps_of[n] = skewq.setup(F, n, random.Random(n))
            ideals_of[n] = {}
        comps = comps_of[n]
        small = [ci for ci, c in enumerate(comps) if c.deg <= maxdeg]
        for ci in small:
            if ci not in ideals_of[n]:
                ideals_of[n][ci] = minimal_ideals(comps[ci], n, rng, 80)
        P = F.rref(np.array([[int(ch) for ch in r] for r in p['rows']], np.uint8))
        assert len(P) == k
        found, prelim = [], []

        def consider(role, rows, kk, m, need, what):
            est = staged(rows, need, rng)
            if est >= need:
                prelim.append((role, rows, kk, m, est, what, need))
            return est

        # ---- up: supercodes
        level1, tested, kept_best = {}, 0, {}
        for ci in small:
            c = comps[ci]
            for J in ideals_of[n][ci]:
                S = F.rref(np.vstack([P, J]))
                if len(S) == k + c.deg:
                    level1.setdefault(S.tobytes(), (S, c.deg))
        # a pass with maxdeg > 3 over a parent already stepped at degree <= 3 only takes the larger components
        fresh = [ci for ci in small if comps[ci].deg > 3] if (steps and maxdeg > 3 and p['name'] in done_base) else small
        if steps:
            seen_before = {key for key, (S, m) in level1.items() if m <= 3 or p['name'] in done2} if old_done else set()
            for ci in fresh:
                for S in xmoves.up_moves(F, comps[ci], P, rng, 40):
                    level1.setdefault(S.tobytes(), (S, comps[ci].deg))
            for key in seen_before:          # the socle steps of this parent were tested by an earlier run
                level1.pop(key, None)
        level2 = {}
        for S, m1 in level1.values():
            for ci in small:
                c = comps[ci]
                if m1 + c.deg > 3 or k + m1 + c.deg > 64:
                    continue
                for J in ideals_of[n][ci]:
                    S2 = F.rref(np.vstack([S, J]))
                    if len(S2) == k + m1 + c.deg and len(level2) < 200:
                        level2.setdefault(S2.tobytes(), (S2, m1 + c.deg))
        for S, m in list(level1.values()) + list(level2.values()):
            k1 = k + m
            if k1 > 64 or (n, k1) not in best:
                continue
            need = None
            for dS in range(max(1, dP - 9), dP + 1):
                if dS > best[(n, k1)] or x_options(best, n, k1, m, dP, dS):
                    need = dS
                    break
            if need is None:
                continue
            tested += 1
            est = consider('big', S, k1, m, need, f'supercode of {p["name"]}, gap {m}')
            kept_best[m] = max(kept_best.get(m, 0), est)
        # ---- down: drop a small component
        one = np.zeros(n, np.uint8)
        one[0] = 1
        dropped = set()
        for ci in small:
            if steps:
                whole = F.rref(np.array([F.mul(r, one ^ comps[ci].eps) for r in P], np.uint8))
                dropped.add(whole.tobytes())
            c = comps[ci]
            if steps and old_done and c.deg <= 3:
                continue                     # the whole-component drops were tested by an earlier run
            sub = F.rref(np.array([F.mul(r, one ^ c.eps) for r in P], np.uint8))
            m = k - len(sub)
            if m == 0 or m > 8 or len(sub) == 0:
                continue
            need = None
            for D in range(m, 9):
                key = (n + D, k)
                if key in best and dP + D - m + 1 > best[key]:
                    need = best[key] + 1 if need is None else min(need, best[key] + 1)
            if need is None:
                continue
            tested += 1
            consider('small', sub, len(sub), m, need, f'subcode of {p["name"]}, gap {m}')
        # ---- down, single steps: every maximal subcode in a small component
        if steps:
            for ci in fresh:
                c = comps[ci]
                for sub in xmoves.down_moves(F, c, P, rng, 40):
                    if sub.tobytes() in dropped or len(sub) == 0:
                        continue
                    m = k - len(sub)
                    need = best[(n, len(sub))] + 1 if (n, len(sub)) in best else None      # good by itself
                    for D in range(m, 9):
                        key = (n + D, k)
                        if key in best and dP + D - m + 1 > best[key]:
                            need = best[key] + 1 if need is None else min(need, best[key] + 1)
                    if need is None:
                        continue
                    tested += 1
                    consider('small', sub, len(sub), m, need, f'maximal subcode of {p["name"]}, gap {m}')
        # long vetting only for the best one or two of each kind (same role, dimension and gap): once one of
        # them is proved the others add nothing
        # twins: other parents of this length may already have staged a code with the same [n, kk] and an
        # estimate at least as high; two such candidates waiting for the GPU are enough
        twins = {}
        cpath = os.path.join(G, 'candidates.jsonl')
        for cl in open(cpath) if os.path.exists(cpath) else []:
            try:
                cc = json.loads(cl)
            except ValueError:
                continue
            if 'nest' in cc and cc['n'] == n:
                twins.setdefault(cc['k'], []).append(cc['estimate'])
        groups = {}
        for item in prelim:
            groups.setdefault((item[0], item[2], item[3]), []).append(item)
        for items in groups.values():
            items.sort(key=lambda t: -t[4])
            kept = min(2, sum(1 for e in twins.get(items[0][2], []) if e >= items[0][4]))
            for role, rows, kk, m, est, what, need in items:
                if kept == 2:
                    break
                est = min(est, isd(rows, vet, rng.randrange(1, 10 ** 6)))
                if est >= need:
                    found.append((role, rows, kk, m, est, what))
                    kept += 1
        line = f'{p["name"]} [{n},{k},{dP}]: {len(level1)} + {len(level2)} supercodes, {tested} worth testing, best estimates by gap {kept_best}'
        for role, rows, kk, m, est, what in found:
            if dry:
                line += f' | DRY {role} [{n},{kk}] est {est} ({what})'
                continue
            if role == 'big':
                opts = x_options(best, n, kk, m, dP, est)
                alone = est > best[(n, kk)]
            else:
                opts = x_options(best, n, k, m, est, dP)
                alone = est > best[(n, kk)]
            i = 0
            while os.path.exists(os.path.join(G, f'c8_{n}_{kk}_x{i}.txt')):
                i += 1
            name = f'c8_{n}_{kk}_x{i}.txt'
            skewq.write_rows(os.path.join(G, name), rows)
            tag = f'c8_{n}_{kk}_x{i}_F{est - 1}'
            tab = TABLE[f'{n},{kk}'][0]
            cand8.append(os.path.join(G, 'candidates.jsonl'), json.dumps({
                'n': n, 'k': kk, 'estimate': est, 'table': tab, 'base': best[(n, kk)], 'rows': f'gf8/{name}',
                'F': est - 1, 'tag': tag, 'generator': '', 'nest': {'parent': p['name'], 'role': role, 'gap': m}}))
            cand8.append(os.path.join(G, 'xpairs.jsonl'), json.dumps({
                'big': name if role == 'big' else p['name'], 'small': p['name'] if role == 'big' else name,
                'new': name, 'n': n, 'k_big': kk if role == 'big' else k, 'gap': m,
                'd_new_estimate': est, 'd_parent': dP, 'alone': alone, 'options': opts}))
            line += (f' | staged {name} ({what}) at estimate {est}: '
                     + ', '.join(f'[{o["n"]},{o["k"]},{o["d"]}] (best {o["best"]}, table {o["table"]})' for o in opts)
                     + (f' and alone [{n},{kk},{est}] (best {best[(n, kk)]})' if alone else ''))
        log(line)
        if not dry:
            if not old_done:
                cand8.append(dpath, p['name'])
            if steps:
                cand8.append(dpath2, p['name'])


if __name__ == '__main__':
    main()
