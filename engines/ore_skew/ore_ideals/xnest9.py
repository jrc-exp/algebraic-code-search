"""Construction X scan for GF(9): nested pairs built around the skew-cyclic GF(9) parents (see xnest.py).

usage: xnest9.py [maxdeg=2] [vet=20000] [dry]

Parents: the skew-cyclic base codes of parents_skew_gf9.json and parents_skew_gf9_gpu.json, plus the
candidates of gf9/candidates.jsonl that have no verdict yet (their estimate stands in for the distance; a
pair built on one is only as good as that estimate).
For each parent P = [n, k, dP]: supercodes S = P + J (J a minimal left ideal of a component of degree
<= maxdeg; over GF(9) a component is M_2(K), so there are |K| + 1 of them) and S + J'; subcodes that drop a
small component.  Value of small = [n, k2, d2] < big = [n, k1, d1], gap m, Reed-Solomon tail [D, m, D-m+1],
m <= D <= 9:    [n + D, k1, min(d2, d1 + D - m + 1)].
Survivors (ISD estimates 60 / 600 / 6000 rounds, then `vet`) are written to gf9/c9_<n>_<k>_x<i>.txt,
appended to gf9/queue.txt and gf9/candidates.jsonl; pairs go to gf9/xpairs.jsonl.  Log: gf9/xnest.log.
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

import skew9

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
G = os.path.join(HERE, 'gf9')
NL = chr(10)
EXE = os.path.join(HERE, 'deep9d.exe')
TABLE = json.load(open(os.path.join(ROOT, 'codetables_gf9.json')))
F = skew9.Field9()


def append(path, line):
    for attempt in range(60):
        try:
            with open(path, 'a') as fh:
                fh.write(line + NL)
            return
        except PermissionError:
            time.sleep(0.3)


def log(msg):
    line = time.strftime('%H:%M:%S ') + msg
    print(line, flush=True)
    append(os.path.join(G, 'xnest.log'), line)


def best_map():
    best = {}
    for key, v in TABLE.items():
        if ',' in key:
            n, k = map(int, key.split(','))
            best[(n, k)] = v[0]
    for line in open(os.path.join(ROOT, 'wild_experiments', 'unified_floors.txt')):
        p = line.split()
        if len(p) >= 6 and p[0] == '9':
            n, k, g, f, u = map(int, p[1:6])
            if (n, k) in best and f <= u:
                best[(n, k)] = max(best[(n, k)], f)
    files = glob.glob(os.path.join(ROOT, 'records_*gf9*.json'))
    files += [os.path.join(HERE, f) for f in ('records_skew_gf9.json', 'records_skew_gf9_gpu.json')]
    for path in files:
        try:
            data = json.load(open(path))
        except (OSError, ValueError):
            continue
        for r in data if isinstance(data, list) else []:
            if isinstance(r, dict) and all(x in r for x in ('n', 'k', 'd')) and r.get('q', 9) == 9:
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
    skew9.write_rows(tmp, rows)
    out = subprocess.run([EXE, 'isd', tmp, str(rounds), str(seed), '3'], capture_output=True, text=True,
                         env=dict(os.environ, DEEP9_NORMAL='1')).stdout
    os.remove(tmp)
    return int(re.search(r'lightest=(\d+)', out).group(1))


def staged(rows, need, rng, stages=(60, 600, 6000)):
    est = None
    for rounds in stages:
        est = isd(rows, rounds, rng.randrange(1, 10 ** 6))
        if est < need:
            return est
    return est


def x_options(best, n, k1, m, d2, d1):
    out = []
    for D in range(m, 10):
        key = (n + D, k1)
        if key in best:
            d = min(d2, d1 + D - m + 1)
            if d > best[key]:
                out.append({'D': D, 'n': n + D, 'k': k1, 'd': d, 'best': best[key], 'table': TABLE[f'{n + D},{k1}'][0]})
    return out


def minimal_ideals(c, n, rng, cap):
    total = c.Q + 1 if hasattr(c, 'Q') else 3 ** c.deg + 1
    base = F.mul(c.upow[c.e - 1], c.g[0])
    seen, tries = {}, 0
    while len(seen) < min(total, cap) and tries < 40 * min(total, cap):
        tries += 1
        q = np.array([rng.randrange(9) for _ in range(n)], np.uint8)
        J = F.left_ideal(F.mul(base, q))
        if len(J) == c.deg:
            seen.setdefault(J.tobytes(), J)
    return list(seen.values())


def load_parents():
    out, rows_seen = [], set()
    for f in ('parents_skew_gf9.json', 'parents_skew_gf9_gpu.json'):
        path = os.path.join(HERE, f)
        if os.path.exists(path):
            for p in json.load(open(path)):
                if p['kind'] == 'skew-cyclic':
                    out.append({'name': p['name'], 'n': p['n'], 'k': p['k'], 'd': p['d'], 'rows': p['rows'], 'proved': True})
                    rows_seen.add(p.get('rows_file'))
    path = os.path.join(G, 'candidates.jsonl')
    for line in open(path) if os.path.exists(path) else []:
        try:
            c = json.loads(line)
        except ValueError:
            continue
        if c['rows'] in rows_seen or 'nest' in c:
            continue
        rows_seen.add(c['rows'])
        rows = [l.strip() for l in open(os.path.join(HERE, c['rows'])) if l.strip()]
        out.append({'name': 'S9_' + os.path.basename(c['rows'])[3:-4], 'n': c['n'], 'k': c['k'], 'd': c['estimate'],
                    'rows': rows, 'proved': False})
    return out


def main():
    maxdeg = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    vet = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
    dry = len(sys.argv) > 3 and sys.argv[3] == 'dry'
    rng = random.Random(9009)
    best = best_map()
    parents = sorted(load_parents(), key=lambda p: (p['n'], p['k']))
    dpath = os.path.join(G, 'xnest_done.txt')
    done = set(open(dpath).read().split()) if os.path.exists(dpath) else set()
    comps_of, ideals_of = {}, {}
    for p in parents:
        if p['name'] in done:
            continue
        n, k, dP = p['n'], p['k'], p['d']
        if n not in comps_of:
            comps_of[n] = skew9.setup(F, n, random.Random(n))
            ideals_of[n] = {}
        comps = comps_of[n]
        small = [ci for ci, c in enumerate(comps) if c.deg <= maxdeg]
        for ci in small:
            if ci not in ideals_of[n]:
                ideals_of[n][ci] = minimal_ideals(comps[ci], n, rng, 90)
        P = F.rref(np.array([[int(ch) for ch in r] for r in p['rows']], np.uint8))
        assert len(P) == k
        prelim, found, tested, kept_best = [], [], 0, {}
        level1 = {}
        for ci in small:
            c = comps[ci]
            for J in ideals_of[n][ci]:
                S = F.rref(np.vstack([P, J]))
                if len(S) == k + c.deg:
                    level1.setdefault(S.tobytes(), (S, c.deg))
        level2 = {}
        for S, m1 in level1.values():
            for ci in small:
                c = comps[ci]
                if m1 + c.deg > 3 or k + m1 + c.deg > 32:
                    continue
                for J in ideals_of[n][ci]:
                    S2 = F.rref(np.vstack([S, J]))
                    if len(S2) == k + m1 + c.deg and len(level2) < 200:
                        level2.setdefault(S2.tobytes(), (S2, m1 + c.deg))
        for S, m in list(level1.values()) + list(level2.values()):
            k1 = k + m
            if k1 > 32 or (n, k1) not in best:
                continue
            need = None
            for dS in range(max(1, dP - 9), dP + 1):
                if dS > best[(n, k1)] or x_options(best, n, k1, m, dP, dS):
                    need = dS
                    break
            if need is None:
                continue
            tested += 1
            est = staged(S, need, rng)
            kept_best[m] = max(kept_best.get(m, 0), est)
            if est >= need:
                prelim.append(('big', S, k1, m, est, f'supercode of {p["name"]}, gap {m}', need))
        one = np.zeros(n, np.uint8)
        one[0] = 1
        for ci in small:
            c = comps[ci]
            sub = F.rref(np.array([F.mul(r, F.sub(one, c.eps)) for r in P], np.uint8))
            m = k - len(sub)
            if m == 0 or m > 9 or len(sub) == 0:
                continue
            need = None
            for D in range(m, 10):
                key = (n + D, k)
                if key in best and dP + D - m + 1 > best[key]:
                    need = best[key] + 1 if need is None else min(need, best[key] + 1)
            if need is None:
                continue
            tested += 1
            est = staged(sub, need, rng)
            if est >= need:
                prelim.append(('small', sub, len(sub), m, est, f'subcode of {p["name"]}, gap {m}', need))
        groups = {}
        for item in prelim:
            groups.setdefault((item[0], item[2], item[3]), []).append(item)
        for items in groups.values():
            items.sort(key=lambda t: -t[4])
            kept = 0
            for role, rows, kk, m, est, what, need in items:
                if kept == 2:
                    break
                est = min(est, isd(rows, vet, rng.randrange(1, 10 ** 6)))
                if est >= need:
                    found.append((role, rows, kk, m, est, what))
                    kept += 1
        line = (f'{p["name"]} [{n},{k},{dP}]{"" if p["proved"] else " (estimate, no verdict yet)"}: {len(level1)} + {len(level2)} '
                f'supercodes, {tested} worth testing, best estimates by gap {kept_best}')
        for role, rows, kk, m, est, what in found:
            if role == 'big':
                opts = x_options(best, n, kk, m, dP, est)
            else:
                opts = x_options(best, n, k, m, est, dP)
            alone = est > best[(n, kk)]
            desc = (', '.join(f'[{o["n"]},{o["k"]},{o["d"]}] (best {o["best"]}, table {o["table"]})' for o in opts)
                    + (f' and alone [{n},{kk},{est}] (best {best[(n, kk)]})' if alone else ''))
            if dry:
                line += f' | DRY {what} at estimate {est}: {desc}'
                continue
            i = 0
            while os.path.exists(os.path.join(G, f'c9_{n}_{kk}_x{i}.txt')):
                i += 1
            name = f'c9_{n}_{kk}_x{i}.txt'
            skew9.write_rows(os.path.join(G, name), rows)
            tag = f'c9_{n}_{kk}_x{i}_F{est - 1}'
            append(os.path.join(G, 'candidates.jsonl'), json.dumps({
                'n': n, 'k': kk, 'estimate': est, 'table': TABLE[f'{n},{kk}'][0], 'rows': f'gf9/{name}', 'F': est - 1,
                'tag': tag, 'generator': '', 'nest': {'parent': p['name'], 'role': role, 'gap': m}}))
            append(os.path.join(G, 'queue.txt'), f'{name} {est - 1} {tag}')
            append(os.path.join(G, 'xpairs.jsonl'), json.dumps({
                'big': name if role == 'big' else p['name'], 'small': p['name'] if role == 'big' else name,
                'new': name, 'n': n, 'k_big': kk if role == 'big' else k, 'gap': m,
                'd_new_estimate': est, 'd_parent': dP, 'parent_proved': p['proved'], 'alone': alone, 'options': opts}))
            line += f' | queued {name} ({what}) at estimate {est}: {desc}'
        log(line)
        if not dry:
            append(dpath, p['name'])


if __name__ == '__main__':
    main()
