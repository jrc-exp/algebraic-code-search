"""Re-run the CPU distance programs on the Tier-2 parent codes as they are stored in the record files.

A record whose 'basis' is 'symmetric' is a code with a rotation symmetry, and its bound d >= D is the
statement "no nonzero word of weight <= D-1", which the programs in verifiers/skew_provers/ test
directly on the stored rows.  A record whose basis is 'construction_x' needs two such statements:
the inner code (the words with a zero tail, tail columns removed) has no word of weight <= D-1, and the
outer code (all words, tail columns removed) has no word of weight <= D-t-1, where t is the minimum
distance of the tail code (computed here by listing its words).  Records of the other two kinds
('derived', 'edge') follow from these by shortening, deleting or appending coordinates and are not run.

Each run gets a time limit.  A run that does not finish says nothing about the record; the result
file lists it as 'not finished'.  The search is exhaustive only when a program prints its final line.

Build the programs first (see verifiers/skew_provers/README.md) and pass the folder that holds them.

A Construction XX record (two tails, named in its label as tails=[a, b]) needs four statements: on the
words that vanish on both tails, on one tail, on the other, and on all words, each with the tail
distances it may subtract.

usage: recheck_parents.py <repo_root> <bin_dir> <out_json> [threads=8] [limit_seconds=30] [budget_minutes=60] [both|one] [cells]
       with 'both', the second program is also run on every code the first one finished;
       cells: only these records, as n,k pairs joined by ';' (for example 82,19;81,21)
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'label_audit'))
import audit_labels as A  # noqa: E402
import check_basis as C  # noqa: E402


def tail_distance(F, q, T):
    """Minimum distance of the code spanned by the rows of T, by listing all of its words."""
    S = np.zeros((1, T.shape[1]), dtype=np.uint8)
    for row in T:
        S = np.concatenate([F.A[S, F.M[a][row][None, :]] for a in range(q)])
    w = np.count_nonzero(S, axis=1)
    if len(S) != q ** len(T) or int((w == 0).sum()) != 1:
        return None                                  # tail rows are dependent
    return int(w[w > 0].min())


def commands(q, bin_dir, f, bound, threads, s, e, lam):
    """The two programs for a code closed under rotation by s places, Frobenius power e, wrap lam."""
    tw, x = str(e), bin_dir + '/'
    if q == 8:
        first = ['stair8q', [x + 'stair8q', f, bound, threads, '3', '20', tw, str(s)]]
        second = ['skew_verify2q', [x + 'skew_verify2q', f, bound, threads, '3', '22', tw, '0', str(s)]]
    else:
        first = ['stair9q', [x + 'stair9q', f, bound, threads, '3', '20', tw, str(s), str(lam)]]
        second = ['skew_verify9q', [x + 'skew_verify9q', f, bound, threads, '3', '22', tw, '0', str(s), str(lam)]]
    return first, second


def run(name, cmd, limit):
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=limit)
        text = p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        return {'program': name, 'result': 'not finished', 'limit_seconds': limit}
    wall = round(time.time() - t0, 2)
    m = re.search(r'nodes=(\d+) leaves=(\d+) words(?:_tested)?=(\d+)', text)
    ok = ('RESULT: no nonzero word' in text or 'PROVED' in text) and 'WITNESS' not in text and 'hypothesis ok' in text
    out = {'program': name, 'result': 'no word of weight <= F' if ok else 'FAILED', 'wall_seconds': wall}
    if m:
        out.update(nodes=int(m.group(1)), leaves=int(m.group(2)), words_tested=int(m.group(3)))
    if not ok:
        out['output'] = text.strip().split('\n')[-4:]
    return out


def main():
    root, bin_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
    threads = sys.argv[4] if len(sys.argv) > 4 else '8'
    limit = float(sys.argv[5]) if len(sys.argv) > 5 else 30.0
    budget = 60 * float(sys.argv[6]) if len(sys.argv) > 6 else 3600.0
    both = len(sys.argv) > 7 and sys.argv[7] == 'both'
    only = set(tuple(int(v) for v in c.split(',')) for c in sys.argv[8].split(';')) if len(sys.argv) > 8 else None
    work = tempfile.mkdtemp(prefix='recheck_')
    jobs = []
    for fname, q in C.FILES:
        F = A.Field(q)
        for i, r in enumerate(C.load(root + '/submissions/tier2_custom_verified/' + fname)):
            if only and (r['n'], r['k']) not in only:
                continue
            b, G, d = r['basis'], C.mat(r), r['d']
            parts = []
            if b['type'] == 'symmetric':
                parts.append(('whole code', G, d - 1, b['step'], b['frobenius_power'], b['wrap']))
            elif b['type'] == 'construction_x':
                t, k2, n = b['tail'], b['inner_dimension'], r['n']
                tail = list(range(t)) if b['side'] == 'leading' else list(range(n - t, n))
                core = [j for j in range(n) if j not in tail]
                inner = A.shorten(F, G, tail)                 # the words with a zero tail, tail removed
                ET, pt = F.rref(G[:, tail])                   # the tail code: what the words show on the tail
                dt = tail_distance(F, q, ET[:len(pt)])
                if dt is None or len(inner) != k2 or len(pt) != r['k'] - k2:
                    sys.exit(f"{fname} record {i}: not of the Construction X shape its basis states")
                parts.append(('inner code', inner, d - 1) + tuple(b['inner']))
                xx = re.search(r'XX .*tails=\[(\d+), (\d+)\]', r['provenance'])
                if xx and int(xx.group(1)) + int(xx.group(2)) == t and b['side'] == 'trailing':
                    ta = tail[:int(xx.group(1))]
                    tb = tail[int(xx.group(1)):]

                    def proj(M, cols):               # distance of what the rows of M show on cols
                        E2, p2 = F.rref(M[:, cols])
                        return tail_distance(F, q, E2[:len(p2)]) if len(p2) else 0

                    da, db = proj(G, ta), proj(G, tb)
                    for name, zero, other, dd in (('words vanishing on the second tail', tb, ta, None),
                                                  ('words vanishing on the first tail', ta, tb, None)):
                        Z = A.shorten(F, G, zero)                      # columns: core, then the other tail
                        keep = [j for j in range(n) if j not in zero]
                        dd = proj(Z, [keep.index(j) for j in other])
                        parts.append((f'{name} (tail distance {dd})', Z[:, [keep.index(j) for j in core]], d - dd - 1)
                                     + tuple(b['outer']))
                    parts.append((f'outer code (tail distances {da} + {db})', G[:, core], d - da - db - 1) + tuple(b['outer']))
                else:
                    parts.append((f'outer code (tail distance {dt})', G[:, core], d - dt - 1) + tuple(b['outer']))
            else:
                continue
            jobs.append((r['k'], fname, i, q, r, parts))
    jobs.sort(key=lambda j: (j[0], j[1], j[2]))
    res, t_start = [], time.time()
    for _, fname, i, q, r, parts in jobs:
        if time.time() - t_start > budget:
            break
        entry = {'file': fname, 'cell': f"[{r['n']},{r['k']},{r['d']}]_{q}", 'matrix_sha256': r['matrix_sha256'],
                 'basis': r['basis']['type'], 'subtier': r['subtier'][:7], 'runs': []}
        done = True
        for what, M, bound, s, e, lam in parts:
            f = f'{work}/rows.txt'
            open(f, 'w', newline='\n').write('\n'.join(C.rows_of(M)) + '\n')
            first, second = commands(q, bin_dir, f, str(bound), threads, s, e, lam)
            x = run(first[0], first[1], limit)
            x.update(part=what, F=bound, length=int(M.shape[1]), dimension=int(M.shape[0]))
            entry['runs'].append(x)
            if x['result'] != 'no word of weight <= F':
                done = False
                break
            if both:
                y = run(second[0], second[1], limit)
                y.update(part=what, F=bound, length=int(M.shape[1]), dimension=int(M.shape[0]))
                entry['runs'].append(y)
                if y['result'] == 'FAILED':
                    done = False
        two = both and done and all(x['result'] == 'no word of weight <= F' for x in entry['runs'])
        entry['status'] = ('FAILED' if any(x['result'] == 'FAILED' for x in entry['runs'])
                           else 'bound confirmed again by two programs' if two
                           else 'bound confirmed again by one program' if done else 'not finished in the time limit')
        res.append(entry)
        print(entry['cell'], entry['status'], [(x['program'], x.get('wall_seconds', 'limit')) for x in entry['runs']], flush=True)
        json.dump({'date': time.strftime('%Y-%m-%d'), 'threads': int(threads), 'limit_seconds': limit, 'second_program_run': both,
                   'parents_in_files': len(jobs), 'parents_tried': len(res), 'records': res},
                  open(out, 'w', encoding='utf-8', newline='\n'), indent=1)
    c = {}
    for x in res:
        c[x['status']] = c.get(x['status'], 0) + 1
    print('parents in the files:', len(jobs), '| tried:', len(res), '|', c)
    sys.exit(1 if c.get('FAILED') else 0)


if __name__ == '__main__':
    main()
