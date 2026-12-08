"""Candidate finder for skew-cyclic GF(8) cells: sample deeply, raise the target while survivors keep
coming, and hand the best code of a cell to the GPU prover's queue (no CPU proofs here).

usage: cand8.py cells.txt [seconds=150] [seed=1] [vet=30000]
  cells.txt: lines "n k".  For each cell:
    1. base = best lower bound known now: best8_now.json (table + every bank) and the GPU proofs in
       ../skew_gpu_proofs/summary.jsonl, closed under subcode / shorten / puncture / pad
    2. pools8.py pools -> gf8/pool_<n>_<k>.txt (once)
    3. deep8 sample at target = base + 1, + 2, ... (each up to `seconds`, stopping at 3 survivors) until a
       level has no survivor
    4. the survivors of the last level that had some are vetted (deep8 isd, `vet` rounds; an UPPER bound)
    5. the best one, if still above base, is written to gf8/c8_<n>_<k>_<i>.txt and appended to queue.txt as
           gf8/c8_<n>_<k>_<i>.txt <estimate - 1> c8_<n>_<k>_<i>_F<estimate - 1>
       (agy's runner proves "no word of weight <= F" on the GPU; logs in ../skew_gpu_proofs/)
  Appends one line per cell to gf8/sweep.log and one JSON line per queued candidate to gf8/candidates.jsonl.
"""
import json
import os
import random
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import skewq  # noqa: E402

G = os.path.join(HERE, 'gf8')
NL = chr(10)
TABLE = json.load(open(os.path.join(ROOT, 'codetables_gf8.json')))
F = skewq.Field(8)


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
    append(os.path.join(G, 'sweep.log'), line)


def best_now():
    """Lower bounds known now, closed under the four standard rules, as {(n, k): d}."""
    best = {}
    for key, d in json.load(open(os.path.join(HERE, 'best8_now.json'))).items():
        n, k = map(int, key.split(','))
        best[(n, k)] = d
    path = os.path.join(HERE, '..', 'skew_gpu_proofs', 'summary.jsonl')
    if os.path.exists(path):
        for line in open(path, encoding='utf-8', errors='replace'):
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            m = re.search(r'\[(\d+),(\d+)\]', rec.get('line', ''))
            if rec.get('verdict') == 'PROVED' and rec.get('q', 8) == 8 and m:
                key = (int(m.group(1)), int(m.group(2)))
                best[key] = max(best.get(key, 0), int(rec['F']) + 1)
    changed = True
    while changed:
        changed = False
        for (n, k), d in list(best.items()):
            for key, v in (((n, k - 1), d), ((n - 1, k - 1), d), ((n - 1, k), d - 1), ((n + 1, k), d)):
                if key[1] >= 1 and key[0] >= key[1] and key in best and best[key] < v:
                    best[key] = v
                    changed = True
    return best


def sample(pool, target, seconds, seed):
    env = dict(os.environ, DEEP8_NORMAL='1')
    out = subprocess.run([os.path.join(HERE, 'deep8b.exe'), 'sample', pool, str(target), str(seconds), str(seed), '30', '300', '3000', '-1', '3'],
                         capture_output=True, text=True, env=env).stdout
    hits = re.findall(r'HIT best=(\d+) combo=(\d+) g=(\d+)', out)
    m = re.search(r'samples=(\d+)', out)
    return hits, int(m.group(1)) if m else 0


def refine(rows_path, rounds, seed):
    out = subprocess.run([os.path.join(HERE, 'deep8b.exe'), 'isd', rows_path, str(rounds), str(seed), '3'], capture_output=True, text=True).stdout
    return int(re.search(r'lightest=(\d+)', out).group(1))


def gpu_seconds(n, k, f):
    """Predicted GPU time of a proof at threshold f (fit to the finished proofs, see gf8/_cost_model.json)."""
    import math
    coef = json.load(open(os.path.join(G, '_cost_model.json')))['coef']
    w = int(f * k / n)
    lc = sum(math.log10((k - i) / (i + 1)) for i in range(w))
    feats = [1, k, f, n, f * k / n, lc + w * math.log10(7)]
    return 10 ** sum(x * y for x, y in zip(coef, feats)) / 24e9


def queued_estimates():
    out = {}
    for name in ('candidates.jsonl', 'candidates_cpu.jsonl'):
        path = os.path.join(G, name)
        if os.path.exists(path):
            for line in open(path):
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                key = (rec['n'], rec['k'])
                out[key] = max(out.get(key, 0), rec['estimate'])
    return out


def main():
    cells = [l.split() for l in open(sys.argv[1]) if l.strip() and not l.startswith('#')]
    seconds = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 1)
    vet = int(sys.argv[4]) if len(sys.argv) > 4 else 30000
    os.makedirs(G, exist_ok=True)
    claim = os.environ.get('CAND8_CLAIM')      # lanes sharing a cell list: the first to reach a cell takes it
    if claim:
        os.makedirs(os.path.join(G, 'claims'), exist_ok=True)
    out_name = os.environ.get('CAND8_OUT')    # k > 64: no GPU prover; a file of their own that the feeder never reads
    cpu = bool(os.environ.get('CAND8_CPU'))    # cells beyond the GPU prover's k <= 32: held in candidates_cpu.jsonl, not fed to the queue
    for cell in cells:
        n, k = int(cell[0]), int(cell[1])
        if claim:
            try:
                os.close(os.open(os.path.join(G, 'claims', f'{claim}_{n}_{k}'), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                continue
        tab = TABLE[f'{n},{k}'][0]
        base = max(best_now().get((n, k), tab), queued_estimates().get((n, k), 0))
        if not out_name and gpu_seconds(n, k, base) > (2200 if k > 32 else 1300):      # the runner's cap is 1800 s, 2800 s for k > 32
            log(f'[{n},{k}] table {tab} best {base}: skipped, a proof of {base + 1} would take about {gpu_seconds(n, k, base):.0f} s on the GPU')
            continue
        # POOLS8_RANK3 (read by pools8.py) adds the types with a component used in full; those pools get their own files
        pool = os.path.join(G, f'pool_{n}_{k}_r3.txt' if os.environ.get('POOLS8_RANK3') else f'pool_{n}_{k}_b.txt')
        if not os.path.exists(pool):
            subprocess.run([sys.executable, os.path.join(HERE, 'pools8.py'), 'pools', str(n), str(k), pool, '3', str(rng.randrange(1, 10 ** 6)), '99', '60'], capture_output=True, text=True)
        if not os.path.exists(pool) or open(pool).readline().split()[2] == '0':
            log(f'[{n},{k}] table {tab}: no type combination')
            continue
        target, last, trail = base + 1, None, []
        while True:
            hits, samples = sample(pool, target, seconds, rng.randrange(1, 10 ** 6))
            trail.append(f'{target}:{len(hits)}/{samples}')
            if not hits:
                break
            last = (target, hits)
            target += 1
        if last is None:
            log(f'[{n},{k}] table {tab} best {base}: nothing at {base + 1} ({" ".join(trail)})')
            continue
        target, hits = last
        cands = []
        for best, combo, g in hits:
            rows = F.left_ideal(np.array([int(ch) for ch in g], np.uint8))
            assert len(rows) == k
            tmp = os.path.join(G, f'_tmp_{os.getpid()}.txt')
            skewq.write_rows(tmp, rows)
            cands.append((refine(tmp, vet, rng.randrange(1, 10 ** 6)), g, rows))
            try:
                os.remove(tmp)
            except PermissionError:      # held for a moment by a sync or scan process; leave it
                pass
        cands.sort(key=lambda c: -c[0])
        est, g, rows = cands[0]
        if est <= base:
            log(f'[{n},{k}] table {tab} best {base}: survivors at {target} fell to {est} on vetting ({" ".join(trail)})')
            continue
        i = 0
        while os.path.exists(os.path.join(G, f'c8_{n}_{k}_{i}.txt')):
            i += 1
        name = f'c8_{n}_{k}_{i}.txt'
        skewq.write_rows(os.path.join(G, name), rows)
        qtag = f'c8_{n}_{k}_{i}_F{est - 1}'
        append(os.path.join(G, out_name or ('candidates_cpu.jsonl' if cpu else 'candidates.jsonl')), json.dumps({'n': n, 'k': k, 'estimate': est, 'table': tab, 'base': base, 'rows': f'gf8/{name}', 'F': est - 1, 'tag': qtag, 'generator': g}))
        if os.environ.get('CAND8_DIRECT'):
            append(os.path.join(HERE, 'queue.txt'), f'gf8/{name} {est - 1} {qtag}')
        log(f'[{n},{k}] table {tab} best {base}: staged {name} at estimate {est} ({est - tab:+d} on the table, {est - base:+d} on best; {" ".join(trail)})')


if __name__ == '__main__':
    main()
