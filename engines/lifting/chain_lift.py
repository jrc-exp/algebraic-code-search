#!/usr/bin/env python3
"""
Multi-column extension chains on TIES (codes that only equal the table).

Why: uplift_scan.py scans codes that already beat the table and stops after three columns.
A code [n,k,d] that merely ties is still worth extending: if it accepts s columns, each raising
the distance by one, it becomes [n+s,k,d+s], and wherever the table is flat
(LB(n+1,k) = LB(n,k)) the chain overtakes it. Found this way on 2026-12-06:
[225,10,150]_4 (a tie) -> six columns -> [229,10,154], [230,10,155], [231,10,156], each +1.

Method: exact. Enumerate every message of weight <= d + depth + 1 once. A column c raises the
distance iff no minimum-weight message is orthogonal to c (counted for all columns at once by
uplift_scan.zero_counts). Depth-first over the choice of column, a few branches per level.
Every reported code is re-enumerated from its final matrix.

    python chain_lift.py --files ties_gf3.jsonl ties_gf4.jsonl --out records_chain.json
    python chain_lift.py --files some.json --only 4,225,10 --depth 8 --branch 6
Input: .json (list) or .jsonl (one record per line) with q (or gf<q> in the file name), n, k, d, rows.
Output: <out>_gf<q>.json, best code per new cell.
"""
import argparse
import glob
import json
import os
import re
import time

import numpy as np

import uplift_scan as us


def load(path):
    text = open(path, encoding="utf-8").read().strip()
    recs = json.loads(text) if text.startswith("[") else [json.loads(l) for l in text.splitlines() if l.strip()]
    m = re.search(r"gf(\d+)", os.path.basename(path).lower())
    for r in recs:
        if "q" not in r:
            r["q"] = int(m.group(1)) if m else 2
    return [r for r in recs if isinstance(r, dict) and (r.get("rows") or r.get("rows_hex"))]


def chain(q, G, d0, depth, branch, node_cap=300):
    """Longest chain of distance-raising columns found. Returns the list of columns."""
    k = G.shape[0]
    dmin, idx, w = us.low_weight_words(q, G, slack=1, d_hint=d0)
    if dmin != d0:
        return None
    digs = us.digits(q, idx, k)
    n0 = us.zero_counts(q, k, digs[w == d0])
    n0[0] = 1
    if not (n0 == 0).any():
        return []
    del n0
    dmin, idx, w = us.low_weight_words(q, G, slack=depth + 1, d_hint=d0)
    digs = us.digits(q, idx, k)
    w = w.astype(np.int32)
    best = {"cols": []}
    nodes = [0]

    def rec(w, d, cols):
        if len(cols) > len(best["cols"]):
            best["cols"] = list(cols)
        if len(cols) >= depth or nodes[0] >= node_cap:
            return
        nodes[0] += 1
        n0 = us.zero_counts(q, k, digs[w == d])
        n0[0] = 1
        win = np.nonzero(n0 == 0)[0]
        del n0
        if len(win) == 0:
            return
        nxt = digs[w == d + 1]
        if len(nxt) and len(win) > 1:
            n1 = us.zero_counts(q, k, nxt)
            win = win[np.argsort(n1[win], kind="stable")]
            del n1
        tried = set()
        for c_flat in win:
            c = us.to_col(q, k, int(c_flat))
            lead = int(c[np.nonzero(c)[0][0]])
            key = tuple(us.smul(q, us.inv(q, lead), c).tolist())
            if key in tried:
                continue
            tried.add(key)
            rec(w + (us.dots(q, digs, c) != 0), d + 1, cols + [c])
            if len(tried) >= branch or len(best["cols"]) >= depth:
                break

    rec(w, d0, [])
    return best["cols"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--only", action="append", default=[], metavar="Q,N,K")
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--branch", type=int, default=3)
    ap.add_argument("--max-size", type=float, default=1.5e8, help="skip codes with q^k above this")
    ap.add_argument("--out", default="records_chain.json")
    args = ap.parse_args()
    only = {tuple(int(x) for x in s.split(",")) for s in args.only}
    floor = us.load_tables()
    ours = {}  # every record file, including the lift files that uplift_scan.load_records skips
    for f in glob.glob("records*.json"):
        if "qecc" in f:
            continue
        m = re.search(r"gf(\d+)", f.lower())
        try:
            data = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        for r in data if isinstance(data, list) else []:
            if isinstance(r, dict) and "n" in r:
                key = (r.get("q", int(m.group(1)) if m else 2), r["n"], r["k"])
                ours[key] = max(ours.get(key, 0), r["d"])
    recs = []
    for f in args.files:
        recs += load(f)
    # one code per (cell, d, A_d): equal counts are almost always the same code again
    seen, todo = set(), []
    for r in recs:
        key = (r["q"], r["n"], r["k"], r["d"], r.get("A_d"))
        if key in seen or (only and key[:3] not in only) or r["q"] ** r["k"] > args.max_size:
            continue
        if r["q"] not in us.QS or (r["q"], r["n"], r["k"]) not in floor:
            continue
        seen.add(key)
        todo.append(r)
    print(f"{len(recs)} records read, {len(todo)} distinct codes to try (depth {args.depth}, branch {args.branch})", flush=True)
    found = {}
    lifted = 0
    for i, r in enumerate(todo):
        q, n, k, d0 = r["q"], r["n"], r["k"], r["d"]
        G = us.rows_of(r, q)
        t0 = time.time()
        cols = chain(q, G, d0, args.depth, args.branch)
        if cols is None:
            print(f"[{n},{k},{d0}]_{q}: distance does not match the record, skipped", flush=True)
            continue
        if not cols:
            continue
        lifted += 1
        Gx = np.concatenate([G] + [c[:, None] for c in cols], axis=1)
        gains = []
        for s in range(1, len(cols) + 1):
            cell = (q, n + s, k)
            if cell in floor and d0 + s > floor[cell]:
                gains.append((s, cell))
        print(f"[{n},{k},{d0}]_{q}: {len(cols)} columns -> [{n + len(cols)},{k},{d0 + len(cols)}] "
              f"({time.time() - t0:.0f}s){'  *** ABOVE FLOOR at n=' + ','.join(str(c[1]) for _, c in gains) if gains else ''}", flush=True)
        for s, cell in gains:
            Gs = Gx[:, :n + s]
            dm, _, ww = us.low_weight_words(q, Gs, slack=0)
            ad = int((ww == dm).sum()) * (q - 1)
            if dm != d0 + s:
                print(f"   !! re-enumeration gives {dm}, expected {d0 + s}: dropped", flush=True)
                continue
            mine = ours.get(cell, 0)
            tag = "NEW CELL" if dm > mine else f"already held at {mine}"
            print(f"   [{cell[1]},{k},{dm}]_{q} A_d={ad} floor {floor[cell]} ({tag})", flush=True)
            if dm > mine and (cell not in found or (dm, -ad) > (found[cell]["d"], -found[cell]["A_d"])):
                found[cell] = {"q": q, "n": cell[1], "k": k, "d": int(dm), "A_d": ad, "prev_live": floor[cell],
                               "provenance": f"chain_lift: {s} extension columns on [{n},{k},{d0}]_{q} "
                                             f"({r.get('provenance') or r.get('desc') or 'tie'})",
                               "rows": us.rows_str(Gs)}
    print(f"\n{lifted} of {len(todo)} codes accept at least one column; {len(found)} new cells", flush=True)
    base = args.out[:-5] if args.out.endswith(".json") else args.out
    for q in sorted({c[0] for c in found}):
        name = f"{base}_gf{q}.json"
        cur = json.load(open(name, encoding="utf-8")) if os.path.exists(name) else []
        merged = {(r["q"], r["n"], r["k"]): r for r in cur}
        for cell, r in found.items():
            if cell[0] == q and (cell not in merged or r["d"] > merged[cell]["d"]):
                merged[cell] = r
        json.dump([merged[c] for c in sorted(merged)], open(name, "w", encoding="utf-8"), indent=1)
        print(f"wrote {name}: {len(merged)} cells", flush=True)


if __name__ == "__main__":
    main()
