#!/usr/bin/env python3
"""
Shorten-then-lift ladder over record codes, all fields. Builds on uplift_scan.py.

For a code [n,k,d]: shortening at coordinate j gives [n-1,k-1,d_j >= d]. Its minimum-weight
words are only those original words that vanish at j, so the shortened code can accept a
lifting column even when the parent provably cannot. Each step is exact:

    [n,k,d]  --shorten at j-->  [n-1,k-1,d_j]  --uplift (uplift_scan.scan_one)-->  [n,k-1,d_j+1] ...

Found on 2026-12-05: [45,15,19]_4 has no lifting column, but shortened at column 42 it is a
[44,14,19]_4 (new) that lifts to [45,14,20]_4 (new).

Per level the script:
  1. enumerates the low-weight words of the code once,
  2. reads off (d_j, A_d) of every shortened code from that list,
  3. keeps the few best distinct shortenings (higher d, then lower A_d),
  4. reports a shortened code that is itself a new cell, runs the exact uplift on each kept
     one, and recurses on the kept codes and on every new code found.

Every reported code is re-enumerated from its final matrix. Results are merged into
records_uplift_gf{q}.json (never dropping an earlier find).

    python shorten_lift.py                         # every record, smallest first
    python shorten_lift.py --only 4,45,15 --depth 4 --max-size 1.2e9

Needs numpy (.venv\\Scripts\\python.exe).
"""

import argparse
import glob
import json
import os
import re
import time

import numpy as np

import uplift_scan as us


def codewords(q, G, digs):
    """Codewords for message digit rows `digs` (len x k) -> len x n."""
    out = np.zeros((len(digs), G.shape[1]), dtype=np.uint8)
    for i in range(G.shape[0]):
        col = digs[:, i]
        if q == 4:
            term = us.MUL4[col[:, None], G[i][None, :]]
            out ^= term
        elif q == 2:
            out ^= (col[:, None] & G[i][None, :])
        else:
            out = ((out.astype(np.uint16) + col[:, None].astype(np.uint16) * G[i][None, :]) % q).astype(np.uint8)
    return out


def shortenings(q, G, d_hint, keep, slack=2):
    """Best distinct shortenings of the code: list of (d_j, A_dj, j, G_short)."""
    k, n = G.shape
    dmin, idx, w = us.low_weight_words(q, G, slack=slack, d_hint=d_hint)
    cw = codewords(q, G, us.digits(q, idx, k))
    seen, cands = set(), []
    for j in range(n):
        if not G[:, j].any():
            continue
        z = cw[:, j] == 0
        if not z.any():
            continue  # d_j > dmin + slack: unknown here, skip (would need a larger slack)
        dj = int(w[z].min())
        adj = int((w[z] == dj).sum()) * (q - 1)
        if (dj, adj) in seen:
            continue
        seen.add((dj, adj))
        cands.append((dj, adj, j))
    cands.sort(key=lambda t: (-t[0], t[1]))
    out = []
    for dj, adj, j in cands[:keep]:
        Gs = np.delete(us.subcode_generator(q, G, G[:, j].copy()), j, axis=1)
        out.append((dj, adj, j, Gs))
    return dmin, out


def ladder(q, G, d, label, best, found, depth, keep, max_size, log):
    k, n = G.shape
    if depth == 0 or k <= 4 or q ** k > max_size:
        return
    t0 = time.time()
    dmin, shorts = shortenings(q, G, d, keep)
    log(f"{label}: {len(shorts)} distinct shortenings kept ({time.time() - t0:.1f}s): "
        + ", ".join(f"col {j} -> [{n - 1},{k - 1},{dj}] A_d={adj}" for dj, adj, j, _ in shorts))
    for dj, adj, j, Gs in shorts:
        rec = {"n": n - 1, "k": k - 1, "d": dj, "A_d": adj, "rows": us.rows_str(Gs),
               "_file": label, "provenance": f"Shorten(col={j}) of {label}"}
        cell = (q, n - 1, k - 1)
        if dj > best.get(cell, 10 ** 9):
            found.append(("shorten", q, n - 1, k - 1, dj, best[cell], Gs.copy(), rec))
            best[cell] = dj
        sub = []
        liftable = (dj + 1 > best.get((q, n, k - 1), 10 ** 9) or dj + 2 > best.get((q, n + 1, k - 1), 10 ** 9)
                    or dj + 1 > best.get((q, n - 1, k - 2), 10 ** 9))
        if liftable and q ** (k - 1) <= max_size:
            us.scan_one(q, rec, best, sub)
        for item in sub:
            kind, _, n2, k2, d2, prev, G2, src = item
            src = dict(src, _file=label)
            found.append((kind, q, n2, k2, d2, prev, G2, src))
            best[(q, n2, k2)] = max(best.get((q, n2, k2), 0), d2)
            ladder(q, G2, d2, f"[{n2},{k2},{d2}]_{q} <- {label}", best, found, depth - 1, keep, max_size, log)
        ladder(q, Gs, dj, f"[{n - 1},{k - 1},{dj}]_{q} <- {label}", best, found, depth - 1, keep, max_size, log)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", action="append", default=[], metavar="Q,N,K")
    ap.add_argument("--files", nargs="+", metavar="JSON", help="start from the codes in these files")
    ap.add_argument("--depth", type=int, default=3, help="how many shortening levels to descend")
    ap.add_argument("--keep", type=int, default=3, help="distinct shortenings kept per level")
    ap.add_argument("--max-size", type=float, default=3e8, help="skip codes with q^k above this")
    ap.add_argument("--out", default="records_uplift.json")
    args = ap.parse_args()

    floor = us.load_tables()
    ours = us.load_records()
    best = dict(floor)
    for key, r in ours.items():
        if key in best:
            best[key] = max(best[key], r["d"])
    for f in glob.glob(args.out.replace(".json", "_gf*.json")):
        m = re.search(r"gf(\d+)", os.path.basename(f).lower())
        for r in json.load(open(f, encoding="utf-8")):
            key = (int(m.group(1)), r["n"], r["k"])
            if key in best:
                best[key] = max(best[key], r["d"])
            if not args.files and (key not in ours or r["d"] > ours[key]["d"]):
                ours[key] = dict(r, _file=f)  # earlier uplift finds are start codes too

    if args.files:
        starts = []
        for f in args.files:
            m = re.search(r"gf(\d+)", os.path.basename(f).lower())
            fq = int(m.group(1)) if m else 2
            for r in json.load(open(f, encoding="utf-8")):
                starts.append((fq, dict(r, _file=f)))
    else:
        starts = [(q, r) for (q, n, k), r in ours.items()]
    only = {tuple(int(x) for x in s.split(",")) for s in args.only}
    starts = [(q, r) for q, r in starts if (not only or (q, r["n"], r["k"]) in only) and q ** r["k"] <= args.max_size]
    starts.sort(key=lambda t: t[0] ** t[1]["k"] * t[1]["n"])
    print(f"{len(starts)} start codes, depth {args.depth}, keep {args.keep}", flush=True)

    found = []
    for q, r in starts:
        label = f"[{r['n']},{r['k']},{r['d']}]_{q}"
        try:
            ladder(q, us.rows_of(r, q), r["d"], label, best, found, args.depth, args.keep, args.max_size,
                   lambda s: print(s, flush=True))
        except MemoryError:
            print(f"{label}: out of memory, skipped", flush=True)

    top = {}
    for kind, q, n, k, d, prev, Gm, src in found:
        key = (q, n, k)
        if key not in top or d > top[key][4]:
            top[key] = (kind, q, n, k, d, prev, Gm, src)
    out = []
    print(f"\n{len(top)} candidate new cells; re-enumerating each", flush=True)
    for key in sorted(top):
        kind, q, n, k, d, prev, Gm, src = top[key]
        dmin, idx, w = us.low_weight_words(q, Gm, slack=0)
        ad = int((w == dmin).sum()) * (q - 1)
        ok = dmin >= d and Gm.shape == (k, n) and dmin > floor.get((q, n, k), 10 ** 9)
        print(f"  {'OK  ' if ok else 'FAIL'} [{n},{k},{dmin}]_{q} (table+floors {floor.get((q, n, k))}) A_d={ad} "
              f"via {kind} from {src.get('_file', '?')}", flush=True)
        if ok:
            out.append({"q": q, "n": n, "k": k, "d": dmin, "A_d": ad,
                        "prev_live": floor.get((q, n, k), prev), "prev_best": prev,
                        "provenance": f"shorten_lift {kind}: {src.get('provenance', src.get('_file', ''))}"[:300],
                        "rows": us.rows_str(Gm)})
    for q in sorted({r["q"] for r in out}):
        name = args.out.replace(".json", f"_gf{q}.json")
        merged = {}
        if os.path.exists(name):
            for r in json.load(open(name, encoding="utf-8")):
                merged[(r["n"], r["k"])] = r
        added = 0
        for r in out:
            key = (r["n"], r["k"])
            if r["q"] == q and (key not in merged or r["d"] > merged[key]["d"]):
                merged[key] = r
                added += 1
        json.dump([merged[key] for key in sorted(merged)], open(name, "w", encoding="utf-8"), indent=1)
        print(f"{name}: {added} added or improved, {len(merged)} total")


if __name__ == "__main__":
    main()
