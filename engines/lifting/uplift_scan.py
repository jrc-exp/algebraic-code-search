#!/usr/bin/env python3
"""
Exact one-column "uplift" scan over every record file, all fields.

For a record [n,k,d]_q with generator G, a new column c in F_q^k gives
[n+1,k,d+1] exactly when every minimum-weight message m has m.c != 0.
The same c gives the hyperplane subcode [n,k-1,d+1] (messages with m.c = 0),
and if c is proportional to a column of G, the shortened code [n-1,k-1,d+1].

The test is exhaustive over all c at once: the number of minimum-weight
messages orthogonal to c is a Fourier transform of their indicator function
(Walsh-Hadamard for GF(2)/GF(4), q-ary FFT for prime q), so "no such column
exists" is a proof for that code, not a sampling result.

Up to three columns are added greedily (exact first step, greedy afterwards).
Every code reported is re-enumerated from its final generator matrix.

    python uplift_scan.py                    # every record whose lift would be a new cell
    python uplift_scan.py --only 3,156,15 --force     # positive control ([157,15,83]_3 is known)

Needs numpy.
"""

import argparse
import glob
import json
import os
import re
import time

import numpy as np

QS = [2, 3, 4, 5, 7]
MUL4 = np.array([[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]], dtype=np.uint8)
INV4 = [0, 1, 3, 2]
# Walsh index y (2 bits per symbol) -> column symbol c with (-1)^<m,y> = (-1)^Tr(m*c)
YC = np.array([0, 3, 1, 2], dtype=np.uint8)
CY = np.array([0, 2, 3, 1], dtype=np.uint8)
for _m in range(4):
    for _y in range(4):
        assert (int(MUL4[_m][YC[_y]]) >> 1) == bin(_m & _y).count("1") % 2


def add(q, a, b):
    if q in (2, 4):
        return a ^ b
    return ((a.astype(np.uint16) + b) % q).astype(np.uint8)


def smul(q, a, row):
    if q == 4:
        return MUL4[a][row]
    return ((a * row.astype(np.uint16)) % q).astype(np.uint8)


def neg(q, row):
    if q in (2, 4):
        return row
    return ((q - row.astype(np.int16)) % q).astype(np.uint8)


def inv(q, a):
    return INV4[a] if q == 4 else pow(int(a), q - 2, q)


def digits(q, idx, k):
    idx = np.asarray(idx, dtype=np.int64)
    out = np.empty((len(idx), k), dtype=np.uint8)
    for j in range(k):
        out[:, j] = (idx // q ** (k - 1 - j)) % q
    return out


def undigits(q, digs):
    k = digs.shape[1]
    idx = np.zeros(len(digs), dtype=np.int64)
    for j in range(k):
        idx = idx * q + digs[:, j]
    return idx


def span_table(q, rows, n):
    t = np.zeros((1, n), dtype=np.uint8)
    for r in rows:
        mults = np.stack([smul(q, a, r) for a in range(q)])
        t = add(q, t[:, None, :], mults[None, :, :]).reshape(-1, n)
    return t


def lead_digit(q, size, kk):
    if kk == 0:
        return np.zeros(1, dtype=np.uint8)
    digs = digits(q, np.arange(size), kk)
    first = (digs != 0).argmax(axis=1)
    return digs[np.arange(size), first]


def low_weight_words(q, G, slack, d_hint=None):
    """Projective representatives (leading symbol 1) of all messages of weight
    <= dmin + slack. Returns (dmin, idx, weights)."""
    k, n = G.shape
    kl = 1
    while kl < k and q ** (kl + 1) * n <= 2_000_000:
        kl += 1
    kh = k - kl
    L = span_table(q, G[kh:], n)
    H = span_table(q, G[:kh], n)
    lead_l = lead_digit(q, q ** kl, kl)
    lead_h = lead_digit(q, q ** kh, kh)
    wl = np.count_nonzero(L, axis=1)
    cut = (d_hint if d_hint is not None else n) + slack
    idxs, ws = [], []
    sel = np.nonzero((wl <= cut) & (lead_l == 1))[0]
    idxs.append(sel.astype(np.int64))
    ws.append(wl[sel].astype(np.int16))
    base = q ** kl
    for h in range(1, q ** kh):
        if lead_h[h] != 1:
            continue
        w = np.count_nonzero(L != neg(q, H[h]), axis=1)
        sel = np.nonzero(w <= cut)[0]
        if len(sel):
            idxs.append(h * base + sel.astype(np.int64))
            ws.append(w[sel].astype(np.int16))
    idx = np.concatenate(idxs)
    w = np.concatenate(ws)
    dmin = int(w.min())
    keep = w <= dmin + slack
    return dmin, idx[keep], w[keep]


def dots(q, digs, c):
    if q == 2:
        return (digs & c[None, :]).sum(axis=1) & 1
    if q == 4:
        return np.bitwise_xor.reduce(MUL4[digs, c[None, :]], axis=1)
    return (digs.astype(np.int64) * c[None, :]).sum(axis=1) % q


def zero_counts(q, k, digs):
    """For every column c (flat base-q index), the number of messages in the
    scalar closure of `digs` with m.c = 0. For q = 4 the array is indexed by
    the Walsh index y; convert with y_to_c / c_to_y."""
    A = len(digs) * (q - 1)
    if q in (2, 4):
        f = np.zeros(q ** k, dtype=np.int32)
        for a in range(1, q):
            f[undigits(q, smul(q, a, digs) if a > 1 else digs)] = 1
        nb = k if q == 2 else 2 * k
        for i in range(nb):
            v = f.reshape(-1, 2, 1 << i)
            a0 = v[:, 0, :].copy()
            v[:, 0, :] += v[:, 1, :]
            v[:, 1, :] = a0 - v[:, 1, :]
        f *= (q - 1)
        f += A
        f //= q
        return f
    f = np.zeros((q,) * k, dtype=np.float32)
    for a in range(1, q):
        f.reshape(-1)[undigits(q, smul(q, a, digs))] = 1.0
    F = np.fft.fftn(f).real
    del f
    n0 = np.rint((A + (q - 1) * F) / q).astype(np.int32).reshape(-1)
    return n0


def to_col(q, k, flat):
    d = digits(q, [flat], k)[0]
    return YC[d] if q == 4 else d


def col_index(q, c):
    d = CY[c] if q == 4 else c
    return int(undigits(q, d[None, :])[0])


def rows_of(rec, q):
    rows = rec.get("rows") or rec.get("rows_hex")
    return np.array([[int(ch) for ch in r] for r in rows], dtype=np.uint8)


def rows_str(G):
    return ["".join(str(int(x)) for x in r) for r in G]


def subcode_generator(q, G, c):
    """Generator of the hyperplane subcode {m : m.c = 0}."""
    k = G.shape[0]
    p = int(np.nonzero(c)[0][0])
    ip = inv(q, c[p])
    out = []
    for i in range(k):
        if i == p:
            continue
        coef = smul(q, ip, np.array([c[i]], dtype=np.uint8))[0]
        row = add(q, G[i], neg(q, smul(q, int(coef), G[p])))
        out.append(row)
    return np.array(out, dtype=np.uint8)


def load_tables():
    floor = {}
    for q in QS:
        for key, v in json.load(open(f"codetables_gf{q}.json", encoding="utf-8")).items():
            n, k = map(int, key.split(","))
            floor[(q, n, k)] = v[0]
    if os.path.exists("external_floors_2026.txt"):
        for line in open("external_floors_2026.txt"):
            p = line.split()
            if len(p) == 4 and p[0].startswith("GF"):
                key = (int(p[0][2:]), int(p[1]), int(p[2]))
                if key in floor:
                    floor[key] = max(floor[key], int(p[3]))
    return floor


def load_records():
    ours = {}
    for f in sorted(glob.glob("records*.json")):
        if "qecc" in f or "uplift" in f:
            continue
        try:
            recs = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(recs, list):
            continue
        m = re.search(r"gf(\d+)", f.lower())
        q = int(m.group(1)) if m else 2
        for r in recs:
            key = (q, r["n"], r["k"])
            if key not in ours or r["d"] > ours[key]["d"]:
                ours[key] = dict(r, _file=f)
    return ours


def scan_one(q, rec, best, found, max_steps=3):
    n, k, d0 = rec["n"], rec["k"], rec["d"]
    G = rows_of(rec, q)
    t0 = time.time()
    dmin, idx, w = low_weight_words(q, G, slack=2, d_hint=d0)
    msg = f"[{n},{k},{d0}]_{q}: enumerated in {time.time() - t0:.1f}s, d={dmin}, A_d={int((w == dmin).sum()) * (q - 1)}"
    if dmin != d0 or ("A_d" in rec and int((w == dmin).sum()) * (q - 1) != rec["A_d"]):
        print(msg + "  ** MISMATCH with record, skipped **", flush=True)
        return
    digs = digits(q, idx, k)
    w = w.astype(np.int32)
    Gcur, cols, d = G, [], d0
    for step in range(1, max_steps + 1):
        md = digs[w == d]
        n0 = zero_counts(q, k, md)
        n0[0] = 1
        win = np.nonzero(n0 == 0)[0]
        if step == 1:
            # shortening: is an existing column of G a winner?
            short_cols = [j for j in range(n) if G[:, j].any() and n0[col_index(q, G[:, j])] == 0]
        del n0
        if len(win) == 0:
            print(f"{msg} | step {step}: no column exists (proved) -> stops at [{n + step - 1},{k},{d}]", flush=True)
            break
        nxt = digs[w == d + 1]
        if len(nxt) and len(win) > 1:
            n1 = zero_counts(q, k, nxt)
            c_flat = int(win[np.argmin(n1[win])])
            del n1
        else:
            c_flat = int(win[0])
        c = to_col(q, k, c_flat)
        print(f"{msg} | step {step}: {len(win) // (q - 1)} columns work", flush=True)
        if step == 1:
            sub_best = best.get((q, n, k - 1), 10 ** 9)
            if d0 + 1 > sub_best:
                found.append(("subcode", q, n, k - 1, d0 + 1, sub_best, subcode_generator(q, G, c), rec))
            sh_best = best.get((q, n - 1, k - 1), 10 ** 9)
            if short_cols and d0 + 1 > sh_best:
                j = short_cols[0]
                Gs = np.delete(subcode_generator(q, G, G[:, j].copy()), j, axis=1)
                found.append(("shorten", q, n - 1, k - 1, d0 + 1, sh_best, Gs, rec))
        w = w + (dots(q, digs, c) != 0)
        d += 1
        cols.append(c)
        Gcur = np.concatenate([Gcur, c[:, None]], axis=1)
        cell_best = best.get((q, n + step, k), 10 ** 9)
        if d > cell_best:
            found.append(("extend", q, n + step, k, d, cell_best, Gcur.copy(), rec))
        msg = f"[{n + step},{k},{d}]_{q}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", action="append", default=[], metavar="Q,N,K")
    ap.add_argument("--force", action="store_true", help="scan the selected records even if no lift would be a new cell")
    ap.add_argument("--max-size", type=float, default=1.5e8, help="skip codes with q^k above this")
    ap.add_argument("--out", default="records_uplift.json", help="base name; the field is appended (_gf4.json)")
    ap.add_argument("--files", nargs="+", metavar="JSON",
                    help="scan every code in these files instead of the best code per cell (banked ties, near-misses)")
    args = ap.parse_args()

    floor = load_tables()
    ours = load_records()
    best = dict(floor)
    for key, r in ours.items():
        if key in best:
            best[key] = max(best[key], r["d"])
    # earlier uplift finds count as known, so "new" means new relative to them too
    for f in glob.glob(args.out.replace(".json", "_gf*.json")):
        m = re.search(r"gf(\d+)", os.path.basename(f).lower())
        for r in json.load(open(f, encoding="utf-8")):
            key = (int(m.group(1)), r["n"], r["k"])
            if key in best:
                best[key] = max(best[key], r["d"])
    only = {tuple(int(x) for x in s.split(",")) for s in args.only}

    if args.files:
        # every code in the named files, several per cell allowed (banked ties, near-misses)
        cand = []
        for f in args.files:
            m = re.search(r"gf(\d+)", os.path.basename(f).lower())
            fq = int(m.group(1)) if m else 2
            for r in json.load(open(f, encoding="utf-8")):
                cand.append((fq, r["n"], r["k"], dict(r, _file=f)))
    else:
        cand = [(q, n, k, r) for (q, n, k), r in ours.items()]

    jobs = []
    for q, n, k, r in cand:
        if only and (q, n, k) not in only:
            continue
        if q ** k > args.max_size:
            continue
        d = r["d"]
        useful = (d + 1 > best.get((q, n + 1, k), 10 ** 9) or d + 1 > best.get((q, n, k - 1), 10 ** 9)
                  or d + 1 > best.get((q, n - 1, k - 1), 10 ** 9) or d + 2 > best.get((q, n + 2, k), 10 ** 9))
        if useful or args.force:
            jobs.append((q ** k * n, q, r))
    jobs.sort(key=lambda t: t[0])
    print(f"{len(jobs)} records to scan", flush=True)

    found = []
    for _, q, r in jobs:
        try:
            scan_one(q, r, best, found)
        except MemoryError:
            print(f"[{r['n']},{r['k']},{r['d']}]_{q}: out of memory, skipped", flush=True)

    # keep the best per cell, then re-enumerate each final matrix from scratch
    top = {}
    for kind, q, n, k, d, prev, Gm, src in found:
        key = (q, n, k)
        if key not in top or d > top[key][4]:
            top[key] = (kind, q, n, k, d, prev, Gm, src)
    out = []
    print(f"\n{len(top)} candidate new cells; re-enumerating each", flush=True)
    for key in sorted(top):
        kind, q, n, k, d, prev, Gm, src = top[key]
        dmin, idx, w = low_weight_words(q, Gm, slack=0)
        ad = int((w == dmin).sum()) * (q - 1)
        ok = (dmin == d and Gm.shape == (k, n))
        print(f"  {'OK  ' if ok else 'FAIL'} [{n},{k},{d}]_{q} (best known here {prev}) A_d={ad} via {kind} from "
              f"[{src['n']},{src['k']},{src['d']}] recheck d={dmin}", flush=True)
        if ok:
            # prev_live = codetables + external floors (what the dashboard calls the live bound);
            # prev_best also counts our own earlier records for the cell.
            out.append({"q": q, "n": n, "k": k, "d": d, "A_d": ad,
                        "prev_live": floor.get((q, n, k), prev), "prev_best": prev,
                        "provenance": f"{kind} of [{src['n']},{src['k']},{src['d']}]_{q} ({os.path.basename(src['_file'])})",
                        "rows": rows_str(Gm)})
    if out:
        # one file per field, so tools that read the field from the file name work
        # Merge with what the file already holds: a later run never drops an earlier find.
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
