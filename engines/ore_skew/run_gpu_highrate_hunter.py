#!/usr/bin/env python3
"""
Blackwell GPU High-Rate Dual / PG(r-1, q) Cap Hunter (#1) — 100% Tier-1 Magma V2.30-1 PASS
==========================================================================================
Drives `wild_experiments/blackwell_cap_hunter.exe` on the RTX 5070 Ti across ALL open
high-rate Magma-fast cells (r = n - k in 5..10, d in 5..8) over GF(7), GF(8), and GF(9).

Every GPU HIT H (r x n) is sent directly to Magma V2.30-1 (online calculator):
  C := Dual(LinearCode(H)); G := GeneratorMatrix(C); d := MinimumWeight(C); ad := NumberOfWords(C, d);
Because r <= 10 and d <= 8, Magma certifies both C and its generator matrix G in 0.1 - 2 seconds!
Every beating code (and every beating shortening obtained by deleting columns of H) is
hashed into `magma_status.json` and persisted to `records_wild_gf{7,8,9}_highrate_t1.json`
(auto-ingested by dashboard_server.py as Tier-1 Magma V2.30-1 PASS).
"""

import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import magma_calc_verify as mcv

EXE = os.path.join(ROOT, "wild_experiments", "blackwell_cap_hunter.exe")
MAGMA_DB_PATH = os.path.join(ROOT, "magma_status.json")


def out_file(q):
    return os.path.join(ROOT, f"records_wild_gf{q}_highrate_t1.json")


def load_json(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def save_json_atomic(path, obj):
    tmp = path + f".tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def load_tables_and_best():
    ext = load_json(os.path.join(ROOT, "external_bounds_2026.json"), {}).get("propagated", {})
    tables, ext_floors, best = {}, {}, {}
    for q in (7, 8, 9):
        ct = load_json(os.path.join(ROOT, f"codetables_gf{q}.json"), {})
        ext_q = ext.get(f"GF{q}", {})
        tables[q], ext_floors[q], best[q] = {}, {}, {}
        for ks, val in ct.items():
            if "," not in ks:
                continue
            n, k = map(int, ks.split(","))
            lb, ub = int(val[0]), int(val[1])
            e = ext_q.get(ks)
            ed = int(e["d"]) if isinstance(e, dict) else (int(e) if e is not None else 0)
            fl = max(lb, ed)
            tables[q][(n, k)] = (lb, ub)
            ext_floors[q][(n, k)] = fl
            best[q][(n, k)] = fl
    try:
        raw = urllib.request.urlopen("http://localhost:8765/api/status", timeout=5).read()
        st = json.loads(raw)
        for rec in st.get("records", []):
            fld = rec.get("field", "")
            q = 7 if fld == "GF(7)" else (8 if fld == "GF(8)" else (9 if fld == "GF(9)" else 0))
            if q:
                key = (int(rec["n"]), int(rec["k"]))
                d = int(rec["d"])
                if d > best[q].get(key, 0):
                    best[q][key] = d
    except Exception:
        pass
    for q in (7, 8, 9):
        for rec in load_json(out_file(q), []):
            key = (int(rec["n"]), int(rec["k"]))
            d = int(rec["d"])
            if d > best[q].get(key, 0):
                best[q][key] = d
    return tables, ext_floors, best


def find_n_need(q, r, d_tgt, tables, best):
    """Smallest n (with k = n - r >= 2) where [n, n-r, d_tgt] strictly beats current best and <= ub."""
    for n in range(r + 2, 131):
        k = n - r
        if (n, k) not in tables[q]:
            continue
        _, ub = tables[q][(n, k)]
        cur = best[q].get((n, k), 0)
        if cur < d_tgt <= ub:
            return n
    return None


def magma_certify_dual_H(q, h_rows):
    """Certify C = Dual(LinearCode(H)) in Magma V2.30-1 (online calculator) and return (ok, n, k, d, ad, G_rows, dt)."""
    r = len(h_rows)
    n = len(h_rows[0])
    entries = ",".join(f"dec[{int(ch) + 1}]" for row in h_rows for ch in row)
    if q == 7:
        hdr = [
            "F := GF(7);",
            "dec := [F!0, F!1, F!2, F!3, F!4, F!5, F!6];",
            "enc := func<x | IntegerToString(Integers()!x)>;",
        ]
    elif q == 8:
        hdr = [
            "P<x> := PolynomialRing(GF(2)); F<w> := ext<GF(2) | x^3 + x + 1>;",
            "dec := [F!0, F!1, w, w+1, w^2, w^2+1, w^2+w, w^2+w+1];",
            "enc := func<x | IntegerToString(Index(dec, x) - 1)>;",
        ]
    else:
        hdr = [
            "P<x> := PolynomialRing(GF(3)); F<t> := ext<GF(3) | x^2 - x - 1>;",
            "dec := [F!0, F!1, F!2, t, t+1, t+2, 2*t, 2*t+1, 2*t+2];",
            "enc := func<x | IntegerToString(Index(dec, x) - 1)>;",
        ]
    code = "\n".join(hdr + [
        f"H := Matrix(F, {r}, {n}, [{entries}]);",
        "C := Dual(LinearCode(H));",
        "d := MinimumWeight(C); ad := NumberOfWords(C, d);",
        "G := GeneratorMatrix(C);",
        'printf "CERT n=%o k=%o rkH=%o d=%o ad=%o\\n", Length(C), Dimension(C), Rank(H), d, ad;',
        'for i := 1 to Nrows(G) do s := ""; for j := 1 to Ncols(G) do s cat:= enc(G[i,j]); end for; printf "ROW %o\\n", s; end for;',
    ])
    t0 = time.time()
    try:
        res = mcv.post(code, 45)
    except Exception as e:
        print(f"    [MAGMA-ERR] GF({q}) r={r} n={n}: {e}", flush=True)
        return False, 0, 0, 0, 0, [], time.time() - t0
    dt = time.time() - t0
    out = res.get("stdout", "") if isinstance(res, dict) else ""
    cert = None
    g_rows = []
    for ln in out.splitlines():
        if ln.startswith("CERT "):
            kv = dict(tok.split("=", 1) for tok in ln.split()[1:] if "=" in tok)
            cert = (int(kv["n"]), int(kv["k"]), int(kv["rkH"]), int(kv["d"]), int(kv["ad"]))
        elif ln.startswith("ROW "):
            g_rows.append(ln[4:].strip())
    time.sleep(0.3)
    if cert and len(g_rows) == cert[1] and all(len(s) == cert[0] for s in g_rows):
        return True, cert[0], cert[1], cert[3], cert[4], g_rows, dt
    print(f"    [MAGMA-NO-CERT] GF({q}) r={r} n={n} ({dt:.1f}s) out={out[:160]!r}", flush=True)
    return False, 0, 0, 0, 0, [], dt


def save_and_shorten_cascade(q, r, d_tgt, h_rows, tables, ext_floors, best):
    """Magma-certify H and all beating shortenings (deleting columns from H) down to n_need."""
    out_path = out_file(q)
    bank_path = out_path.replace(".json", "_banked.json")
    source_name = os.path.basename(out_path)
    records = load_json(out_path, [])
    rec_map = {(int(x["n"]), int(x["k"])): x for x in records}
    added = 0

    cur_h = list(h_rows)
    while len(cur_h[0]) >= r + 2:
        n = len(cur_h[0])
        k = n - r
        if (n, k) not in tables[q]:
            break
        tab_lb, tab_ub = tables[q][(n, k)]
        ext_lb = ext_floors[q].get((n, k), tab_lb)
        cur_best = best[q].get((n, k), ext_lb)
        if d_tgt <= cur_best:
            # Already tied/beaten at this length; keep checking shorter? Shortening keeps d>=d_tgt,
            # while table lb increases as n decreases, so once cur_best >= d_tgt shorter won't beat either.
            break

        ok, cn, ck, cd, cad, g_rows, dt = magma_certify_dual_H(q, cur_h)
        if not ok or cn != n or ck != k or cd <= cur_best:
            break

        norm = "\n".join(g_rows)
        dig = hashlib.sha256(f"{q}|{cn}|{ck}|\n{norm}".encode("utf-8")).hexdigest()
        ms_db = load_json(MAGMA_DB_PATH, {})
        ms_db[dig] = {
            "q": q, "n": cn, "k": ck, "d": cd, "A_d": cad,
            "status": "PASS", "magma_version": "V2.30-1",
            "source": source_name,
            "verified_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        save_json_atomic(MAGMA_DB_PATH, ms_db)

        best[q][(cn, ck)] = cd
        is_derived = len(cur_h[0]) < len(h_rows[0])
        desc = (
            f"GF({q}) PG({r-1},{q}) cap dual [{cn},{ck},{cd}] (Blackwell GPU)"
            + (f" [shortened from n={len(h_rows[0])}]" if is_derived else "")
        )
        rec_map[(cn, ck)] = {
            "q": q,
            "field": f"GF({q})",
            "n": cn,
            "k": ck,
            "d": cd,
            "A_d": cad,
            "codetables_lb": tab_lb,
            "codetables_ub": tab_ub,
            "external_lb": ext_lb,
            "gain_vs_table": cd - tab_lb,
            "gain_vs_external": cd - ext_lb,
            "class": "Blackwell GPU High-Rate Cap Dual" + (" (derived)" if is_derived else ""),
            "provenance": desc,
            "magma_verified": True,
            "cert_label": f"Magma V2.30-1 PASS (A_d={cad})",
            "verified_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "rows": g_rows,
            "H_rows": cur_h,
        }
        out_list = sorted(rec_map.values(), key=lambda x: (int(x["k"]), int(x["n"])))
        save_json_atomic(out_path, out_list)
        save_json_atomic(bank_path, out_list)
        added += 1
        print(
            f"  *** [TIER-1 MAGMA PASS!!] GF({q}) [{cn},{ck},{cd}] A_d={cad} "
            f"(+{cd - tab_lb} vs table {tab_lb}, +{cd - ext_lb} vs ext {ext_lb}, Magma {dt:.2f}s) | {desc}",
            flush=True,
        )
        # Drop last column of H -> shorten code [n-1, k-1, >= d] (always keeps I_r prefix intact!)
        cur_h = [row[:-1] for row in cur_h]
    return added


def main():
    max_rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    base_secs = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0

    # Prioritized sweet-spot targets (fastest shared-memory / L2 targets first!)
    plan = [
        # Tier A: On-chip shared memory (r=5,6,7) — 50,000..300,000 swaps/sec!
        (9, 5, 5), (8, 5, 5), (7, 5, 5),
        (7, 6, 6), (9, 6, 6), (8, 6, 6),
        (7, 6, 5), (8, 6, 5), (9, 6, 5),
        (7, 7, 7), (8, 7, 7), (9, 7, 7),
        (7, 7, 6), (8, 7, 6), (9, 7, 6),
        (7, 7, 5), (8, 7, 5), (9, 7, 5),
        # Tier B: L2-resident (r=8,9)
        (7, 8, 7), (9, 8, 7), (8, 8, 7),
        (8, 8, 8), (9, 8, 8),
        (7, 8, 6), (8, 8, 6), (9, 8, 6),
        (7, 9, 7), (8, 9, 7), (9, 9, 7),
        (7, 9, 8), (8, 9, 8), (9, 9, 8),
        (7, 9, 6), (8, 9, 6), (9, 9, 6),
    ]

    print(
        f"=== BLACKWELL GPU HIGH-RATE CAP HUNTER (#1) STARTED ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n"
        f"    rounds={max_rounds} base_secs={base_secs}s targets={len(plan)}",
        flush=True,
    )
    total_added = 0
    for rd in range(1, max_rounds + 1):
        secs = base_secs * (1.5 ** (rd - 1))
        tables, ext_floors, best = load_tables_and_best()
        print(f"\n--- ROUND {rd}/{max_rounds} ({secs:.0f}s/target) ---", flush=True)
        for idx, (q, r, d_tgt) in enumerate(plan, 1):
            n_need = find_n_need(q, r, d_tgt, tables, best)
            if n_need is None:
                continue
            seed = int(time.time() * 1000) ^ (rd * 7919 + idx * 104729 + q * 997 + r * 31 + d_tgt)
            cmd = [EXE, str(q), str(r), str(d_tgt), str(n_need), f"{secs:.1f}", str(seed)]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=secs + 60)
            except subprocess.TimeoutExpired:
                print(f"[{time.strftime('%H:%M:%S')}] R{rd} #{idx} GF({q}) r={r} d={d_tgt} n_need={n_need} -> TIMEOUT", flush=True)
                continue
            lines = proc.stdout.splitlines()
            done_ln = next((l for l in lines if l.startswith("DONE")), "")
            hits = [l for l in lines if l.startswith("HIT ")]
            print(
                f"[{time.strftime('%H:%M:%S')}] R{rd} #{idx:2d}/{len(plan)} GF({q}) r={r} d>={d_tgt} n_need={n_need:2d} -> "
                f"{len(hits)} HIT(S) | {done_ln}",
                flush=True,
            )
            if hits:
                # Take the longest HIT emitted
                best_hit = hits[-1]
                kv = dict(tok.split("=", 1) for tok in best_hit.split()[1:] if "=" in tok)
                h_rows = kv["H"].split(",")
                n_add = save_and_shorten_cascade(q, r, d_tgt, h_rows, tables, ext_floors, best)
                total_added += n_add
                if n_add:
                    print(f"    >>> High-Rate GPU Tier-1 Magma PASS total: +{total_added}", flush=True)
    print(f"\n=== HIGH-RATE GPU SWEEP COMPLETE: +{total_added} Tier-1 Magma PASS records ===", flush=True)


if __name__ == "__main__":
    main()
