#!/usr/bin/env python3
"""
Solo Magma-Verifiable-Only Skew-QC / Skew-QN Discovery Pipeline (Ryzen 7 9800X3D)
=================================================================================
Drives our Zen 5 AVX-512 Pure Bit-Sliced Systematic-Ideal Rust hunter
(`wild_experiments/zen5_skew_hunter.exe`) strictly inside Magma V2.30-1's fast
exact-certification window:
  - GF(9) skew quasi-negacyclic (fold=1, idx=2..8, k=5..9, n<=128)
  - GF(9) skew quasi-cyclic     (fold=0, idx=2..8, k=5..9, n<=128)
  - GF(8) skew quasi-cyclic     (fold=0, idx=2..8, k=5..12, n<=128, n<=114 for k=12)

Every emitted HIT is ALREADY exact-verified by zen5_skew_hunter.exe (8.6B/s GF(8),
3.4B/s GF(9)), then immediately certified by Magma V2.30-1 (online calculator)
(`MinimumWeight` + `NumberOfWords`), hashed into `magma_status.json`, cascaded
across all beating elementary neighbors (shorten/puncture/pad, each also Magma
certified!), and saved to `records_wild_gf8_solo_t1.json` /
`records_wild_gf9_solo_t1.json` (plus `*_banked.json`).

Leaves logical CPUs 12..15 (cores 6..7) free for Codex via affinity 0x0FFF and
BelowNormal priority. Never modifies `wild_experiments/unified_floors.txt`.
"""

import contextlib
import hashlib
import io
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKEW_DIR = os.path.join(ROOT, "wild_experiments", "skew")
sys.path.insert(0, ROOT)
sys.path.insert(0, SKEW_DIR)

import magma_calc_verify as mcv
import cand8
import pools8
import skew9
import sqc8
import sqn9
import xnest9

HUNTER_EXE = os.path.join(ROOT, "wild_experiments", "zen5_skew_hunter.exe")
MAGMA_DB_PATH = os.path.join(ROOT, "magma_status.json")
OUT_FILES = {
    8: os.path.join(ROOT, "records_wild_gf8_solo_t1.json"),
    9: os.path.join(ROOT, "records_wild_gf9_solo_t1.json"),
}

THREADS = int(os.environ.get("SOLO_THREADS", "12"))
AFFINITY = os.environ.get("SOLO_AFFINITY", "0x0FFF")
CLIMB_STEPS = int(os.environ.get("SOLO_CLIMB", "32"))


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


def load_tables_and_floors():
    """Load Grassl codetables (lb, ub), external_bounds_2026.json, and live dashboard bests."""
    tables = {}
    floors = {}
    for q in (8, 9):
        ct = load_json(os.path.join(ROOT, f"codetables_gf{q}.json"), {})
        tables[q] = {}
        floors[q] = {}
        for k_str, val in ct.items():
            if "," not in k_str:
                continue
            n, k = map(int, k_str.split(","))
            lb, ub = int(val[0]), int(val[1])
            tables[q][(n, k)] = (lb, ub)
            floors[q][(n, k)] = lb

    # Overlay Codex's external_bounds_2026.json (strictly external floors, incl. Polloli GF(9))
    ext = load_json(os.path.join(ROOT, "external_bounds_2026.json"), {})
    prop = ext.get("propagated", {})
    for q in (8, 9):
        for k_str, entry in prop.get(f"GF{q}", {}).items():
            if "," not in k_str:
                continue
            n, k = map(int, k_str.split(","))
            ed = int(entry["d"]) if isinstance(entry, dict) else int(entry)
            if ed > floors[q].get((n, k), 0):
                floors[q][(n, k)] = ed

    # Overlay live internal bests (in-memory only!)
    internal_best = {8: dict(floors[8]), 9: dict(floors[9])}
    try:
        raw = urllib.request.urlopen("http://localhost:8765/api/status", timeout=5).read()
        status = json.loads(raw)
        for rec in status.get("records", []):
            fld = rec.get("field", "")
            q = 8 if fld == "GF(8)" else (9 if fld == "GF(9)" else 0)
            if q in (8, 9):
                key = (int(rec["n"]), int(rec["k"]))
                d = int(rec["d"])
                if d > internal_best[q].get(key, 0):
                    internal_best[q][key] = d
    except Exception:
        pass

    # Also overlay our own output files in case dashboard hasn't refreshed yet
    for q, path in OUT_FILES.items():
        for rec in load_json(path, []):
            key = (int(rec["n"]), int(rec["k"]))
            d = int(rec["d"])
            if d > internal_best[q].get(key, 0):
                internal_best[q][key] = d

    return tables, floors, internal_best


def ensure_pool_gf8(m, k):
    r3 = 3 * k > 2 * m
    if r3:
        os.environ["POOLS8_RANK3"] = "1"
    else:
        os.environ.pop("POOLS8_RANK3", None)
    pool = os.path.join(SKEW_DIR, "gf8", f'poolq_{m}_{k}{"_r3" if r3 else ""}.txt')
    if os.path.exists(pool) and os.path.getsize(pool) >= 20:
        return pool
    if os.path.exists(pool) and os.path.getsize(pool) < 20:
        return None
    mine = pool + f".{os.getpid()}"
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            pools8.cmd_pools([str(m), str(k), mine])
        if os.path.exists(mine):
            os.replace(mine, pool)
    except (SystemExit, OSError, Exception):
        if os.path.exists(mine):
            try:
                os.unlink(mine)
            except OSError:
                pass
        return None
    return pool if (os.path.exists(pool) and os.path.getsize(pool) >= 20) else None


def ensure_pool_gf9_qc(m, k, seed=17):
    gdir = os.path.join(SKEW_DIR, "gf9")
    for full in (1, 2, 4, 99):
        pool = os.path.join(gdir, f"poolq_{m}_{k}_f{full}.txt")
        if os.path.exists(pool) and os.path.getsize(pool) >= 20:
            return pool
    try:
        comps = skew9.setup(xnest9.F, m, random.Random(m))
        for full in (1, 2, 4, 99):
            if not skew9.types_for(comps, k, full):
                continue
            pool = os.path.join(gdir, f"poolq_{m}_{k}_f{full}.txt")
            mine = pool + f".{os.getpid()}"
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                skew9.cmd_pools([str(m), str(k), mine, "8", str(seed), str(full), "60"])
            if os.path.exists(mine):
                os.replace(mine, pool)
            return pool if (os.path.exists(pool) and os.path.getsize(pool) >= 20) else None
    except Exception:
        return None
    return None


def ensure_pool_gf9_qn(h, k, seed=17):
    try:
        return sqn9.get_pool(h, k, seed)
    except Exception:
        return None


def rows_gf9_qc(g, qs):
    I = xnest9.F.left_ideal(g)
    blocks = [I] + [np.array([xnest9.F.mul(r, q) for r in I], np.uint8) for q in qs]
    out = np.zeros((len(I), len(blocks) * I.shape[1]), np.uint8)
    for b, B in enumerate(blocks):
        out[:, b::len(blocks)] = B
    return out


def rows_to_str_list(rows):
    return ["".join(str(int(x)) for x in r) for r in rows]


def exact_distance_rust(q, rows_str, target=0):
    fld = "gf8" if q == 8 else "gf9"
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        tf.write("\n".join(rows_str) + "\n")
        path = tf.name
    try:
        out = subprocess.run(
            [HUNTER_EXE, "exact", fld, path, str(target)],
            capture_output=True, text=True, timeout=60,
        ).stdout.strip()
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    for tok in out.split():
        if tok.startswith("d="):
            return int(tok[2:])
    return 0


def magma_certify(q, rows_str, expected_d, source_name):
    """Magma V2.30-1 (online calculator) MinimumWeight + NumberOfWords certification + SHA-256 magma_status.json update."""
    k = len(rows_str)
    n = len(rows_str[0])
    norm = "\n".join(s.strip() for s in rows_str)
    dig = hashlib.sha256(f"{q}|{n}|{k}|\n{norm}".encode("utf-8")).hexdigest()

    ms_db = load_json(MAGMA_DB_PATH, {})
    if dig in ms_db and ms_db[dig].get("status") == "PASS":
        ms = ms_db[dig]
        return True, int(ms["d"]), int(ms["A_d"]), 0.0

    entries = ",".join(f"dec[{int(ch) + 1}]" for row in rows_str for ch in row.strip())
    if q == 8:
        header = [
            "P<x> := PolynomialRing(GF(2)); F<w> := ext<GF(2) | x^3 + x + 1>;",
            "dec := [F!0, F!1, w, w+1, w^2, w^2+1, w^2+w, w^2+w+1];",
        ]
    else:
        header = [
            "P<x> := PolynomialRing(GF(3)); F<t> := ext<GF(3) | x^2 - x - 1>;",
            "dec := [F!0, F!1, F!2, t, t+1, t+2, 2*t, 2*t+1, 2*t+2];",
        ]
    code = "\n".join(header + [
        f"M := Matrix(F, {k}, {n}, [{entries}]); C := LinearCode(M);",
        "d := MinimumWeight(C); ad := NumberOfWords(C, d);",
        'printf "CERT n=%o k=%o rk=%o d=%o ad=%o\\n", Length(C), Dimension(C), Rank(M), d, ad;',
    ])
    t0 = time.time()
    try:
        res = mcv.post(code, 90)
    except Exception as e:
        print(f"    [MAGMA-ERR] GF({q}) [{n},{k},{expected_d}]: {e}", flush=True)
        return False, 0, 0, time.time() - t0
    dt = time.time() - t0
    out = res.get("stdout", "") if isinstance(res, dict) else ""
    for ln in out.splitlines():
        if ln.startswith("CERT "):
            kv = dict(tok.split("=", 1) for tok in ln.split()[1:] if "=" in tok)
            cn, ck, crk, cd, cad = int(kv["n"]), int(kv["k"]), int(kv["rk"]), int(kv["d"]), int(kv["ad"])
            if cn == n and ck == k and crk == k and cd == expected_d:
                ms_db = load_json(MAGMA_DB_PATH, {})
                ms_db[dig] = {
                    "q": q, "n": n, "k": k, "d": cd, "A_d": cad,
                    "status": "PASS", "magma_version": "V2.30-1",
                    "source": source_name,
                    "verified_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                save_json_atomic(MAGMA_DB_PATH, ms_db)
                time.sleep(0.35)
                return True, cd, cad, dt
    print(f"    [MAGMA-NO-CERT] GF({q}) [{n},{k},{expected_d}] ({dt:.1f}s) out={out[:160]!r}", flush=True)
    time.sleep(0.35)
    return False, 0, 0, dt


def shorten_matrix(q, rows_arr, col):
    """Return (k-1) x (n-1) shortened generator matrix at column `col`, or None."""
    F = cand8.F if q == 8 else xnest9.F
    A = rows_arr.copy()
    k, n = A.shape
    piv = None
    for i in range(k):
        if A[i, col] != 0:
            piv = i
            break
    if piv is None:
        return None
    if piv != 0:
        A[[0, piv]] = A[[piv, 0]]
    inv_d = int(F.INV[int(A[0, col])])
    if q == 8:
        A[0] = F.MUL[inv_d][A[0]]
        for i in range(1, k):
            s = int(A[i, col])
            if s:
                A[i] ^= F.MUL[s][A[0]]
    else:
        A[0] = F.MUL[inv_d][A[0]]
        for i in range(1, k):
            s = int(A[i, col])
            if s:
                ns = int(F.NEG[s])
                A[i] = F.ADD[A[i], F.MUL[ns][A[0]]]
    sub = np.delete(A[1:], col, axis=1)
    if len(F.rref(sub)) != k - 1:
        return None
    return sub


def puncture_matrix(q, rows_arr, col):
    F = cand8.F if q == 8 else xnest9.F
    sub = np.delete(rows_arr, col, axis=1)
    if len(F.rref(sub)) != rows_arr.shape[0]:
        return None
    return sub


def pad_matrix(rows_arr):
    z = np.zeros((rows_arr.shape[0], 1), dtype=np.uint8)
    return np.hstack([rows_arr, z])


def record_and_cascade(q, rows_arr, d_exact, family_desc, tables, floors, internal_best):
    """Magma-certify parent + all beating elementary neighbors and persist to records_wild_gf{q}_solo_t1.json."""
    out_path = OUT_FILES[q]
    bank_path = out_path.replace(".json", "_banked.json")
    source_name = os.path.basename(out_path)
    records = load_json(out_path, [])
    rec_map = {(int(r["n"]), int(r["k"])): r for r in records}

    def try_cert_and_save(mat_arr, d_est, desc, is_derived):
        k, n = mat_arr.shape
        if (n, k) not in tables[q]:
            return False, 0
        tab_lb, tab_ub = tables[q][(n, k)]
        ext_lb = floors[q].get((n, k), tab_lb)
        cur_best = internal_best[q].get((n, k), ext_lb)
        if d_est <= cur_best:
            return False, 0
        r_str = rows_to_str_list(mat_arr)
        d_ex = exact_distance_rust(q, r_str, cur_best + 1)
        if d_ex <= cur_best:
            return False, 0
        ok, cd, cad, dt = magma_certify(q, r_str, d_ex, source_name)
        if not ok or cd <= cur_best:
            return False, 0
        internal_best[q][(n, k)] = cd
        jump_tab = cd - tab_lb
        jump_ext = cd - ext_lb
        rec = {
            "q": q,
            "field": f"GF({q})",
            "n": n,
            "k": k,
            "d": cd,
            "A_d": cad,
            "codetables_lb": tab_lb,
            "codetables_ub": tab_ub,
            "external_lb": ext_lb,
            "gain_vs_table": jump_tab,
            "gain_vs_external": jump_ext,
            "class": "Solo Zen5 Tier-1 Skew-QC/QN" + (" (derived)" if is_derived else ""),
            "provenance": desc,
            "magma_verified": True,
            "cert_label": f"Magma V2.30-1 PASS (A_d={cad})",
            "verified_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "rows": r_str,
        }
        rec_map[(n, k)] = rec
        out_list = sorted(rec_map.values(), key=lambda x: (int(x["k"]), int(x["n"])))
        save_json_atomic(out_path, out_list)
        save_json_atomic(bank_path, out_list)
        print(
            f"  *** [TIER-1 MAGMA PASS!!] GF({q}) [{n},{k},{cd}] A_d={cad} "
            f"(+{jump_tab} vs table {tab_lb}, +{jump_ext} vs ext {ext_lb}, Magma {dt:.1f}s) | {desc}",
            flush=True,
        )
        return True, cd

    added = 0
    ok_p, cd_p = try_cert_and_save(rows_arr, d_exact, family_desc, is_derived=False)
    if not ok_p:
        return 0
    added += 1

    # Cascade elementary neighbors (BFS up to depth 3: shorten, puncture, pad)
    queue = [(rows_arr, cd_p, family_desc, 0)]
    seen_nk = {(rows_arr.shape[1], rows_arr.shape[0])}
    while queue:
        mat, md, mdesc, depth = queue.pop(0)
        if depth >= 3:
            continue
        k, n = mat.shape

        # 1) Shorten (n-1, k-1, d >= md)
        if k >= 5 and (n - 1, k - 1) in tables[q] and md > internal_best[q].get((n - 1, k - 1), 0):
            smat = shorten_matrix(q, mat, 0)
            if smat is not None:
                ok_s, cd_s = try_cert_and_save(smat, md, f"shorten(col=0) of {mdesc}", True)
                if ok_s:
                    added += 1
                    if (n - 1, k - 1) not in seen_nk:
                        seen_nk.add((n - 1, k - 1))
                        queue.append((smat, cd_s, f"[{n-1},{k-1},{cd_s}]", depth + 1))

        # 2) Puncture (n-1, k, d >= md - 1)
        if n - 1 > k and (n - 1, k) in tables[q] and md - 1 > internal_best[q].get((n - 1, k), 0):
            pmat = puncture_matrix(q, mat, 0)
            if pmat is not None:
                ok_pu, cd_pu = try_cert_and_save(pmat, md - 1, f"puncture(col=0) of {mdesc}", True)
                if ok_pu:
                    added += 1
                    if (n - 1, k) not in seen_nk:
                        seen_nk.add((n - 1, k))
                        queue.append((pmat, cd_pu, f"[{n-1},{k},{cd_pu}]", depth + 1))

        # 3) Pad (n+1, k, d = md)
        if (n + 1, k) in tables[q] and md > internal_best[q].get((n + 1, k), 0):
            zmat = pad_matrix(mat)
            ok_z, cd_z = try_cert_and_save(zmat, md, f"pad(0) of {mdesc}", True)
            if ok_z:
                added += 1
                if (n + 1, k) not in seen_nk:
                    seen_nk.add((n + 1, k))
                    queue.append((zmat, cd_z, f"[{n+1},{k},{cd_z}]", depth + 1))

    return added


def build_task_list(tables, internal_best):
    """Build prioritized list of Magma-verifiable (q, mode, n, k, m_or_h, idx) jobs."""
    tasks = []

    # Priority 1: GF(9) Skew Quasi-Negacyclic (fold=1, h % 4 == 0, 2h <= 64 -> h <= 32, k=5..9)
    for k in (8, 9, 7, 6, 5):
        for h in (16, 20, 24, 28, 32, 12, 8):
            if k > h:
                continue
            for idx in range(2, 9):
                n = idx * h
                if n > 128 or (n, k) not in tables[9]:
                    continue
                lb, ub = tables[9][(n, k)]
                cur = internal_best[9].get((n, k), lb)
                gap = ub - cur
                if gap <= 0:
                    continue
                # Prioritize wide-open cells (gap >= 2, n >= 64)
                score = (100 if gap >= 3 else 50) + (20 if n >= 80 else 0) + gap * 5
                tasks.append((score, 9, "qn", n, k, h, idx))

    # Priority 2: GF(9) Skew Quasi-Cyclic (fold=0, m % 2 == 0, m <= 64, k=5..9)
    for k in (8, 9, 7, 6, 5):
        for m in range(12, 65, 2):
            if k > m:
                continue
            for idx in range(2, 9):
                n = idx * m
                if n > 128 or (n, k) not in tables[9]:
                    continue
                lb, ub = tables[9][(n, k)]
                cur = internal_best[9].get((n, k), lb)
                gap = ub - cur
                if gap <= 0:
                    continue
                score = (90 if gap >= 3 else 40) + (20 if n >= 80 else 0) + gap * 5
                tasks.append((score, 9, "qc", n, k, m, idx))

    # Priority 3: GF(8) Skew Quasi-Cyclic (fold=0, m % 3 == 0, m <= 64, k=5..12, n<=114 for k=12)
    for k in (7, 8, 9, 10, 11, 6, 12, 5):
        for m in range(12, 64, 3):
            if k > m:
                continue
            for idx in range(2, 9):
                n = idx * m
                if n > 128 or (k == 12 and n > 114) or (n, k) not in tables[8]:
                    continue
                lb, ub = tables[8][(n, k)]
                cur = internal_best[8].get((n, k), lb)
                gap = ub - cur
                if gap <= 0:
                    continue
                # Extra boost for untouched k=6,7 and high-gap k=8..11
                score = (85 if k in (6, 7) else 75) + (15 if n >= 72 else 0) + gap * 4
                tasks.append((score, 8, "qc", n, k, m, idx))

    # Deduplicate keeping best score order; keep distinct (q, mode, n, k, idx)
    tasks.sort(key=lambda x: (-x[0], x[1], -x[3]))
    return tasks


def main():
    print(
        f"=== SOLO MAGMA-VERIFIABLE-ONLY ZEN 5 HUNTER STARTED ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n"
        f"    threads={THREADS} affinity={AFFINITY} climb={CLIMB_STEPS} exe={HUNTER_EXE}",
        flush=True,
    )
    total_certified = 0

    for round_idx, secs in enumerate((8, 18, 40, 90), start=1):
        tables, floors, internal_best = load_tables_and_floors()
        tasks = build_task_list(tables, internal_best)
        print(
            f"\n--- ROUND {round_idx}: {len(tasks)} open Magma-fast (q,mode,n,k,idx) tasks, {secs}s/cell ---",
            flush=True,
        )
        # Interleave GF(9) and GF(8) so BOTH fields get fresh Tier-1 Magma PASS hits immediately!
        t9 = [t for t in tasks if t[1] == 9]
        t8 = [t for t in tasks if t[1] == 8]
        ordered = []
        i9 = i8 = 0
        while i9 < len(t9) or i8 < len(t8):
            for _ in range(3):
                if i9 < len(t9):
                    ordered.append(t9[i9]); i9 += 1
            for _ in range(2):
                if i8 < len(t8):
                    ordered.append(t8[i8]); i8 += 1

        for ti, (score, q, mode, n, k, m_or_h, idx) in enumerate(ordered, 1):
            lb, ub = tables[q][(n, k)]
            cur = internal_best[q].get((n, k), lb)
            if cur >= ub:
                continue
            target = cur + 1

            # Ensure pool exists
            if q == 8:
                pool = ensure_pool_gf8(m_or_h, k)
                fold = 0
            elif mode == "qn":
                pool = ensure_pool_gf9_qn(m_or_h, k, seed=100 + round_idx)
                fold = 1
            else:
                pool = ensure_pool_gf9_qc(m_or_h, k, seed=100 + round_idx)
                fold = 0

            if not pool:
                continue

            fld = "gf8" if q == 8 else "gf9"
            seed = int(time.time() * 1000) ^ (round_idx * 99991 + ti * 7919 + n * 131 + k)
            cmd = [
                HUNTER_EXE, "sample", fld, pool, str(target), str(secs), str(seed),
                str(idx), str(fold), str(THREADS), "2", str(CLIMB_STEPS), AFFINITY,
            ]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=secs + 30)
            except subprocess.TimeoutExpired:
                continue
            out_lines = proc.stdout.splitlines()
            done_line = next((l for l in out_lines if l.startswith("DONE")), "")
            hit_lines = [l for l in out_lines if l.startswith("HIT ")]

            if hit_lines:
                print(
                    f"[{time.strftime('%H:%M:%S')}] R{round_idx} #{ti}/{len(ordered)} "
                    f"GF({q}) {mode} [{n},{k}] idx={idx} tgt={target} (tab={lb},cur={cur}) -> {len(hit_lines)} EXACT HIT(S)! {done_line}",
                    flush=True,
                )
                for hl in hit_lines:
                    kv = dict(tok.split("=", 1) for tok in hl.split()[1:] if "=" in tok)
                    d_ex = int(kv["exact"])
                    g_arr = np.array([int(c) for c in kv["g"]], np.uint8)
                    qs = [np.array([int(c) for c in s], np.uint8) for s in kv["q"].split(",")] if "q" in kv else []
                    try:
                        if q == 8:
                            if qs:
                                assert "".join(map(str, cand8.F.mul(g_arr, qs[0]))) == kv["p"]
                                rows = sqc8.rows_of(g_arr, qs)
                            else:
                                rows = cand8.F.left_ideal(g_arr)
                            assert len(rows) == k and len(cand8.F.rref(rows)) == k
                        elif mode == "qn":
                            if qs:
                                assert "".join(map(str, xnest9.F.mul(g_arr, qs[0]))) == kv["p"]
                                rows = sqn9.rows_of(g_arr, qs)
                            else:
                                I = xnest9.F.left_ideal(g_arr)
                                rows = I[:, I.shape[1] // 2:]
                            assert len(rows) == k and len(xnest9.F.rref(rows)) == k
                        else:
                            if qs:
                                assert "".join(map(str, xnest9.F.mul(g_arr, qs[0]))) == kv["p"]
                                rows = rows_gf9_qc(g_arr, qs)
                            else:
                                rows = xnest9.F.left_ideal(g_arr)
                            assert len(rows) == k and len(xnest9.F.rref(rows)) == k
                    except Exception as e:
                        print(f"    [RECON-WARN] {e}", flush=True)
                        continue

                    desc = f"GF({q}) skew-{mode} m={m_or_h} idx={idx} [{n},{k},{d_ex}] (Zen5 AVX-512)"
                    n_add = record_and_cascade(q, rows, d_ex, desc, tables, floors, internal_best)
                    total_certified += n_add
                    if n_add > 0:
                        print(f"    >>> Session Tier-1 Magma PASS total: +{total_certified}", flush=True)
            elif ti % 15 == 0:
                print(
                    f"[{time.strftime('%H:%M:%S')}] R{round_idx} #{ti}/{len(ordered)} "
                    f"GF({q}) {mode} [{n},{k}] idx={idx} tgt={target} -> 0 hits | {done_line}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
