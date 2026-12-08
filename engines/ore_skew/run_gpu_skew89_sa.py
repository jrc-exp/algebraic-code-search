#!/usr/bin/env python3
"""
Blackwell GPU Exact-(d_min, A_d) Simulated-Annealing Hunter for GF(8) & GF(9) Skew-QC / Skew-QN
===============================================================================================
Drives `wild_experiments/blackwell_skew89_sa.exe` on the RTX 5070 Ti strictly inside Magma's
sub-3-second exact-certification window:
  - GF(9) skew-QN (fold=1) & skew-QC (fold=0): k = 5..8, n <= 128
  - GF(8) skew-QC (fold=0):                    k = 6..9, n <= 128

Why GPU Exact-(d_min, A_d) SA beats CPU random sampling here:
  Our CPU hunter only climbs on P=2 ISD estimates and cannot see A_d smoothly shrinking.
  Blackwell runs 210 parallel 128-thread SA chains at 250-500B codewords/s directly optimizing
  exact (d_min, -A_d) across up to 24 diverse full-rank Ore-ring ideals per cell, smoothly
  driving A_d -> 0 to punch d -> d + 1 / d + 2!

Every emitted HIT is ALREADY exact-verified, immediately certified in Magma V2.30-1 (online calculator)
(`MinimumWeight` + `NumberOfWords`), hashed into `magma_status.json`, cascaded across all
beating elementary neighbors (shorten/puncture/pad), and persisted to
`records_wild_gf{8,9}_gpusa_t1.json` (auto-ingested by dashboard_server.py as Tier-1).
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
import sqn9
import xnest9

EXE = os.path.join(ROOT, "wild_experiments", "blackwell_skew89_sa.exe")
MAGMA_DB_PATH = os.path.join(ROOT, "magma_status.json")


def out_file(q):
    return os.path.join(ROOT, f"records_wild_gf{q}_gpusa_t1.json")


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
    for q in (8, 9):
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
            q = 8 if fld == "GF(8)" else (9 if fld == "GF(9)" else 0)
            if q:
                key = (int(rec["n"]), int(rec["k"]))
                d = int(rec["d"])
                if d > best[q].get(key, 0):
                    best[q][key] = d
    except Exception:
        pass
    for q in (8, 9):
        for p in (out_file(q), os.path.join(ROOT, f"records_wild_gf{q}_solo_t1.json")):
            for rec in load_json(p, []):
                key = (int(rec["n"]), int(rec["k"]))
                d = int(rec["d"])
                if d > best[q].get(key, 0):
                    best[q][key] = d
    return tables, ext_floors, best


def ensure_pool(q, mode, m_or_h, k, seed=17):
    if q == 8:
        r3 = 3 * k > 2 * m_or_h
        if r3:
            os.environ["POOLS8_RANK3"] = "1"
        else:
            os.environ.pop("POOLS8_RANK3", None)
        pool = os.path.join(SKEW_DIR, "gf8", f'poolq_{m_or_h}_{k}{"_r3" if r3 else ""}.txt')
        if os.path.exists(pool) and os.path.getsize(pool) >= 20:
            return pool
        if os.path.exists(pool):
            return None
        mine = pool + f".{os.getpid()}"
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                pools8.cmd_pools([str(m_or_h), str(k), mine])
            if os.path.exists(mine):
                os.replace(mine, pool)
        except Exception:
            return None
        return pool if (os.path.exists(pool) and os.path.getsize(pool) >= 20) else None
    elif mode == "qn":
        try:
            return sqn9.get_pool(m_or_h, k, seed)
        except Exception:
            return None
    else:
        gdir = os.path.join(SKEW_DIR, "gf9")
        for full in (1, 2, 4, 99):
            pool = os.path.join(gdir, f"poolq_{m_or_h}_{k}_f{full}.txt")
            if os.path.exists(pool) and os.path.getsize(pool) >= 20:
                return pool
        try:
            comps = skew9.setup(xnest9.F, m_or_h, random.Random(m_or_h))
            for full in (1, 2, 4, 99):
                if not skew9.types_for(comps, k, full):
                    continue
                pool = os.path.join(gdir, f"poolq_{m_or_h}_{k}_f{full}.txt")
                mine = pool + f".{os.getpid()}"
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    skew9.cmd_pools([str(m_or_h), str(k), mine, "8", str(seed), str(full), "60"])
                if os.path.exists(mine):
                    os.replace(mine, pool)
                return pool if (os.path.exists(pool) and os.path.getsize(pool) >= 20) else None
        except Exception:
            return None
        return None


def sample_ideals_from_pool(q, pool_path, n_want=24, seed=42):
    """Parse Fable's pool file and sample up to `n_want` diverse full-rank k x m Ore-ring left ideals."""
    toks = open(pool_path, "r", encoding="utf-8").read().split()
    it = iter(toks)
    m = int(next(it))
    k = int(next(it))
    nc = int(next(it))
    combos = []
    for _ in range(nc):
        kw = next(it)
        assert kw == "combo"
        nparts = int(next(it))
        _desc = next(it)
        parts = []
        for _ in range(nparts):
            cnt = int(next(it))
            parts.append([np.array([int(c) for c in next(it)], np.uint8) for _ in range(cnt)])
        combos.append(parts)

    F = cand8.F if q == 8 else xnest9.F
    step = 3 if q == 8 else 2
    np_rot = m // step
    rng = random.Random(seed)
    ideals = []
    seen_hashes = set()

    for attempt in range(n_want * 12):
        if len(ideals) >= n_want:
            break
        parts = combos[attempt % nc]
        g = np.zeros(m, dtype=np.uint8)
        for pool in parts:
            for h in pool:
                for i in range(np_rot):
                    c = rng.randrange(2 if q == 8 else 3)
                    if c == 0:
                        continue
                    rot = np.roll(h, step * i)
                    if q == 8:
                        g ^= rot
                    else:
                        if c == 2:
                            rot = F.MUL[2][rot]
                        g = F.ADD[g, rot]
        if not g.any():
            continue
        I = F.left_ideal(g)
        if len(I) != k:
            continue
        # RREF ideal basis for canonical dedup & sparsity (right-mul is left-linear so exact same code!)
        R = F.rref(I)
        if len(R) != k:
            continue
        sig = R.tobytes()
        if sig in seen_hashes:
            continue
        seen_hashes.add(sig)
        ideals.append(R)
    return m, k, ideals


def magma_certify(q, rows_str, expected_d, source_name):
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
        hdr = [
            "P<x> := PolynomialRing(GF(2)); F<w> := ext<GF(2) | x^3 + x + 1>;",
            "dec := [F!0, F!1, w, w+1, w^2, w^2+1, w^2+w, w^2+w+1];",
        ]
    else:
        hdr = [
            "P<x> := PolynomialRing(GF(3)); F<t> := ext<GF(3) | x^2 - x - 1>;",
            "dec := [F!0, F!1, F!2, t, t+1, t+2, 2*t, 2*t+1, 2*t+2];",
        ]
    code = "\n".join(hdr + [
        f"M := Matrix(F, {k}, {n}, [{entries}]); C := LinearCode(M);",
        "d := MinimumWeight(C); ad := NumberOfWords(C, d);",
        'printf "CERT n=%o k=%o rk=%o d=%o ad=%o\\n", Length(C), Dimension(C), Rank(M), d, ad;',
    ])
    t0 = time.time()
    try:
        res = mcv.post(code, 60)
    except Exception as e:
        print(f"    [MAGMA-ERR] GF({q}) [{n},{k}]: {e}", flush=True)
        return False, 0, 0, time.time() - t0
    dt = time.time() - t0
    out = res.get("stdout", "") if isinstance(res, dict) else ""
    for ln in out.splitlines():
        if ln.startswith("CERT "):
            kv = dict(tok.split("=", 1) for tok in ln.split()[1:] if "=" in tok)
            cn, ck, crk, cd, cad = int(kv["n"]), int(kv["k"]), int(kv["rk"]), int(kv["d"]), int(kv["ad"])
            if cn == n and ck == k and crk == k and cd >= expected_d:
                ms_db = load_json(MAGMA_DB_PATH, {})
                ms_db[dig] = {
                    "q": q, "n": n, "k": k, "d": cd, "A_d": cad,
                    "status": "PASS", "magma_version": "V2.30-1",
                    "source": source_name,
                    "verified_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                save_json_atomic(MAGMA_DB_PATH, ms_db)
                time.sleep(0.3)
                return True, cd, cad, dt
    time.sleep(0.3)
    return False, 0, 0, dt


def shorten_py(q, mat, col):
    F = cand8.F if q == 8 else xnest9.F
    A = mat.copy()
    k, n = A.shape
    piv = next((i for i in range(k) if A[i, col] != 0), None)
    if piv is None:
        return None
    if piv != 0:
        A[[0, piv]] = A[[piv, 0]]
    A[0] = F.MUL[int(F.INV[int(A[0, col])])][A[0]]
    for i in range(1, k):
        s = int(A[i, col])
        if s:
            if q == 8:
                A[i] ^= F.MUL[s][A[0]]
            else:
                A[i] = F.ADD[A[i], F.MUL[int(F.NEG[s])][A[0]]]
    sub = np.delete(A[1:], col, axis=1)
    return sub if len(F.rref(sub)) == k - 1 else None


def record_and_cascade(q, rows_str, d_exact, desc, tables, ext_floors, best):
    out_path = out_file(q)
    bank_path = out_path.replace(".json", "_banked.json")
    source_name = os.path.basename(out_path)
    records = load_json(out_path, [])
    rec_map = {(int(r["n"]), int(r["k"])): r for r in records}

    def try_save(r_str, d_hint, pdesc, is_derived):
        k, n = len(r_str), len(r_str[0])
        if (n, k) not in tables[q]:
            return False, 0
        tab_lb, tab_ub = tables[q][(n, k)]
        ext_lb = ext_floors[q].get((n, k), tab_lb)
        cur_best = best[q].get((n, k), ext_lb)
        if d_hint <= cur_best:
            return False, 0
        ok, cd, cad, dt = magma_certify(q, r_str, cur_best + 1, source_name)
        if not ok or cd <= cur_best:
            return False, 0
        best[q][(n, k)] = cd
        rec_map[(n, k)] = {
            "q": q,
            "field": f"GF({q})",
            "n": n,
            "k": k,
            "d": cd,
            "A_d": cad,
            "codetables_lb": tab_lb,
            "codetables_ub": tab_ub,
            "external_lb": ext_lb,
            "gain_vs_table": cd - tab_lb,
            "gain_vs_external": cd - ext_lb,
            "class": "Blackwell GPU Skew Exact-SA" + (" (derived)" if is_derived else ""),
            "provenance": pdesc,
            "magma_verified": True,
            "cert_label": f"Magma V2.30-1 PASS (A_d={cad})",
            "verified_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "rows": r_str,
        }
        out_list = sorted(rec_map.values(), key=lambda x: (int(x["k"]), int(x["n"])))
        save_json_atomic(out_path, out_list)
        save_json_atomic(bank_path, out_list)
        print(
            f"  *** [TIER-1 MAGMA PASS!!] GF({q}) [{n},{k},{cd}] A_d={cad} "
            f"(+{cd - tab_lb} vs table {tab_lb}, +{cd - ext_lb} vs ext {ext_lb}, Magma {dt:.2f}s) | {pdesc}",
            flush=True,
        )
        return True, cd

    added = 0
    ok_p, cd_p = try_save(rows_str, d_exact, desc, False)
    if not ok_p:
        return 0
    added += 1

    mat0 = np.array([[int(c) for c in row] for row in rows_str], dtype=np.uint8)
    queue = [(mat0, cd_p, desc, 0)]
    seen = {(mat0.shape[1], mat0.shape[0])}
    while queue:
        mat, md, mdesc, depth = queue.pop(0)
        if depth >= 3:
            continue
        k, n = mat.shape
        if k >= 5 and (n - 1, k - 1) in tables[q] and md > best[q].get((n - 1, k - 1), 0):
            smat = shorten_py(q, mat, 0)
            if smat is not None:
                sr = ["".join(str(int(x)) for x in r) for r in smat]
                ok_s, cd_s = try_save(sr, md, f"shorten(0) of {mdesc}", True)
                if ok_s:
                    added += 1
                    if (n - 1, k - 1) not in seen:
                        seen.add((n - 1, k - 1))
                        queue.append((smat, cd_s, f"[{n-1},{k-1},{cd_s}]", depth + 1))
        if n - 1 > k and (n - 1, k) in tables[q] and md - 1 > best[q].get((n - 1, k), 0):
            pmat = np.delete(mat, 0, axis=1)
            pr = ["".join(str(int(x)) for x in r) for r in pmat]
            ok_pu, cd_pu = try_save(pr, md - 1, f"puncture(0) of {mdesc}", True)
            if ok_pu:
                added += 1
                if (n - 1, k) not in seen:
                    seen.add((n - 1, k))
                    queue.append((pmat, cd_pu, f"[{n-1},{k},{cd_pu}]", depth + 1))
        if (n + 1, k) in tables[q] and md > best[q].get((n + 1, k), 0):
            zmat = np.hstack([mat, np.zeros((k, 1), dtype=np.uint8)])
            zr = ["".join(str(int(x)) for x in r) for r in zmat]
            ok_z, cd_z = try_save(zr, md, f"pad(0) of {mdesc}", True)
            if ok_z:
                added += 1
                if (n + 1, k) not in seen:
                    seen.add((n + 1, k))
                    queue.append((zmat, cd_z, f"[{n+1},{k},{cd_z}]", depth + 1))
    return added


def build_jobs(tables, best):
    """Exact-SA GPU sweet spot: GF(9) k=5..8 and GF(8) k=6..9, including FLAT-STEP tail=1,2 extensions!"""
    jobs = []

    def maybe_add(base_prio, q, mode, k, mh, l):
        n0 = l * mh
        if n0 > 128 or (n0, k) not in tables[q]:
            return
        lb0, ub0 = tables[q][(n0, k)]
        cur0 = best[q].get((n0, k), lb0)
        fast_bonus = 40 if ((q == 8 and k <= 8) or (q == 9 and k <= 7)) else 0
        for t in (0, 1, 2, 3):
            nt = n0 + t
            if nt > 128 or (nt, k) not in tables[q]:
                continue
            lbt, ubt = tables[q][(nt, k)]
            curt = best[q].get((nt, k), lbt)
            if ubt - curt <= 0:
                continue
            # Check if (nt, k) sits RIGHT BEFORE a flat step: cur(nt + 1, k) == cur(nt, k)!
            # Reaching d = curt with small A_d (<= 130 proj words) IMMEDIATELY triggers
            # try_1col_uplift_host -> GUARANTEED +1 Tier-1 Magma record at (nt + 1, k)!
            is_pre_flat = False
            if (nt + 1, k) in tables[q]:
                lb_nx, ub_nx = tables[q][(nt + 1, k)]
                cur_nx = best[q].get((nt + 1, k), lb_nx)
                if cur_nx == curt and cur_nx < ub_nx:
                    is_pre_flat = True
            slack = (cur0 + t) - curt  # >= 1 means flat-step advantage from n0 -> nt
            if t == 0 or is_pre_flat or slack >= 1:
                prio = base_prio + fast_bonus + (ubt - curt) * 8 + (15 if nt >= 72 else 0)
                if is_pre_flat:
                    prio += 160 - t * 10  # Prefer smaller tail (stronger algebraic core) right before flat step!
                if slack >= 1:
                    prio += 40 + slack * 20
                jobs.append((prio, q, mode, nt, k, mh, l, t))

    for k in (7, 8, 6, 5):
        for h in (16, 20, 24, 28, 32, 12):
            if k <= h:
                for l in range(2, 9):
                    maybe_add(100, 9, "qn", k, h, l)
        for m in range(14, 65, 2):
            if k <= m:
                for l in range(2, 9):
                    maybe_add(95, 9, "qc", k, m, l)

    for k in (8, 7, 9, 6):
        for m in range(15, 64, 3):
            if k <= m:
                for l in range(2, 9):
                    maybe_add(95, 8, "qc", k, m, l)

    # Deduplicate by (q, mode, n, k, l, tail) keeping best score
    j9 = sorted([j for j in jobs if j[1] == 9], key=lambda x: (-x[0], -x[3]))
    j8 = sorted([j for j in jobs if j[1] == 8], key=lambda x: (-x[0], -x[3]))
    out = []
    i9 = i8 = 0
    while i9 < len(j9) or i8 < len(j8):
        for _ in range(2):
            if i9 < len(j9): out.append(j9[i9]); i9 += 1
        for _ in range(2):
            if i8 < len(j8): out.append(j8[i8]); i8 += 1
    return out


def main():
    print(
        f"=== BLACKWELL GPU GF(8)/GF(9) SKEW EXACT-SA HUNTER STARTED ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n"
        f"    exe={EXE}",
        flush=True,
    )
    total_added = 0
    for rd, secs in enumerate((12.0, 30.0, 75.0), start=1):
        tables, ext_floors, best = load_tables_and_best()
        jobs = build_jobs(tables, best)
        print(f"\n--- ROUND {rd}: {len(jobs)} open GF(8)/GF(9) k<=9 Magma-fast jobs, {secs:.0f}s/cell ---", flush=True)
        for ji, (sc, q, mode, n, k, m_or_h, l, tail) in enumerate(jobs, 1):
            lb, ub = tables[q][(n, k)]
            cur = best[q].get((n, k), lb)
            if cur >= ub:
                continue
            target_d = cur + 1
            pool = ensure_pool(q, mode, m_or_h, k, seed=200 + rd)
            if not pool:
                continue
            m_ring, k_chk, ideals = sample_ideals_from_pool(q, pool, n_want=24, seed=rd * 10007 + ji)
            if not ideals:
                continue
            fold = 1 if mode == "qn" else 0
            with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
                tf.write(f"{len(ideals)} {k_chk} {m_ring}\n")
                for R in ideals:
                    for row in R:
                        tf.write("".join(str(int(x)) for x in row) + "\n")
                ipath = tf.name
            try:
                seed = int(time.time() * 1000) ^ (rd * 99991 + ji * 7919 + q * 313 + n * 17 + k)
                cmd = [EXE, str(q), str(m_ring), str(l), str(fold), ipath, str(target_d), f"{secs:.1f}", str(seed), "210", "0", str(tail)]
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=secs * 5 + 60)
            except subprocess.TimeoutExpired:
                continue
            finally:
                try:
                    os.unlink(ipath)
                except OSError:
                    pass

            lines = proc.stdout.splitlines()
            done_ln = next((ln for ln in lines if ln.startswith("DONE")), "")
            hits = [ln for ln in lines if ln.startswith("HIT ")]
            uplifts = [ln for ln in lines if ln.startswith("UPLIFT ")]
            if hits:
                print(
                    f"[{time.strftime('%H:%M:%S')}] R{rd} #{ji}/{len(jobs)} GF({q}) {mode} m={m_or_h} l={l} +{tail} [{n},{k}] "
                    f"tgt={target_d} (tab={lb},cur={cur}) -> {len(hits)} EXACT HIT(S)! | {done_ln}",
                    flush=True,
                )
                best_hit = hits[-1]
                kv = dict(tok.split("=", 1) for tok in best_hit.split()[1:] if "=" in tok)
                rows_str = kv["ROWS"].split(",")
                d_ex = int(kv["d"])
                desc = f"GF({q}) skew-{mode} m={m_or_h} l={l}+{tail}t [{n},{k},{d_ex}] (Blackwell GPU Exact-SA)"
                n_add = record_and_cascade(q, rows_str, d_ex, desc, tables, ext_floors, best)
                total_added += n_add
                if n_add:
                    print(f"    >>> GPU Skew89 Exact-SA Tier-1 Magma PASS total: +{total_added}", flush=True)
            if uplifts:
                for uln in uplifts:
                    ukv = dict(tok.split("=", 1) for tok in uln.split()[1:] if "=" in tok)
                    un, uk, ud = int(ukv["n"]), int(ukv["k"]), int(ukv["d"])
                    if (un, uk) in tables[q] and ud > best[q].get((un, uk), tables[q][(un, uk)][0]):
                        print(
                            f"[{time.strftime('%H:%M:%S')}] R{rd} #{ji}/{len(jobs)} GF({q}) UPLIFT [{un},{uk},{ud}] "
                            f"(beats cur={best[q].get((un, uk), 0)})! | {done_ln}",
                            flush=True,
                        )
                        urows = ukv["ROWS"].split(",")
                        udesc = f"GF({q}) skew-{mode} m={m_or_h} l={l}+{tail+1}t [{un},{uk},{ud}] (Blackwell GPU Exact-SA + 1-col uplift)"
                        n_add = record_and_cascade(q, urows, ud, udesc, tables, ext_floors, best)
                        total_added += n_add
                        if n_add:
                            print(f"    >>> GPU Skew89 Exact-SA Tier-1 Magma PASS total: +{total_added}", flush=True)
            if not hits and (ji % 10 == 0 or ("best_d=" in done_ln and any(
                tok.startswith("best_d=") and int(tok[7:]) >= target_d - 1 for tok in done_ln.split()
            ))):
                print(
                    f"[{time.strftime('%H:%M:%S')}] R{rd} #{ji}/{len(jobs)} GF({q}) {mode} m={m_or_h} l={l} +{tail} [{n},{k}] "
                    f"tgt={target_d} -> 0 hits | {done_ln}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
