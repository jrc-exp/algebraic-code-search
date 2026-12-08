#!/usr/bin/env python3
"""
Phase 3 — Stage A: Construction XX Combiner over Banked Ties & Records.
Zero external dependencies (Python stdlib only).

Combines pairs of same-length codes (C2, C3) from ties_gf{q}.jsonl and verified
record files into parent C1 = C2 + C3 with intersection C0 = C2 ∩ C3, builds
explicit Construction XX generator matrices [n + t2 + t3, k1] using optimal
short auxiliary tails, screens strictly above codetables.de AND the expanded
current public floor (external_floors_2026.txt), and optionally
certifies strict winners via magma_calc_verify.py.

Usage:
    python phase3_xx_combiner.py --dry-run
    python phase3_xx_combiner.py --run --fields 2,3,4
    python phase3_xx_combiner.py --run --fields 3,4 --verify-magma
"""

import argparse
import glob
import json
import os
import random
import subprocess
import sys
import time
from collections import defaultdict

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class FiniteField:
    """Exact arithmetic for GF(2), GF(3), GF(4), GF(5), GF(7) matching magma_calc_verify.py."""

    def __init__(self, q: int):
        self.q = q
        if q == 4:
            # 0=0, 1=1, 2=w, 3=w^2 with w^2 + w + 1 = 0
            self.add = [
                [0, 1, 2, 3],
                [1, 0, 3, 2],
                [2, 3, 0, 1],
                [3, 2, 1, 0],
            ]
            self.sub = self.add
            self.mul = [
                [0, 0, 0, 0],
                [0, 1, 2, 3],
                [0, 2, 3, 1],
                [0, 3, 1, 2],
            ]
            self.inv = [0, 1, 3, 2]
            self.neg = [0, 1, 2, 3]
        elif q in (2, 3, 5, 7):
            self.add = [[(a + b) % q for b in range(q)] for a in range(q)]
            self.sub = [[(a - b) % q for b in range(q)] for a in range(q)]
            self.mul = [[(a * b) % q for b in range(q)] for a in range(q)]
            self.inv = [0] + [pow(a, q - 2, q) for a in range(1, q)]
            self.neg = [(-a) % q for a in range(q)]
        else:
            raise ValueError(f"Unsupported field GF({q})")


def rref(rows, F: FiniteField):
    """Return (rref_rows, pivot_cols) over GF(q)."""
    if not rows:
        return [], []
    m = [list(r) for r in rows]
    nrows, ncols = len(m), len(m[0])
    pivots = []
    r = 0
    add, sub, mul, inv = F.add, F.sub, F.mul, F.inv
    for c in range(ncols):
        piv = -1
        for i in range(r, nrows):
            if m[i][c] != 0:
                piv = i
                break
        if piv == -1:
            continue
        if piv != r:
            m[r], m[piv] = m[piv], m[r]
        iv = inv[m[r][c]]
        if iv != 1:
            row_r = m[r]
            for j in range(c, ncols):
                row_r[j] = mul[row_r[j]][iv]
        row_r = m[r]
        for i in range(nrows):
            if i != r and m[i][c] != 0:
                f = m[i][c]
                row_i = m[i]
                for j in range(c, ncols):
                    if row_r[j]:
                        row_i[j] = sub[row_i[j]][mul[f][row_r[j]]]
        pivots.append(c)
        r += 1
        if r == nrows:
            break
    return m[:r], pivots


def rank_of(rows, F: FiniteField) -> int:
    return len(rref(rows, F)[0])


def in_span(vec, basis_rref, pivots, F: FiniteField) -> bool:
    v = list(vec)
    sub, mul = F.sub, F.mul
    for row, p in zip(basis_rref, pivots):
        f = v[p]
        if f != 0:
            for j in range(p, len(v)):
                if row[j]:
                    v[j] = sub[v[j]][mul[f][row[j]]]
    return all(x == 0 for x in v)


def intersection_basis(rows_a, rows_b, F: FiniteField):
    """Compute a basis for span(rows_a) ∩ span(rows_b) via Zassenhaus algorithm."""
    if not rows_a or not rows_b:
        return []
    n = len(rows_a[0])
    z = [0] * n
    mat = [list(r) + list(r) for r in rows_a] + [list(r) + z for r in rows_b]
    rr, _ = rref(mat, F)
    inter = []
    for row in rr:
        if all(x == 0 for x in row[:n]) and any(x != 0 for x in row[n:]):
            inter.append(row[n:])
    return inter


def coset_reps(parent_rows, sub_rows, F: FiniteField):
    """Return a list of vectors in parent_rows completing sub_rows to span(parent_rows)."""
    cur, pivs = rref(sub_rows, F)
    reps = []
    for r in parent_rows:
        if not in_span(r, cur, pivs, F):
            reps.append(list(r))
            cur, pivs = rref(cur + [r], F)
    return reps


def best_small_aux(q: int, k_aux: int, max_len: int = 8):
    """Return small optimal auxiliary generator matrices [n_aux, k_aux, d_aux]_q."""
    F = FiniteField(q)
    out = []
    if k_aux == 1:
        # Repetition codes [t, 1, t]_q
        for t in range(1, min(max_len, 6) + 1):
            out.append((t, t, [[1] * t]))
    elif k_aux == 2:
        # [2,2,1], [3,2,2], [4,2,3] (q>=3), [5,2,4] (q>=4), simplex/MDS columns
        cols = [[1, 0], [0, 1]] + [[1, a] for a in range(1, q)]
        for t in range(2, min(len(cols), max_len) + 1):
            use = cols[:t]
            G = [[use[j][i] for j in range(t)] for i in range(2)]
            d = t - 1 if t <= q + 1 else max(1, t - 2)
            out.append((t, d, G))
    elif k_aux == 3:
        # [3,3,1], [4,3,2] parity, plus simplex columns
        cols = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]]
        if q >= 3:
            cols += [[1, 1, 2], [1, 2, 1]]
        for t in range(3, min(len(cols), max_len) + 1):
            use = cols[:t]
            G = [[use[j][i] for j in range(t)] for i in range(3)]
            d = 1 if t == 3 else (2 if t == 4 else 3)
            out.append((t, d, G))
    return out


def isd_upper_bound(rows, F: FiniteField, target_d: int, trials: int = 80, rng=None) -> int:
    """
    Fast randomized Information-Set Decoding (weight 1..3 combinations across random
    systematic bases). Returns lowest weight found (an upper bound on d).
    Stops early as soon as a witness with weight < target_d is found!
    """
    if rng is None:
        rng = random.Random(42)
    k = len(rows)
    n = len(rows[0])
    q = F.q
    add, sub, mul, inv = F.add, F.sub, F.mul, F.inv
    best = n
    # Quick weight-1 check on raw rows
    for r in rows:
        w = sum(1 for x in r if x)
        if 0 < w < best:
            best = w
            if best < target_d:
                return best

    cols = list(range(n))
    for _ in range(trials):
        rng.shuffle(cols)
        # Put matrix into systematic form along shuffled column order
        M = [[row[c] for c in cols] for row in rows]
        r = 0
        for c in range(n):
            piv = -1
            for i in range(r, k):
                if M[i][c] != 0:
                    piv = i
                    break
            if piv == -1:
                continue
            if piv != r:
                M[r], M[piv] = M[piv], M[r]
            iv = inv[M[r][c]]
            if iv != 1:
                rr = M[r]
                for j in range(c, n):
                    rr[j] = mul[rr[j]][iv]
            rr = M[r]
            for i in range(k):
                if i != r and M[i][c] != 0:
                    f = M[i][c]
                    ri = M[i]
                    for j in range(c, n):
                        if rr[j]:
                            ri[j] = sub[ri[j]][mul[f][rr[j]]]
            r += 1
            if r == k:
                break
        if r < k:
            return 0  # rank deficient

        # Weight-1 rows
        for i in range(k):
            w = sum(1 for x in M[i] if x)
            if 0 < w < best:
                best = w
                if best < target_d:
                    return best
        # Weight-2 combinations: M[i] + a * M[j]
        for i in range(k):
            ri = M[i]
            for j in range(i + 1, k):
                rj = M[j]
                for a in range(1, q):
                    w = 0
                    for c in range(n):
                        if add[ri[c]][mul[a][rj[c]]]:
                            w += 1
                            if w >= best:
                                break
                    if 0 < w < best:
                        best = w
                        if best < target_d:
                            return best
    return best


def load_floors(q: int):
    """Load codetables.de LB/UB and expanded 2026 floor."""
    ct_path = os.path.join(BASE_DIR, f"codetables_gf{q}.json")
    ct = json.load(open(ct_path, encoding="utf-8")) if os.path.exists(ct_path) else {}
    floors = {}
    for key, v in ct.items():
        n, k = map(int, key.split(","))
        floors[(n, k)] = [v[0], v[1], v[0]]  # [ct_lb, ct_ub, expanded_floor]
    exp_path = os.path.join(BASE_DIR, "external_floors_2026.txt")
    if not os.path.exists(exp_path):
        exp_path = os.path.join(BASE_DIR, "external_floors_expanded_2026-12-06.txt")
    if os.path.exists(exp_path):
        tag = f"GF{q}"
        for line in open(exp_path, encoding="utf-8"):
            p = line.split()
            if len(p) == 4 and p[0] == tag:
                n, k, d = int(p[1]), int(p[2]), int(p[3])
                if (n, k) in floors and d > floors[(n, k)][2]:
                    floors[(n, k)][2] = d
    return floors


def load_bank(q: int):
    """Load all banked tie & record matrices for GF(q), deduplicated by RREF."""
    F = FiniteField(q)
    sym_to_int = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6}
    files = []
    tpath = os.path.join(BASE_DIR, f"ties_gf{q}.jsonl")
    if os.path.exists(tpath):
        files.append(("jsonl", tpath))
    for pat in (f"records_*gf{q}*.json",):
        for p in sorted(glob.glob(os.path.join(BASE_DIR, pat))):
            if "phase3" in os.path.basename(p):
                continue
            files.append(("json", p))
    if q == 2:
        for fn in ("records_verified.json", "records_baseline_18.json", "records_track1.json", "records_track2.json"):
            p = os.path.join(BASE_DIR, fn)
            if os.path.exists(p):
                files.append(("json", p))

    seen = set()
    by_n = defaultdict(list)
    for kind, path in files:
        try:
            items = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()] if kind == "jsonl" else json.load(open(path, encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(items, list):
            continue
        for item in items:
            raw_rows = item.get("rows")
            if not raw_rows or not isinstance(raw_rows[0], str):
                continue
            try:
                mat = [[sym_to_int[ch] for ch in r.strip()] for r in raw_rows]
            except KeyError:
                continue
            n = len(mat[0])
            if any(len(r) != n for r in mat):
                continue
            rr, pivs = rref(mat, F)
            k = len(rr)
            if k == 0:
                continue
            sig = (n, k, tuple(tuple(r) for r in rr))
            if sig in seen:
                continue
            seen.add(sig)
            by_n[n].append({
                "q": q, "n": n, "k": k, "d": item.get("d", 0),
                "rows": rr, "pivs": pivs,
                "src": os.path.basename(path),
                "prov": item.get("provenance", ""),
            })
    return by_n


def build_xx_matrix(C0, R2, R3, aux2_G, aux3_G, n):
    """
    Build explicit Construction XX generator matrix for:
      - C0: basis of C2 ∩ C3 (appends 0, 0)
      - R2: coset reps of C2 / C0 (appends 0, aux3_G rows — nonzero on tail 3)
      - R3: coset reps of C3 / C0 (appends aux2_G rows, 0 — nonzero on tail 2)
    Wait: standard Construction XX attaches tail A2 (dim = dim(C1/C2) = len(R3)) to R3
    and tail A3 (dim = dim(C1/C3) = len(R2)) to R2!
    """
    t2 = len(aux2_G[0])
    t3 = len(aux3_G[0])
    out = []
    for r in C0:
        out.append(list(r) + [0] * t2 + [0] * t3)
    for i, r in enumerate(R3):
        out.append(list(r) + list(aux2_G[i]) + [0] * t3)
    for i, r in enumerate(R2):
        out.append(list(r) + [0] * t2 + list(aux3_G[i]))
    return out


def analyze_field(q: int, run_mode: bool, max_codim: int, trials: int, verify_magma: bool):
    F = FiniteField(q)
    floors = load_floors(q)
    by_n = load_bank(q)
    total_codes = sum(len(v) for v in by_n.values())
    print(f"\n=== GF({q}) Stage A: Construction XX Bank Audit ===")
    print(f"  Loaded {total_codes} unique banked matrices across {len(by_n)} blocklengths")

    candidate_pairs = 0
    promising_xx = 0
    winners = []
    rng = random.Random(20261206 + q)

    for n, codes in sorted(by_n.items()):
        if len(codes) < 2:
            continue
        # Only test pairs with close dimensions so codim <= max_codim is possible
        for i in range(len(codes)):
            c2 = codes[i]
            for j in range(i + 1, len(codes)):
                c3 = codes[j]
                if abs(c2["k"] - c3["k"]) > max_codim:
                    continue
                sum_rr, _ = rref(c2["rows"] + c3["rows"], F)
                k1 = len(sum_rr)
                codim2 = k1 - c2["k"]  # dim(C1 / C2) = dim(C3 / C0)
                codim3 = k1 - c3["k"]  # dim(C1 / C3) = dim(C2 / C0)
                if codim2 < 1 or codim3 < 1 or codim2 > max_codim or codim3 > max_codim:
                    continue
                k0 = c2["k"] + c3["k"] - k1
                if k0 < 1:
                    continue
                candidate_pairs += 1
                aux2_list = best_small_aux(q, codim2, max_len=6)
                aux3_list = best_small_aux(q, codim3, max_len=6)

                # Quick theoretical filter before building full matrix
                possible = []
                for t2, d_a2, G2 in aux2_list:
                    for t3, d_a3, G3 in aux3_list:
                        n_xx = n + t2 + t3
                        fl = floors.get((n_xx, k1))
                        if not fl:
                            continue
                        ct_lb, ct_ub, exp_floor = fl
                        if exp_floor >= ct_ub:
                            continue
                        # Upper optimism check: XX distance <= min(c2.d + d_a2?, actually <= min(d0, d2+d_a2, d3+d_a3) wait:
                        # elements of C2 have 0 on tail2 and aux3 on tail3, so wt <= d2 + t3!
                        # elements of C3 have aux2 on tail2 and 0 on tail3, so wt <= d3 + t2!
                        #Wait: actually C0 elements have 0 on BOTH tails, so d_XX <= d0 (often > d2, d3)!
                        # And minimum coset weight of C2\C0 is >= d2, adding aux3 gives >= d2 + d_a3.
                        if min(c2["d"] + t3, c3["d"] + t2) <= exp_floor:
                            continue
                        possible.append((n_xx, t2, d_a2, G2, t3, d_a3, G3, ct_lb, ct_ub, exp_floor))
                if not possible:
                    continue
                promising_xx += len(possible)

                if not run_mode:
                    continue

                C0 = intersection_basis(c2["rows"], c3["rows"], F)
                if len(C0) != k0:
                    continue
                R2 = coset_reps(c2["rows"], C0, F)
                R3 = coset_reps(c3["rows"], C0, F)
                if len(R2) != codim3 or len(R3) != codim2:
                    continue

                # First check if C0 itself has low weight <= exp_floor (instant witness kill!)
                max_needed = max(p[9] + 1 for p in possible)
                d0_ub = isd_upper_bound(C0, F, max_needed, trials=30, rng=rng)
                for n_xx, t2, d_a2, G2, t3, d_a3, G3, ct_lb, ct_ub, exp_floor in possible:
                    if d0_ub <= exp_floor:
                        continue
                    G_xx = build_xx_matrix(C0, R2, R3, G2, G3, n)
                    d_ub = isd_upper_bound(G_xx, F, exp_floor + 1, trials=trials, rng=rng)
                    if d_ub > exp_floor:
                        rec = {
                            "q": q, "n": n_xx, "k": k1, "d": d_ub, "d_is_isd_est": True,
                            "prev_live": ct_lb, "expanded_floor": exp_floor, "ct_ub": ct_ub,
                            "provenance": f"Phase3-XX({n},k2={c2['k']}/d={c2['d']},k3={c3['k']}/d={c3['d']},k0={k0},t2={t2},t3={t3})",
                            "rows": ["".join(str(x) for x in row) for row in G_xx],
                        }
                        winners.append(rec)
                        print(f"  *** XX CANDIDATE [{n_xx},{k1},~{d_ub}]_{q} > floor {exp_floor} (CT {ct_lb}..{ct_ub}) | {rec['provenance']}")

    print(f"  Valid XX pairs (codim 1..{max_codim}): {candidate_pairs} | Promising tail configs above expanded floor: {promising_xx}")
    if run_mode:
        print(f"  ISD survivors strictly above expanded floor: {len(winners)}")
        if winners:
            out_path = os.path.join(BASE_DIR, f"candidates_phase3_xx_gf{q}.json")
            json.dump(winners, open(out_path, "w", encoding="utf-8"), indent=2)
            print(f"  Wrote {out_path}")
            if verify_magma:
                print(f"  Verifying via magma_calc_verify.py ...")
                subprocess.run([sys.executable, os.path.join(BASE_DIR, "magma_calc_verify.py"), out_path, "--q", str(q)])
    return {"q": q, "codes": total_codes, "pairs": candidate_pairs, "promising": promising_xx, "winners": len(winners)}


def main():
    ap = argparse.ArgumentParser(description="Phase 3 Stage A: Construction XX combiner over banked codes")
    ap.add_argument("--fields", default="2,3,4", help="Comma-separated fields (default: 2,3,4)")
    ap.add_argument("--max-codim", type=int, default=3, help="Max codimension dim(C1/C2), dim(C1/C3) (default: 3)")
    ap.add_argument("--trials", type=int, default=100, help="ISD pivot trials per candidate (default: 100)")
    ap.add_argument("--dry-run", action="store_true", help="Inventory pairs & targets without running ISD")
    ap.add_argument("--run", action="store_true", help="Run Construction XX ISD screening")
    ap.add_argument("--verify-magma", action="store_true", help="Auto-verify survivors with magma_calc_verify.py")
    args = ap.parse_args()
    if not args.run and not args.dry_run:
        args.dry_run = True

    t0 = time.time()
    summary = []
    for tok in args.fields.split(","):
        q = int(tok.strip())
        summary.append(analyze_field(q, args.run, args.max_codim, args.trials, args.verify_magma))
    print(f"\nDone in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
