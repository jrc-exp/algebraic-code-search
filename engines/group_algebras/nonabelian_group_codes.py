#!/usr/bin/env python3
"""
Experiment 3: Non-Abelian Group Algebra Left Ideals (Artin-Wedderburn Grassmannians)
+ Non-Abelian Construction X, accelerated by Zen 5 AVX-512 exact distance (avx512_batch_d.exe).

Searches genuinely NON-ABELIAN group algebras F_q[G] for:
  - Frobenius / Metacyclic groups G = C_m \rtimes_alpha C_r (order n = m*r)
  - Affine & Matrix non-abelian groups: AGL(1,8) (56), AGL(1,9) (72), A_5 (60),
    GL(2,3) (48), S_5 (120), PSL(2,7) (168), C_5^2 \rtimes C_3 (75), C_5^2 \rtimes C_4 (100)

Uses conjugacy-class center Z(F_q[G]) + MeatAxe kernel spinning to find minimal left ideals
I_1, ..., I_t across Wedderburn matrix blocks M_{d_i}(K_i), then sweeps the Grassmannian
via right-translates I_j * y and direct sums (I_1 * y_1) + (I_2 * y_2) + ..., plus
Construction X on nested left ideals!
"""

import argparse
import json
import math
import subprocess
import time
from collections import defaultdict

import numpy as np
from nonabelian_orbit_milp import GF, load_floors


# ============================================================
# Non-Abelian Group Builders (exact multiplication tables)
# ============================================================
def build_semidirect(m: int, r: int, alpha: int):
    """G = C_m \rtimes_alpha C_r = <a, b | a^m=1, b^r=1, b a b^-1 = a^alpha>."""
    assert pow(alpha, r, m) == 1 and alpha % m != 1
    n = m * r
    # Element (i, j) = a^i b^j -> index i + m*j
    # (a^i b^j)(a^u b^v) = a^{i + alpha^j * u} b^{j + v}
    pows = [pow(alpha, j, m) for j in range(r)]
    mul = np.zeros((n, n), dtype=np.int32)
    for j in range(r):
        aj = pows[j]
        for i in range(m):
            g1 = i + m * j
            for v in range(r):
                jv = (j + v) % r
                for u in range(m):
                    g2 = u + m * v
                    mul[g1, g2] = ((i + aj * u) % m) + m * jv
    # Generators: a=(1,0) and b=(0,1)
    return f"C{m}x{alpha}_C{r}", n, mul, [1, m]


def build_group_from_perms(name: str, gens_perm: list):
    """BFS closure of permutation generators -> multiplication table."""
    deg = len(gens_perm[0])
    id_p = tuple(range(deg))
    def comp(p, q):
        return tuple(p[q[i]] for i in range(deg))

    elems = [id_p]
    idx = {id_p: 0}
    q = [id_p]
    while q:
        cur = q.pop(0)
        for g in gens_perm:
            nxt = comp(cur, g)
            if nxt not in idx:
                idx[nxt] = len(elems)
                elems.append(nxt)
                q.append(nxt)
    n = len(elems)
    mul = np.zeros((n, n), dtype=np.int32)
    for i, p in enumerate(elems):
        for j, r in enumerate(elems):
            mul[i, j] = idx[comp(p, r)]
    gen_ids = [idx[g] for g in gens_perm]
    return name, n, mul, gen_ids


def build_agl1_q(q_base: int):
    """AGL(1, q_base) = F_{q_base}^+ \rtimes F_{q_base}^* of order q_base*(q_base-1)."""
    gf_b = GF(q_base)
    # x -> x + 1, x -> x + prim_add, x -> prim * x
    gens = []
    # Additive generators
    add_elts = [1] if gf_b.e == 1 else [1, gf_b.p] if gf_b.e == 2 else [1, gf_b.p, gf_b.p**2]
    for a in add_elts:
        gens.append(tuple(int(gf_b.add[x, a]) for x in range(q_base)))
    # Multiplicative generator
    gens.append(tuple(int(gf_b.mul[gf_b.prim, x]) for x in range(q_base)))
    return build_group_from_perms(f"AGL1_{q_base}", gens)


def build_special_nonabelian_groups(n_max: int):
    groups = []
    # AGL(1, 8) order 56, AGL(1, 9) order 72
    if 56 <= n_max:
        groups.append(build_agl1_q(8))
    if 72 <= n_max:
        groups.append(build_agl1_q(9))
    # A_5 order 60
    if 60 <= n_max:
        groups.append(build_group_from_perms("A5_60", [(1, 2, 0, 3, 4), (1, 2, 3, 4, 0)]))
    # S_5 order 120
    if 120 <= n_max:
        groups.append(build_group_from_perms("S5_120", [(1, 0, 2, 3, 4), (1, 2, 3, 4, 0)]))
    # PSL(2, 7) order 168 on 7 points of Fano plane
    if 168 <= n_max:
        vecs = [((x >> 0) & 1, (x >> 1) & 1, (x >> 2) & 1) for x in range(1, 8)]
        v2i = {v: i for i, v in enumerate(vecs)}
        def m2p(M):
            return tuple(v2i[tuple(sum(M[r][c] * v[c] for c in range(3)) % 2 for r in range(3))] for v in vecs)
        g1 = m2p([[0, 0, 1], [1, 0, 1], [0, 1, 0]])
        g2 = m2p([[1, 1, 0], [0, 1, 0], [0, 0, 1]])
        groups.append(build_group_from_perms("PSL2_7_168", [g1, g2]))
    return groups


# ============================================================
# Fast Linear Algebra over GF(q) for Left-Ideal Spinning
# ============================================================
def rref_basis(gf: GF, M: np.ndarray):
    """Return RREF nonzero rows of M over GF(q)."""
    if M.shape[0] == 0:
        return M
    A = M.copy()
    rows, cols = A.shape
    r = 0
    for c in range(cols):
        piv = -1
        for i in range(r, rows):
            if A[i, c] != 0:
                piv = i
                break
        if piv == -1:
            continue
        if piv != r:
            A[[r, piv]] = A[[piv, r]]
        invp = int(gf.inv[A[r, c]])
        A[r, c:] = gf.mul[A[r, c:], invp]
        for i in range(rows):
            if i != r and A[i, c] != 0:
                f = int(A[i, c])
                A[i, c:] = gf.sub[A[i, c:], gf.mul[f, A[r, c:]]]
        r += 1
        if r == rows:
            break
    return A[:r]


def left_act_perm(mul: np.ndarray, g: int) -> np.ndarray:
    """Permutation matrix action: coefficient of h in g * sum_x c_x x is c_{g^-1 h}."""
    n = mul.shape[0]
    # Find inv of g
    ginv = int(np.where(mul[g] == 0)[0][0])
    # new_vec[h] = old_vec[mul[ginv, h]]
    return mul[ginv]


def right_act_perm(mul: np.ndarray, g: int) -> np.ndarray:
    """Coefficient of h in (sum_x c_x x) * g is c_{h g^-1}."""
    ginv = int(np.where(mul[g] == 0)[0][0])
    return mul[:, ginv]


def spin_left_ideal(gf: GF, lperms: list, seed_vecs: np.ndarray, max_dim: int = 32):
    """Spin left ideal F_q[G] * seed_vecs using left-multiplication permutations lperms."""
    n = seed_vecs.shape[1]
    basis = rref_basis(gf, seed_vecs)
    if basis.shape[0] == 0:
        return basis
    pivots = []
    for row in basis:
        pivots.append(int(np.nonzero(row)[0][0]))

    def reduce_and_insert(v):
        v = v.copy()
        for row, p in zip(basis_list, pivots):
            if v[p] != 0:
                f = int(v[p])
                v = gf.sub[v, gf.mul[f, row]]
        nz = np.nonzero(v)[0]
        if len(nz) == 0:
            return False
        p = int(nz[0])
        v = gf.mul[v, int(gf.inv[v[p]])]
        basis_list.append(v)
        pivots.append(p)
        return True

    basis_list = [basis[i].copy() for i in range(basis.shape[0])]
    queue_idx = 0
    while queue_idx < len(basis_list):
        v = basis_list[queue_idx]
        queue_idx += 1
        for lp in lperms:
            w = v[lp]
            if reduce_and_insert(w):
                if len(basis_list) > max_dim:
                    return None  # Exceeded target dimension
    return np.array(basis_list, dtype=np.int32)


def right_translate_ideal(gf: GF, basis: np.ndarray, mul: np.ndarray, y_coeffs: np.ndarray):
    """Compute basis of right translate I * y where y = sum y_g g."""
    # (sum c_h h) * (sum y_g g) => for each g with y_g != 0, add y_g * (basis[:, right_act_perm(g)])
    out = np.zeros_like(basis)
    nz = np.nonzero(y_coeffs)[0]
    for g in nz:
        rp = right_act_perm(mul, int(g))
        term = gf.mul[basis[:, rp], int(y_coeffs[g])]
        out = gf.add[out, term]
    return rref_basis(gf, out)


def find_small_left_ideals(gf: GF, mul: np.ndarray, gen_ids: list, max_dim: int, n_trials: int = 80):
    """
    Discover minimal & small-dimensional left ideals inside F_q[G] via:
    1. Conjugacy-class central elements + eigenspace/kernel spinning (MeatAxe)
    2. Subgroup idempotents e_H = sum_{h in H} h (for cyclic subgroups H < G) -> I = F_q[G] * e_H!
    3. Random sparse elements in ker(L(z) - lambda I)!
    """
    n = mul.shape[0]
    q = gf.q
    lperms = [left_act_perm(mul, g) for g in gen_ids]

    # Build conjugacy classes
    visited = [False] * n
    invs = np.array([int(np.where(mul[g] == 0)[0][0]) for g in range(n)], dtype=np.int32)
    classes = []
    for x in range(n):
        if visited[x]:
            continue
        cls = set()
        for g in range(n):
            c = int(mul[mul[g, x], invs[g]])
            cls.add(c)
            visited[c] = True
        classes.append(sorted(cls))

    # Build left-multiplication matrices for conjugacy class sums
    class_mats = []
    for cls in classes:
        M = np.zeros((n, n), dtype=np.int32)
        for g in cls:
            lp = left_act_perm(mul, g)
            for h in range(n):
                M[h, lp[h]] = int(gf.add[M[h, lp[h]], 1])
        class_mats.append(M)

    rng = np.random.default_rng(20261207 + 97 * q + n)
    ideals = []  # list of (dim, basis)
    seen_sigs = set()

    def try_add(B):
        if B is None or B.shape[0] == 0 or B.shape[0] > max_dim:
            return
        B = rref_basis(gf, B)
        d = B.shape[0]
        if d == 0 or d > max_dim:
            return
        sig = (d, B.tobytes())
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            ideals.append((d, B))

    # Strategy A: Cyclic subgroup idempotents (sum of powers of g, and twisted sums with roots of unity)
    for g in range(1, n):
        cur = 0
        cyc = []
        while True:
            cyc.append(cur)
            cur = int(mul[cur, g])
            if cur == 0:
                break
        if len(cyc) >= 2:
            v = np.zeros((1, n), dtype=np.int32)
            for c in cyc:
                v[0, c] = 1
            B = spin_left_ideal(gf, lperms, v, max_dim=max_dim)
            try_add(B)

    # Strategy B: MeatAxe on random linear combinations of conjugacy class sums (and group generators)!
    # Find nullspace of (Z - lam * I) for all lam in GF(q), spin random nullvectors!
    def nullspace_gf(M):
        A = rref_basis(gf, M)
        r, cols = A.shape
        if r == cols:
            return np.zeros((0, cols), dtype=np.int32)
        pivs = [int(np.nonzero(A[i])[0][0]) for i in range(r)]
        piv_set = set(pivs)
        free = [c for c in range(cols) if c not in piv_set]
        ns = np.zeros((len(free), cols), dtype=np.int32)
        for idx_f, fc in enumerate(free):
            ns[idx_f, fc] = 1
            for row_i, pc in enumerate(pivs):
                if A[row_i, fc] != 0:
                    ns[idx_f, pc] = int(gf.neg[A[row_i, fc]])
        return ns

    I_n = np.eye(n, dtype=np.int32)
    for trial in range(n_trials):
        if trial < n_trials // 2 and len(class_mats) > 1:
            # Random central element
            Z = np.zeros((n, n), dtype=np.int32)
            for M in class_mats:
                c = int(rng.integers(0, q))
                if c != 0:
                    Z = gf.add[Z, gf.mul[M, c]]
        else:
            # Random sparse element of F_q[G] (sum of 2-3 group elements)
            Z = np.zeros((n, n), dtype=np.int32)
            for _ in range(3):
                g = int(rng.integers(0, n))
                c = int(rng.integers(1, q))
                lp = left_act_perm(mul, g)
                for h in range(n):
                    Z[h, lp[h]] = int(gf.add[Z[h, lp[h]], c])
        # Check eigenvalues in GF(q) (and small quadratic factors Z^2 + a Z + b I for irreducible degree-2!)
        for lam in range(q):
            M = gf.sub[Z, gf.mul[I_n, lam]]
            ns = nullspace_gf(M)
            if ns.shape[0] > 0:
                for row_i in range(min(3, ns.shape[0])):
                    B = spin_left_ideal(gf, lperms, ns[row_i : row_i + 1], max_dim=max_dim)
                    try_add(B)
        if len(ideals) >= 40:
            break

    return ideals


# ============================================================
# Batch AVX-512 Exact Distance Client
# ============================================================
class BatchAVX512:
    def __init__(self, exe="wild_experiments/avx512_batch_d.exe"):
        self.proc = subprocess.Popen(
            [exe],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def eval(self, q: int, G: np.ndarray, abort_le: int = 0):
        k, n = G.shape
        rows_s = " ".join("".join(str(int(x)) for x in G[r]) for r in range(k))
        self.proc.stdin.write(f"{q} {n} {k} {abort_le} {rows_s}\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline().strip()
        d, ad, ab = map(int, line.split())
        return d, ad, bool(ab)

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()


def scan_group_algebra(
    gf: GF,
    name: str,
    n: int,
    mul: np.ndarray,
    gen_ids: list,
    floors: dict,
    k_min: int,
    k_max: int,
    evaluator: BatchAVX512,
    samples_per_combo: int = 120,
    out_path: str = "wild_experiments/records_nonabelian_algebra.jsonl",
):
    q = gf.q
    t0 = time.time()
    # Find small left ideals (dim <= k_max)
    ideals = find_small_left_ideals(gf, mul, gen_ids, max_dim=k_max, n_trials=45)
    dims = sorted(set(d for d, _ in ideals))
    if not ideals:
        return 0, f"no small ideals (k<={k_max})"

    rng = np.random.default_rng(7777 + 131 * q + n)
    tested = 0
    hits = 0
    best_rel = {}  # k -> (best_d, floor)

    # Group ideals by dimension (keep up to 12 distinct ideals per dimension)
    by_dim = defaultdict(list)
    for d, B in ideals:
        if len(by_dim[d]) < 12:
            by_dim[d].append(B)

    def check_code(B, desc):
        nonlocal tested, hits
        k, nn = B.shape
        if k < k_min or k > k_max:
            return
        info = floors.get((q, nn, k))
        if not info:
            return
        glb, fl, ub = info
        if ub <= fl:
            return
        tested += 1
        d, ad, ab = evaluator.eval(q, B, abort_le=fl - 1)
        prev = best_rel.get(k, (0, fl))
        if not ab and d > prev[0]:
            best_rel[k] = (d, fl)
        if not ab and d > fl:
            # Double-check exact without abort!
            vd, vad, _ = evaluator.eval(q, B, abort_le=0)
            if vd > fl:
                hits += 1
                rows_str = ["".join(str(int(x)) for x in B[r]) for r in range(k)]
                rec = {
                    "q": q, "n": nn, "k": k, "d": vd, "A_d": vad,
                    "grassl": glb, "floor": fl, "ub": ub,
                    "group": name, "desc": desc,
                    "method": "nonabelian_group_algebra_left_ideal",
                    "rows": rows_str,
                }
                with open(out_path, "a") as outf:
                    outf.write(json.dumps(rec) + "\n")
                print(
                    f"  >>> [RECORD!!] GF({q}) [{nn},{k},{vd}] (A_d={vad}, floor={fl}, grassl={glb}, ub={ub}, +{vd-fl}) in F_{q}[{name}] ({desc})!",
                    flush=True,
                )

    # 1. Direct minimal left ideals + Grassmannian right-translates I * y!
    for d in sorted(by_dim):
        for idx_b, B in enumerate(by_dim[d]):
            check_code(B, f"direct_d{d}_{idx_b}")
            if k_min <= d <= k_max:
                for s in range(samples_per_combo):
                    y = np.zeros(n, dtype=np.int32)
                    # Sparse random right multiplier (2 to 5 terms)
                    nt = int(rng.integers(2, 6))
                    for _ in range(nt):
                        y[int(rng.integers(0, n))] = int(rng.integers(1, q))
                    By = right_translate_ideal(gf, B, mul, y)
                    if By.shape[0] == d:
                        check_code(By, f"rtrans_d{d}_{idx_b}_s{s}")

    # 2. Direct sums of 2 left ideals (I_1 * y_1) + (I_2 * y_2) hitting k_min..k_max!
    all_ideals = [(d, B) for d in sorted(by_dim) for B in by_dim[d]]
    for i in range(len(all_ideals)):
        d1, B1 = all_ideals[i]
        for j in range(i, len(all_ideals)):
            d2, B2 = all_ideals[j]
            if d1 + d2 < k_min or d1 + d2 > k_max:
                continue
            # Try baseline sum + random Grassmannian right-translates of B2!
            S0 = rref_basis(gf, np.vstack([B1, B2]))
            if S0.shape[0] == d1 + d2:
                check_code(S0, f"sum_{d1}+{d2}")
            for s in range(min(40, samples_per_combo)):
                y2 = np.zeros(n, dtype=np.int32)
                for _ in range(int(rng.integers(2, 5))):
                    y2[int(rng.integers(0, n))] = int(rng.integers(1, q))
                B2y = right_translate_ideal(gf, B2, mul, y2)
                S = rref_basis(gf, np.vstack([B1, B2y]))
                if S.shape[0] == d1 + d2:
                    check_code(S, f"gsum_{d1}+{d2}_s{s}")

    dt = time.time() - t0
    best_str = ", ".join(f"k={k}:{bd}/{fl}" for k, (bd, fl) in sorted(best_rel.items()))
    return hits, f"ideals={len(ideals)} dims={dims} tested={tested} hits={hits} [{best_str}] ({dt:.1f}s)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", type=int, required=True)
    ap.add_argument("--kmin", type=int, required=True)
    ap.add_argument("--kmax", type=int, required=True)
    ap.add_argument("--samples", type=int, default=80)
    args = ap.parse_args()

    q = args.q
    gf = GF(q)
    floors = load_floors()
    n_max = {2: 256, 3: 243, 4: 256, 5: 130, 7: 100, 8: 130, 9: 130}[q]

    # Enumerate interesting non-abelian Frobenius / metacyclic groups C_m \rtimes C_r
    groups = []
    # Primes & prime powers m with nontrivial automorphism of order r
    cand_mr = [
        (13, 3, 3), (13, 4, 5), (13, 6, 4),
        (17, 4, 4), (17, 8, 2),
        (19, 3, 7), (19, 6, 11),
        (25, 4, 7),
        (29, 4, 12), (29, 7, 7),
        (31, 3, 5), (31, 5, 2),
        (37, 3, 10), (37, 4, 6),
        (41, 2, 40), (41, 4, 9), (41, 5, 10),
        (43, 3, 6),
        (11, 5, 4), (11, 10, 2),
        (21, 3, 4), (21, 6, 2),
        (15, 4, 2),
        (23, 11, 2),
        (53, 4, 23),
        (61, 3, 13), (67, 3, 29), (73, 3, 8),
    ]
    for m, r, alpha in cand_mr:
        if m * r <= n_max and pow(alpha, r, m) == 1 and alpha % m != 1:
            groups.append(build_semidirect(m, r, alpha))
    groups.extend(build_special_nonabelian_groups(n_max))

    print(f"[NONABELIAN-GROUP-ALGEBRA] GF({q}) k={args.kmin}..{args.kmax} | {len(groups)} non-abelian groups", flush=True)
    ev = BatchAVX512()
    total_hits = 0
    try:
        for name, n, mul, gen_ids in groups:
            hits, msg = scan_group_algebra(gf, name, n, mul, gen_ids, floors, args.kmin, args.kmax, ev, samples_per_combo=args.samples)
            total_hits += hits
            print(f"  {name:18s} (n={n:3d}) -> {msg}", flush=True)
    finally:
        ev.close()
    print(f"[DONE] GF({q}) total_hits={total_hits}", flush=True)


if __name__ == "__main__":
    main()
