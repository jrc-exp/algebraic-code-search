# Matrix-level re-derivation of constructed GF(9) cells (Construction X / XX on cyclic codes, then
# shortening / puncturing). Counterpart of fable_gf8_recipe_check.py; field arithmetic here is by
# discrete logarithms, not shared with fable_gf9_build_x.py.
#
# For each record (keys: n, k, d, parent_length, parent, kernels, tail_lengths, operations, rows,
# attaining_word) it checks, from the stored rows:
#   1. after undoing nothing: for base cells the first N columns span exactly the parent cyclic code
#   2. every kernel generator is a multiple of the parent generator
#   3. every word whose i-th tail block is zero has its head in kernel i
#   4. the minimum weight delta_i of the nonzero tails of block i (all listed)
#   5. bound = min over subsets S of kernels of d(lcm of S) + sum of delta_i for i outside S,
#      with d(.) taken only from fable_gf9_audit.json (entries confirmed by two programs)
#   6. cells with operations: the base matrix is rebuilt from a record with the same parent, kernels and
#      tails and no operations, the operations are replayed, and the row space is compared
#   7. the stored word, if any, is in the row space and has weight equal to the bound
#
# Run:  python -I -X utf8 fable_gf9_recipe_check.py records.json
import itertools, json, sys
EXP = []; c0, c1 = 1, 0
for e in range(8):
    EXP.append(c0 + 3 * c1); c0, c1 = c1, (c0 + c1) % 3          # multiply by t, t^2 = t + 1
LOG = {v: e for e, v in enumerate(EXP)}
assert len(LOG) == 8
def mul(a, b): return EXP[(LOG[a] + LOG[b]) % 8] if a and b else 0
def inv(a): return EXP[(8 - LOG[a]) % 8]
ADD = [[(a % 3 + b % 3) % 3 + 3 * ((a // 3 + b // 3) % 3) for b in range(9)] for a in range(9)]
NEG = [(3 - a % 3) % 3 + 3 * ((3 - a // 3) % 3) for a in range(9)]
def P(s): return [int(ch) for ch in s]
def trim(p):
    p = list(p)
    while p and p[-1] == 0: p.pop()
    return p
def monic(p):
    p = trim(p); f = inv(p[-1]); return [mul(f, c) for c in p]
def pdivmod(a, b):
    a = list(a); b = trim(b); db = len(b) - 1; ib = inv(b[-1]); q = [0] * max(1, len(a) - db)
    for i in range(len(a) - 1, db - 1, -1):
        if a[i]:
            f = mul(a[i], ib); q[i - db] = f; nf = NEG[f]
            for j in range(db + 1): a[i - db + j] = ADD[a[i - db + j]][mul(nf, b[j])]
    return trim(q), trim(a[:db])
def pmod(a, b): return pdivmod(a, b)[1]
def pmul(a, b):
    r = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b): r[i + j] = ADD[r[i + j]][mul(x, y)]
    return r
def pgcd(a, b):
    a, b = trim(a), trim(b)
    while b: a, b = b, pmod(a, b)
    return monic(a)
def plcm(a, b):
    q, r = pdivmod(pmul(a, b), pgcd(a, b)); assert not r
    return monic(q)
def axpy(a, x, y): return [ADD[yy][mul(a, xx)] for xx, yy in zip(x, y)]     # y + a*x
def rref(M):
    M = [list(r) for r in M]; out = []
    for c in range(len(M[0]) if M else 0):
        piv = next((r for r in M if r[c]), None)
        if piv is None: continue
        M.remove(piv); f = inv(piv[c]); piv = [mul(f, x) for x in piv]
        for S in (M, out):
            for idx in range(len(S)):
                if S[idx][c]: S[idx] = axpy(NEG[S[idx][c]], piv, S[idx])
        out.append(piv)
    return sorted(out, reverse=True)
def in_span(R, w):
    w = list(w)
    for r in R:
        c = next(i for i, x in enumerate(r) if x)
        if w[c]: w = axpy(NEG[w[c]], r, w)
    return not any(w)
def left_null(T):
    k, t = len(T), len(T[0])
    A = [list(T[i]) + [1 if j == i else 0 for j in range(k)] for i in range(k)]
    for c in range(t):
        pi = next((i for i, r in enumerate(A) if r[c] and not any(r[:c])), None)
        if pi is None: continue
        for i in range(k):
            if i != pi and A[i][c] and not any(A[i][:c]):
                A[i] = axpy(NEG[mul(A[i][c], inv(A[pi][c]))], A[pi], A[i])
    return [r[t:] for r in A if not any(r[:t])]
def combine(coef, rows):
    w = [0] * len(rows[0])
    for a, r in zip(coef, rows):
        if a: w = axpy(a, r, w)
    return w
def min_tail_weight(T):
    B = rref(T); best = None
    for coef in itertools.product(range(9), repeat=len(B)):
        if not any(coef): continue
        wt = sum(1 for x in combine(coef, B) if x)
        if best is None or wt < best: best = wt
    return best, len(B)
def main():
    recs = json.load(open(sys.argv[1], encoding="utf-8"))
    audit = json.load(open("fable_gf9_audit.json", encoding="utf-8"))
    table = json.load(open("codetables_gf9.json", encoding="utf-8"))
    proved = {}
    for v in audit.values():
        if v["verdict"] == "CONFIRMED exact by two programs":
            proved[(v["n"], tuple(monic(P(v["generator"]))))] = v["d"]
    def d_lb(N, h):
        return max((b for (n2, g), b in proved.items() if n2 == N and not pmod(h, list(g))), default=0)
    def keyof(c): return (c["parent"], tuple(c["kernels"]), tuple(c["tail_lengths"]))
    def check_base(c, rows):
        N = c["parent_length"]; g = P(c["parent"]); tails = c["tail_lengths"]; kernels = [P(x) for x in c["kernels"]]
        assert not pmod([NEG[1]] + [0] * (N - 1) + [1], g), "parent does not divide x^N-1"
        k = N - (len(g) - 1)
        assert len(rows) == k and all(len(r) == N + sum(tails) for r in rows), "shape"
        heads = [r[:N] for r in rows]
        assert all(not pmod(h, g) for h in heads), "a head is outside the parent code"
        assert len(rref(heads)) == k, "heads are dependent"
        delta = []; off = N
        for gi, t in zip(kernels, tails):
            assert not pmod(gi, g), "kernel is not inside the parent"
            T = [r[off:off + t] for r in rows]; null = left_null(T); dl, rank = min_tail_weight(T)
            assert len(null) == k - rank, "null space dimension"
            for m in null: assert not pmod(combine(m, heads), gi), "a word with zero tail is outside its kernel"
            delta.append(dl); off += t
        bound = None
        for mask in range(1 << len(kernels)):
            h = monic(g)
            for i, gi in enumerate(kernels):
                if (mask >> i) & 1: h = plcm(h, gi)
            db = d_lb(N, h); assert db, f"no two-program bound for subset {mask}"
            val = db + sum(dl for i, dl in enumerate(delta) if not (mask >> i) & 1)
            bound = val if bound is None else min(bound, val)
        return bound, delta
    problems = 0
    for c in recs:
        if "parent_length" not in c: continue           # direct cyclic records are covered by the audit file
        tag = f"[{c['n']},{c['k']},{c['d']}]"
        try:
            rows = [P(r) for r in c["rows"]]
            assert len(rows) == c["k"] and all(len(r) == c["n"] for r in rows), "stored shape"
            R = rref(rows); assert len(R) == c["k"], "stored rows are dependent"
            if not c["operations"]:
                bound, delta = check_base(c, rows)
            else:
                b = next(x for x in recs if "parent_length" in x and not x["operations"] and keyof(x) == keyof(c))
                M = [P(r) for r in b["rows"]]; bound, delta = check_base(b, M)
                for op, arg in c["operations"]:
                    if op == "shorten":
                        pi = next(i for i, r in enumerate(M) if r[arg]); piv = M.pop(pi)
                        M = [axpy(NEG[mul(r[arg], inv(piv[arg]))], piv, r) if r[arg] else r for r in M]
                        M = [r[:arg] + r[arg + 1:] for r in M]
                    elif op == "puncture":
                        M = [r[:arg] + r[arg + 1:] for r in M]; assert len(rref(M)) == len(M); bound -= 1
                    else: raise AssertionError("unknown operation")
                assert rref(M) == R, "stored rows differ from the replayed operations"
            ww = None
            if c.get("attaining_word"):
                w = P(c["attaining_word"]); assert in_span(R, w), "stored word is not in the code"
                ww = sum(1 for x in w if x); assert ww == bound, "stored word weight differs from the bound"
            lb, ub = table[f"{c['n']},{c['k']}"]
            status = "OK" if bound == c["d"] and lb < bound <= ub else f"MISMATCH (re-derived {bound}, table {lb}..{ub})"
        except AssertionError as e:
            status, bound, delta, ww = "FAILED: " + str(e), None, None, None
        problems += not status.startswith("OK")
        print(f"{tag:13s} re-derived {bound}  tails {delta}  word {ww}  {status}")
    print("problems:", problems)
if __name__ == "__main__":
    main()
