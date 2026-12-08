// Credit: the staircase bound used in this file (some rotation of a word of weight <= F has at most
// floor(F*L/n) nonzeros in every prefix of length L) is due to Scott Duplichan: "An Exact
// Minimum-Distance Algorithm for Binary Cyclic Codes" (2026) and "cyclicSearch: Theory of Operation",
// Theorem 2.2 (Zenodo 10.5281/zenodo.24792742).  This file applies it over a larger field and, where
// stated, to skew-cyclic codes.  See docs/PRIOR_ART_AND_CREDITS.md.
// stair9q.cpp -- exhaustive lower-bound proof for a code over GF(9) whose SUPPORTS are closed under
// cyclic rotation by l places (l = the index; l = 1: skew-cyclic codes; l > 1: one-generator skew
// quasi-cyclic codes written with their l blocks interleaved, position l*i + b = coefficient i of block b).
// GF(9) port of stair8q.cpp: same search, other arithmetic (two byte planes of digits 0..2, AVX-512).
//
// Claim tested: no nonzero word of weight <= F.
// Hypothesis, CHECKED first: rank k, and for every row r the word  s_j = frob(r_{j-l})  (frob: a -> a^3,
// or the identity with twist=0) lies in the row space.  frob maps only 0 to 0, so the support of s is the
// support of r rotated by l places: supports of codewords are closed under rotation by l.
// Cycle lemma on the n/l groups of l consecutive positions: a word of weight <= F has such a rotation in
// which every prefix made of j whole groups holds at most floor(F*l*j/n) nonzeros.  A prefix of any
// length L lies inside the prefix of ceil(L/l) groups, so the staircase used here is
//        nonzeros in the first L places  <=  floor(F * l*ceil(L/l) / n).
// Positions are decided left to right: "zero" restricts to the subcode vanishing there (one elimination),
// "nonzero" is allowed only if the staircase permits and keeps the subcode (a superset of what is needed,
// which is safe for a lower bound).  When the subcode has dimension <= T all its words are listed, up to
// scalars.
//
// input: k lines of n digits 0..8, digit = c0 + 3*c1 for c0 + c1*t, t^2 = t + 1
// (With twist = 0 any nonzero lam 1..8 is accepted: quasi-twisted codes, blocks modulo x^m - lam.)
// With lam (1, the default, or 2 = -1) the hypothesis checked is closure under the CONSTA-rotation
//        s_j = frob(r_{j-l}),  multiplied by lam for the l places j < l that wrapped round,
// which is what skew quasi-negacyclic codes (blocks modulo x^m + 1, lam = 2 = -1) satisfy.  lam is not zero,
// so supports are still rotated by l places and nothing else in the proof changes.
// usage: stair9q rows.txt F threads [T=3] [splitdepth=20] [twist=1] [index=1] [lam=1]
// build: g++ -O3 -march=native -std=c++17 -static -pthread -o stair9q.exe stair9q.cpp
#include <immintrin.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

static int MUL[9][9], ADD[9][9], NEG[9], INV[9], CUBE[9], COEF[9][4];
static void build_field() {
    for (int a = 0; a < 9; ++a) for (int b = 0; b < 9; ++b) {
        int a0 = a % 3, a1 = a / 3, b0 = b % 3, b1 = b / 3;
        MUL[a][b] = (a0 * b0 + a1 * b1) % 3 + 3 * ((a0 * b1 + a1 * b0 + a1 * b1) % 3);     // t^2 = t + 1
        ADD[a][b] = (a0 + b0) % 3 + 3 * ((a1 + b1) % 3);
    }
    for (int a = 0; a < 9; ++a) {
        for (int b = 0; b < 9; ++b) { if (ADD[a][b] == 0) NEG[a] = b; if (a && MUL[a][b] == 1) INV[a] = b; }
        CUBE[a] = MUL[a][MUL[a][a]];
        int s0 = a % 3, s1 = a / 3;      // (s0 + s1 t)(x0 + x1 t) = (s0 x0 + s1 x1) + (s1 x0 + (s0 + s1) x1) t
        COEF[a][0] = s0; COEF[a][1] = s1; COEF[a][2] = s1; COEF[a][3] = (s0 + s1) % 3;
    }
}

static int n, k, F, T = 3, IDX = 1, NV = 1;
struct W { __m512i a[2], b[2]; };
static __m512i T3[3], THREE;
static inline __m512i add3(__m512i x, __m512i y) { __m512i s = _mm512_add_epi8(x, y); return _mm512_min_epu8(s, _mm512_sub_epi8(s, THREE)); }
static inline W wadd(const W& x, const W& y) { W r; for (int i = 0; i < 2; ++i) { r.a[i] = add3(x.a[i], y.a[i]); r.b[i] = add3(x.b[i], y.b[i]); } return r; }
static inline W wmul(int d, const W& x) {
    W r; const int* c = COEF[d];
    for (int i = 0; i < 2; ++i) {
        r.a[i] = add3(_mm512_shuffle_epi8(T3[c[0]], x.a[i]), _mm512_shuffle_epi8(T3[c[1]], x.b[i]));
        r.b[i] = add3(_mm512_shuffle_epi8(T3[c[2]], x.a[i]), _mm512_shuffle_epi8(T3[c[3]], x.b[i]));
    }
    return r;
}
static inline int weight(const W& x) { int w = 0; for (int i = 0; i < NV; ++i) { __m512i o = _mm512_or_si512(x.a[i], x.b[i]); w += (int)_mm_popcnt_u64(_mm512_test_epi8_mask(o, o)); } return w; }
static inline int sym(const W& x, int pos) { return ((const uint8_t*)&x.a[pos >> 6])[pos & 63] + 3 * ((const uint8_t*)&x.b[pos >> 6])[pos & 63]; }
static W fromdigits(const std::vector<int>& d) {
    alignas(64) uint8_t pa[128], pb[128]; memset(pa, 0, 128); memset(pb, 0, 128);
    for (int i = 0; i < n; ++i) { pa[i] = (uint8_t)(d[i] % 3); pb[i] = (uint8_t)(d[i] / 3); }
    W v; for (int j = 0; j < 2; ++j) { v.a[j] = _mm512_load_si512((void*)(pa + 64 * j)); v.b[j] = _mm512_load_si512((void*)(pb + 64 * j)); }
    return v;
}

static std::atomic<bool> stop_flag{false}; static std::mutex mu; static std::string witness; static int witness_w = 0;
static std::atomic<uint64_t> g_nodes{0}, g_leaves{0}, g_words{0}, g_done{0};
struct Ctx { uint64_t nodes = 0, leaves = 0, words = 0; std::vector<W> arena, mult; };
static void report(const W& w) {
    std::lock_guard<std::mutex> lock(mu);
    if (!witness.empty()) return;
    witness.assign(n, '0'); for (int i = 0; i < n; ++i) witness[i] = char('0' + sym(w, i)); witness_w = weight(w);
    stop_flag.store(true);
}
// may position L (0-based) be the (s+1)-th nonzero?  prefix length L+1, rounded up to whole groups
static inline bool allowed(int s, int L) { int Lb = ((L + IDX) / IDX) * IDX; return (s + 1) * n <= F * Lb; }

// all words of span(B[0..dim-1]) up to scalars: leading coefficient 1 at B[lead], any coefficients after it
static void leaf_rec(Ctx& c, const W* M, int i, int dim, const W& acc) {
    if (i == dim) { ++c.words; int wt = weight(acc); if (wt <= F && wt > 0) report(acc); return; }
    leaf_rec(c, M, i + 1, dim, acc);
    for (int a = 1; a < 9; ++a) leaf_rec(c, M, i + 1, dim, wadd(acc, M[i * 9 + a]));
}
static void leaf(Ctx& c, const W* B, int dim) {
    ++c.leaves;
    if (dim == 0) return;
    if ((int)c.mult.size() < dim * 9) c.mult.resize((size_t)dim * 9);
    W* M = c.mult.data();
    for (int i = 1; i < dim; ++i) { M[i * 9 + 1] = B[i]; for (int a = 2; a < 9; ++a) M[i * 9 + a] = wmul(a, B[i]); }
    for (int lead = 0; lead < dim; ++lead) leaf_rec(c, M, lead + 1, dim, B[lead]);
}
// B has `dim` vectors.  The subcode after "zero at L" is built in arena slot dim-1; the "nonzero" branch
// below this node only writes slots < dim, and it is finished before this node fills its own slot.
static void rec(Ctx& c, int L, int s, const W* B, int dim) {
    if (dim <= T || L == n) { leaf(c, B, dim); return; }
    ++c.nodes;
    int piv = -1; for (int i = 0; i < dim; ++i) if (sym(B[i], L)) { piv = i; break; }
    if (piv < 0) { rec(c, L + 1, s, B, dim); return; }
    if (allowed(s, L)) rec(c, L + 1, s + 1, B, dim);
    if (stop_flag.load(std::memory_order_relaxed)) return;
    W* nb = &c.arena[(size_t)(dim - 1) * k];
    W pr = wmul(INV[sym(B[piv], L)], B[piv]); int idx = 0;
    for (int i = 0; i < dim; ++i) { if (i == piv) continue; int a = sym(B[i], L); nb[idx++] = a ? wadd(B[i], wmul(NEG[a], pr)) : B[i]; }
    rec(c, L + 1, s, nb, dim - 1);
}
struct Job { int L, s, dim; std::vector<W> B; };
static std::vector<Job> jobs; static Ctx split_ctx;
static void split(int L, int s, const W* B, int dim, int depth) {
    if (dim <= T || L == n || L == depth) { jobs.push_back({L, s, dim, std::vector<W>(B, B + dim)}); return; }
    ++split_ctx.nodes;
    int piv = -1; for (int i = 0; i < dim; ++i) if (sym(B[i], L)) { piv = i; break; }
    if (piv < 0) { split(L + 1, s, B, dim, depth); return; }
    if (allowed(s, L)) split(L + 1, s + 1, B, dim, depth);
    std::vector<W> nb(dim - 1); W pr = wmul(INV[sym(B[piv], L)], B[piv]); int idx = 0;
    for (int i = 0; i < dim; ++i) { if (i == piv) continue; int a = sym(B[i], L); nb[idx++] = a ? wadd(B[i], wmul(NEG[a], pr)) : B[i]; }
    split(L + 1, s, nb.data(), dim - 1, depth);
}
static int rank_of(std::vector<std::vector<int>> M) {
    int r = 0, rows = (int)M.size();
    for (int c = 0; c < n && r < rows; ++c) {
        int p = -1; for (int i = r; i < rows; ++i) if (M[i][c]) { p = i; break; }
        if (p < 0) continue; std::swap(M[r], M[p]); int iv = INV[M[r][c]];
        for (int j = 0; j < n; ++j) M[r][j] = MUL[iv][M[r][j]];
        for (int i = 0; i < rows; ++i) if (i != r && M[i][c]) { int a = NEG[M[i][c]]; for (int j = 0; j < n; ++j) M[i][j] = ADD[M[i][j]][MUL[a][M[r][j]]]; }
        ++r;
    }
    return r;
}
int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: stair9q rows.txt F threads [T] [splitdepth] [twist] [index]\n"); return 2; }
    build_field();
    for (int c = 0; c < 3; ++c) { alignas(64) uint8_t t[64]; for (int i = 0; i < 64; ++i) t[i] = (i & 15) < 3 ? (uint8_t)((c * (i & 15)) % 3) : 0; T3[c] = _mm512_load_si512((void*)t); }
    THREE = _mm512_set1_epi8(3);
    std::ifstream in(argv[1]); std::vector<std::vector<int>> G; std::string line;
    while (std::getline(in, line)) { while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back(); if (line.empty()) continue; std::vector<int> r; for (char ch : line) { if (ch < '0' || ch > '8') { fprintf(stderr, "bad digit\n"); return 2; } r.push_back(ch - '0'); } G.push_back(r); }
    if (G.empty()) { fprintf(stderr, "no rows\n"); return 2; }
    F = atoi(argv[2]); int threads = atoi(argv[3]); if (argc > 4) T = atoi(argv[4]); int depth = argc > 5 ? atoi(argv[5]) : 20; int twist = argc > 6 ? atoi(argv[6]) : 1; IDX = argc > 7 ? atoi(argv[7]) : 1; int lam = argc > 8 ? atoi(argv[8]) : 1;
    k = (int)G.size(); n = (int)G[0].size();
    for (auto& r : G) if ((int)r.size() != n) { fprintf(stderr, "ragged rows\n"); return 2; }
    if (n > 128 || k > 64 || T < 0 || T > 6 || IDX < 1 || n % IDX || lam < 1 || lam > 8 || (twist && lam > 2)) { fprintf(stderr, "bad size\n"); return 2; }
    NV = (n + 63) / 64;
    if (rank_of(G) != k) { fprintf(stderr, "rows are not independent\n"); return 2; }
    // hypothesis check: rotation by IDX (with or without Frobenius twist) maps the code to itself
    for (int i = 0; i < k; ++i) {
        std::vector<int> s(n);
        for (int j = 0; j < n; ++j) { int v = G[i][(j + n - IDX) % n]; s[j] = twist ? CUBE[v] : v; if (j < IDX) s[j] = MUL[lam][s[j]]; }
        auto M = G; M.push_back(s);
        if (rank_of(M) != k) { fprintf(stderr, "HYPOTHESIS FAILS: rotated row %d is not in the code\n", i); printf("HYPOTHESIS FAILS: rotated row %d is not in the code\n", i); return 2; }
    }
    printf("hypothesis ok: [%d,%d] code over GF(9), closed under %s rotation by %d", n, k, twist ? "Frobenius-twisted" : "plain", IDX);
    if (lam != 1) printf(" with constant %d on the wrapped places", lam);
    printf("\n"); fflush(stdout);
    std::vector<W> B(k); for (int i = 0; i < k; ++i) B[i] = fromdigits(G[i]);
    split(0, 0, B.data(), k, depth);
    fprintf(stderr, "jobs=%zu\n", jobs.size());
    auto t0 = std::chrono::steady_clock::now();
    std::atomic<size_t> next{0};
    auto worker = [&] { Ctx c; c.arena.resize((size_t)k * k);
        for (;;) { size_t id = next.fetch_add(1); if (id >= jobs.size() || stop_flag.load()) break; rec(c, jobs[id].L, jobs[id].s, jobs[id].B.data(), jobs[id].dim); g_done.fetch_add(1); }
        g_nodes += c.nodes; g_leaves += c.leaves; g_words += c.words; };
    std::atomic<bool> fin{false};
    std::thread mon([&] { while (!fin.load()) { for (int i = 0; i < 300 && !fin.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[%.0fs] jobs %llu/%zu\n", el, (unsigned long long)g_done.load(), jobs.size()); } });
    std::vector<std::thread> pool; for (int t = 1; t < threads; ++t) pool.emplace_back(worker);
    worker(); for (auto& th : pool) th.join(); fin.store(true); mon.join();
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("n=%d k=%d F=%d T=%d jobs=%zu nodes=%llu leaves=%llu words_tested=%llu seconds=%.1f\n", n, k, F, T, jobs.size(),
           (unsigned long long)(g_nodes.load() + split_ctx.nodes), (unsigned long long)g_leaves.load(), (unsigned long long)g_words.load(), el);
    if (!witness.empty()) printf("WITNESS weight=%d %s\n", witness_w, witness.c_str());
    else printf("RESULT: no nonzero word of weight <= %d, so d >= %d\n", F, F + 1);
    return 0;
}
