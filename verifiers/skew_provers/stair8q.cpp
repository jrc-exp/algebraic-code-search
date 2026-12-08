// Credit: the staircase bound used in this file (some rotation of a word of weight <= F has at most
// floor(F*L/n) nonzeros in every prefix of length L) is due to Scott Duplichan: "An Exact
// Minimum-Distance Algorithm for Binary Cyclic Codes" (2026) and "cyclicSearch: Theory of Operation",
// Theorem 2.2 (Zenodo 10.5281/zenodo.24792742).  This file applies it over a larger field and, where
// stated, to skew-cyclic codes.  See docs/PRIOR_ART_AND_CREDITS.md.
// stair8q.cpp -- stair8.cpp with an INDEX l: supports closed under rotation by l places only.
//
// For skew quasi-cyclic codes of index l written with their l blocks interleaved (position l*i + b holds
// coefficient i of block b), the map c_j -> th(c_{j-l}) keeps the code, so supports are closed under
// rotation by l.  Cycle lemma on the n/l groups of l consecutive positions: a word of weight <= F has such
// a rotation in which every prefix made of j whole groups holds at most floor(F*l*j/n) nonzeros.  A prefix
// of any length L is inside the prefix of ceil(L/l) groups, so the staircase used here is
//        nonzeros in the first L places  <=  floor(F * l*ceil(L/l) / n).
// With l = 1 this is stair8 exactly.  usage: stair8q rows.txt F threads [T=3] [splitdepth=20] [twist=1] [index=1]
// Original header:
// stair8.cpp -- exhaustive lower-bound proof for a code over GF(8) whose SUPPORTS are closed
// under cyclic rotation (cyclic codes, and skew-cyclic codes: sigma(c) = (th(c_{n-1}), th(c_0), ...)
// is in the code and th fixes only 0, so supp(sigma(c)) = supp(c) rotated by one).
//
// Claim tested: no nonzero word of weight <= F.
// Cycle lemma: a word of weight <= F has a rotation whose every prefix of length L holds at most
// floor(F*L/n) nonzeros.  The rotated word is again a codeword, so it suffices to search words
// obeying that "staircase".  Positions are decided left to right: "zero" restricts to the subcode
// vanishing there (one elimination), "nonzero" is allowed only if the staircase permits.  When the
// subcode has dimension <= T all its words are listed.
//
// The program first CHECKS the hypothesis: rank k, and sigma(row) in the row space for every row.
//
// input: file with k lines of n digits 0..7 (GF(8) = GF(2)[z]/(z^3+z+1), digit = bits of z^0,z^1,z^2)
// usage: stair8 rows.txt F threads [T=3] [splitdepth=20] [twist=1 (0: plain cyclic)]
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
static int mul8(int a, int b) { int r = 0; for (int i = 0; i < 3; ++i) if ((b >> i) & 1) r ^= a << i; if (r & 16) r ^= 22; if (r & 8) r ^= 11; return r; }
struct W { uint64_t p[3][2]; };
static uint64_t MASK[8][3][3]; static int INV[8]; static int n, k, F, T = 3, IDX = 1;
static inline W wxor(const W& a, const W& b) { W r; for (int j = 0; j < 3; ++j) { r.p[j][0] = a.p[j][0] ^ b.p[j][0]; r.p[j][1] = a.p[j][1] ^ b.p[j][1]; } return r; }
static inline W wmul(int a, const W& w) { W r; for (int j = 0; j < 3; ++j) for (int h = 0; h < 2; ++h) r.p[j][h] = (MASK[a][j][0] & w.p[0][h]) ^ (MASK[a][j][1] & w.p[1][h]) ^ (MASK[a][j][2] & w.p[2][h]); return r; }
static inline int sym(const W& w, int pos) { int h = pos >> 6, s = pos & 63; return int((w.p[0][h] >> s) & 1) | int(((w.p[1][h] >> s) & 1) << 1) | int(((w.p[2][h] >> s) & 1) << 2); }
static inline int weight(const W& w) { return __builtin_popcountll(w.p[0][0] | w.p[1][0] | w.p[2][0]) + __builtin_popcountll(w.p[0][1] | w.p[1][1] | w.p[2][1]); }
static W fromdigits(const std::vector<int>& d) { W w; memset(&w, 0, sizeof w); for (int i = 0; i < n; ++i) for (int b = 0; b < 3; ++b) if ((d[i] >> b) & 1) w.p[b][i >> 6] |= uint64_t(1) << (i & 63); return w; }
static std::atomic<bool> stop_flag{false}; static std::mutex mu; static std::string witness; static int witness_w = 0;
static std::atomic<uint64_t> g_nodes{0}, g_leaves{0}, g_words{0}, g_done{0};
struct Ctx { uint64_t nodes = 0, leaves = 0, words = 0; };
static void report(const W& w) {
    std::lock_guard<std::mutex> lock(mu);
    if (!witness.empty()) return;
    witness.assign(n, '0'); for (int i = 0; i < n; ++i) witness[i] = char('0' + sym(w, i)); witness_w = weight(w);
    stop_flag.store(true);
}
// may position L (0-based) be the (s+1)-th nonzero?  prefix length L+1, rounded up to whole groups
static inline bool allowed(int s, int L) { int Lb = ((L + IDX) / IDX) * IDX; return (s + 1) * n <= F * Lb; }
static void leaf(Ctx& c, const W* B, int dim) {
    ++c.leaves;
    for (int lead = 0; lead < dim; ++lead) {
        int rest = dim - lead - 1; uint64_t total = 1; for (int i = 0; i < rest; ++i) total *= 8;
        for (uint64_t code = 0; code < total; ++code) {
            W w = B[lead]; uint64_t x = code;
            for (int i = 0; i < rest; ++i, x >>= 3) { int a = int(x & 7); if (a) w = wxor(w, wmul(a, B[lead + 1 + i])); }
            ++c.words; int wt = weight(w);
            if (wt <= F && wt > 0) report(w);
        }
    }
}
static void rec(Ctx& c, int L, int s, const W* B, int dim) {
    if (dim <= T || L == n) { leaf(c, B, dim); return; }
    ++c.nodes;
    int piv = -1; for (int i = 0; i < dim; ++i) if (sym(B[i], L)) { piv = i; break; }
    if (piv < 0) { rec(c, L + 1, s, B, dim); return; }
    if (allowed(s, L)) rec(c, L + 1, s + 1, B, dim);
    if (stop_flag.load(std::memory_order_relaxed)) return;
    W nb[64]; W pr = wmul(INV[sym(B[piv], L)], B[piv]); int idx = 0;
    for (int i = 0; i < dim; ++i) { if (i == piv) continue; int a = sym(B[i], L); nb[idx++] = a ? wxor(B[i], wmul(a, pr)) : B[i]; }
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
    W nb[64]; W pr = wmul(INV[sym(B[piv], L)], B[piv]); int idx = 0;
    for (int i = 0; i < dim; ++i) { if (i == piv) continue; int a = sym(B[i], L); nb[idx++] = a ? wxor(B[i], wmul(a, pr)) : B[i]; }
    split(L + 1, s, nb, dim - 1, depth);
}
static int rank_of(std::vector<std::vector<int>> M) {
    int r = 0, rows = M.size();
    for (int c = 0; c < n && r < rows; ++c) {
        int p = -1; for (int i = r; i < rows; ++i) if (M[i][c]) { p = i; break; }
        if (p < 0) continue; std::swap(M[r], M[p]); int iv = INV[M[r][c]];
        for (int j = 0; j < n; ++j) M[r][j] = mul8(iv, M[r][j]);
        for (int i = 0; i < rows; ++i) if (i != r && M[i][c]) { int a = M[i][c]; for (int j = 0; j < n; ++j) M[i][j] ^= mul8(a, M[r][j]); }
        ++r;
    }
    return r;
}
int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: stair8q rows.txt F threads [T] [splitdepth] [twist] [index]\n"); return 2; }
    std::ifstream in(argv[1]); std::vector<std::vector<int>> G; std::string line;
    while (std::getline(in, line)) { while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back(); if (line.empty()) continue; std::vector<int> r; for (char ch : line) { if (ch < '0' || ch > '7') { fprintf(stderr, "bad digit\n"); return 2; } r.push_back(ch - '0'); } G.push_back(r); }
    F = atoi(argv[2]); int threads = atoi(argv[3]); if (argc > 4) T = atoi(argv[4]); int depth = argc > 5 ? atoi(argv[5]) : 20; int twist = argc > 6 ? atoi(argv[6]) : 1; IDX = argc > 7 ? atoi(argv[7]) : 1;
    k = G.size(); n = G[0].size();
    for (auto& r : G) if ((int)r.size() != n) { fprintf(stderr, "ragged rows\n"); return 2; }
    if (n > 128 || k > 64 || T < 0 || T > 6 || IDX < 1 || n % IDX) { fprintf(stderr, "bad size\n"); return 2; }
    for (int a = 1; a < 8; ++a) for (int b = 1; b < 8; ++b) if (mul8(a, b) == 1) INV[a] = b;
    for (int a = 0; a < 8; ++a) for (int i = 0; i < 3; ++i) { int v = mul8(a, 1 << i); for (int j = 0; j < 3; ++j) MASK[a][j][i] = ((v >> j) & 1) ? ~uint64_t(0) : 0; }
    if (rank_of(G) != k) { fprintf(stderr, "rows are not independent\n"); return 2; }
    // hypothesis check: rotation (with or without Frobenius twist) maps the code to itself
    for (int i = 0; i < k; ++i) {
        std::vector<int> s(n);
        for (int j = 0; j < n; ++j) { int v = G[i][(j + n - IDX) % n]; s[j] = twist ? mul8(v, v) : v; }
        auto M = G; M.push_back(s);
        if (rank_of(M) != k) { fprintf(stderr, "HYPOTHESIS FAILS: rotated row %d is not in the code\n", i); return 2; }
    }
    printf("hypothesis ok: [%d,%d] code over GF(8), closed under %s rotation by %d\n", n, k, twist ? "Frobenius-twisted" : "plain", IDX); fflush(stdout);
    std::vector<W> B(k); for (int i = 0; i < k; ++i) B[i] = fromdigits(G[i]);
    split(0, 0, B.data(), k, depth);
    fprintf(stderr, "jobs=%zu\n", jobs.size());
    auto t0 = std::chrono::steady_clock::now();
    std::atomic<size_t> next{0};
    auto worker = [&] { Ctx c; for (;;) { size_t id = next.fetch_add(1); if (id >= jobs.size() || stop_flag.load()) break; rec(c, jobs[id].L, jobs[id].s, jobs[id].B.data(), jobs[id].dim); g_done.fetch_add(1); }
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
