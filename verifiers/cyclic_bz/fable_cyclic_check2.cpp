// Credit: the staircase bound used in this file (some rotation of a word of weight <= F has at most
// floor(F*L/n) nonzeros in every prefix of length L) is due to Scott Duplichan: "An Exact
// Minimum-Distance Algorithm for Binary Cyclic Codes" (2026) and "cyclicSearch: Theory of Operation",
// Theorem 2.2 (Zenodo 10.5281/zenodo.24792742).  This file applies it over a larger field and, where
// stated, to skew-cyclic codes.  See docs/PRIOR_ART_AND_CREDITS.md.
// Second independent exhaustive lower-bound check for cyclic codes over GF(8), length <= 128.
// Same theorem as fable_cyclic_check.cpp (cycle lemma), different enumeration, no shared code with
// verify_gf8_cyclic.cpp.
//
// Claim tested: the cyclic code with generator g has no nonzero word of weight <= F.
//
// Cycle lemma: a word of weight <= F has a rotation in which, for every L = 1..n, the first L
// symbols contain at most floor(F*L/n) nonzeros ("the staircase"). Rotations stay in the code.
//
// Enumeration: walk the positions 0,1,2,... and decide for each one "zero" or "nonzero".
//   zero    -> restrict to the subcode of words that vanish there (one elimination step; the
//              dimension drops by one unless the whole subcode already vanishes there)
//   nonzero -> allowed only if the staircase permits another nonzero; the subcode is kept as is
// When the subcode has dimension <= T, list all of its words (up to a scalar) and test them.
// A word obeying the staircase lies in the subcode along its own path, so it is always listed.
// Only words that obey the full staircase are reported, so the set of reported words is exactly
// the set of staircase words of weight <= F; the control script compares that set with brute force.
//
// Build:  g++ -O3 -march=native -std=c++17 -pthread fable_cyclic_check2.cpp -o fable_cyclic_check2.exe
// Run:    fable_cyclic_check2 n F generator threads [T=3] [all]
//         generator: digits 0..7, ascending powers of x, field GF(2)[z]/(z^3+z+1)
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

static int mul8(int a, int b) {
    int r = 0;
    for (int i = 0; i < 3; ++i) if ((b >> i) & 1) r ^= a << i;
    if (r & 16) r ^= 22;
    if (r & 8) r ^= 11;
    return r;
}

struct W { uint64_t p[3][2]; };
static uint64_t MASK[8][3][3];     // MASK[a][j][i] = all-ones if bit j of a*z^i is set
static int INV[8];
static int n, k, F, T = 3;
static bool count_all = false;

static inline W wxor(const W& a, const W& b) {
    W r;
    for (int j = 0; j < 3; ++j) { r.p[j][0] = a.p[j][0] ^ b.p[j][0]; r.p[j][1] = a.p[j][1] ^ b.p[j][1]; }
    return r;
}
static inline W wmul(int a, const W& w) {
    W r;
    for (int j = 0; j < 3; ++j)
        for (int h = 0; h < 2; ++h)
            r.p[j][h] = (MASK[a][j][0] & w.p[0][h]) ^ (MASK[a][j][1] & w.p[1][h]) ^ (MASK[a][j][2] & w.p[2][h]);
    return r;
}
static inline int sym(const W& w, int pos) {
    int h = pos >> 6, s = pos & 63;
    return int((w.p[0][h] >> s) & 1) | int(((w.p[1][h] >> s) & 1) << 1) | int(((w.p[2][h] >> s) & 1) << 2);
}
static inline int weight(const W& w) {
    return __builtin_popcountll(w.p[0][0] | w.p[1][0] | w.p[2][0]) + __builtin_popcountll(w.p[0][1] | w.p[1][1] | w.p[2][1]);
}

static std::atomic<bool> stop_flag{false};
static std::mutex mu;
static std::set<std::string> witnesses;
static std::atomic<uint64_t> g_nodes{0}, g_leaves{0}, g_words{0};

struct Ctx { uint64_t nodes = 0, leaves = 0, words = 0; };

static void test_word(const W& w) {
    if (weight(w) > F) return;
    int s = 0, first = 0;
    std::string digits(n, '0');
    for (int i = 0; i < n; ++i) {
        int v = sym(w, i);
        if (v) { ++s; if (!first) first = v; }
        if (s * n > F * (i + 1)) return;           // not the staircase rotation of this word
        digits[i] = char('0' + v);
    }
    if (!s) return;
    int f = INV[first];
    for (auto& ch : digits) ch = char('0' + mul8(f, ch - '0'));
    std::lock_guard<std::mutex> lock(mu);
    witnesses.insert(digits);
    if (!count_all) stop_flag.store(true);
}

static void leaf(Ctx& c, const W* B, int dim) {
    ++c.leaves;
    if (dim > 8) { fprintf(stderr, "subcode of dimension %d at a leaf; raise nothing, report this\n", dim); exit(3); }
    // all words with leading coefficient 1 on row `lead`, arbitrary coefficients on later rows
    for (int lead = 0; lead < dim; ++lead) {
        int rest = dim - lead - 1;
        uint64_t total = 1;
        for (int i = 0; i < rest; ++i) total *= 8;
        for (uint64_t code = 0; code < total; ++code) {
            W w = B[lead];
            uint64_t x = code;
            for (int i = 0; i < rest; ++i, x >>= 3) {
                int a = int(x & 7);
                if (a) w = wxor(w, wmul(a, B[lead + 1 + i]));
            }
            ++c.words;
            if (weight(w) <= F) test_word(w);
        }
    }
}

// Positions < L are decided: s of them "nonzero", the rest forced to zero. B spans the words
// of the code that vanish on the forced-zero positions.
static void rec(Ctx& c, int L, int s, const W* B, int dim) {
    if (dim <= T || L == n) { leaf(c, B, dim); return; }
    ++c.nodes;
    int piv = -1;
    for (int i = 0; i < dim; ++i) if (sym(B[i], L)) { piv = i; break; }
    if (piv < 0) { rec(c, L + 1, s, B, dim); return; }     // every word of the subcode is zero here
    if ((s + 1) * n <= F * (L + 1)) rec(c, L + 1, s + 1, B, dim);
    if (stop_flag.load(std::memory_order_relaxed)) return;
    W nb[64];
    W pr = wmul(INV[sym(B[piv], L)], B[piv]);
    int idx = 0;
    for (int i = 0; i < dim; ++i) {
        if (i == piv) continue;
        int a = sym(B[i], L);
        nb[idx++] = a ? wxor(B[i], wmul(a, pr)) : B[i];
    }
    rec(c, L + 1, s, nb, dim - 1);
}

struct Job { int L, s, dim; std::vector<W> B; };
static std::vector<Job> jobs;
static Ctx split_ctx;

static void split(int L, int s, const W* B, int dim, int depth) {
    if (dim <= T || L == n || L == depth) { jobs.push_back({L, s, dim, std::vector<W>(B, B + dim)}); return; }
    ++split_ctx.nodes;
    int piv = -1;
    for (int i = 0; i < dim; ++i) if (sym(B[i], L)) { piv = i; break; }
    if (piv < 0) { split(L + 1, s, B, dim, depth); return; }
    if ((s + 1) * n <= F * (L + 1)) split(L + 1, s + 1, B, dim, depth);
    W nb[64];
    W pr = wmul(INV[sym(B[piv], L)], B[piv]);
    int idx = 0;
    for (int i = 0; i < dim; ++i) {
        if (i == piv) continue;
        int a = sym(B[i], L);
        nb[idx++] = a ? wxor(B[i], wmul(a, pr)) : B[i];
    }
    split(L + 1, s, nb, dim - 1, depth);
}

int main(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "usage: fable_cyclic_check2 n F generator threads [T] [all]\n"); return 2; }
    n = atoi(argv[1]); F = atoi(argv[2]);
    std::string gs = argv[3];
    int threads = atoi(argv[4]);
    if (argc > 5) T = atoi(argv[5]);
    count_all = argc > 6 && !strcmp(argv[6], "all");
    int deg = (int)gs.size() - 1;
    k = n - deg;
    if (n > 128 || k < 1 || k > 64 || T < 0 || T > 6 || gs.back() == '0' || gs[0] == '0') { fprintf(stderr, "bad input\n"); return 2; }
    for (int a = 1; a < 8; ++a) for (int b = 1; b < 8; ++b) if (mul8(a, b) == 1) INV[a] = b;
    for (int a = 0; a < 8; ++a) for (int i = 0; i < 3; ++i) { int v = mul8(a, 1 << i); for (int j = 0; j < 3; ++j) MASK[a][j][i] = ((v >> j) & 1) ? ~uint64_t(0) : 0; }
    std::vector<int> g;
    for (char ch : gs) { if (ch < '0' || ch > '7') { fprintf(stderr, "bad digit\n"); return 2; } g.push_back(ch - '0'); }
    std::vector<int> r(n + 1, 0); r[0] = 1; r[n] = 1;
    for (int i = n; i >= deg; --i) {
        int f = mul8(r[i], INV[g[deg]]);
        if (f) for (int j = 0; j <= deg; ++j) r[i - deg + j] ^= mul8(f, g[j]);
    }
    for (int v : r) if (v) { fprintf(stderr, "generator does not divide x^n-1\n"); return 2; }
    std::vector<W> B(k);
    memset(B.data(), 0, sizeof(W) * k);
    for (int i = 0; i < k; ++i)
        for (int j = 0; j <= deg; ++j) {
            int v = g[j], pos = i + j;
            for (int b = 0; b < 3; ++b) if ((v >> b) & 1) B[i].p[b][pos >> 6] |= uint64_t(1) << (pos & 63);
        }
    split(0, 0, B.data(), k, 18);
    std::atomic<size_t> next{0};
    auto worker = [&] {
        Ctx c;
        for (;;) {
            size_t id = next.fetch_add(1);
            if (id >= jobs.size() || stop_flag.load()) break;
            rec(c, jobs[id].L, jobs[id].s, jobs[id].B.data(), jobs[id].dim);
        }
        g_nodes += c.nodes; g_leaves += c.leaves; g_words += c.words;
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < threads; ++t) pool.emplace_back(worker);
    worker();
    for (auto& th : pool) th.join();
    printf("n=%d k=%d F=%d T=%d jobs=%zu nodes=%llu leaves=%llu words_tested=%llu staircase_words_of_weight_le_F=%zu%s\n",
           n, k, F, T, jobs.size(), (unsigned long long)(g_nodes.load() + split_ctx.nodes), (unsigned long long)g_leaves.load(),
           (unsigned long long)g_words.load(), witnesses.size(), (stop_flag.load() && !count_all) ? " (stopped at first)" : "");
    if (!witnesses.empty()) {
        const std::string& s = *witnesses.begin();
        int w = 0; for (char ch : s) w += ch != '0';
        printf("word weight=%d %s\n", w, s.c_str());
    } else {
        printf("RESULT: no word of weight <= %d, so d >= %d\n", F, F + 1);
    }
    return 0;
}
