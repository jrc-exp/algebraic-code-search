// Credit: the staircase bound used in this file (some rotation of a word of weight <= F has at most
// floor(F*L/n) nonzeros in every prefix of length L) is due to Scott Duplichan: "An Exact
// Minimum-Distance Algorithm for Binary Cyclic Codes" (2026) and "cyclicSearch: Theory of Operation",
// Theorem 2.2 (Zenodo 10.5281/zenodo.24792742).  This file applies it over a larger field and, where
// stated, to skew-cyclic codes.  See docs/PRIOR_ART_AND_CREDITS.md.
// Second, independent exhaustive lower-bound check for a cyclic code over GF(9).
// Different method and different arithmetic from fable_cyclic_check_gf9.cpp (which walks positions
// and forces zeros). This one enumerates messages on an information set.
//
// Claim tested: the cyclic code of length n with generator g has no nonzero word of weight <= F.
//
// Method (cycle lemma). A word of weight <= F has a cyclic rotation in which, for every L, the
// first L symbols contain at most floor(F*L/n) nonzeros. A rotation of a codeword is a codeword,
// and the first k positions of a cyclic code are an information set. So it is enough to list every
// message whose support obeys that bound for L = 1..k, encode it, and test the total weight.
// Scalar multiples have equal weight, so the first nonzero message symbol is fixed to 1.
//
// Field: GF(9) = GF(3)[t]/(t^2 - t - 1) (= t^2 + 2t + 2, Magma's default). Digit = c0 + 3*c1 for
// the element c0 + c1*t. Here multiplication goes through discrete logarithms to the base t;
// parity vectors are stored as four bit planes (two per GF(3) coordinate).
//
// Build:  g++ -O3 -march=native -std=c++17 -pthread fable_cyclic_check_gf9_b.cpp -o fable_cyclic_check_gf9_b.exe
// Run:    fable_cyclic_check_gf9_b n F generator threads [all]
//         generator = digits 0..8, ascending powers of x
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

static int LOGT[9], EXPT[8];
static int add9(int a, int b) { return (a % 3 + b % 3) % 3 + 3 * ((a / 3 + b / 3) % 3); }
static int neg9(int a) { return (3 - a % 3) % 3 + 3 * ((3 - a / 3) % 3); }
static int mul9(int a, int b) { return (a && b) ? EXPT[(LOGT[a] + LOGT[b]) % 8] : 0; }
static int inv9(int a) { return EXPT[(8 - LOGT[a]) % 8]; }
static void init_field() {
    // powers of t: (c0 + c1 t) * t = c1 + (c0 + c1) t
    int c0 = 1, c1 = 0;
    for (int e = 0; e < 8; ++e) {
        EXPT[e] = c0 + 3 * c1;
        LOGT[c0 + 3 * c1] = e;
        int n0 = c1, n1 = (c0 + c1) % 3;
        c0 = n0; c1 = n1;
    }
    if (c0 != 1 || c1 != 0) { fprintf(stderr, "t is not of order 8\n"); exit(2); }
}

// planes: [0]=coordinate c0 equals 1, [1]=c0 equals 2, [2]=c1 equals 1, [3]=c1 equals 2
struct P { uint64_t b[4][2]; };
static inline void add3(uint64_t al, uint64_t ah, uint64_t bl, uint64_t bh, uint64_t& rl, uint64_t& rh) {
    uint64_t az = ~(al | ah), bz = ~(bl | bh);
    rl = (al & bz) | (az & bl) | (ah & bh);
    rh = (ah & bz) | (az & bh) | (al & bl);
}
static inline P padd(const P& a, const P& b) {
    P r;
    for (int w = 0; w < 2; ++w) {
        add3(a.b[0][w], a.b[1][w], b.b[0][w], b.b[1][w], r.b[0][w], r.b[1][w]);
        add3(a.b[2][w], a.b[3][w], b.b[2][w], b.b[3][w], r.b[2][w], r.b[3][w]);
    }
    return r;
}
static inline int pweight(const P& a) {
    return __builtin_popcountll(a.b[0][0] | a.b[1][0] | a.b[2][0] | a.b[3][0]) +
           __builtin_popcountll(a.b[0][1] | a.b[1][1] | a.b[2][1] | a.b[3][1]);
}

static int n, k, F;
static int cap[140];
static P row[128][9];
static std::vector<std::vector<int>> sysrows;
static std::atomic<uint64_t> total_nodes{0}, total_found{0};
static std::atomic<bool> stop_flag{false};
static bool count_all = false;
static std::mutex mu;
static std::vector<int> first_witness;

struct Ctx { uint64_t nodes = 0, found = 0; int coef[128]; };

static void report(Ctx& c) {
    ++c.found;
    std::lock_guard<std::mutex> lock(mu);
    if (first_witness.empty()) {
        first_witness.assign(n, 0);
        for (int i = 0; i < k; ++i)
            if (c.coef[i])
                for (int j = 0; j < n; ++j) first_witness[j] = add9(first_witness[j], mul9(c.coef[i], sysrows[i][j]));
    }
    if (!count_all) stop_flag.store(true);
}

// The message has w nonzeros, all at positions < start; p is the parity of that part.
static void rec(Ctx& c, int start, int w, const P& p) {
    const int w1 = w + 1;
    const bool last = (w1 == cap[k]);
    for (int i = start; i < k; ++i) {
        if (w1 > cap[i + 1]) continue;
        for (int a = 1; a < 9; ++a) {
            P q = padd(p, row[i][a]);
            ++c.nodes;
            if (w1 + pweight(q) <= F) { c.coef[i] = a; report(c); c.coef[i] = 0; }
            if (!last) { c.coef[i] = a; rec(c, i + 1, w1, q); c.coef[i] = 0; }
        }
        if (stop_flag.load(std::memory_order_relaxed)) return;
    }
}

int main(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "usage: fable_cyclic_check_gf9_b n F generator threads [all]\n"); return 2; }
    init_field();
    n = atoi(argv[1]); F = atoi(argv[2]);
    std::string gs = argv[3];
    int threads = atoi(argv[4]);
    count_all = argc > 5 && !strcmp(argv[5], "all");
    int deg = (int)gs.size() - 1;
    k = n - deg;
    if (n > 136 || k < 1 || k > 127 || deg > 128 || gs.back() == '0' || gs[0] == '0') { fprintf(stderr, "bad input\n"); return 2; }
    std::vector<int> g;
    for (char ch : gs) { if (ch < '0' || ch > '8') { fprintf(stderr, "bad digit\n"); return 2; } g.push_back(ch - '0'); }
    // g must divide x^n - 1
    std::vector<int> r(n + 1, 0); r[0] = neg9(1); r[n] = 1;
    for (int i = n; i >= deg; --i) {
        int f = mul9(r[i], inv9(g[deg]));
        if (f) for (int j = 0; j <= deg; ++j) r[i - deg + j] = add9(r[i - deg + j], neg9(mul9(f, g[j])));
    }
    for (int v : r) if (v) { fprintf(stderr, "generator does not divide x^n-1\n"); return 2; }
    // generator matrix reduced so that columns 0..k-1 are the identity
    sysrows.assign(k, std::vector<int>(n, 0));
    for (int i = 0; i < k; ++i) for (int j = 0; j <= deg; ++j) sysrows[i][i + j] = g[j];
    for (int c = 0; c < k; ++c) {
        int piv = c;
        while (piv < k && !sysrows[piv][c]) ++piv;
        if (piv == k) { fprintf(stderr, "first k columns are not an information set\n"); return 2; }
        std::swap(sysrows[piv], sysrows[c]);
        int f = inv9(sysrows[c][c]);
        for (int j = 0; j < n; ++j) sysrows[c][j] = mul9(f, sysrows[c][j]);
        for (int i = 0; i < k; ++i) if (i != c && sysrows[i][c]) {
            int a = neg9(sysrows[i][c]);
            for (int j = 0; j < n; ++j) sysrows[i][j] = add9(sysrows[i][j], mul9(a, sysrows[c][j]));
        }
    }
    for (int i = 0; i < k; ++i) for (int a = 1; a < 9; ++a) {
        P p; memset(&p, 0, sizeof p);
        for (int j = k; j < n; ++j) {
            int v = mul9(a, sysrows[i][j]);
            int pos = j - k;
            uint64_t bit = uint64_t(1) << (pos & 63);
            if (v % 3 == 1) p.b[0][pos >> 6] |= bit;
            if (v % 3 == 2) p.b[1][pos >> 6] |= bit;
            if (v / 3 == 1) p.b[2][pos >> 6] |= bit;
            if (v / 3 == 2) p.b[3][pos >> 6] |= bit;
        }
        row[i][a] = p;
    }
    for (int L = 0; L <= k; ++L) cap[L] = F * L / n;
    if (cap[k] < 1) { printf("n=%d k=%d F=%d: no message allowed, nothing to check\n", n, k, F); return 0; }
    struct Job { int i, j, b; };
    std::vector<Job> jobs;
    for (int i = 0; i < k; ++i) {
        if (1 > cap[i + 1]) continue;
        jobs.push_back({i, -1, 0});
        if (cap[k] >= 2)
            for (int j = i + 1; j < k; ++j)
                if (2 <= cap[j + 1]) for (int b = 1; b < 9; ++b) jobs.push_back({i, j, b});
    }
    std::atomic<size_t> next{0};
    auto worker = [&] {
        Ctx c; memset(c.coef, 0, sizeof c.coef);
        for (;;) {
            size_t id = next.fetch_add(1);
            if (id >= jobs.size() || stop_flag.load()) break;
            Job jb = jobs[id];
            P p = row[jb.i][1];
            c.coef[jb.i] = 1;
            if (jb.j < 0) {
                ++c.nodes;
                if (1 + pweight(p) <= F) report(c);
            } else {
                P q = padd(p, row[jb.j][jb.b]);
                c.coef[jb.j] = jb.b;
                ++c.nodes;
                if (2 + pweight(q) <= F) report(c);
                if (cap[k] >= 3) rec(c, jb.j + 1, 2, q);
                c.coef[jb.j] = 0;
            }
            c.coef[jb.i] = 0;
        }
        total_nodes += c.nodes; total_found += c.found;
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < threads; ++t) pool.emplace_back(worker);
    worker();
    for (auto& th : pool) th.join();
    printf("q=9 n=%d k=%d F=%d max_info_weight=%d messages_enumerated=%llu words_of_weight_le_F=%llu%s\n",
           n, k, F, cap[k], (unsigned long long)total_nodes.load(), (unsigned long long)total_found.load(),
           (stop_flag.load() && !count_all) ? " (stopped at first)" : "");
    if (!first_witness.empty()) {
        int w = 0; std::string s;
        for (int v : first_witness) { s += char('0' + v); w += v != 0; }
        printf("word weight=%d %s\n", w, s.c_str());
    } else {
        printf("RESULT: no word of weight <= %d, so d >= %d\n", F, F + 1);
    }
    return 0;
}
