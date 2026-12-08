// Completely independent, zero-shared-code C verifier for GF(3) linear codes!
// Reads raw '0'/'1'/'2' generator matrix rows, checks exact GF(3) rank via Gaussian elimination,
// and exhaustively enumerates ALL 3^k - 1 nonzero codewords (naive recursive ternary loop)
// to verify exact minimum distance d and exact multiplicity A_d!

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    uint64_t p1[4];
    uint64_t p2[4];
} W256x3;

static inline uint8_t get_sym(W256x3 a, int pos) {
    int w = pos >> 6, b = pos & 63;
    if ((a.p1[w] >> b) & 1ULL) return 1;
    if ((a.p2[w] >> b) & 1ULL) return 2;
    return 0;
}
static inline void set_sym(W256x3 *a, int pos, uint8_t c) {
    int w = pos >> 6, b = pos & 63;
    uint64_t mask = ~(1ULL << b);
    a->p1[w] &= mask;
    a->p2[w] &= mask;
    if (c == 1) a->p1[w] |= (1ULL << b);
    else if (c == 2) a->p2[w] |= (1ULL << b);
}
static inline W256x3 wadd(W256x3 a, W256x3 b) {
    W256x3 r;
    for (int i = 0; i < 4; i++) {
        uint64_t a0 = ~(a.p1[i] | a.p2[i]);
        uint64_t b0 = ~(b.p1[i] | b.p2[i]);
        r.p1[i] = (a.p1[i] & b0) | (a0 & b.p1[i]) | (a.p2[i] & b.p2[i]);
        r.p2[i] = (a.p2[i] & b0) | (a0 & b.p2[i]) | (a.p1[i] & b.p1[i]);
    }
    return r;
}
static inline W256x3 wneg(W256x3 a) {
    W256x3 r;
    for (int i = 0; i < 4; i++) { r.p1[i] = a.p2[i]; r.p2[i] = a.p1[i]; }
    return r;
}
static inline int weight3(W256x3 a) {
    return __builtin_popcountll(a.p1[0] | a.p2[0])
         + __builtin_popcountll(a.p1[1] | a.p2[1])
         + __builtin_popcountll(a.p1[2] | a.p2[2])
         + __builtin_popcountll(a.p1[3] | a.p2[3]);
}

static int gf3_rank(const W256x3 *rows, int k, int n) {
    W256x3 m[20];
    memcpy(m, rows, k * sizeof(W256x3));
    int r = 0;
    for (int col = 0; col < n && r < k; col++) {
        int piv = -1;
        for (int i = r; i < k; i++) {
            if (get_sym(m[i], col) != 0) { piv = i; break; }
        }
        if (piv == -1) continue;
        W256x3 tmp = m[r]; m[r] = m[piv]; m[piv] = tmp;
        if (get_sym(m[r], col) == 2) m[r] = wneg(m[r]);
        for (int i = r + 1; i < k; i++) {
            uint8_t c = get_sym(m[i], col);
            if (c == 1) m[i] = wadd(m[i], wneg(m[r]));
            else if (c == 2) m[i] = wadd(m[i], m[r]);
        }
        r++;
    }
    return r;
}

static int g_min_d;
static uint64_t g_ad;
static W256x3 g_rows[20];
static W256x3 g_neg_rows[20];
static int g_k;

static void dfs3(int idx, W256x3 cur, int nonzero) {
    if (idx == g_k) {
        if (!nonzero) return;
        int w = weight3(cur);
        if (w < g_min_d) { g_min_d = w; g_ad = 1; }
        else if (w == g_min_d) { g_ad++; }
        return;
    }
    dfs3(idx + 1, cur, nonzero);
    dfs3(idx + 1, wadd(cur, g_rows[idx]), 1);
    dfs3(idx + 1, wadd(cur, g_neg_rows[idx]), 1);
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "records_gf3_verified.txt";
    FILE *fp = fopen(path, "r");
    if (!fp) { perror("fopen"); return 1; }
    int n, k, exp_d;
    unsigned long long exp_ad;
    char line[512];
    int count = 0;
    while (fscanf(fp, "%d %d %d %llu", &n, &k, &exp_d, &exp_ad) == 4) {
        memset(g_rows, 0, sizeof(g_rows));
        for (int i = 0; i < k; i++) {
            if (fscanf(fp, "%511s", line) != 1) { fprintf(stderr, "EOF\n"); return 1; }
            if ((int)strlen(line) != n) { fprintf(stderr, "len mismatch\n"); return 1; }
            for (int c = 0; c < n; c++) {
                uint8_t sym = (uint8_t)(line[c] - '0');
                if (sym > 2) { fprintf(stderr, "bad sym\n"); return 1; }
                set_sym(&g_rows[i], c, sym);
            }
            g_neg_rows[i] = wneg(g_rows[i]);
        }
        int rk = gf3_rank(g_rows, k, n);
        if (rk != k) {
            fprintf(stderr, "FAIL #%d [%d,%d]_3: rank=%d != k=%d\n", count, n, k, rk, k);
            return 1;
        }
        g_k = k;
        g_min_d = n + 1;
        g_ad = 0;
        W256x3 zero;
        memset(&zero, 0, sizeof(zero));
        dfs3(0, zero, 0);
        if (g_min_d != exp_d || g_ad != (uint64_t)exp_ad) {
            fprintf(stderr, "MISMATCH #%d [%d,%d]_3: C got (d=%d, A_d=%llu), Rust claimed (d=%d, A_d=%llu)\n",
                    count, n, k, g_min_d, (unsigned long long)g_ad, exp_d, exp_ad);
            return 1;
        }
        count++;
        printf("  C-VERIFIED GF(3) #%2d: [%3d, %2d, %3d]_3 rank=%2d A_d=%llu PASS!\n",
               count, n, k, exp_d, k, exp_ad);
        fflush(stdout);
    }
    fclose(fp);
    printf("\nALL %d GF(3) CODES INDEPENDENTLY VERIFIED BY STANDALONE C ENUMERATOR (0 MISMATCHES)!\n", count);
    return 0;
}
