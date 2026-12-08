// Completely independent, zero-shared-code C verifier for GF(4) linear codes!
// Reads raw '0'/'1'/'2'/'3' generator matrix rows (0=0, 1=1, 2=w, 3=w^2=w+1),
// checks exact GF(4) rank via Gaussian elimination, and exhaustively enumerates
// ALL 4^k - 1 nonzero codewords (naive Gray code over 2k F_2 basis rows) to verify
// exact minimum distance d and exact multiplicity A_d!

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

static const uint8_t GF4_MUL[4][4] = {
    {0, 0, 0, 0},
    {0, 1, 2, 3},
    {0, 2, 3, 1},
    {0, 3, 1, 2}
};
static const uint8_t GF4_INV[4] = {0, 1, 3, 2};

typedef struct {
    uint64_t lo[4];
    uint64_t hi[4];
} W256x4;

static inline uint8_t get_sym(W256x4 a, int pos) {
    int w = pos >> 6, b = pos & 63;
    return (uint8_t)(((a.lo[w] >> b) & 1ULL) | (((a.hi[w] >> b) & 1ULL) << 1));
}
static inline void set_sym(W256x4 *a, int pos, uint8_t c) {
    int w = pos >> 6, b = pos & 63;
    uint64_t mask = ~(1ULL << b);
    a->lo[w] = (a->lo[w] & mask) | (((uint64_t)(c & 1)) << b);
    a->hi[w] = (a->hi[w] & mask) | (((uint64_t)((c >> 1) & 1)) << b);
}
static inline W256x4 wadd(W256x4 a, W256x4 b) {
    W256x4 r;
    for (int i = 0; i < 4; i++) { r.lo[i] = a.lo[i] ^ b.lo[i]; r.hi[i] = a.hi[i] ^ b.hi[i]; }
    return r;
}
static inline W256x4 wscale(W256x4 a, uint8_t c) {
    W256x4 r;
    memset(&r, 0, sizeof(r));
    if (c == 0) return r;
    if (c == 1) return a;
    if (c == 2) {
        for (int i = 0; i < 4; i++) { r.lo[i] = a.hi[i]; r.hi[i] = a.lo[i] ^ a.hi[i]; }
        return r;
    }
    for (int i = 0; i < 4; i++) { r.lo[i] = a.lo[i] ^ a.hi[i]; r.hi[i] = a.lo[i]; }
    return r;
}
static inline int weight4(W256x4 a) {
    return __builtin_popcountll(a.lo[0] | a.hi[0])
         + __builtin_popcountll(a.lo[1] | a.hi[1])
         + __builtin_popcountll(a.lo[2] | a.hi[2])
         + __builtin_popcountll(a.lo[3] | a.hi[3]);
}

static int gf4_rank(const W256x4 *rows, int k, int n) {
    W256x4 m[16];
    memcpy(m, rows, k * sizeof(W256x4));
    int r = 0;
    for (int col = 0; col < n && r < k; col++) {
        int piv = -1;
        for (int i = r; i < k; i++) {
            if (get_sym(m[i], col) != 0) { piv = i; break; }
        }
        if (piv == -1) continue;
        W256x4 tmp = m[r]; m[r] = m[piv]; m[piv] = tmp;
        m[r] = wscale(m[r], GF4_INV[get_sym(m[r], col)]);
        for (int i = r + 1; i < k; i++) {
            uint8_t c = get_sym(m[i], col);
            if (c != 0) m[i] = wadd(m[i], wscale(m[r], c));
        }
        r++;
    }
    return r;
}

static void verify_code4(const W256x4 *rows, int k, int n, int exp_d, uint64_t exp_ad, int idx) {
    int rk = gf4_rank(rows, k, n);
    if (rk != k) {
        fprintf(stderr, "FAIL #%d [%d,%d]_4: rank=%d != k=%d\n", idx, n, k, rk, k);
        exit(1);
    }
    W256x4 basis[32];
    for (int i = 0; i < k; i++) {
        basis[2 * i] = rows[i];
        basis[2 * i + 1] = wscale(rows[i], 2);
    }
    uint64_t total = 1ULL << (2 * k);
    W256x4 cur;
    memset(&cur, 0, sizeof(cur));
    int min_d = n + 1;
    uint64_t ad = 0;
    for (uint64_t step = 1; step < total; step++) {
        int bit = __builtin_ctzll(step);
        cur = wadd(cur, basis[bit]);
        int wt = weight4(cur);
        if (wt < min_d) { min_d = wt; ad = 1; }
        else if (wt == min_d) { ad++; }
    }
    if (min_d != exp_d || ad != exp_ad) {
        fprintf(stderr, "MISMATCH #%d [%d,%d]_4: C got (d=%d, A_d=%llu), Rust claimed (d=%d, A_d=%llu)\n",
                idx, n, k, min_d, (unsigned long long)ad, exp_d, (unsigned long long)exp_ad);
        exit(1);
    }
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "records_gf4_verified.txt";
    FILE *fp = fopen(path, "r");
    if (!fp) { perror("fopen"); return 1; }
    int n, k, exp_d;
    unsigned long long exp_ad;
    char line[512];
    int count = 0;
    while (fscanf(fp, "%d %d %d %llu", &n, &k, &exp_d, &exp_ad) == 4) {
        W256x4 rows[16];
        memset(rows, 0, sizeof(rows));
        for (int i = 0; i < k; i++) {
            if (fscanf(fp, "%511s", line) != 1) { fprintf(stderr, "EOF\n"); return 1; }
            if ((int)strlen(line) != n) { fprintf(stderr, "len mismatch\n"); return 1; }
            for (int c = 0; c < n; c++) {
                uint8_t sym = (uint8_t)(line[c] - '0');
                if (sym > 3) { fprintf(stderr, "bad sym\n"); return 1; }
                set_sym(&rows[i], c, sym);
            }
        }
        verify_code4(rows, k, n, exp_d, (uint64_t)exp_ad, count);
        count++;
        printf("  C-VERIFIED GF(4) #%2d: [%3d, %2d, %3d]_4 rank=%2d A_d=%llu PASS!\n",
               count, n, k, exp_d, k, exp_ad);
        fflush(stdout);
    }
    fclose(fp);
    printf("\nALL %d GF(4) CODES INDEPENDENTLY VERIFIED BY STANDALONE C ENUMERATOR (0 MISMATCHES)!\n", count);
    return 0;
}
