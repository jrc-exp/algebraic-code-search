// Completely independent, dead-simple C verifier for records_verified.json.
// Zero shared code with Rust code_hunter: reads raw '0'/'1' generator matrix rows,
// checks exact GF(2) rank via Gaussian elimination, and exhaustively enumerates
// ALL 2^k - 1 nonzero codewords (naive Gray code, plain 64-bit popcount) to verify
// exact minimum distance d and exact multiplicity A_d!

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    uint64_t w[4];
} W256;

static inline int get_bit(W256 a, int b) {
    return (int)((a.w[b >> 6] >> (b & 63)) & 1ULL);
}
static inline void set_bit(W256 *a, int b) {
    a->w[b >> 6] |= (1ULL << (b & 63));
}
static inline W256 wxor(W256 a, W256 b) {
    W256 r;
    r.w[0] = a.w[0] ^ b.w[0];
    r.w[1] = a.w[1] ^ b.w[1];
    r.w[2] = a.w[2] ^ b.w[2];
    r.w[3] = a.w[3] ^ b.w[3];
    return r;
}
static inline int popcnt(W256 a) {
    return __builtin_popcountll(a.w[0]) + __builtin_popcountll(a.w[1])
         + __builtin_popcountll(a.w[2]) + __builtin_popcountll(a.w[3]);
}

static int gf2_rank(const W256 *rows, int k, int n) {
    W256 m[32];
    memcpy(m, rows, k * sizeof(W256));
    int r = 0;
    for (int col = 0; col < n && r < k; col++) {
        int piv = -1;
        for (int i = r; i < k; i++) {
            if (get_bit(m[i], col)) { piv = i; break; }
        }
        if (piv == -1) continue;
        W256 tmp = m[r]; m[r] = m[piv]; m[piv] = tmp;
        for (int i = r + 1; i < k; i++) {
            if (get_bit(m[i], col)) m[i] = wxor(m[i], m[r]);
        }
        r++;
    }
    return r;
}

static void verify_code(const W256 *rows, int k, int n, int exp_d, uint64_t exp_ad, int idx) {
    int rk = gf2_rank(rows, k, n);
    if (rk != k) {
        fprintf(stderr, "FAIL #%d [%d,%d]: rank=%d != k=%d\n", idx, n, k, rk, k);
        exit(1);
    }
    uint64_t total = 1ULL << k;
    W256 cur = {{0, 0, 0, 0}};
    int min_d = n + 1;
    uint64_t ad = 0;
    for (uint64_t step = 1; step < total; step++) {
        int bit = __builtin_ctzll(step);
        cur = wxor(cur, rows[bit]);
        int wt = popcnt(cur);
        if (wt < min_d) {
            min_d = wt;
            ad = 1;
        } else if (wt == min_d) {
            ad++;
        }
    }
    if (min_d != exp_d || ad != exp_ad) {
        fprintf(stderr, "MISMATCH #%d [%d,%d]: C got (d=%d, A_d=%llu), Rust claimed (d=%d, A_d=%llu)\n",
                idx, n, k, min_d, (unsigned long long)ad, exp_d, (unsigned long long)exp_ad);
        exit(1);
    }
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "/home/rcrawford/projects/personal/codes/records_verified.txt";
    FILE *fp = fopen(path, "r");
    if (!fp) { perror("fopen"); return 1; }
    int n, k, exp_d;
    unsigned long long exp_ad;
    char line[512];
    int count = 0;
    while (fscanf(fp, "%d %d %d %llu", &n, &k, &exp_d, &exp_ad) == 4) {
        W256 rows[32];
        memset(rows, 0, sizeof(rows));
        for (int i = 0; i < k; i++) {
            if (fscanf(fp, "%511s", line) != 1) { fprintf(stderr, "EOF\n"); return 1; }
            if ((int)strlen(line) != n) { fprintf(stderr, "len mismatch\n"); return 1; }
            for (int c = 0; c < n; c++) {
                if (line[c] == '1') set_bit(&rows[i], c);
            }
        }
        verify_code(rows, k, n, exp_d, (uint64_t)exp_ad, count);
        count++;
        printf("  C-VERIFIED #%2d: [%3d, %2d, %3d] rank=%2d A_d=%llu PASS!\n",
               count, n, k, exp_d, k, exp_ad);
        fflush(stdout);
    }
    fclose(fp);
    printf("\nALL %d CODES INDEPENDENTLY VERIFIED BY STANDALONE C ENUMERATOR (0 MISMATCHES)!\n", count);
    return 0;
}
