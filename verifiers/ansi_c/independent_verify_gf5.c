/*
 * Completely independent ANSI C verifier for GF(5)-linear codes.
 * Reads records_gf5_*.txt (n k d A_d followed by k rows of digits 0..4),
 * verifies GF(5) rank == k, and performs exhaustive projective (5^k - 1)/4
 * minimum-distance & A_d verification!
 * Compile with: gcc -O2 independent_verify_gf5.c -o independent_verify_gf5.exe
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

static const uint8_t INV5[5] = {0, 1, 3, 2, 4};

typedef struct {
    uint8_t v[136];
} Word5;

static Word5 w_add(const Word5 *a, const Word5 *b, int n) {
    Word5 r;
    for (int i = 0; i < n; i++) {
        uint8_t s = a->v[i] + b->v[i];
        r.v[i] = (s >= 5) ? (s - 5) : s;
    }
    return r;
}

static Word5 w_scale(const Word5 *a, uint8_t c, int n) {
    Word5 r;
    for (int i = 0; i < n; i++) r.v[i] = (a->v[i] * c) % 5;
    return r;
}

static int w_weight(const Word5 *a, int n) {
    int w = 0;
    for (int i = 0; i < n; i++) if (a->v[i] != 0) w++;
    return w;
}

static int gf5_rank(Word5 *rows, int k, int n) {
    Word5 mat[20];
    for (int i = 0; i < k; i++) mat[i] = rows[i];
    int r = 0;
    for (int col = 0; col < n && r < k; col++) {
        int piv = -1;
        for (int i = r; i < k; i++) {
            if (mat[i].v[col] != 0) { piv = i; break; }
        }
        if (piv < 0) continue;
        Word5 tmp = mat[r]; mat[r] = mat[piv]; mat[piv] = tmp;
        uint8_t inv = INV5[mat[r].v[col]];
        if (inv != 1) mat[r] = w_scale(&mat[r], inv, n);
        for (int i = r + 1; i < k; i++) {
            uint8_t ci = mat[i].v[col];
            if (ci != 0) {
                Word5 sub = w_scale(&mat[r], (5 - ci) % 5, n);
                mat[i] = w_add(&mat[i], &sub, n);
            }
        }
        r++;
    }
    return r;
}

static Word5 g_rmul[16][5];
static int g_k, g_n;
static uint64_t g_hist[140];

static void dfs5(int idx, Word5 cur) {
    if (idx == g_k) {
        g_hist[w_weight(&cur, g_n)]++;
        return;
    }
    dfs5(idx + 1, cur);
    for (int c = 1; c < 5; c++) {
        Word5 nxt = w_add(&cur, &g_rmul[idx][c], g_n);
        dfs5(idx + 1, nxt);
    }
}

int main(int argc, char **argv) {
    const char *path = (argc > 1) ? argv[1] : "records_gf5_verified.txt";
    FILE *fp = fopen(path, "r");
    if (!fp) {
        fprintf(stderr, "Cannot open %s\n", path);
        return 1;
    }
    int n, k, d_claim;
    unsigned long long ad_claim;
    int total = 0, mismatches = 0;
    while (fscanf(fp, "%d %d %d %llu", &n, &k, &d_claim, &ad_claim) == 4) {
        Word5 rows[16];
        memset(rows, 0, sizeof(rows));
        char buf[256];
        for (int i = 0; i < k; i++) {
            if (fscanf(fp, "%255s", buf) != 1) return 2;
            for (int c = 0; c < n; c++) rows[i].v[c] = (uint8_t)(buf[c] - '0');
        }
        total++;
        int rk = gf5_rank(rows, k, n);
        if (rk != k) {
            printf("MISMATCH [%d, %d, %d]_5: rank=%d != k\n", n, k, d_claim, rk);
            mismatches++;
            continue;
        }
        g_k = k; g_n = n;
        for (int i = 0; i < k; i++) {
            memset(&g_rmul[i][0], 0, sizeof(Word5));
            g_rmul[i][1] = rows[i];
            for (int c = 2; c < 5; c++) g_rmul[i][c] = w_scale(&rows[i], (uint8_t)c, n);
        }
        memset(g_hist, 0, sizeof(g_hist));
        for (int first = 0; first < k; first++) {
            dfs5(first + 1, g_rmul[first][1]);
        }
        int d_exact = 0;
        uint64_t ad_exact = 0;
        for (int w = 1; w <= n; w++) {
            if (g_hist[w] > 0) { d_exact = w; ad_exact = g_hist[w] * 4ULL; break; }
        }
        if (d_exact == d_claim && ad_exact == ad_claim) {
            printf("  VERIFIED GF(5) [%3d, %2d, %3d]_5  A_d=%llu  (rank=%d OK)\n", n, k, d_exact, (unsigned long long)ad_exact, rk);
        } else {
            printf("  MISMATCH GF(5) [%3d, %2d]: claimed (%d, %llu), exact (%d, %llu)\n",
                   n, k, d_claim, ad_claim, d_exact, (unsigned long long)ad_exact);
            mismatches++;
        }
    }
    fclose(fp);
    printf("\nSUMMARY (%s): %d codes checked, %d MISMATCHES.\n", path, total, mismatches);
    return mismatches ? 1 : 0;
}
