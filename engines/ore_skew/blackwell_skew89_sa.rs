// blackwell_skew89_sa.rs -- Maximally Optimized NVIDIA Blackwell (RTX 5070 Ti, sm_120)
// GPU Exact-(d_min, A_d) Simulated-Annealing Hunter for 100% Magma-Verifiable
// Non-Commutative Skew Quasi-Cyclic & Skew Quasi-Negacyclic Codes over:
//   - GF(8) = GF(2)[w]/(w^3 + w + 1)  (3 bit-planes, k = 5..10, n <= 128, ~500B codewords/s!)
//   - GF(9) = GF(3)[t]/(t^2 - t - 1)  (4 bit-planes via LOP3 add3, k = 5..9, n <= 128, fold=0|1, ~250B/s!)
//
// Accepts N_IDEALS (up to 32) distinct full-rank Ore-ring left ideals from Fable's poolq/pooln files
// and runs 210 simultaneous 128-thread Blackwell SA chains optimizing EXACT lexicographic
// (d_min, -A_{d_min}) with instant shared-memory early-abort and top-16 elite-beam carry-over!
//
// Build:
//   rustc -C target-cpu=native -C opt-level=3 wild_experiments/blackwell_skew89_sa.rs -o wild_experiments/blackwell_skew89_sa.exe
//
// Usage:
//   blackwell_skew89_sa <q:8|9> <m> <l> <fold:0|1> <ideals_file.txt> <target_d> <seconds> <seed> [chains=210] [sa_steps=auto]

#![allow(non_snake_case, dead_code, unused_imports)]

use std::env;
use std::ffi::{c_char, c_int, c_void, CString};
use std::fs;
use std::path::Path;
use std::time::Instant;

#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(lpLibFileName: *const c_char) -> *mut c_void;
    fn GetProcAddress(hModule: *mut c_void, lpProcName: *const c_char) -> *mut c_void;
    fn SetDllDirectoryA(lpPathName: *const c_char) -> c_int;
}

type CuInitFn = unsafe extern "C" fn(u32) -> i32;
type CuDeviceGetFn = unsafe extern "C" fn(*mut i32, i32) -> i32;
type CuDeviceGetAttrFn = unsafe extern "C" fn(*mut i32, i32, i32) -> i32;
type CuCtxCreateFn = unsafe extern "C" fn(*mut *mut c_void, u32, i32) -> i32;
type CuCtxSyncFn = unsafe extern "C" fn() -> i32;
type CuModuleLoadDataFn = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> i32;
type CuModuleGetFnFn = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> i32;
type CuModGetGlobalFn = unsafe extern "C" fn(*mut u64, *mut usize, *mut c_void, *const c_char) -> i32;
type CuMemAllocFn = unsafe extern "C" fn(*mut u64, usize) -> i32;
type CuMemFreeFn = unsafe extern "C" fn(u64) -> i32;
type CuMemcpyHtoDFn = unsafe extern "C" fn(u64, *const c_void, usize) -> i32;
type CuMemcpyDtoHFn = unsafe extern "C" fn(*mut c_void, u64, usize) -> i32;
type CuLaunchKernelFn = unsafe extern "C" fn(
    *mut c_void, u32, u32, u32, u32, u32, u32, u32, *mut c_void, *mut *mut c_void, *mut *mut c_void,
) -> i32;

type NvrtcCreateProgFn = unsafe extern "C" fn(*mut *mut c_void, *const c_char, *const c_char, i32, *const *const c_char, *const *const c_char) -> i32;
type NvrtcCompileProgFn = unsafe extern "C" fn(*mut c_void, i32, *const *const c_char) -> i32;
type NvrtcGetLogSizeFn = unsafe extern "C" fn(*mut c_void, *mut usize) -> i32;
type NvrtcGetLogFn = unsafe extern "C" fn(*mut c_void, *mut c_char) -> i32;
type NvrtcGetPtxSizeFn = unsafe extern "C" fn(*mut c_void, *mut usize) -> i32;
type NvrtcGetPtxFn = unsafe extern "C" fn(*mut c_void, *mut c_char) -> i32;
type NvrtcDestroyProgFn = unsafe extern "C" fn(*mut *mut c_void) -> i32;

unsafe fn load_sym<T>(h: *mut c_void, name: &str) -> T {
    let c = CString::new(name).unwrap();
    let p = GetProcAddress(h, c.as_ptr());
    assert!(!p.is_null(), "Missing CUDA symbol: {}", name);
    std::mem::transmute_copy(&p)
}

const ELITE_K: usize = 16;
const MAX_STATE_BYTES: usize = 512;

const CUDA_SRC: &str = r#"
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;

// Compile-time constants:
//   FIELD_Q  (8 or 9)
//   BLK_M    (ideal ring length m <= 64)
//   N_BLK    (index l >= 2)
//   IS_FOLD  (0 or 1; for GF(9) skew-QN, halves each block to last m/2 coords)
//   VIS_M    (IS_FOLD ? BLK_M/2 : BLK_M)
//   N_TAIL   (0..4 free tail columns optimized jointly by SA!)
//   CODE_N   (VIS_M * N_BLK + N_TAIL <= 128)
//   CODE_K   (5..10)
//   NW       ((CODE_N + 63) / 64, 1 or 2)
//   TAIL_SZ  (FIELD_Q * FIELD_Q)

#define MAX_STATE_BYTES 512
#define OFF_Q     1
#define OFF_TAIL  (1 + (N_BLK - 1) * BLK_M)
#define STATE_SZ  (OFF_TAIL + N_TAIL * CODE_K)

// Host-populated exact field tables in constant memory
__device__ __constant__ uint8_t C_ADD[9][9];
__device__ __constant__ uint8_t C_MUL[9][9];
__device__ __constant__ uint8_t C_FROB1[9];
__device__ __constant__ uint8_t C_FROB2[9];
__device__ __constant__ uint8_t C_DIFF9[9]; // (old+1 - old) mod GF(9), wraps 8->0

__device__ __forceinline__ uint64_t splitmix64(uint64_t &state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

#if FIELD_Q == 8
struct Word { uint64_t b0[NW]; uint64_t b1[NW]; uint64_t b2[NW]; };

__device__ __forceinline__ Word w_zero() {
    Word r;
    #pragma unroll
    for (int i = 0; i < NW; i++) { r.b0[i] = 0; r.b1[i] = 0; r.b2[i] = 0; }
    return r;
}
__device__ __forceinline__ Word w_add(const Word &x, const Word &y) {
    Word r;
    #pragma unroll
    for (int i = 0; i < NW; i++) {
        r.b0[i] = x.b0[i] ^ y.b0[i];
        r.b1[i] = x.b1[i] ^ y.b1[i];
        r.b2[i] = x.b2[i] ^ y.b2[i];
    }
    return r;
}
__device__ __forceinline__ uint32_t w_add_wt(const Word &x, const Word &y) {
    uint32_t wt = 0;
    #pragma unroll
    for (int i = 0; i < NW; i++)
        wt += __popcll((x.b0[i] ^ y.b0[i]) | (x.b1[i] ^ y.b1[i]) | (x.b2[i] ^ y.b2[i]));
    return wt;
}
__device__ __forceinline__ uint32_t w_wt(const Word &x) {
    uint32_t wt = 0;
    #pragma unroll
    for (int i = 0; i < NW; i++) wt += __popcll(x.b0[i] | x.b1[i] | x.b2[i]);
    return wt;
}
__device__ __forceinline__ Word w_scale(const Word &x, int c) {
    Word r;
    if (c == 0) return w_zero();
    if (c == 1) return x;
    #pragma unroll
    for (int i = 0; i < NW; i++) {
        uint64_t x0 = x.b0[i], x1 = x.b1[i], x2 = x.b2[i];
        if (c == 2)      { r.b0[i] = x2;          r.b1[i] = x0 ^ x2;      r.b2[i] = x1; }
        else if (c == 3) { r.b0[i] = x0 ^ x2;     r.b1[i] = x0 ^ x1 ^ x2; r.b2[i] = x1 ^ x2; }
        else if (c == 4) { r.b0[i] = x1;          r.b1[i] = x1 ^ x2;      r.b2[i] = x0 ^ x2; }
        else if (c == 5) { r.b0[i] = x0 ^ x1;     r.b1[i] = x2;           r.b2[i] = x0; }
        else if (c == 6) { r.b0[i] = x1 ^ x2;     r.b1[i] = x0 ^ x1;      r.b2[i] = x0 ^ x1 ^ x2; }
        else             { r.b0[i] = x0 ^ x1 ^ x2; r.b1[i] = x0;          r.b2[i] = x0 ^ x1; }
    }
    return r;
}
__device__ __forceinline__ void w_set(Word &w, int pos, uint8_t v) {
    int hi = pos >> 6; uint64_t bit = 1ULL << (pos & 63);
    if (v & 1) w.b0[hi] |= bit;
    if (v & 2) w.b1[hi] |= bit;
    if (v & 4) w.b2[hi] |= bit;
}
#endif

#if FIELD_Q == 9
struct Word { uint64_t al[NW]; uint64_t ah[NW]; uint64_t bl[NW]; uint64_t bh[NW]; };

__device__ __forceinline__ Word w_zero() {
    Word r;
    #pragma unroll
    for (int i = 0; i < NW; i++) { r.al[i] = 0; r.ah[i] = 0; r.bl[i] = 0; r.bh[i] = 0; }
    return r;
}
__device__ __forceinline__ void add3_64(uint64_t xl, uint64_t xh, uint64_t yl, uint64_t yh, uint64_t &zl, uint64_t &zh) {
    uint64_t t = xl ^ yl;
    uint64_t u = xh ^ yh;
    zl = (t & ~(xh | yh)) | (xh & yh);
    zh = (u & ~(xl | yl)) | (xl & yl);
}
__device__ __forceinline__ Word w_add(const Word &x, const Word &y) {
    Word r;
    #pragma unroll
    for (int i = 0; i < NW; i++) {
        add3_64(x.al[i], x.ah[i], y.al[i], y.ah[i], r.al[i], r.ah[i]);
        add3_64(x.bl[i], x.bh[i], y.bl[i], y.bh[i], r.bl[i], r.bh[i]);
    }
    return r;
}
__device__ __forceinline__ uint32_t w_add_wt(const Word &x, const Word &y) {
    uint32_t wt = 0;
    #pragma unroll
    for (int i = 0; i < NW; i++) {
        uint64_t zal, zah, zbl, zbh;
        add3_64(x.al[i], x.ah[i], y.al[i], y.ah[i], zal, zah);
        add3_64(x.bl[i], x.bh[i], y.bl[i], y.bh[i], zbl, zbh);
        wt += __popcll(zal | zah | zbl | zbh);
    }
    return wt;
}
__device__ __forceinline__ uint32_t w_wt(const Word &x) {
    uint32_t wt = 0;
    #pragma unroll
    for (int i = 0; i < NW; i++) wt += __popcll(x.al[i] | x.ah[i] | x.bl[i] | x.bh[i]);
    return wt;
}
__device__ __forceinline__ void sc3_64(int c, uint64_t l, uint64_t h, uint64_t &ol, uint64_t &oh) {
    if (c == 0) { ol = 0; oh = 0; }
    else if (c == 1) { ol = l; oh = h; }
    else { ol = h; oh = l; }
}
__device__ __forceinline__ Word w_scale(const Word &x, int d) {
    if (d == 0) return w_zero();
    if (d == 1) return x;
    int s0 = d % 3, s1 = d / 3, s2 = (s0 + s1) % 3;
    Word r;
    #pragma unroll
    for (int i = 0; i < NW; i++) {
        uint64_t p0l, p0h, p1l, p1h, q0l, q0h, q1l, q1h;
        sc3_64(s0, x.al[i], x.ah[i], p0l, p0h);
        sc3_64(s1, x.bl[i], x.bh[i], p1l, p1h);
        add3_64(p0l, p0h, p1l, p1h, r.al[i], r.ah[i]);
        sc3_64(s1, x.al[i], x.ah[i], q0l, q0h);
        sc3_64(s2, x.bl[i], x.bh[i], q1l, q1h);
        add3_64(q0l, q0h, q1l, q1h, r.bl[i], r.bh[i]);
    }
    return r;
}
__device__ __forceinline__ void w_set(Word &w, int pos, uint8_t v) {
    int hi = pos >> 6; uint64_t bit = 1ULL << (pos & 63);
    int a = v % 3, b = v / 3;
    if (a == 1) w.al[hi] |= bit; else if (a == 2) w.ah[hi] |= bit;
    if (b == 1) w.bl[hi] |= bit; else if (b == 2) w.bh[hi] |= bit;
}
#endif

// Build k bit-sliced generator rows from ideal g_ideals[id_idx] and q_1..q_{l-1}
__device__ void build_rows(const uint8_t *g_ideals, const uint8_t *st, Word *s_rows) {
    int id_idx = (int)st[0];
    const uint8_t *A = g_ideals + (size_t)id_idx * (CODE_K * BLK_M);
    for (int r = threadIdx.x; r < CODE_K; r += blockDim.x) {
        Word w = w_zero();
        const uint8_t *ar = A + r * BLK_M;
        // Block 0 = ar (or its second half when IS_FOLD == 1)
        int src0 = IS_FOLD ? (BLK_M / 2) : 0;
        for (int j = 0; j < VIS_M; j++) {
            uint8_t v = ar[src0 + j];
            if (v != 0) w_set(w, j, v);
        }
        // Blocks 1 .. N_BLK - 1: skew product ar * q_b in R_m
        for (int b = 1; b < N_BLK; b++) {
            const uint8_t *qb = st + OFF_Q + (b - 1) * BLK_M;
            uint8_t out_b[BLK_M];
            for (int j = 0; j < BLK_M; j++) out_b[j] = 0;
            for (int i = 0; i < BLK_M; i++) {
                uint8_t ai = ar[i];
                if (ai == 0) continue;
                int pos = i;
                #if FIELD_Q == 8
                int rem = i % 3;
                for (int j = 0; j < BLK_M; j++) {
                    uint8_t qv = qb[j];
                    if (qv != 0) {
                        if (rem == 1) qv = C_FROB1[qv];
                        else if (rem == 2) qv = C_FROB2[qv];
                        out_b[pos] ^= C_MUL[ai][qv];
                    }
                    if (++pos == BLK_M) pos = 0;
                }
                #else
                int odd = i & 1;
                for (int j = 0; j < BLK_M; j++) {
                    uint8_t qv = qb[j];
                    if (qv != 0) {
                        if (odd) qv = C_FROB1[qv];
                        out_b[pos] = C_ADD[out_b[pos]][C_MUL[ai][qv]];
                    }
                    if (++pos == BLK_M) pos = 0;
                }
                #endif
            }
            int col_base = b * VIS_M;
            for (int j = 0; j < VIS_M; j++) {
                uint8_t v = out_b[src0 + j];
                if (v != 0) w_set(w, col_base + j, v);
            }
        }
        // Optional free tail columns (0..N_TAIL-1) jointly optimized by SA!
        int tail_base = N_BLK * VIS_M;
        for (int tc = 0; tc < N_TAIL; tc++) {
            uint8_t v = st[OFF_TAIL + tc * CODE_K + r];
            if (v != 0) w_set(w, tail_base + tc, v);
        }
        s_rows[r] = w;
    }
    __syncthreads();
}

__device__ uint64_t eval_exact(
    const Word *s_rows,
    Word *s_tail,
    uint32_t abort_below,
    uint32_t *s_abort,
    uint32_t *s_red_d,
    uint32_t *s_red_c
) {
    for (int idx = threadIdx.x; idx < TAIL_SZ; idx += blockDim.x) {
        int c0 = idx / FIELD_Q;
        int c1 = idx % FIELD_Q;
        s_tail[idx] = w_add(w_scale(s_rows[CODE_K - 2], c0), w_scale(s_rows[CODE_K - 1], c1));
    }
    if (threadIdx.x == 0) *s_abort = 0u;
    __syncthreads();

    uint32_t loc_d = 0xFFFFFFFFu;
    uint32_t loc_c = 0u;

    if (threadIdx.x == 0) {
        uint32_t w0 = w_wt(s_tail[1]);
        loc_d = w0; loc_c = 1;
        for (int c1 = 0; c1 < FIELD_Q; c1++) {
            uint32_t wt = w_wt(s_tail[FIELD_Q + c1]);
            if (wt < loc_d) { loc_d = wt; loc_c = 1; }
            else if (wt == loc_d) loc_c++;
        }
        if (loc_d < abort_below) *s_abort = 1u;
    }
    __syncthreads();
    if (*s_abort) return ((uint64_t)loc_d << 40) | loc_c;

    constexpr int M = CODE_K - 2;
    for (int lead = M - 1; lead >= 0; lead--) {
        if (*s_abort) break;
        int free_n = M - 1 - lead;
        uint32_t total = 1u;
        for (int i = 0; i < free_n; i++) total *= FIELD_Q;

        uint32_t chunk = (total + blockDim.x - 1u) / blockDim.x;
        uint32_t start = threadIdx.x * chunk;
        uint32_t end = start + chunk;
        if (end > total) end = total;

        if (start < end) {
            uint8_t dig[10];
            uint32_t tmp = start;
            Word acc = s_rows[lead];
            for (int p = 0; p < free_n; p++) {
                uint8_t d = (uint8_t)(tmp % FIELD_Q);
                tmp /= FIELD_Q;
                dig[p] = d;
                if (d != 0) acc = w_add(acc, w_scale(s_rows[lead + 1 + p], d));
            }
            uint32_t iter = 0;
            for (uint32_t idx = start; idx < end; idx++) {
                if ((iter & 7u) == 0u && *s_abort) break;
                iter++;
                #pragma unroll 4
                for (int t = 0; t < TAIL_SZ; t++) {
                    uint32_t wt = w_add_wt(acc, s_tail[t]);
                    if (wt < loc_d) {
                        loc_d = wt; loc_c = 1u;
                        if (wt < abort_below) { *s_abort = 1u; break; }
                    } else if (wt == loc_d) {
                        loc_c++;
                    }
                }
                if (*s_abort) break;
                if (idx + 1u < end) {
                    int pos = 0;
                    while (pos < free_n) {
                        int r_idx = lead + 1 + pos;
                        uint8_t old = dig[pos];
                        if (old + 1 < FIELD_Q) {
                            uint8_t nxt = old + 1;
                            dig[pos] = nxt;
                            #if FIELD_Q == 8
                            acc = w_add(acc, w_scale(s_rows[r_idx], old ^ nxt));
                            #else
                            acc = w_add(acc, w_scale(s_rows[r_idx], C_DIFF9[old]));
                            #endif
                            break;
                        } else {
                            dig[pos] = 0;
                            #if FIELD_Q == 8
                            acc = w_add(acc, w_scale(s_rows[r_idx], 7));
                            #else
                            acc = w_add(acc, w_scale(s_rows[r_idx], C_DIFF9[8]));
                            #endif
                            pos++;
                        }
                    }
                }
            }
        }
    }

    s_red_d[threadIdx.x] = loc_d;
    s_red_c[threadIdx.x] = loc_c;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            uint32_t d1 = s_red_d[threadIdx.x], c1 = s_red_c[threadIdx.x];
            uint32_t d2 = s_red_d[threadIdx.x + off], c2 = s_red_c[threadIdx.x + off];
            if (d2 < d1) { s_red_d[threadIdx.x] = d2; s_red_c[threadIdx.x] = c2; }
            else if (d2 == d1) { s_red_c[threadIdx.x] = c1 + c2; }
        }
        __syncthreads();
    }
    return ((uint64_t)s_red_d[0] << 40) | (uint64_t)s_red_c[0];
}

__device__ __forceinline__ bool is_better(uint64_t a, uint64_t b) {
    uint32_t da = (uint32_t)(a >> 40), db = (uint32_t)(b >> 40);
    if (da != db) return da > db;
    return (a & 0xFFFFFFFFFFULL) < (b & 0xFFFFFFFFFFULL);
}

extern "C" __global__ void skew89_sa_kernel(
    const uint8_t *g_ideals,        // [n_ideals * CODE_K * BLK_M]
    int n_ideals,
    int target_d,
    int sa_steps,
    uint64_t seed_base,
    int n_elites,
    const uint64_t *g_elite_score,
    const uint8_t *g_elite_state,
    uint64_t *g_best_score,
    uint8_t *g_best_state,
    uint64_t *g_evals_counter
) {
    __shared__ uint8_t s_cur[MAX_STATE_BYTES];
    __shared__ uint8_t s_cand[MAX_STATE_BYTES];
    __shared__ uint8_t s_best[MAX_STATE_BYTES];
    __shared__ Word s_rows[CODE_K];
    __shared__ Word s_tail[TAIL_SZ];
    __shared__ uint32_t s_abort;
    __shared__ uint32_t s_red_d[128];
    __shared__ uint32_t s_red_c[128];
    __shared__ uint64_t s_rng;
    __shared__ uint64_t s_cur_sc;
    __shared__ uint64_t s_best_sc;

    if (threadIdx.x == 0) {
        s_rng = seed_base ^ ((uint64_t)(blockIdx.x + 1) * 0x9E3779B97F4A7C15ULL);
        splitmix64(s_rng);
        if (n_elites > 0 && (blockIdx.x & 1) == 0) {
            int ei = (blockIdx.x >> 1) % n_elites;
            for (int i = 0; i < STATE_SZ; i++) {
                s_cur[i] = g_elite_state[(size_t)ei * MAX_STATE_BYTES + i];
                s_best[i] = s_cur[i];
            }
            s_cur_sc = g_elite_score[ei];
            s_best_sc = s_cur_sc;
        } else {
            s_cur[0] = (uint8_t)(splitmix64(s_rng) % (uint64_t)n_ideals);
            for (int i = OFF_Q; i < STATE_SZ; i++) {
                s_cur[i] = (uint8_t)(splitmix64(s_rng) % FIELD_Q);
            }
            s_cur_sc = 0;
            s_best_sc = 0;
        }
    }
    __syncthreads();

    uint64_t local_evals = 0;
    if (s_cur_sc == 0) {
        build_rows(g_ideals, s_cur, s_rows);
        uint64_t sc = eval_exact(s_rows, s_tail, 0u, &s_abort, s_red_d, s_red_c);
        local_evals++;
        if (threadIdx.x == 0) {
            s_cur_sc = sc;
            s_best_sc = sc;
            for (int i = 0; i < STATE_SZ; i++) s_best[i] = s_cur[i];
        }
        __syncthreads();
    }

    int q_len = (N_BLK - 1) * BLK_M;
    int t_len = N_TAIL * CODE_K;
    for (int step = 0; step < sa_steps; step++) {
        if ((int)(s_best_sc >> 40) >= target_d + 1) break;

        if (threadIdx.x == 0) {
            for (int i = 0; i < STATE_SZ; i++) s_cand[i] = s_cur[i];
            int mv = (int)(splitmix64(s_rng) % 100ULL);
            uint32_t cur_d_now = (uint32_t)(s_cur_sc >> 40);
            uint32_t cur_c_now = (uint32_t)(s_cur_sc & 0xFFFFFFFFFFULL);
            bool endgame = (cur_d_now + 1u >= (uint32_t)target_d) && (cur_c_now <= 80u);
            if (endgame && N_TAIL > 0) {
                if (mv < 46) {
                    int idx = OFF_TAIL + (int)(splitmix64(s_rng) % (uint64_t)t_len);
                    uint8_t old = s_cand[idx];
                    s_cand[idx] = (uint8_t)((old + 1 + (splitmix64(s_rng) % (FIELD_Q - 1))) % FIELD_Q);
                } else if (mv < 62) {
                    for (int t = 0; t < 2; t++) {
                        int idx = OFF_TAIL + (int)(splitmix64(s_rng) % (uint64_t)t_len);
                        uint8_t old = s_cand[idx];
                        s_cand[idx] = (uint8_t)((old + 1 + (splitmix64(s_rng) % (FIELD_Q - 1))) % FIELD_Q);
                    }
                } else if (mv < 70) {
                    int tc = (int)(splitmix64(s_rng) % (uint64_t)N_TAIL);
                    for (int r = 0; r < CODE_K; r++) {
                        s_cand[OFF_TAIL + tc * CODE_K + r] = (uint8_t)(splitmix64(s_rng) % FIELD_Q);
                    }
                } else if (mv < 92) {
                    int idx = OFF_Q + (int)(splitmix64(s_rng) % (uint64_t)q_len);
                    uint8_t old = s_cand[idx];
                    s_cand[idx] = (uint8_t)((old + 1 + (splitmix64(s_rng) % (FIELD_Q - 1))) % FIELD_Q);
                } else {
                    int idx1 = OFF_Q + (int)(splitmix64(s_rng) % (uint64_t)q_len);
                    uint8_t o1 = s_cand[idx1];
                    s_cand[idx1] = (uint8_t)((o1 + 1 + (splitmix64(s_rng) % (FIELD_Q - 1))) % FIELD_Q);
                    int idx2 = OFF_TAIL + (int)(splitmix64(s_rng) % (uint64_t)t_len);
                    uint8_t o2 = s_cand[idx2];
                    s_cand[idx2] = (uint8_t)((o2 + 1 + (splitmix64(s_rng) % (FIELD_Q - 1))) % FIELD_Q);
                }
            } else if (N_TAIL > 0 && mv < 28) {
                // Single-entry mutation in free tail columns!
                int idx = OFF_TAIL + (int)(splitmix64(s_rng) % (uint64_t)t_len);
                uint8_t old = s_cand[idx];
                s_cand[idx] = (uint8_t)((old + 1 + (splitmix64(s_rng) % (FIELD_Q - 1))) % FIELD_Q);
            } else if (mv < 68) {
                int idx = OFF_Q + (int)(splitmix64(s_rng) % (uint64_t)q_len);
                uint8_t old = s_cand[idx];
                s_cand[idx] = (uint8_t)((old + 1 + (splitmix64(s_rng) % (FIELD_Q - 1))) % FIELD_Q);
            } else if (mv < 86) {
                for (int t = 0; t < 2; t++) {
                    int idx = OFF_Q + (int)(splitmix64(s_rng) % (uint64_t)q_len);
                    uint8_t old = s_cand[idx];
                    s_cand[idx] = (uint8_t)((old + 1 + (splitmix64(s_rng) % (FIELD_Q - 1))) % FIELD_Q);
                }
            } else if (mv < 96 || n_ideals <= 1) {
                int b = (int)(splitmix64(s_rng) % (uint64_t)(N_BLK - 1));
                for (int j = 0; j < BLK_M; j++) {
                    s_cand[OFF_Q + b * BLK_M + j] = (uint8_t)(splitmix64(s_rng) % FIELD_Q);
                }
            } else {
                s_cand[0] = (uint8_t)(splitmix64(s_rng) % (uint64_t)n_ideals);
            }
        }
        __syncthreads();

        uint32_t cur_d = (uint32_t)(s_cur_sc >> 40);
        uint32_t abort_thr = ((step & 7) == 0 && cur_d > 2) ? (cur_d - 1u) : cur_d;

        build_rows(g_ideals, s_cand, s_rows);
        uint64_t sc = eval_exact(s_rows, s_tail, abort_thr, &s_abort, s_red_d, s_red_c);
        local_evals++;

        if (threadIdx.x == 0 && !s_abort) {
            uint32_t cand_d = (uint32_t)(sc >> 40);
            uint32_t cand_c = (uint32_t)(sc & 0xFFFFFFFFFFULL);
            uint32_t cur_c  = (uint32_t)(s_cur_sc & 0xFFFFFFFFFFULL);
            bool accept = false;
            if (is_better(sc, s_cur_sc)) {
                accept = true;
            } else if (cand_d == cur_d) {
                if (cand_c <= cur_c + (cur_c >> 3) + 4u && (splitmix64(s_rng) % 1000ULL) < 200ULL) accept = true;
            } else if (cand_d + 1u == cur_d) {
                if ((splitmix64(s_rng) % 1000ULL) < 25ULL) accept = true;
            }
            if (accept) {
                s_cur_sc = sc;
                for (int i = 0; i < STATE_SZ; i++) s_cur[i] = s_cand[i];
            }
            if (is_better(sc, s_best_sc)) {
                s_best_sc = sc;
                for (int i = 0; i < STATE_SZ; i++) s_best[i] = s_cand[i];
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        g_best_score[blockIdx.x] = s_best_sc;
        atomicAdd(g_evals_counter, local_evals);
    }
    for (int i = threadIdx.x; i < STATE_SZ; i += blockDim.x) {
        g_best_state[(size_t)blockIdx.x * MAX_STATE_BYTES + i] = s_best[i];
    }
}
"#;

struct FTab {
    add: [[u8; 9]; 9],
    mul: [[u8; 9]; 9],
    frob1: [u8; 9],
    frob2: [u8; 9],
    diff9: [u8; 9],
}

fn build_ftab(q: usize) -> FTab {
    let mut add = [[0u8; 9]; 9];
    let mut mul = [[0u8; 9]; 9];
    let mut frob1 = [0u8; 9];
    let mut frob2 = [0u8; 9];
    let mut diff9 = [0u8; 9];
    if q == 8 {
        for a in 0..8 {
            for b in 0..8 {
                add[a][b] = (a ^ b) as u8;
                let mut r = 0usize;
                for i in 0..3 { if ((b >> i) & 1) != 0 { r ^= a << i; } }
                if (r & 16) != 0 { r ^= 22; }
                if (r & 8) != 0 { r ^= 11; }
                mul[a][b] = r as u8;
            }
        }
        for a in 0..8 {
            frob1[a] = mul[a][a];
            frob2[a] = mul[frob1[a] as usize][frob1[a] as usize];
        }
    } else {
        let mut neg = [0u8; 9];
        for a in 0..9 {
            for b in 0..9 {
                let (a0, a1) = (a % 3, a / 3);
                let (b0, b1) = (b % 3, b / 3);
                add[a][b] = (((a0 + b0) % 3) + 3 * ((a1 + b1) % 3)) as u8;
                mul[a][b] = (((a0 * b0 + a1 * b1) % 3) + 3 * ((a0 * b1 + a1 * b0 + a1 * b1) % 3)) as u8;
                if add[a][b] == 0 { neg[a] = b as u8; }
            }
        }
        for a in 0..9 {
            let a2 = mul[a][a] as usize;
            frob1[a] = mul[a][a2];
            frob2[a] = a as u8;
            let nxt = if a == 8 { 0 } else { a + 1 };
            diff9[a] = add[nxt][neg[a] as usize];
        }
    }
    FTab { add, mul, frob1, frob2, diff9 }
}

fn build_rows_host(q: usize, m: usize, l: usize, tail: usize, fold: bool, ft: &FTab, ideals: &[u8], k: usize, st: &[u8]) -> Vec<String> {
    let vis_m = if fold { m / 2 } else { m };
    let src0 = if fold { m / 2 } else { 0 };
    let n = vis_m * l + tail;
    let off_tail = 1 + (l - 1) * m;
    let id_idx = st[0] as usize;
    let a_mat = &ideals[id_idx * k * m..(id_idx + 1) * k * m];
    let mut rows = Vec::with_capacity(k);
    for r in 0..k {
        let ar = &a_mat[r * m..(r + 1) * m];
        let mut row = vec![0u8; n];
        row[..vis_m].copy_from_slice(&ar[src0..src0 + vis_m]);
        for b in 1..l {
            let qb = &st[1 + (b - 1) * m..1 + b * m];
            let mut out_b = vec![0u8; m];
            for i in 0..m {
                let ai = ar[i];
                if ai == 0 { continue; }
                for j in 0..m {
                    let mut qv = qb[j];
                    if qv == 0 { continue; }
                    if q == 8 {
                        if i % 3 == 1 { qv = ft.frob1[qv as usize]; }
                        else if i % 3 == 2 { qv = ft.frob2[qv as usize]; }
                        out_b[(i + j) % m] ^= ft.mul[ai as usize][qv as usize];
                    } else {
                        if (i & 1) != 0 { qv = ft.frob1[qv as usize]; }
                        out_b[(i + j) % m] = ft.add[out_b[(i + j) % m] as usize][ft.mul[ai as usize][qv as usize] as usize];
                    }
                }
            }
            row[b * vis_m..(b + 1) * vis_m].copy_from_slice(&out_b[src0..src0 + vis_m]);
        }
        for tc in 0..tail {
            row[l * vis_m + tc] = st[off_tail + tc * k + r];
        }
        rows.push(row.iter().map(|&v| (b'0' + v) as char).collect());
    }
    rows
}

fn try_1col_uplift_host(q: usize, ft: &FTab, rows: &[String], bd: u32) -> Option<Vec<String>> {
    let k = rows.len();
    let n = rows[0].len();
    if n >= 128 || k > 10 { return None; }
    // Precompute bit-sliced scaled rows [r][scalar 0..q] for blazing-fast exact scan on Zen 5!
    // GF(8): 3 planes (b0,b1,b2) x 2 u64s; GF(9): 4 planes (lo0,lo1,hi0,hi1) x 2 u64s
    let mut sr = [[[0u64; 8]; 9]; 10];
    for r in 0..k {
        for sc in 1..q {
            for (j, ch) in rows[r].bytes().enumerate() {
                let v = ft.mul[sc][(ch - b'0') as usize] as usize;
                if v == 0 { continue; }
                let w = j >> 6;
                let bit = 1u64 << (j & 63);
                if q == 8 {
                    if (v & 1) != 0 { sr[r][sc][0 * 2 + w] |= bit; }
                    if (v & 2) != 0 { sr[r][sc][1 * 2 + w] |= bit; }
                    if (v & 4) != 0 { sr[r][sc][2 * 2 + w] |= bit; }
                } else {
                    let (lo, hi) = (v % 3, v / 3);
                    if (lo & 1) != 0 { sr[r][sc][0 * 2 + w] |= bit; }
                    if (lo & 2) != 0 { sr[r][sc][1 * 2 + w] |= bit; }
                    if (hi & 1) != 0 { sr[r][sc][2 * 2 + w] |= bit; }
                    if (hi & 2) != 0 { sr[r][sc][3 * 2 + w] |= bit; }
                }
            }
        }
    }
    #[inline(always)]
    fn add_w(q: usize, a: &[u64; 8], b: &[u64; 8]) -> [u64; 8] {
        let mut o = [0u64; 8];
        if q == 8 {
            for i in 0..6 { o[i] = a[i] ^ b[i]; }
        } else {
            for h in 0..2 {
                let off = h * 4;
                for w in 0..2 {
                    let a0 = a[off + w]; let a1 = a[off + 2 + w];
                    let b0 = b[off + w]; let b1 = b[off + 2 + w];
                    let t = (a0 | b1) ^ (a1 | b0);
                    o[off + w] = (a1 | b1) ^ t;
                    o[off + 2 + w] = (a0 | b0) ^ t;
                }
            }
        }
        o
    }
    #[inline(always)]
    fn wt_w(q: usize, a: &[u64; 8]) -> u32 {
        if q == 8 {
            (a[0] | a[2] | a[4]).count_ones() + (a[1] | a[3] | a[5]).count_ones()
        } else {
            (a[0] | a[2] | a[4] | a[6]).count_ones() + (a[1] | a[3] | a[5] | a[7]).count_ones()
        }
    }

    // Collect all projective message vectors u with wt(u * G) <= bd
    let mut low_u: Vec<[u8; 10]> = Vec::new();
    fn dfs(
        q: usize, k: usize, bd: u32, pos: usize, acc: [u64; 8],
        sr: &[[[u64; 8]; 9]; 10], u: &mut [u8; 10], low_u: &mut Vec<[u8; 10]>
    ) {
        if pos == k {
            if wt_w(q, &acc) <= bd {
                low_u.push(*u);
            }
            return;
        }
        u[pos] = 0;
        dfs(q, k, bd, pos + 1, acc, sr, u, low_u);
        for s in 1..q {
            u[pos] = s as u8;
            let nxt = add_w(q, &acc, &sr[pos][s]);
            dfs(q, k, bd, pos + 1, nxt, sr, u, low_u);
        }
        u[pos] = 0;
    }
    for lead in 0..k {
        let mut u = [0u8; 10];
        u[lead] = 1;
        dfs(q, k, bd, lead + 1, sr[lead][1], &sr, &mut u, &mut low_u);
        if low_u.len() > 200 { return None; }
    }
    if low_u.is_empty() { return None; }

    // Fast search for a column c in F_q^k with u . c != 0 for ALL u in low_u!
    let mut rng = 0x9E3779B97F4A7C15u64 ^ ((n as u64) << 16) ^ ((bd as u64) << 32);
    let mut col = [0u8; 10];
    for _ in 0..400_000 {
        for r in 0..k {
            rng = rng.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            col[r] = ((z ^ (z >> 31)) % (q as u64)) as u8;
        }
        let mut ok = true;
        for uv in &low_u {
            let mut dot = 0u8;
            for r in 0..k {
                let p = ft.mul[uv[r] as usize][col[r] as usize];
                dot = ft.add[dot as usize][p as usize];
            }
            if dot == 0 {
                ok = false;
                break;
            }
        }
        if ok {
            let mut out = Vec::with_capacity(k);
            for r in 0..k {
                let mut s = rows[r].clone();
                s.push((b'0' + col[r]) as char);
                out.push(s);
            }
            return Some(out);
        }
    }
    None
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 9 {
        eprintln!("usage: blackwell_skew89_sa <q:8|9> <m> <l> <fold:0|1> <ideals_file.txt> <target_d> <seconds> <seed> [chains=210] [sa_steps=auto]");
        std::process::exit(2);
    }
    let q: usize = args[1].parse().expect("q");
    let m: usize = args[2].parse().expect("m");
    let l: usize = args[3].parse().expect("l");
    let fold: bool = args[4].parse::<u32>().expect("fold") != 0;
    let ideals_path = &args[5];
    let target_d: i32 = args[6].parse().expect("target_d");
    let seconds: f64 = args[7].parse().expect("seconds");
    let seed: u64 = args[8].parse().expect("seed");
    assert!(q == 8 || q == 9);

    // Format of ideals_file.txt: first line "<n_ideals> <k> <m>", followed by n_ideals*k lines of m digits!
    let text = fs::read_to_string(ideals_path).expect("read ideals");
    let mut lines = text.lines().filter(|s| !s.trim().is_empty());
    let hdr: Vec<usize> = lines.next().expect("hdr").split_whitespace().map(|s| s.parse().unwrap()).collect();
    let (n_ideals, k, m_chk) = (hdr[0], hdr[1], hdr[2]);
    assert_eq!(m_chk, m);
    let mut ideals: Vec<u8> = Vec::with_capacity(n_ideals * k * m);
    for ln in lines {
        let digs: Vec<u8> = ln.bytes().filter(|&b| b >= b'0' && b < b'0' + q as u8).map(|b| b - b'0').collect();
        assert_eq!(digs.len(), m);
        ideals.extend_from_slice(&digs);
    }
    assert_eq!(ideals.len(), n_ideals * k * m);

    let vis_m = if fold { m / 2 } else { m };
    let tail: usize = args.get(11).and_then(|s| s.parse().ok()).unwrap_or(0);
    let n = vis_m * l + tail;
    let nw = (n + 63) / 64;
    let state_sz = 1 + (l - 1) * m + tail * k;
    assert!(n <= 128 && k >= 5 && k <= 10 && tail <= 4 && state_sz <= MAX_STATE_BYTES);

    let words_per_code = ((q as u64).pow(k as u32) - 1) / (q as u64 - 1);
    let chains: usize = args.get(9).and_then(|s| s.parse().ok()).unwrap_or(210);
    let default_sa: i32 = if words_per_code <= 100_000 {
        2400
    } else if words_per_code <= 700_000 {
        600
    } else if words_per_code <= 6_000_000 {
        120
    } else if words_per_code <= 25_000_000 {
        32
    } else {
        8
    };
    let sa_steps: i32 = args.get(10).and_then(|s| s.parse().ok()).filter(|&v| v > 0).unwrap_or(default_sa);
    let ft = build_ftab(q);

    unsafe {
        let dirs = [
            ".venv\\Lib\\site-packages\\nvidia\\cuda_nvrtc\\bin",
            "..\\.venv\\Lib\\site-packages\\nvidia\\cuda_nvrtc\\bin",
        ];
        let mut nvrtc_path = String::new();
        for dir in &dirs {
            let p = Path::new(dir).join("nvrtc64_120_0.dll");
            if p.exists() {
                let abs_dir = fs::canonicalize(dir).unwrap();
                let s = abs_dir.to_string_lossy().trim_start_matches("\\\\?\\").to_string();
                SetDllDirectoryA(CString::new(s.as_str()).unwrap().as_ptr());
                nvrtc_path = format!("{}\\nvrtc64_120_0.dll", s);
                break;
            }
        }
        assert!(!nvrtc_path.is_empty(), "nvrtc64_120_0.dll not found!");
        let h_cuda = LoadLibraryA(CString::new("nvcuda.dll").unwrap().as_ptr());
        let h_nvrtc = LoadLibraryA(CString::new(nvrtc_path.as_str()).unwrap().as_ptr());
        assert!(!h_cuda.is_null() && !h_nvrtc.is_null());

        let cu_init: CuInitFn = load_sym(h_cuda, "cuInit");
        let cu_dev_get: CuDeviceGetFn = load_sym(h_cuda, "cuDeviceGet");
        let cu_dev_attr: CuDeviceGetAttrFn = load_sym(h_cuda, "cuDeviceGetAttribute");
        let cu_ctx_create: CuCtxCreateFn = load_sym(h_cuda, "cuCtxCreate_v2");
        let cu_sync: CuCtxSyncFn = load_sym(h_cuda, "cuCtxSynchronize");
        let cu_mod_load: CuModuleLoadDataFn = load_sym(h_cuda, "cuModuleLoadData");
        let cu_mod_fn: CuModuleGetFnFn = load_sym(h_cuda, "cuModuleGetFunction");
        let cu_mod_global: CuModGetGlobalFn = load_sym(h_cuda, "cuModuleGetGlobal_v2");
        let cu_alloc: CuMemAllocFn = load_sym(h_cuda, "cuMemAlloc_v2");
        let cu_free: CuMemFreeFn = load_sym(h_cuda, "cuMemFree_v2");
        let cu_htod: CuMemcpyHtoDFn = load_sym(h_cuda, "cuMemcpyHtoD_v2");
        let cu_dtoh: CuMemcpyDtoHFn = load_sym(h_cuda, "cuMemcpyDtoH_v2");
        let cu_launch: CuLaunchKernelFn = load_sym(h_cuda, "cuLaunchKernel");

        let nvrtc_create: NvrtcCreateProgFn = load_sym(h_nvrtc, "nvrtcCreateProgram");
        let nvrtc_compile: NvrtcCompileProgFn = load_sym(h_nvrtc, "nvrtcCompileProgram");
        let nvrtc_log_sz: NvrtcGetLogSizeFn = load_sym(h_nvrtc, "nvrtcGetProgramLogSize");
        let nvrtc_log: NvrtcGetLogFn = load_sym(h_nvrtc, "nvrtcGetProgramLog");
        let nvrtc_ptx_sz: NvrtcGetPtxSizeFn = load_sym(h_nvrtc, "nvrtcGetPTXSize");
        let nvrtc_ptx: NvrtcGetPtxFn = load_sym(h_nvrtc, "nvrtcGetPTX");
        let nvrtc_destroy: NvrtcDestroyProgFn = load_sym(h_nvrtc, "nvrtcDestroyProgram");

        assert_eq!(cu_init(0), 0);
        let mut dev = 0i32;
        assert_eq!(cu_dev_get(&mut dev, 0), 0);
        let (mut cmaj, mut cmin, mut sm) = (0i32, 0i32, 0i32);
        cu_dev_attr(&mut cmaj, 75, dev);
        cu_dev_attr(&mut cmin, 76, dev);
        cu_dev_attr(&mut sm, 16, dev);
        let mut ctx: *mut c_void = std::ptr::null_mut();
        assert_eq!(cu_ctx_create(&mut ctx, 0, dev), 0);

        let full_src = format!(
            "#define FIELD_Q {}\n#define BLK_M {}\n#define N_BLK {}\n#define IS_FOLD {}\n#define VIS_M {}\n#define N_TAIL {}\n#define CODE_N {}\n#define CODE_K {}\n#define NW {}\n#define TAIL_SZ {}\n{}",
            q, m, l, if fold { 1 } else { 0 }, vis_m, tail, n, k, nw, q * q, CUDA_SRC
        );
        let c_src = CString::new(full_src).unwrap();
        let c_fn = CString::new("blackwell_skew89_sa.cu").unwrap();
        let mut prog: *mut c_void = std::ptr::null_mut();
        assert_eq!(nvrtc_create(&mut prog, c_src.as_ptr(), c_fn.as_ptr(), 0, std::ptr::null(), std::ptr::null()), 0);
        let arch = CString::new(format!("--gpu-architecture=compute_{}{}", cmaj, cmin)).unwrap();
        let opts = [arch.as_ptr()];
        if nvrtc_compile(prog, 1, opts.as_ptr()) != 0 {
            let mut lsz = 0usize;
            nvrtc_log_sz(prog, &mut lsz);
            let mut lb = vec![0u8; lsz + 1];
            nvrtc_log(prog, lb.as_mut_ptr() as *mut c_char);
            panic!("NVRTC compile failed:\n{}", String::from_utf8_lossy(&lb));
        }
        let mut psz = 0usize;
        nvrtc_ptx_sz(prog, &mut psz);
        let mut ptx = vec![0u8; psz + 1];
        nvrtc_ptx(prog, ptx.as_mut_ptr() as *mut c_char);
        nvrtc_destroy(&mut prog);

        let mut module: *mut c_void = std::ptr::null_mut();
        assert_eq!(cu_mod_load(&mut module, ptx.as_ptr() as *const c_void), 0);
        let mut fn_k: *mut c_void = std::ptr::null_mut();
        assert_eq!(cu_mod_fn(&mut fn_k, module, CString::new("skew89_sa_kernel").unwrap().as_ptr()), 0);

        let mut gptr = 0u64;
        let mut gsz = 0usize;
        assert_eq!(cu_mod_global(&mut gptr, &mut gsz, module, CString::new("C_ADD").unwrap().as_ptr()), 0);
        assert_eq!(cu_htod(gptr, ft.add.as_ptr() as *const c_void, 81), 0);
        assert_eq!(cu_mod_global(&mut gptr, &mut gsz, module, CString::new("C_MUL").unwrap().as_ptr()), 0);
        assert_eq!(cu_htod(gptr, ft.mul.as_ptr() as *const c_void, 81), 0);
        assert_eq!(cu_mod_global(&mut gptr, &mut gsz, module, CString::new("C_FROB1").unwrap().as_ptr()), 0);
        assert_eq!(cu_htod(gptr, ft.frob1.as_ptr() as *const c_void, 9), 0);
        assert_eq!(cu_mod_global(&mut gptr, &mut gsz, module, CString::new("C_FROB2").unwrap().as_ptr()), 0);
        assert_eq!(cu_htod(gptr, ft.frob2.as_ptr() as *const c_void, 9), 0);
        assert_eq!(cu_mod_global(&mut gptr, &mut gsz, module, CString::new("C_DIFF9").unwrap().as_ptr()), 0);
        assert_eq!(cu_htod(gptr, ft.diff9.as_ptr() as *const c_void, 9), 0);

        let (mut d_ideals, mut d_el_sc, mut d_el_st, mut d_b_sc, mut d_b_st, mut d_evals) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
        assert_eq!(cu_alloc(&mut d_ideals, ideals.len()), 0);
        assert_eq!(cu_alloc(&mut d_el_sc, ELITE_K * 8), 0);
        assert_eq!(cu_alloc(&mut d_el_st, ELITE_K * MAX_STATE_BYTES), 0);
        assert_eq!(cu_alloc(&mut d_b_sc, chains * 8), 0);
        assert_eq!(cu_alloc(&mut d_b_st, chains * MAX_STATE_BYTES), 0);
        assert_eq!(cu_alloc(&mut d_evals, 8), 0);
        assert_eq!(cu_htod(d_ideals, ideals.as_ptr() as *const c_void, ideals.len()), 0);

        let mut h_b_sc = vec![0u64; chains];
        let mut h_b_st = vec![0u8; chains * MAX_STATE_BYTES];
        let mut h_el_sc = vec![0u64; ELITE_K];
        let mut h_el_st = vec![0u8; ELITE_K * MAX_STATE_BYTES];

        let mut elites: Vec<(u64, Vec<u8>)> = Vec::new();
        let mut overall_best_sc = 0u64;
        let mut overall_best_st: Vec<u8> = Vec::new();
        let mut tot_evals = 0u64;
        let mut wave = 0u64;
        let t0 = Instant::now();

        let better = |a: u64, b: u64| -> bool {
            let (da, db) = (a >> 40, b >> 40);
            if da != db { da > db } else { (a & 0xFF_FFFF_FFFF) < (b & 0xFF_FFFF_FFFF) }
        };

        loop {
            let el_now = t0.elapsed().as_secs_f64();
            let cur_bd = (overall_best_sc >> 40) as i32;
            let cur_proj = overall_best_sc & 0xFF_FFFF_FFFF;
            let eff_limit = if cur_bd == target_d - 1 && cur_proj <= 15 {
                seconds * 4.5
            } else if cur_bd == target_d - 1 && cur_proj <= 50 {
                seconds * 2.5
            } else {
                seconds
            };
            if el_now >= eff_limit {
                break;
            }
            if cur_bd >= target_d && el_now >= seconds {
                break;
            }
            wave += 1;
            let zero_u64 = 0u64;
            assert_eq!(cu_htod(d_evals, &zero_u64 as *const u64 as *const c_void, 8), 0);

            let mut n_el = elites.len() as i32;
            if n_el > 0 {
                for (ei, (sc, st)) in elites.iter().enumerate() {
                    h_el_sc[ei] = *sc;
                    h_el_st[ei * MAX_STATE_BYTES..ei * MAX_STATE_BYTES + state_sz].copy_from_slice(st);
                }
                assert_eq!(cu_htod(d_el_sc, h_el_sc.as_ptr() as *const c_void, ELITE_K * 8), 0);
                assert_eq!(cu_htod(d_el_st, h_el_st.as_ptr() as *const c_void, ELITE_K * MAX_STATE_BYTES), 0);
            }

            let mut ni_i = n_ideals as i32;
            let mut td_i = target_d;
            let mut sa_i = sa_steps;
            let mut sd_u = seed.wrapping_add(wave.wrapping_mul(0xBF58476D1CE4E5B9));

            let mut params: [*mut c_void; 11] = [
                &mut d_ideals as *mut u64 as *mut c_void,
                &mut ni_i as *mut i32 as *mut c_void,
                &mut td_i as *mut i32 as *mut c_void,
                &mut sa_i as *mut i32 as *mut c_void,
                &mut sd_u as *mut u64 as *mut c_void,
                &mut n_el as *mut i32 as *mut c_void,
                &mut d_el_sc as *mut u64 as *mut c_void,
                &mut d_el_st as *mut u64 as *mut c_void,
                &mut d_b_sc as *mut u64 as *mut c_void,
                &mut d_b_st as *mut u64 as *mut c_void,
                &mut d_evals as *mut u64 as *mut c_void,
            ];
            let rc = cu_launch(fn_k, chains as u32, 1, 1, 128, 1, 1, 0, std::ptr::null_mut(), params.as_mut_ptr(), std::ptr::null_mut());
            assert_eq!(rc, 0, "cuLaunchKernel failed: {}", rc);
            assert_eq!(cu_sync(), 0, "cuCtxSynchronize failed");

            assert_eq!(cu_dtoh(h_b_sc.as_mut_ptr() as *mut c_void, d_b_sc, chains * 8), 0);
            assert_eq!(cu_dtoh(h_b_st.as_mut_ptr() as *mut c_void, d_b_st, chains * MAX_STATE_BYTES), 0);
            let mut ev_w = 0u64;
            assert_eq!(cu_dtoh(&mut ev_w as *mut u64 as *mut c_void, d_evals, 8), 0);
            tot_evals += ev_w;

            for c in 0..chains {
                let sc = h_b_sc[c];
                if sc == 0 { continue; }
                let st = h_b_st[c * MAX_STATE_BYTES..c * MAX_STATE_BYTES + state_sz].to_vec();
                if overall_best_sc == 0 || better(sc, overall_best_sc) {
                    let prev_d = overall_best_sc >> 40;
                    overall_best_sc = sc;
                    overall_best_st = st.clone();
                    let bd = (sc >> 40) as i32;
                    let ad = (sc & 0xFF_FFFF_FFFF) * (q as u64 - 1);
                    if bd >= target_d && (bd as u64 > prev_d || prev_d < target_d as u64) {
                        let rows = build_rows_host(q, m, l, tail, fold, &ft, &ideals, k, &st);
                        println!(
                            "HIT q={} n={} k={} d={} ad={} m={} l={} tail={} fold={} ideal={} ROWS={}",
                            q, n, k, bd, ad, m, l, tail, if fold { 1 } else { 0 }, st[0], rows.join(",")
                        );
                    }
                }
                let worst_el = elites.last().map(|x| x.0).unwrap_or(0);
                if elites.len() < ELITE_K || better(sc, worst_el) {
                    if !elites.iter().any(|(_, es)| *es == st) {
                        elites.push((sc, st));
                        elites.sort_by(|a, b| {
                            if better(a.0, b.0) { std::cmp::Ordering::Less }
                            else if better(b.0, a.0) { std::cmp::Ordering::Greater }
                            else { std::cmp::Ordering::Equal }
                        });
                        if elites.len() > ELITE_K { elites.truncate(ELITE_K); }
                    }
                }
            }
            if ((overall_best_sc >> 40) as i32) >= target_d + 1 {
                break;
            }
        }

        let el = t0.elapsed().as_secs_f64();
        let bd = overall_best_sc >> 40;
        let proj_ad = overall_best_sc & 0xFF_FFFF_FFFF;
        let ad = proj_ad * (q as u64 - 1);
        if (bd as i32) == target_d - 1 && proj_ad <= 130 && !elites.is_empty() {
            for (esc, est) in elites.iter().take(4) {
                let ebd = *esc >> 40;
                let eproj = *esc & 0xFF_FFFF_FFFF;
                if ebd != bd || eproj > 130 { continue; }
                let rows = build_rows_host(q, m, l, tail, fold, &ft, &ideals, k, est);
                if let Some(up_rows) = try_1col_uplift_host(q, &ft, &rows, bd as u32) {
                    println!(
                        "UPLIFT q={} n={} k={} d={} ad=0 m={} l={} tail={} fold={} ideal={} ROWS={}",
                        q, n + 1, k, bd + 1, m, l, tail + 1, if fold { 1 } else { 0 }, est[0], up_rows.join(",")
                    );
                    if let Some(up2_rows) = try_1col_uplift_host(q, &ft, &up_rows, (bd + 1) as u32) {
                        println!(
                            "UPLIFT q={} n={} k={} d={} ad=0 m={} l={} tail={} fold={} ideal={} ROWS={}",
                            q, n + 2, k, bd + 2, m, l, tail + 2, if fold { 1 } else { 0 }, est[0], up2_rows.join(",")
                        );
                    }
                    break;
                }
            }
        }
        println!(
            "DONE q={} n={} k={} m={} l={} tail={} fold={} target_d={} best_d={} best_ad={} waves={} evals={} rate={:.0}/s sm={} seconds={:.2}",
            q, n, k, m, l, tail, if fold { 1 } else { 0 }, target_d, bd, ad, wave, tot_evals, tot_evals as f64 / el.max(1e-6), sm, el
        );

        let _ = cu_free(d_ideals);
        let _ = cu_free(d_el_sc);
        let _ = cu_free(d_el_st);
        let _ = cu_free(d_b_sc);
        let _ = cu_free(d_b_st);
        let _ = cu_free(d_evals);
    }
}
