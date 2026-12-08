// blackwell_cap_hunter.rs (V2) -- Maximally Optimized NVIDIA Blackwell (RTX 5070 Ti, sm_120)
// GPU Projective-Space PG(r-1, q) Forbidden-Syndrome Bitset Hunter for High-Rate
// Magma-Verifiable Linear Codes [n, n-r, d]_q over GF(7), GF(8), GF(9) (r = 5..10, d = 5..8).
//
// V2 Upgrades:
//   1. PERSISTENT ELITE-BEAM CARRY-OVER ACROSS WAVES:
//        50% of blocks each wave inherit the top-16 elite maximal caps found so far
//        and immediately hammer 1-out/2-out/3-out plateau & hill-climb escape moves!
//        50% run fresh Singer/companion-orbit + random greedy restarts for diversity.
//   2. GENERAL GL(r, q) COMPANION & SINGER-CYCLE ORBIT PACKING:
//        Host precomputes diverse invertible r x r orbit matrices A in GL(r, q)
//        (including Singer-cycle powers of orders dividing |PG(r-1, q)|, Frobenius
//        block-companions, and cyclic-diagonal twists) so orbit chains pack dense
//        projective orbits of order L = 5..73 and top off greedily!
//   3. WDDM-SAFE FAST WAVES (<0.5s per launch) across ALL (q, r=5..10, d=5..8),
//      using on-chip Blackwell shared memory up to 80 KB (all r=5,6,7!).
//
// Build:
//   rustc -C target-cpu=native -C opt-level=3 wild_experiments/blackwell_cap_hunter.rs -o wild_experiments/blackwell_cap_hunter.exe
//
// Usage:
//   blackwell_cap_hunter <q:7|8|9> <r:5..10> <d:5..8> <target_n> <seconds> <seed> [chains=auto] [local_steps=auto]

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
type CuFuncSetAttrFn = unsafe extern "C" fn(*mut c_void, i32, i32) -> i32;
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

const MAX_COLS: usize = 136;
const ELITE_K: usize = 16;

const CUDA_SRC: &str = r#"
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;

#define MAX_COLS 136
#define FREE_CAP 512

__device__ __constant__ uint8_t C_ADD[9][9];
__device__ __constant__ uint8_t C_MUL[9][9];
__device__ __constant__ uint8_t C_INV[9];
__device__ __constant__ uint32_t C_OFF[11];

struct Vec {
    uint8_t c[DIM_R];
};

__device__ __forceinline__ uint64_t splitmix64(uint64_t &state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint32_t vec_to_pid(const Vec &v) {
    int top = DIM_R - 1;
    while (top >= 0 && v.c[top] == 0) top--;
    if (top < 0) return 0xFFFFFFFFu;
    uint8_t inv = C_INV[v.c[top]];
    uint32_t val = 0;
    #pragma unroll
    for (int j = DIM_R - 2; j >= 0; j--) {
        if (j < top) {
            val = val * FIELD_Q + (uint32_t)C_MUL[inv][v.c[j]];
        }
    }
    return C_OFF[top] + val;
}

__device__ __forceinline__ Vec pid_to_vec(uint32_t pid) {
    Vec v;
    #pragma unroll
    for (int j = 0; j < DIM_R; j++) v.c[j] = 0;
    int top = DIM_R - 1;
    while (top > 0 && pid < C_OFF[top]) top--;
    uint32_t rem = pid - C_OFF[top];
    v.c[top] = 1;
    for (int j = 0; j < top; j++) {
        v.c[j] = (uint8_t)(rem % FIELD_Q);
        rem /= FIELD_Q;
    }
    return v;
}

__device__ __forceinline__ void mark_pid(uint32_t *bits, uint32_t pid) {
    if (pid == 0xFFFFFFFFu) return;
    uint32_t idx = pid >> 5;
    uint32_t mask = 1u << (pid & 31u);
    if ((bits[idx] & mask) == 0u) {
        atomicOr(&bits[idx], mask);
    }
}

__device__ __forceinline__ bool is_marked(const uint32_t *bits, uint32_t pid) {
    return ((bits[pid >> 5] >> (pid & 31u)) & 1u) != 0u;
}

__device__ __forceinline__ Vec add_scaled(const Vec &a, const Vec &b, uint8_t s) {
    Vec r;
    #pragma unroll
    for (int j = 0; j < DIM_R; j++) {
        r.c[j] = C_ADD[a.c[j]][C_MUL[s][b.c[j]]];
    }
    return r;
}

__device__ __forceinline__ Vec add_vec(const Vec &a, const Vec &b) {
    Vec r;
    #pragma unroll
    for (int j = 0; j < DIM_R; j++) {
        r.c[j] = C_ADD[a.c[j]][b.c[j]];
    }
    return r;
}

__device__ __forceinline__ void mark_line(uint32_t *bits, const Vec &base, const Vec &h) {
    #if FIELD_Q == 7
    Vec cur = base;
    #pragma unroll
    for (int c = 1; c < 7; c++) {
        cur = add_vec(cur, h);
        mark_pid(bits, vec_to_pid(cur));
    }
    #else
    #pragma unroll
    for (int c = 1; c < FIELD_Q; c++) {
        mark_pid(bits, vec_to_pid(add_scaled(base, h, (uint8_t)c)));
    }
    #endif
}

__device__ __forceinline__ void clear_bits(uint32_t *bits, uint32_t n_words) {
    for (uint32_t i = threadIdx.x; i < n_words; i += blockDim.x) {
        bits[i] = 0u;
    }
    __syncthreads();
}

__device__ void mark_incremental(uint32_t *bits, const Vec *H, int m) {
    Vec hnew = H[m];
    if (threadIdx.x == 0) {
        mark_pid(bits, vec_to_pid(hnew));
    }
    for (int i = threadIdx.x; i < m; i += blockDim.x) {
        mark_line(bits, hnew, H[i]);
    }
    #if DIST_D >= 5
    int n_pairs = (m * (m - 1)) / 2;
    for (int p = threadIdx.x; p < n_pairs; p += blockDim.x) {
        int j = (int)((1.0f + sqrtf(1.0f + 8.0f * (float)p)) * 0.5f);
        while ((j * (j - 1)) / 2 > p) j--;
        while (((j + 1) * j) / 2 <= p) j++;
        int i = p - (j * (j - 1)) / 2;
        Vec hi = H[i], hj = H[j];
        for (int c1 = 1; c1 < FIELD_Q; c1++) {
            Vec v1 = add_scaled(hnew, hi, (uint8_t)c1);
            mark_line(bits, v1, hj);
        }
    }
    #endif
    #if DIST_D >= 6
    if (m >= 3) {
        int total3 = (m * (m - 1) * (m - 2)) / 6;
        for (int idx = threadIdx.x; idx < total3; idx += blockDim.x) {
            int lo = 2, hi_b = m - 1;
            while (lo < hi_b) {
                int mid = (lo + hi_b + 1) >> 1;
                int base = (mid * (mid - 1) * (mid - 2)) / 6;
                if (base <= idx) lo = mid; else hi_b = mid - 1;
            }
            int l = lo;
            int rem = idx - (l * (l - 1) * (l - 2)) / 6;
            int j = (int)((1.0f + sqrtf(1.0f + 8.0f * (float)rem)) * 0.5f);
            while ((j * (j - 1)) / 2 > rem) j--;
            while (((j + 1) * j) / 2 <= rem) j++;
            int i = rem - (j * (j - 1)) / 2;
            Vec hi_v = H[i], hj_v = H[j], hl_v = H[l];
            for (int c1 = 1; c1 < FIELD_Q; c1++) {
                Vec v1 = add_scaled(hnew, hi_v, (uint8_t)c1);
                for (int c2 = 1; c2 < FIELD_Q; c2++) {
                    Vec v2 = add_scaled(v1, hj_v, (uint8_t)c2);
                    mark_line(bits, v2, hl_v);
                }
            }
        }
    }
    #endif
    #if DIST_D >= 7
    if (m >= 4) {
        int tid = threadIdx.x, stride = blockDim.x, ctr = 0;
        for (int u = 3; u < m; u++)
            for (int l = 2; l < u; l++)
                for (int j = 1; j < l; j++)
                    for (int i = 0; i < j; i++) {
                        if (ctr == tid) {
                            Vec hi_v = H[i], hj_v = H[j], hl_v = H[l], hu_v = H[u];
                            for (int c1 = 1; c1 < FIELD_Q; c1++) {
                                Vec v1 = add_scaled(hnew, hi_v, (uint8_t)c1);
                                for (int c2 = 1; c2 < FIELD_Q; c2++) {
                                    Vec v2 = add_scaled(v1, hj_v, (uint8_t)c2);
                                    for (int c3 = 1; c3 < FIELD_Q; c3++) {
                                        Vec v3 = add_scaled(v2, hl_v, (uint8_t)c3);
                                        mark_line(bits, v3, hu_v);
                                    }
                                }
                            }
                            tid += stride;
                        }
                        ctr++;
                    }
    }
    #endif
    #if DIST_D >= 8
    if (m >= 5) {
        int tid = threadIdx.x, stride = blockDim.x, ctr = 0;
        for (int v = 4; v < m; v++)
            for (int u = 3; u < v; u++)
                for (int l = 2; l < u; l++)
                    for (int j = 1; j < l; j++)
                        for (int i = 0; i < j; i++) {
                            if (ctr == tid) {
                                Vec hi_v = H[i], hj_v = H[j], hl_v = H[l], hu_v = H[u], hv_v = H[v];
                                for (int c1 = 1; c1 < FIELD_Q; c1++) {
                                    Vec v1 = add_scaled(hnew, hi_v, (uint8_t)c1);
                                    for (int c2 = 1; c2 < FIELD_Q; c2++) {
                                        Vec v2 = add_scaled(v1, hj_v, (uint8_t)c2);
                                        for (int c3 = 1; c3 < FIELD_Q; c3++) {
                                            Vec v3 = add_scaled(v2, hl_v, (uint8_t)c3);
                                            for (int c4 = 1; c4 < FIELD_Q; c4++) {
                                                Vec v4 = add_scaled(v3, hu_v, (uint8_t)c4);
                                                mark_line(bits, v4, hv_v);
                                            }
                                        }
                                    }
                                }
                                tid += stride;
                            }
                            ctr++;
                        }
    }
    #endif
    __syncthreads();
}

__device__ void rebuild_bits(uint32_t *bits, uint32_t n_words, const Vec *H, int m) {
    clear_bits(bits, n_words);
    for (int i = threadIdx.x; i < m; i += blockDim.x) {
        mark_pid(bits, vec_to_pid(H[i]));
    }
    int n_pairs = (m * (m - 1)) / 2;
    for (int p = threadIdx.x; p < n_pairs; p += blockDim.x) {
        int j = (int)((1.0f + sqrtf(1.0f + 8.0f * (float)p)) * 0.5f);
        while ((j * (j - 1)) / 2 > p) j--;
        while (((j + 1) * j) / 2 <= p) j++;
        int i = p - (j * (j - 1)) / 2;
        mark_line(bits, H[i], H[j]);
    }
    #if DIST_D >= 5
    if (m >= 3) {
        int total3 = (m * (m - 1) * (m - 2)) / 6;
        for (int idx = threadIdx.x; idx < total3; idx += blockDim.x) {
            int lo = 2, hi_b = m - 1;
            while (lo < hi_b) {
                int mid = (lo + hi_b + 1) >> 1;
                int base = (mid * (mid - 1) * (mid - 2)) / 6;
                if (base <= idx) lo = mid; else hi_b = mid - 1;
            }
            int l = lo;
            int rem = idx - (l * (l - 1) * (l - 2)) / 6;
            int j = (int)((1.0f + sqrtf(1.0f + 8.0f * (float)rem)) * 0.5f);
            while ((j * (j - 1)) / 2 > rem) j--;
            while (((j + 1) * j) / 2 <= rem) j++;
            int i = rem - (j * (j - 1)) / 2;
            Vec hi_v = H[i], hj_v = H[j], hl_v = H[l];
            for (int c1 = 1; c1 < FIELD_Q; c1++) {
                Vec v1 = add_scaled(hi_v, hj_v, (uint8_t)c1);
                mark_line(bits, v1, hl_v);
            }
        }
    }
    #endif
    #if DIST_D >= 6
    if (m >= 4) {
        int tid = threadIdx.x, stride = blockDim.x, ctr = 0;
        for (int u = 3; u < m; u++)
            for (int l = 2; l < u; l++)
                for (int j = 1; j < l; j++)
                    for (int i = 0; i < j; i++) {
                        if (ctr == tid) {
                            Vec hi_v = H[i], hj_v = H[j], hl_v = H[l], hu_v = H[u];
                            for (int c1 = 1; c1 < FIELD_Q; c1++) {
                                Vec v1 = add_scaled(hi_v, hj_v, (uint8_t)c1);
                                for (int c2 = 1; c2 < FIELD_Q; c2++) {
                                    Vec v2 = add_scaled(v1, hl_v, (uint8_t)c2);
                                    mark_line(bits, v2, hu_v);
                                }
                            }
                            tid += stride;
                        }
                        ctr++;
                    }
    }
    #endif
    #if DIST_D >= 7
    if (m >= 5) {
        int tid = threadIdx.x, stride = blockDim.x, ctr = 0;
        for (int v = 4; v < m; v++)
            for (int u = 3; u < v; u++)
                for (int l = 2; l < u; l++)
                    for (int j = 1; j < l; j++)
                        for (int i = 0; i < j; i++) {
                            if (ctr == tid) {
                                Vec hi_v = H[i], hj_v = H[j], hl_v = H[l], hu_v = H[u], hv_v = H[v];
                                for (int c1 = 1; c1 < FIELD_Q; c1++) {
                                    Vec v1 = add_scaled(hi_v, hj_v, (uint8_t)c1);
                                    for (int c2 = 1; c2 < FIELD_Q; c2++) {
                                        Vec v2 = add_scaled(v1, hl_v, (uint8_t)c2);
                                        for (int c3 = 1; c3 < FIELD_Q; c3++) {
                                            Vec v3 = add_scaled(v2, hu_v, (uint8_t)c3);
                                            mark_line(bits, v3, hv_v);
                                        }
                                    }
                                }
                                tid += stride;
                            }
                            ctr++;
                        }
    }
    #endif
    #if DIST_D >= 8
    if (m >= 6) {
        int tid = threadIdx.x, stride = blockDim.x, ctr = 0;
        for (int w = 5; w < m; w++)
            for (int v = 4; v < w; v++)
                for (int u = 3; u < v; u++)
                    for (int l = 2; l < u; l++)
                        for (int j = 1; j < l; j++)
                            for (int i = 0; i < j; i++) {
                                if (ctr == tid) {
                                    Vec hi_v = H[i], hj_v = H[j], hl_v = H[l], hu_v = H[u], hv_v = H[v], hw_v = H[w];
                                    for (int c1 = 1; c1 < FIELD_Q; c1++) {
                                        Vec v1 = add_scaled(hi_v, hj_v, (uint8_t)c1);
                                        for (int c2 = 1; c2 < FIELD_Q; c2++) {
                                            Vec v2 = add_scaled(v1, hl_v, (uint8_t)c2);
                                            for (int c3 = 1; c3 < FIELD_Q; c3++) {
                                                Vec v3 = add_scaled(v2, hu_v, (uint8_t)c3);
                                                for (int c4 = 1; c4 < FIELD_Q; c4++) {
                                                    Vec v4 = add_scaled(v3, hv_v, (uint8_t)c4);
                                                    mark_line(bits, v4, hw_v);
                                                }
                                            }
                                        }
                                    }
                                    tid += stride;
                                }
                                ctr++;
                            }
    }
    #endif
    __syncthreads();
}

__device__ uint32_t collect_free(
    const uint32_t *bits,
    uint32_t n_pts,
    uint32_t n_words,
    uint32_t start_word,
    uint32_t *s_free,
    uint32_t *s_cnt
) {
    if (threadIdx.x == 0) *s_cnt = 0u;
    __syncthreads();

    uint32_t tail_bits = n_pts & 31u;
    uint32_t last_mask = (tail_bits == 0u) ? 0xFFFFFFFFu : ((1u << tail_bits) - 1u);

    for (uint32_t step = threadIdx.x; step < n_words; step += blockDim.x) {
        if (*s_cnt >= FREE_CAP) break;
        uint32_t widx = step + start_word;
        if (widx >= n_words) widx -= n_words;
        uint32_t inv = ~bits[widx];
        if (widx == n_words - 1u) inv &= last_mask;
        while (inv != 0u) {
            int b = __ffs(inv) - 1;
            inv &= inv - 1u;
            uint32_t pos = atomicAdd(s_cnt, 1u);
            if (pos < FREE_CAP) {
                s_free[pos] = (widx << 5) | (uint32_t)b;
            } else {
                break;
            }
        }
    }
    __syncthreads();
    uint32_t c = *s_cnt;
    return (c > FREE_CAP) ? FREE_CAP : c;
}

__device__ __forceinline__ Vec mat_mul_vec(const uint8_t *A, const Vec &v) {
    Vec r;
    #pragma unroll
    for (int i = 0; i < DIM_R; i++) {
        uint8_t acc = 0;
        #pragma unroll
        for (int j = 0; j < DIM_R; j++) {
            uint8_t aij = A[i * DIM_R + j];
            if (aij != 0) acc = C_ADD[acc][C_MUL[aij][v.c[j]]];
        }
        r.c[i] = acc;
    }
    return r;
}

extern "C" __global__ void cap_search_kernel(
    uint32_t *g_bitsets,
    uint32_t n_pts,
    uint32_t n_words,
    int target_n,
    int local_steps,
    uint64_t seed_base,
    int n_elites,
    const int *g_elite_n,          // [n_elites]
    const uint32_t *g_elite_pids,  // [n_elites * MAX_COLS]
    int n_mats,
    const uint8_t *g_orbit_mats,   // [n_mats * DIM_R * DIM_R]
    int *g_best_n,                 // [gridDim.x]
    uint32_t *g_best_pids,         // [gridDim.x * MAX_COLS]
    uint64_t *g_stats              // [2]
) {
    #if USE_SHMEM
    extern __shared__ uint32_t sh_bits[];
    uint32_t *bits = sh_bits;
    #else
    uint32_t *bits = g_bitsets + (size_t)blockIdx.x * (size_t)n_words;
    #endif

    __shared__ Vec s_H[MAX_COLS];
    __shared__ uint32_t s_pids[MAX_COLS];
    __shared__ Vec s_best_H[MAX_COLS];
    __shared__ uint32_t s_best_pids[MAX_COLS];
    __shared__ Vec s_bak_H[MAX_COLS];
    __shared__ uint32_t s_bak_pids[MAX_COLS];
    __shared__ uint32_t s_free[FREE_CAP];
    __shared__ uint32_t s_cnt;
    __shared__ int s_m;
    __shared__ int s_best_m;
    __shared__ uint32_t s_pick_pid;
    __shared__ uint32_t s_start_w;
    __shared__ uint64_t s_rng;
    __shared__ uint8_t s_A[DIM_R * DIM_R];
    __shared__ int s_mode; // 0=std greedy, 1=orbit pack, 2=elite inherit

    if (threadIdx.x == 0) {
        s_rng = seed_base ^ ((uint64_t)(blockIdx.x + 1) * 0x9E3779B97F4A7C15ULL);
        splitmix64(s_rng);
        s_best_m = 0;
        if (n_elites > 0 && (blockIdx.x & 1) == 0) {
            s_mode = 2; // 50% elite continuation!
        } else if (n_mats > 0 && (blockIdx.x % 4) == 1) {
            s_mode = 1; // 25% GL(r,q) companion/Singer orbit packing!
        } else {
            s_mode = 0; // 25% fresh [I_r | 1 | ...] greedy
        }
    }
    __syncthreads();

    uint64_t loc_ops = 0;
    uint64_t loc_adds = 0;

    if (s_mode == 2) {
        int eidx = (blockIdx.x >> 1) % n_elites;
        int em = g_elite_n[eidx];
        for (int i = threadIdx.x; i < em; i += blockDim.x) {
            uint32_t p = g_elite_pids[(size_t)eidx * MAX_COLS + i];
            s_pids[i] = p;
            s_H[i] = pid_to_vec(p);
            s_best_pids[i] = p;
            s_best_H[i] = s_H[i];
        }
        if (threadIdx.x == 0) { s_m = em; s_best_m = em; }
        __syncthreads();
    } else {
        clear_bits(bits, n_words);
        if (threadIdx.x == 0) s_m = 0;
        __syncthreads();

        if (s_mode == 1) {
            int midx = (int)(splitmix64(s_rng) % (uint64_t)n_mats);
            // Only thread 0 reads s_rng; share matrix index via s_pick_pid!
            if (threadIdx.x == 0) s_pick_pid = (uint32_t)midx;
            __syncthreads();
            int m_id = (int)s_pick_pid;
            for (int i = threadIdx.x; i < DIM_R * DIM_R; i += blockDim.x) {
                s_A[i] = g_orbit_mats[(size_t)m_id * (DIM_R * DIM_R) + i];
            }
            __syncthreads();

            for (int ot = 0; ot < 10; ot++) {
                if (threadIdx.x == 0) s_start_w = (uint32_t)(splitmix64(s_rng) % n_words);
                __syncthreads();
                uint32_t nf = collect_free(bits, n_pts, n_words, s_start_w, s_free, &s_cnt);
                if (nf == 0) break;
                if (threadIdx.x == 0) s_pick_pid = s_free[splitmix64(s_rng) % nf];
                __syncthreads();
                Vec cur_v = pid_to_vec(s_pick_pid);
                uint32_t cur_p = s_pick_pid;
                for (int step = 0; step < 32; step++) {
                    if (s_m >= MAX_COLS - 1 || is_marked(bits, cur_p)) break;
                    if (threadIdx.x == 0) { s_H[s_m] = cur_v; s_pids[s_m] = cur_p; }
                    __syncthreads();
                    mark_incremental(bits, s_H, s_m);
                    if (threadIdx.x == 0) { s_m++; loc_adds++; }
                    __syncthreads();
                    cur_v = mat_mul_vec(s_A, cur_v);
                    cur_p = vec_to_pid(cur_v);
                }
            }
        } else {
            for (int i = 0; i < DIM_R; i++) {
                if (threadIdx.x == 0) {
                    Vec e;
                    #pragma unroll
                    for (int j = 0; j < DIM_R; j++) e.c[j] = (j == i) ? 1 : 0;
                    s_H[s_m] = e;
                    s_pids[s_m] = vec_to_pid(e);
                }
                __syncthreads();
                mark_incremental(bits, s_H, s_m);
                if (threadIdx.x == 0) { s_m++; loc_adds++; }
                __syncthreads();
            }
            if (DIM_R >= DIST_D - 1) {
                if (threadIdx.x == 0) {
                    Vec ones;
                    #pragma unroll
                    for (int j = 0; j < DIM_R; j++) ones.c[j] = 1;
                    uint32_t op = vec_to_pid(ones);
                    if (!is_marked(bits, op)) {
                        s_H[s_m] = ones; s_pids[s_m] = op; s_pick_pid = 1;
                    } else { s_pick_pid = 0; }
                }
                __syncthreads();
                if (s_pick_pid == 1) {
                    mark_incremental(bits, s_H, s_m);
                    if (threadIdx.x == 0) { s_m++; loc_adds++; }
                    __syncthreads();
                }
            }
        }

        // Greedy completion to maximal cap
        while (s_m < MAX_COLS - 1) {
            if (threadIdx.x == 0) s_start_w = (uint32_t)(splitmix64(s_rng) % n_words);
            __syncthreads();
            uint32_t nf = collect_free(bits, n_pts, n_words, s_start_w, s_free, &s_cnt);
            if (nf == 0) break;
            if (threadIdx.x == 0) {
                uint32_t p = s_free[splitmix64(s_rng) % nf];
                s_pids[s_m] = p;
                s_H[s_m] = pid_to_vec(p);
            }
            __syncthreads();
            mark_incremental(bits, s_H, s_m);
            if (threadIdx.x == 0) { s_m++; loc_adds++; }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            s_best_m = s_m;
            for (int i = 0; i < s_m; i++) { s_best_H[i] = s_H[i]; s_best_pids[i] = s_pids[i]; }
            loc_ops++;
        }
        __syncthreads();
    }

    // Relentless 1-out / 2-out / 3-out / 4-out local search!
    int fixed_prefix = (s_mode == 0) ? DIM_R : 0;
    for (int step = 0; step < local_steps; step++) {
        if (s_best_m >= target_n + 3) break;
        int cur_m = s_m;
        if (cur_m <= fixed_prefix + 2) break;

        int mod8 = step & 7;
        int drop_k = (mod8 == 7) ? 4 : ((mod8 == 5) ? 3 : ((mod8 & 1) == 0 ? 1 : 2));
        if (cur_m - drop_k < fixed_prefix + 1) drop_k = 1;

        for (int i = threadIdx.x; i < cur_m; i += blockDim.x) {
            s_bak_H[i] = s_H[i];
            s_bak_pids[i] = s_pids[i];
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            int rem_m = cur_m;
            for (int d = 0; d < drop_k; d++) {
                int span = rem_m - fixed_prefix;
                int victim = fixed_prefix + (int)(splitmix64(s_rng) % (uint64_t)span);
                rem_m--;
                s_H[victim] = s_H[rem_m];
                s_pids[victim] = s_pids[rem_m];
            }
            s_m = rem_m;
        }
        __syncthreads();

        rebuild_bits(bits, n_words, s_H, s_m);

        while (s_m < MAX_COLS - 1) {
            if (threadIdx.x == 0) s_start_w = (uint32_t)(splitmix64(s_rng) % n_words);
            __syncthreads();
            uint32_t nf = collect_free(bits, n_pts, n_words, s_start_w, s_free, &s_cnt);
            if (nf == 0) break;
            if (threadIdx.x == 0) {
                uint32_t p = s_free[splitmix64(s_rng) % nf];
                s_pids[s_m] = p;
                s_H[s_m] = pid_to_vec(p);
            }
            __syncthreads();
            mark_incremental(bits, s_H, s_m);
            if (threadIdx.x == 0) { s_m++; loc_adds++; }
            __syncthreads();
        }

        if (s_m >= cur_m) {
            if (threadIdx.x == 0) {
                loc_ops++;
                if (s_m > s_best_m) {
                    s_best_m = s_m;
                    for (int i = 0; i < s_m; i++) {
                        s_best_H[i] = s_H[i];
                        s_best_pids[i] = s_pids[i];
                    }
                }
            }
        } else {
            for (int i = threadIdx.x; i < cur_m; i += blockDim.x) {
                s_H[i] = s_bak_H[i];
                s_pids[i] = s_bak_pids[i];
            }
            if (threadIdx.x == 0) { s_m = cur_m; loc_ops++; }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        g_best_n[blockIdx.x] = s_best_m;
        atomicAdd(g_stats, loc_ops);
        atomicAdd(g_stats + 1, loc_adds);
    }
    for (int i = threadIdx.x; i < s_best_m; i += blockDim.x) {
        g_best_pids[(size_t)blockIdx.x * MAX_COLS + i] = s_best_pids[i];
    }
}
"#;

struct FieldHost {
    q: usize,
    add: [[u8; 9]; 9],
    mul: [[u8; 9]; 9],
    inv: [u8; 9],
}

fn build_field(q: usize) -> FieldHost {
    let mut add = [[0u8; 9]; 9];
    let mut mul = [[0u8; 9]; 9];
    let mut inv = [0u8; 9];
    match q {
        7 => {
            for a in 0..7 { for b in 0..7 { add[a][b] = ((a + b) % 7) as u8; mul[a][b] = ((a * b) % 7) as u8; } }
        }
        8 => {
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
        }
        9 => {
            for a in 0..9 {
                for b in 0..9 {
                    let (a0, a1) = (a % 3, a / 3);
                    let (b0, b1) = (b % 3, b / 3);
                    add[a][b] = (((a0 + b0) % 3) + 3 * ((a1 + b1) % 3)) as u8;
                    mul[a][b] = (((a0 * b0 + a1 * b1) % 3) + 3 * ((a0 * b1 + a1 * b0 + a1 * b1) % 3)) as u8;
                }
            }
        }
        _ => panic!("Unsupported q={}", q),
    }
    for a in 1..q { for b in 1..q { if mul[a][b] == 1 { inv[a] = b as u8; } } }
    FieldHost { q, add, mul, inv }
}

fn mat_mul_host(a: &[u8], b: &[u8], r: usize, fh: &FieldHost) -> Vec<u8> {
    let mut c = vec![0u8; r * r];
    for i in 0..r {
        for j in 0..r {
            let mut acc = 0u8;
            for k in 0..r {
                let x = a[i * r + k];
                if x != 0 { acc = fh.add[acc as usize][fh.mul[x as usize][b[k * r + j] as usize] as usize]; }
            }
            c[i * r + j] = acc;
        }
    }
    c
}

fn mat_pow_host(base: &[u8], mut exp: u64, r: usize, fh: &FieldHost) -> Vec<u8> {
    let mut res = vec![0u8; r * r];
    for i in 0..r { res[i * r + i] = 1; }
    let mut cur = base.to_vec();
    while exp > 0 {
        if (exp & 1) != 0 { res = mat_mul_host(&res, &cur, r, fh); }
        cur = mat_mul_host(&cur, &cur, r, fh);
        exp >>= 1;
    }
    res
}

/// Generate diverse invertible GL(r, q) orbit matrices:
/// random companion matrices (always det = +-c_0 != 0!), powers of companion matrices
/// (including Singer-cycle powers of small/medium projective order!), and cyclic-diagonal matrices.
fn build_orbit_mats(q: usize, r: usize, fh: &FieldHost, seed: u64) -> Vec<u8> {
    let mut st = seed ^ 0xD1B54A32D192ED03;
    let mut next_u64 = || -> u64 {
        st = st.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = st;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    };
    let pg_sz = (q as u64).pow(r as u32) - 1;
    let pg_proj = pg_sz / (q as u64 - 1);
    let mut mats: Vec<u8> = Vec::new();
    let n_mats = 64;
    for m_i in 0..n_mats {
        let mut a = vec![0u8; r * r];
        if m_i < 48 {
            // Companion matrix of x^r - sum c_j x^j with c_0 != 0 (guaranteed invertible!)
            for i in 1..r { a[i * r + (i - 1)] = 1; }
            a[0 * r + (r - 1)] = (1 + (next_u64() % (q as u64 - 1))) as u8;
            for i in 1..r { a[i * r + (r - 1)] = (next_u64() % q as u64) as u8; }
            // Occasionally take a Singer-relevant power so orbit sizes hit divisors of |PG(r-1,q)|!
            if m_i % 3 == 1 {
                let divisors = [7u64, 9, 11, 13, 15, 17, 19, 21, 23, 25, 29, 31];
                let d_try = divisors[m_i % divisors.len()];
                if pg_proj % d_try == 0 {
                    a = mat_pow_host(&a, pg_proj / d_try, r, fh);
                } else {
                    a = mat_pow_host(&a, 2 + (next_u64() % 11), r, fh);
                }
            }
        } else {
            // Cyclic shift + diagonal scaling
            let sh = 1 + (next_u64() as usize % (r - 1));
            for i in 0..r {
                let j = (i + sh) % r;
                a[i * r + j] = (1 + (next_u64() % (q as u64 - 1))) as u8;
            }
        }
        mats.extend_from_slice(&a);
    }
    mats
}

fn pid_to_vec_host(pid: u32, q: usize, r: usize, off: &[u32; 11]) -> Vec<u8> {
    let mut v = vec![0u8; r];
    let mut top = r - 1;
    while top > 0 && pid < off[top] { top -= 1; }
    let mut rem = pid - off[top];
    v[top] = 1;
    for j in 0..top {
        v[j] = (rem % q as u32) as u8;
        rem /= q as u32;
    }
    v
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 7 {
        eprintln!("usage: blackwell_cap_hunter <q:7|8|9> <r:5..10> <d:5..8> <target_n> <seconds> <seed> [chains=auto] [local_steps=auto]");
        std::process::exit(2);
    }
    let q: usize = args[1].parse().expect("q");
    let r: usize = args[2].parse().expect("r");
    let d: usize = args[3].parse().expect("d");
    let target_n: i32 = args[4].parse().expect("target_n");
    let seconds: f64 = args[5].parse().expect("seconds");
    let seed: u64 = args[6].parse().expect("seed");
    assert!((q == 7 || q == 8 || q == 9) && (5..=10).contains(&r) && (5..=8).contains(&d));

    let mut off = [0u32; 11];
    let mut p = 1u64;
    for i in 0..=10 {
        off[i] = ((p - 1) / (q as u64 - 1)) as u32;
        p = p.saturating_mul(q as u64);
    }
    let n_pts = off[r];
    let n_words = (n_pts + 31) / 32;
    let bitset_bytes = (n_words as usize) * 4;
    let use_shmem = bitset_bytes <= 80 * 1024;
    let default_chains: usize = if d >= 7 {
        70
    } else if bitset_bytes <= 8192 {
        280
    } else if bitset_bytes <= 800 * 1024 {
        140
    } else {
        70
    };
    let chains: usize = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(default_chains);
    let default_ls: i32 = match d {
        5 => if r <= 6 { 48 } else if r == 7 { 24 } else { 10 },
        6 => if r <= 6 { 20 } else if r == 7 { 8 } else { 3 },
        7 => if r <= 7 { 2 } else { 1 },
        _ => 1,
    };
    let local_steps: i32 = args.get(8).and_then(|s| s.parse().ok()).unwrap_or(default_ls);

    let fh = build_field(q);
    let orbit_mats = build_orbit_mats(q, r, &fh, seed);
    let n_mats = (orbit_mats.len() / (r * r)) as i32;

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
        let cu_func_set_attr: CuFuncSetAttrFn = load_sym(h_cuda, "cuFuncSetAttribute");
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
            "#define FIELD_Q {}\n#define DIM_R {}\n#define DIST_D {}\n#define USE_SHMEM {}\n{}",
            q, r, d, if use_shmem { 1 } else { 0 }, CUDA_SRC
        );
        let c_src = CString::new(full_src).unwrap();
        let c_fn = CString::new("blackwell_cap_hunter.cu").unwrap();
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
        assert_eq!(cu_mod_fn(&mut fn_k, module, CString::new("cap_search_kernel").unwrap().as_ptr()), 0);
        if use_shmem && bitset_bytes > 36 * 1024 {
            assert_eq!(cu_func_set_attr(fn_k, 8, bitset_bytes as i32), 0);
        }

        let mut gptr = 0u64;
        let mut gsz = 0usize;
        assert_eq!(cu_mod_global(&mut gptr, &mut gsz, module, CString::new("C_ADD").unwrap().as_ptr()), 0);
        assert_eq!(cu_htod(gptr, fh.add.as_ptr() as *const c_void, 81), 0);
        assert_eq!(cu_mod_global(&mut gptr, &mut gsz, module, CString::new("C_MUL").unwrap().as_ptr()), 0);
        assert_eq!(cu_htod(gptr, fh.mul.as_ptr() as *const c_void, 81), 0);
        assert_eq!(cu_mod_global(&mut gptr, &mut gsz, module, CString::new("C_INV").unwrap().as_ptr()), 0);
        assert_eq!(cu_htod(gptr, fh.inv.as_ptr() as *const c_void, 9), 0);
        assert_eq!(cu_mod_global(&mut gptr, &mut gsz, module, CString::new("C_OFF").unwrap().as_ptr()), 0);
        assert_eq!(cu_htod(gptr, off.as_ptr() as *const c_void, 11 * 4), 0);

        let mut d_bitsets = 0u64;
        let mut d_elite_n = 0u64;
        let mut d_elite_pids = 0u64;
        let mut d_orbit_mats = 0u64;
        let mut d_best_n = 0u64;
        let mut d_best_pids = 0u64;
        let mut d_stats = 0u64;
        let glob_bitset_bytes = if use_shmem { 4 } else { chains * bitset_bytes };
        assert_eq!(cu_alloc(&mut d_bitsets, glob_bitset_bytes), 0);
        assert_eq!(cu_alloc(&mut d_elite_n, ELITE_K * 4), 0);
        assert_eq!(cu_alloc(&mut d_elite_pids, ELITE_K * MAX_COLS * 4), 0);
        assert_eq!(cu_alloc(&mut d_orbit_mats, orbit_mats.len()), 0);
        assert_eq!(cu_alloc(&mut d_best_n, chains * 4), 0);
        assert_eq!(cu_alloc(&mut d_best_pids, chains * MAX_COLS * 4), 0);
        assert_eq!(cu_alloc(&mut d_stats, 16), 0);
        assert_eq!(cu_htod(d_orbit_mats, orbit_mats.as_ptr() as *const c_void, orbit_mats.len()), 0);

        let t0 = Instant::now();
        let mut overall_best_n = 0i32;
        let mut elites: Vec<(i32, Vec<u32>)> = Vec::new();
        let mut wave = 0u64;
        let mut tot_ops = 0u64;
        let mut tot_adds = 0u64;

        let mut h_best_n = vec![0i32; chains];
        let mut h_best_pids = vec![0u32; chains * MAX_COLS];
        let mut h_elite_n = vec![0i32; ELITE_K];
        let mut h_elite_pids = vec![0u32; ELITE_K * MAX_COLS];
        let mut h_stats = [0u64; 2];

        let shmem_bytes = if use_shmem { bitset_bytes as u32 } else { 0u32 };

        while t0.elapsed().as_secs_f64() < seconds {
            wave += 1;
            let zero_s = [0u64; 2];
            assert_eq!(cu_htod(d_stats, zero_s.as_ptr() as *const c_void, 16), 0);

            let mut n_el = elites.len() as i32;
            if n_el > 0 {
                for (ei, (en, ep)) in elites.iter().enumerate() {
                    h_elite_n[ei] = *en;
                    h_elite_pids[ei * MAX_COLS..ei * MAX_COLS + ep.len()].copy_from_slice(ep);
                }
                assert_eq!(cu_htod(d_elite_n, h_elite_n.as_ptr() as *const c_void, ELITE_K * 4), 0);
                assert_eq!(cu_htod(d_elite_pids, h_elite_pids.as_ptr() as *const c_void, ELITE_K * MAX_COLS * 4), 0);
            }

            let mut np_u = n_pts;
            let mut nw_u = n_words;
            let mut tn_i = target_n;
            let mut ls_i = local_steps;
            let mut sd_u = seed.wrapping_add(wave.wrapping_mul(0xBF58476D1CE4E5B9));
            let mut nm_i = n_mats;

            let mut params: [*mut c_void; 14] = [
                &mut d_bitsets as *mut u64 as *mut c_void,
                &mut np_u as *mut u32 as *mut c_void,
                &mut nw_u as *mut u32 as *mut c_void,
                &mut tn_i as *mut i32 as *mut c_void,
                &mut ls_i as *mut i32 as *mut c_void,
                &mut sd_u as *mut u64 as *mut c_void,
                &mut n_el as *mut i32 as *mut c_void,
                &mut d_elite_n as *mut u64 as *mut c_void,
                &mut d_elite_pids as *mut u64 as *mut c_void,
                &mut nm_i as *mut i32 as *mut c_void,
                &mut d_orbit_mats as *mut u64 as *mut c_void,
                &mut d_best_n as *mut u64 as *mut c_void,
                &mut d_best_pids as *mut u64 as *mut c_void,
                &mut d_stats as *mut u64 as *mut c_void,
            ];
            let rc = cu_launch(
                fn_k,
                chains as u32, 1, 1,
                256, 1, 1,
                shmem_bytes,
                std::ptr::null_mut(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            );
            assert_eq!(rc, 0, "cuLaunchKernel failed: {}", rc);
            assert_eq!(cu_sync(), 0, "cuCtxSynchronize failed");

            assert_eq!(cu_dtoh(h_best_n.as_mut_ptr() as *mut c_void, d_best_n, chains * 4), 0);
            assert_eq!(cu_dtoh(h_best_pids.as_mut_ptr() as *mut c_void, d_best_pids, chains * MAX_COLS * 4), 0);
            assert_eq!(cu_dtoh(h_stats.as_mut_ptr() as *mut c_void, d_stats, 16), 0);
            tot_ops += h_stats[0];
            tot_adds += h_stats[1];

            // Update elite beam + emit any new record >= target_n!
            for c in 0..chains {
                let bn = h_best_n[c];
                if bn <= 0 { continue; }
                let pids = h_best_pids[c * MAX_COLS..c * MAX_COLS + bn as usize].to_vec();
                if bn > overall_best_n {
                    overall_best_n = bn;
                    if overall_best_n >= target_n {
                        let cols: Vec<Vec<u8>> = pids.iter().map(|&pid| pid_to_vec_host(pid, q, r, &off)).collect();
                        let mut h_rows = Vec::with_capacity(r);
                        for row_i in 0..r {
                            let mut s = String::with_capacity(cols.len());
                            for col in &cols { s.push((b'0' + col[row_i]) as char); }
                            h_rows.push(s);
                        }
                        println!(
                            "HIT q={} r={} d={} n={} k={} H={}",
                            q, r, d, overall_best_n, overall_best_n - r as i32, h_rows.join(",")
                        );
                    }
                }
                // Maintain top ELITE_K distinct elite caps
                let min_el = elites.last().map(|x| x.0).unwrap_or(0);
                if elites.len() < ELITE_K || bn > min_el {
                    let mut sorted_p = pids.clone();
                    sorted_p.sort_unstable();
                    let dup = elites.iter().any(|(en, ep)| {
                        if *en != bn { return false; }
                        let mut se = ep.clone();
                        se.sort_unstable();
                        se == sorted_p
                    });
                    if !dup {
                        elites.push((bn, pids));
                        elites.sort_by(|a, b| b.0.cmp(&a.0));
                        if elites.len() > ELITE_K { elites.truncate(ELITE_K); }
                    }
                }
            }
            if overall_best_n >= target_n + 3 {
                break;
            }
        }

        let el = t0.elapsed().as_secs_f64();
        println!(
            "DONE q={} r={} d={} target_n={} best_n={} waves={} ops={} adds={} shmem={} chains={} sm={} seconds={:.2}",
            q, r, d, target_n, overall_best_n, wave, tot_ops, tot_adds, if use_shmem { 1 } else { 0 }, chains, sm, el
        );

        let _ = cu_free(d_bitsets);
        let _ = cu_free(d_elite_n);
        let _ = cu_free(d_elite_pids);
        let _ = cu_free(d_orbit_mats);
        let _ = cu_free(d_best_n);
        let _ = cu_free(d_best_pids);
        let _ = cu_free(d_stats);
    }
}
