// Credit: the staircase bound used in this file (some rotation of a word of weight <= F has at most
// floor(F*L/n) nonzeros in every prefix of length L) is due to Scott Duplichan: "An Exact
// Minimum-Distance Algorithm for Binary Cyclic Codes" (2026) and "cyclicSearch: Theory of Operation",
// Theorem 2.2 (Zenodo 10.5281/zenodo.24792742).  This file applies it over a larger field and, where
// stated, to skew-cyclic codes.  See docs/PRIOR_ART_AND_CREDITS.md.
#![allow(unused_imports, dead_code)]
use std::env;
use std::ffi::{c_char, c_int, c_void, CString};
use std::fs;
use std::path::Path;
use std::time::Instant;

// ============================================================================
// skew_gpu_prover_gf9.rs — Blackwell RTX 5070 Ti (sm_120) Register-Resident
// Warp-Per-DFS-Job Bit-Sliced GF(9) Skew-Cyclic / Cyclic Minimum-Distance Prover
//
// Proves: "this GF(9) code (n <= 128, k <= 32) has no nonzero word of weight <= F"
// (or returns an explicit attaining codeword of weight <= F).
//
// Field: GF(9) = GF(3)[t]/(t^2 - t - 1), digit = c0 + 3*c1 (0..8), Magma default.
// Architecture:
//   * 1 CUDA warp (32 lanes) = 1 DFS job; lane `i` owns basis row `i` in 8 uint64_t
//     bit-sliced GF(3)xGF(3) registers (64 bytes, 2 bits per GF(3) digit).
//   * Characteristic-3 in-place restrict & undo: push adds (-a)*p, pop adds (+a)*p
//     using lane `piv`'s untouched registers — ZERO global/shared stack traffic!
//   * Verifies full rank == k and exact closure under twisted shift
//     tau(c)_i = c_{(i-1) mod n}^3 (twist=1) or plain cyclic shift (twist=0).
//   * Hardened: asserts 1 <= T <= 4, warp-uniform stop flag, exact per-warp
//     g_done_jobs == n_jobs assertion before PROVED, host span+weight check on witness.
// ============================================================================

#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(lpLibFileName: *const c_char) -> *mut c_void;
    fn GetProcAddress(hModule: *mut c_void, lpProcName: *const c_char) -> *mut c_void;
    fn SetDllDirectoryA(lpPathName: *const c_char) -> c_int;
}

type CuInitFn = unsafe extern "C" fn(u32) -> i32;
type CuDeviceGetFn = unsafe extern "C" fn(*mut i32, i32) -> i32;
type CuDeviceGetNameFn = unsafe extern "C" fn(*mut c_char, i32, i32) -> i32;
type CuDeviceGetAttrFn = unsafe extern "C" fn(*mut i32, i32, i32) -> i32;
type CuCtxCreateFn = unsafe extern "C" fn(*mut *mut c_void, u32, i32) -> i32;
type CuCtxSyncFn = unsafe extern "C" fn() -> i32;
type CuModuleLoadDataFn = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> i32;
type CuModuleGetFnFn = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> i32;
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

const CUDA_SRC_GF9: &str = r#"
typedef unsigned char uint8_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;

// Exact GF(9) = GF(3)[t]/(t^2 - t - 1) tables, digit = c0 + 3*c1
__device__ __constant__ uint8_t C_MUL9[9][9] = {
    {0,0,0,0,0,0,0,0,0},
    {0,1,2,3,4,5,6,7,8},
    {0,2,1,6,8,7,3,5,4},
    {0,3,6,4,7,1,8,2,5},
    {0,4,8,7,2,3,5,6,1},
    {0,5,7,1,3,8,2,4,6},
    {0,6,3,8,5,2,4,1,7},
    {0,7,5,2,6,4,1,8,3},
    {0,8,4,5,1,6,7,3,2}
};
__device__ __constant__ uint8_t C_INV9[9] = {0, 1, 2, 5, 8, 3, 7, 6, 4};
__device__ __constant__ uint8_t C_NEG9[9] = {0, 2, 1, 6, 8, 7, 3, 5, 4};

// Bit-sliced GF(9) vector of length <= 128:
// For each GF(3) component (c0, c1): 0=(0,0), 1=(1,0), 2=(0,1)
struct Vec9 {
    uint64_t c0l_0, c0h_0; // c0 bits for coords 0..63
    uint64_t c0l_1, c0h_1; // c0 bits for coords 64..127
    uint64_t c1l_0, c1h_0; // c1 bits for coords 0..63
    uint64_t c1l_1, c1h_1; // c1 bits for coords 64..127
};

__device__ __forceinline__ void gf3_add64(
    uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1,
    uint64_t& r0, uint64_t& r1
) {
    uint64_t t = (a0 | a1) ^ (b0 | b1);
    r0 = ((a0 | b0) & t) | (a1 & b1);
    r1 = ((a1 | b1) & t) | (a0 & b0);
}

__device__ __forceinline__ uint8_t get_sym9(const Vec9& v, int j) {
    if (j < 64) {
        uint64_t m = 1ULL << j;
        uint8_t c0 = (v.c0l_0 & m) ? 1 : ((v.c0h_0 & m) ? 2 : 0);
        uint8_t c1 = (v.c1l_0 & m) ? 1 : ((v.c1h_0 & m) ? 2 : 0);
        return (uint8_t)(c0 + 3 * c1);
    } else {
        uint64_t m = 1ULL << (j - 64);
        uint8_t c0 = (v.c0l_1 & m) ? 1 : ((v.c0h_1 & m) ? 2 : 0);
        uint8_t c1 = (v.c1l_1 & m) ? 1 : ((v.c1h_1 & m) ? 2 : 0);
        return (uint8_t)(c0 + 3 * c1);
    }
}

__device__ __forceinline__ uint32_t weight_v9(const Vec9& v) {
    return __popcll(v.c0l_0 | v.c0h_0 | v.c1l_0 | v.c1h_0)
         + __popcll(v.c0l_1 | v.c0h_1 | v.c1l_1 | v.c1h_1);
}

// dst += a * src in GF(9) (t^2 = t + 1) across all 128 coordinates!
__device__ __forceinline__ void axpy_v9(Vec9& dst, const Vec9& src, uint8_t a) {
    if (a == 0) return;
    uint64_t m0l_0, m0h_0, m1l_0, m1h_0;
    uint64_t m0l_1, m0h_1, m1l_1, m1h_1;

    if (a == 1) {
        m0l_0 = src.c0l_0; m0h_0 = src.c0h_0; m1l_0 = src.c1l_0; m1h_0 = src.c1h_0;
        m0l_1 = src.c0l_1; m0h_1 = src.c0h_1; m1l_1 = src.c1l_1; m1h_1 = src.c1h_1;
    } else if (a == 2) {
        m0l_0 = src.c0h_0; m0h_0 = src.c0l_0; m1l_0 = src.c1h_0; m1h_0 = src.c1l_0;
        m0l_1 = src.c0h_1; m0h_1 = src.c0l_1; m1l_1 = src.c1h_1; m1h_1 = src.c1l_1;
    } else if (a == 3) {
        // * t: (s1, s0 + s1)
        m0l_0 = src.c1l_0; m0h_0 = src.c1h_0;
        gf3_add64(src.c0l_0, src.c0h_0, src.c1l_0, src.c1h_0, m1l_0, m1h_0);
        m0l_1 = src.c1l_1; m0h_1 = src.c1h_1;
        gf3_add64(src.c0l_1, src.c0h_1, src.c1l_1, src.c1h_1, m1l_1, m1h_1);
    } else if (a == 6) {
        // * 2t: (-s1, -(s0 + s1))
        m0l_0 = src.c1h_0; m0h_0 = src.c1l_0;
        gf3_add64(src.c0h_0, src.c0l_0, src.c1h_0, src.c1l_0, m1l_0, m1h_0);
        m0l_1 = src.c1h_1; m0h_1 = src.c1l_1;
        gf3_add64(src.c0h_1, src.c0l_1, src.c1h_1, src.c1l_1, m1l_1, m1h_1);
    } else if (a == 4) {
        // * (1+t): (s0 + s1, s0 - s1)
        gf3_add64(src.c0l_0, src.c0h_0, src.c1l_0, src.c1h_0, m0l_0, m0h_0);
        gf3_add64(src.c0l_0, src.c0h_0, src.c1h_0, src.c1l_0, m1l_0, m1h_0);
        gf3_add64(src.c0l_1, src.c0h_1, src.c1l_1, src.c1h_1, m0l_1, m0h_1);
        gf3_add64(src.c0l_1, src.c0h_1, src.c1h_1, src.c1l_1, m1l_1, m1h_1);
    } else if (a == 8) {
        // * (2+2t): (-(s0 + s1), s1 - s0)
        gf3_add64(src.c0h_0, src.c0l_0, src.c1h_0, src.c1l_0, m0l_0, m0h_0);
        gf3_add64(src.c1l_0, src.c1h_0, src.c0h_0, src.c0l_0, m1l_0, m1h_0);
        gf3_add64(src.c0h_1, src.c0l_1, src.c1h_1, src.c1l_1, m0l_1, m0h_1);
        gf3_add64(src.c1l_1, src.c1h_1, src.c0h_1, src.c0l_1, m1l_1, m1h_1);
    } else if (a == 5) {
        // * (2+t): (s1 - s0, s0)
        gf3_add64(src.c1l_0, src.c1h_0, src.c0h_0, src.c0l_0, m0l_0, m0h_0);
        m1l_0 = src.c0l_0; m1h_0 = src.c0h_0;
        gf3_add64(src.c1l_1, src.c1h_1, src.c0h_1, src.c0l_1, m0l_1, m0h_1);
        m1l_1 = src.c0l_1; m1h_1 = src.c0h_1;
    } else {
        // a == 7 * (1+2t): (s0 - s1, -s0)
        gf3_add64(src.c0l_0, src.c0h_0, src.c1h_0, src.c1l_0, m0l_0, m0h_0);
        m1l_0 = src.c0h_0; m1h_0 = src.c0l_0;
        gf3_add64(src.c0l_1, src.c0h_1, src.c1h_1, src.c1l_1, m0l_1, m0h_1);
        m1l_1 = src.c0h_1; m1h_1 = src.c0l_1;
    }

    uint64_t r0, r1;
    gf3_add64(dst.c0l_0, dst.c0h_0, m0l_0, m0h_0, r0, r1); dst.c0l_0 = r0; dst.c0h_0 = r1;
    gf3_add64(dst.c0l_1, dst.c0h_1, m0l_1, m0h_1, r0, r1); dst.c0l_1 = r0; dst.c0h_1 = r1;
    gf3_add64(dst.c1l_0, dst.c1h_0, m1l_0, m1h_0, r0, r1); dst.c1l_0 = r0; dst.c1h_0 = r1;
    gf3_add64(dst.c1l_1, dst.c1h_1, m1l_1, m1h_1, r0, r1); dst.c1l_1 = r0; dst.c1h_1 = r1;
}

__device__ __forceinline__ Vec9 shfl_vec9(const Vec9& v, int src_lane) {
    Vec9 r;
    r.c0l_0 = __shfl_sync(0xFFFFFFFFU, v.c0l_0, src_lane);
    r.c0h_0 = __shfl_sync(0xFFFFFFFFU, v.c0h_0, src_lane);
    r.c0l_1 = __shfl_sync(0xFFFFFFFFU, v.c0l_1, src_lane);
    r.c0h_1 = __shfl_sync(0xFFFFFFFFU, v.c0h_1, src_lane);
    r.c1l_0 = __shfl_sync(0xFFFFFFFFU, v.c1l_0, src_lane);
    r.c1h_0 = __shfl_sync(0xFFFFFFFFU, v.c1h_0, src_lane);
    r.c1l_1 = __shfl_sync(0xFFFFFFFFU, v.c1l_1, src_lane);
    r.c1h_1 = __shfl_sync(0xFFFFFFFFU, v.c1h_1, src_lane);
    return r;
}

__device__ __forceinline__ void record_witness9(
    const Vec9& w, uint32_t wt, int* g_found, uint32_t* g_wit_wt, uint64_t* g_wit_vec
) {
    if (atomicCAS(g_found, 0, 1) == 0) {
        *g_wit_wt = wt;
        g_wit_vec[0] = w.c0l_0; g_wit_vec[1] = w.c0h_0;
        g_wit_vec[2] = w.c0l_1; g_wit_vec[3] = w.c0h_1;
        g_wit_vec[4] = w.c1l_0; g_wit_vec[5] = w.c1h_0;
        g_wit_vec[6] = w.c1l_1; g_wit_vec[7] = w.c1h_1;
    }
}

// Warp-parallel leaf evaluation for GF(9) subcode of dimension d <= 4:
//   d=1: 1 word, d=2: 10 words, d=3: 91 words (3 warp iters!), d=4: 820 words
__device__ __forceinline__ uint64_t eval_leaf_warp9(
    const Vec9& my_vec, uint32_t active, int d, int lane, int F,
    int* g_found, uint32_t* g_wit_wt, uint64_t* g_wit_vec
) {
    if (d == 0) return 0ULL;
    uint32_t am = active;
    int l0 = __ffs(am) - 1; am &= am - 1U;
    Vec9 v0 = shfl_vec9(my_vec, l0);
    if (d == 1) {
        if (lane == 0) {
            uint32_t wt = weight_v9(v0);
            if (wt > 0 && (int)wt <= F) record_witness9(v0, wt, g_found, g_wit_wt, g_wit_vec);
        }
        return 1ULL;
    }
    int l1 = __ffs(am) - 1; am &= am - 1U;
    Vec9 v1 = shfl_vec9(my_vec, l1);
    if (d == 2) {
        // 1 + 9 = 10 projective words
        if (lane < 10) {
            Vec9 w;
            if (lane == 0) { w = v0; }
            else { w = v1; axpy_v9(w, v0, (uint8_t)(lane - 1)); }
            uint32_t wt = weight_v9(w);
            if (wt > 0 && (int)wt <= F) record_witness9(w, wt, g_found, g_wit_wt, g_wit_vec);
        }
        return 10ULL;
    }
    int l2 = __ffs(am) - 1; am &= am - 1U;
    Vec9 v2 = shfl_vec9(my_vec, l2);
    if (d == 3) {
        // 1 + 9 + 81 = 91 projective words -> 3 warp iterations!
        for (int base = 0; base < 91; base += 32) {
            int idx = base + lane;
            if (idx < 91) {
                Vec9 w;
                if (idx == 0) {
                    w = v0;
                } else if (idx < 10) {
                    w = v1; axpy_v9(w, v0, (uint8_t)(idx - 1));
                } else {
                    int code = idx - 10;
                    int c0 = code % 9;
                    int c1 = code / 9;
                    w = v2;
                    axpy_v9(w, v0, (uint8_t)c0);
                    axpy_v9(w, v1, (uint8_t)c1);
                }
                uint32_t wt = weight_v9(w);
                if (wt > 0 && (int)wt <= F) record_witness9(w, wt, g_found, g_wit_wt, g_wit_vec);
            }
        }
        return 91ULL;
    }
    // d == 4: 91 + 729 = 820 projective words
    int l3 = __ffs(am) - 1;
    Vec9 v3 = shfl_vec9(my_vec, l3);
    for (int base = 0; base < 820; base += 32) {
        int idx = base + lane;
        if (idx < 820) {
            Vec9 w;
            if (idx == 0) {
                w = v0;
            } else if (idx < 10) {
                w = v1; axpy_v9(w, v0, (uint8_t)(idx - 1));
            } else if (idx < 91) {
                int code = idx - 10;
                w = v2;
                axpy_v9(w, v0, (uint8_t)(code % 9));
                axpy_v9(w, v1, (uint8_t)(code / 9));
            } else {
                int code = idx - 91;
                int c0 = code % 9; code /= 9;
                int c1 = code % 9;
                int c2 = code / 9;
                w = v3;
                axpy_v9(w, v0, (uint8_t)c0);
                axpy_v9(w, v1, (uint8_t)c1);
                axpy_v9(w, v2, (uint8_t)c2);
            }
            uint32_t wt = weight_v9(w);
            if (wt > 0 && (int)wt <= F) record_witness9(w, wt, g_found, g_wit_wt, g_wit_vec);
        }
    }
    return 820ULL;
}

// ============================================================================
// MAIN KERNEL: 1 warp per split job (4 warps = 128 threads per block)
// ============================================================================
extern "C" __global__ void skew_dfs_gf9_kernel(
    const uint64_t* __restrict__ root_basis, // k * 8 uint64_t
    const uint64_t* __restrict__ job_paths,  // n_jobs uint64_t
    const uint32_t* __restrict__ job_plens,  // n_jobs uint32_t
    int32_t n_jobs,
    int32_t n,
    int32_t k,
    int32_t F,
    int32_t T,
    int32_t split,
    int* __restrict__ g_found,
    uint32_t* __restrict__ g_wit_wt,
    uint64_t* __restrict__ g_wit_vec,
    uint64_t* __restrict__ g_words,
    uint64_t* __restrict__ g_nodes,
    uint64_t* __restrict__ g_leaves,
    uint64_t* __restrict__ g_done_jobs
) {
    int warp_global = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    int lane = threadIdx.x & 31;
    if (warp_global >= n_jobs) return;
    if (__shfl_sync(0xFFFFFFFFU, (lane == 0) ? *g_found : 0, 0)) return;

    Vec9 my_vec = {0, 0, 0, 0, 0, 0, 0, 0};
    if (lane < k) {
        int o = lane * 8;
        my_vec.c0l_0 = root_basis[o + 0]; my_vec.c0h_0 = root_basis[o + 1];
        my_vec.c0l_1 = root_basis[o + 2]; my_vec.c0h_1 = root_basis[o + 3];
        my_vec.c1l_0 = root_basis[o + 4]; my_vec.c1h_0 = root_basis[o + 5];
        my_vec.c1l_1 = root_basis[o + 6]; my_vec.c1h_1 = root_basis[o + 7];
    }

    uint32_t active = (k == 32) ? 0xFFFFFFFFU : ((1U << k) - 1U);
    int d = k;
    int done = 0;
    int s = 0;

    // Step 1: Replay this job's prefix decision path (left-to-right j = 0, 1, ...)
    uint64_t path = job_paths[warp_global];
    uint32_t used = 0;
    while (done < split && d > T && done < n) {
        int j = done;
        uint8_t val = ((active >> lane) & 1U) ? get_sym9(my_vec, j) : 0;
        uint32_t mask = __ballot_sync(0xFFFFFFFFU, val != 0);
        if (mask == 0) {
            done += 1;
            continue;
        }
        int piv = __ffs(mask) - 1;
        uint32_t bit = (uint32_t)((path >> used) & 1ULL);
        used += 1;
        if (bit == 0) {
            Vec9 p = shfl_vec9(my_vec, piv);
            uint8_t psym = (uint8_t)__shfl_sync(0xFFFFFFFFU, (int)val, piv);
            if (((active >> lane) & 1U) && lane != piv && val != 0) {
                uint8_t a = C_MUL9[val][C_INV9[psym]];
                axpy_v9(my_vec, p, C_NEG9[a]);
            }
            active &= ~(1U << piv);
            d -= 1;
        } else {
            s += 1;
        }
        done += 1;
    }

    // Step 2: Iterative In-Place Characteristic-3 Register-Only DFS!
    uint8_t st_piv[32];
    uint8_t st_done[32];
    uint8_t st_s[32];
    uint8_t saved_a[32]; // per-lane 4-bit scalar: push did -a*p, pop does +a*p!
    int sp = 0;

    uint64_t loc_words = 0;
    uint64_t loc_nodes = 0;
    uint64_t loc_leaves = 0;
    uint32_t iter = 0;

    while (true) {
        if ((++iter & 1023U) == 0) {
            int stop = __shfl_sync(0xFFFFFFFFU, (lane == 0) ? *g_found : 0, 0);
            if (stop) break;
        }

        while (true) {
            if (d <= T || done == n) {
                loc_leaves += 1;
                loc_words += eval_leaf_warp9(my_vec, active, d, lane, F, g_found, g_wit_wt, g_wit_vec);
                break;
            }
            int j = done;
            uint8_t val = ((active >> lane) & 1U) ? get_sym9(my_vec, j) : 0;
            uint32_t mask = __ballot_sync(0xFFFFFFFFU, val != 0);
            if (mask == 0) {
                done += 1;
                continue;
            }
            loc_nodes += 1;
            int piv = __ffs(mask) - 1;
            Vec9 p = shfl_vec9(my_vec, piv);
            uint8_t psym = (uint8_t)__shfl_sync(0xFFFFFFFFU, (int)val, piv);
            uint8_t a = 0;
            if (((active >> lane) & 1U) && lane != piv && val != 0) {
                a = C_MUL9[val][C_INV9[psym]];
                axpy_v9(my_vec, p, C_NEG9[a]);
            }
            st_piv[sp] = (uint8_t)piv;
            st_done[sp] = (uint8_t)done;
            st_s[sp] = (uint8_t)s;
            saved_a[sp] = a;
            sp += 1;
            active &= ~(1U << piv);
            d -= 1;
            done += 1;
        }

        bool resumed = false;
        while (sp > 0) {
            sp -= 1;
            int piv = (int)st_piv[sp];
            int prev_done = (int)st_done[sp];
            int prev_s = (int)st_s[sp];
            uint8_t a = saved_a[sp];

            // Restore basis row in-place: (v - a*p) + a*p == v in GF(9)!
            active |= (1U << piv);
            d += 1;
            Vec9 p = shfl_vec9(my_vec, piv);
            if (a != 0) {
                axpy_v9(my_vec, p, a);
            }

            if ((prev_s + 1) * n <= F * (prev_done + 1)) {
                s = prev_s + 1;
                done = prev_done + 1;
                resumed = true;
                break;
            }
        }
        if (!resumed) break;
    }

    if (lane == 0) {
        atomicAdd(g_words, loc_words);
        atomicAdd(g_nodes, loc_nodes);
        atomicAdd(g_leaves, loc_leaves);
        atomicAdd(g_done_jobs, 1ULL);
    }
}
"#;

// ---------- Host GF(9) = GF(3)[t]/(t^2 - t - 1) arithmetic ----------
const GF9_ADD: [[u8; 9]; 9] = [
    [0,1,2,3,4,5,6,7,8],
    [1,2,0,4,5,3,7,8,6],
    [2,0,1,5,3,4,8,6,7],
    [3,4,5,6,7,8,0,1,2],
    [4,5,3,7,8,6,1,2,0],
    [5,3,4,8,6,7,2,0,1],
    [6,7,8,0,1,2,3,4,5],
    [7,8,6,1,2,0,4,5,3],
    [8,6,7,2,0,1,5,3,4],
];
const GF9_MUL: [[u8; 9]; 9] = [
    [0,0,0,0,0,0,0,0,0],
    [0,1,2,3,4,5,6,7,8],
    [0,2,1,6,8,7,3,5,4],
    [0,3,6,4,7,1,8,2,5],
    [0,4,8,7,2,3,5,6,1],
    [0,5,7,1,3,8,2,4,6],
    [0,6,3,8,5,2,4,1,7],
    [0,7,5,2,6,4,1,8,3],
    [0,8,4,5,1,6,7,3,2],
];
const GF9_INV: [u8; 9] = [0, 1, 2, 5, 8, 3, 7, 6, 4];
const GF9_NEG: [u8; 9] = [0, 2, 1, 6, 8, 7, 3, 5, 4];
const GF9_CUBE: [u8; 9] = [0, 1, 2, 7, 8, 6, 5, 3, 4];

fn rref_gf9(rows: &[Vec<u8>]) -> (Vec<Vec<u8>>, Vec<usize>) {
    let k = rows.len();
    let n = rows[0].len();
    let mut a = rows.to_vec();
    let mut pivs = Vec::new();
    let mut r = 0;
    for c in 0..n {
        if r == k { break; }
        let Some(p) = (r..k).find(|&i| a[i][c] != 0) else { continue };
        a.swap(r, p);
        let iv = GF9_INV[a[r][c] as usize];
        for x in a[r].iter_mut() { *x = GF9_MUL[*x as usize][iv as usize]; }
        let prow = a[r].clone();
        for i in 0..k {
            if i != r && a[i][c] != 0 {
                let f = GF9_NEG[a[i][c] as usize];
                for j in 0..n { a[i][j] = GF9_ADD[a[i][j] as usize][GF9_MUL[f as usize][prow[j] as usize] as usize]; }
            }
        }
        pivs.push(c);
        r += 1;
    }
    a.truncate(r);
    (a, pivs)
}

fn in_span_gf9(ech: &[Vec<u8>], pivs: &[usize], v: &[u8]) -> bool {
    let mut w = v.to_vec();
    for (r, &c) in pivs.iter().enumerate() {
        let f = w[c];
        if f != 0 {
            let nf = GF9_NEG[f as usize];
            for j in 0..w.len() { w[j] = GF9_ADD[w[j] as usize][GF9_MUL[nf as usize][ech[r][j] as usize] as usize]; }
        }
    }
    w.iter().all(|&x| x == 0)
}

fn verify_closure_gf9(rows: &[Vec<u8>], twist: bool) -> Result<(Vec<Vec<u8>>, Vec<usize>), String> {
    let (ech, pivs) = rref_gf9(rows);
    let k = rows.len();
    let n = rows[0].len();
    if ech.len() != k {
        return Err(format!("rows are linearly dependent (rank {} < {})", ech.len(), k));
    }
    for (ri, row) in rows.iter().enumerate() {
        let mut shifted = vec![0u8; n];
        for i in 0..n {
            let src = row[(i + n - 1) % n];
            shifted[i] = if twist { GF9_CUBE[src as usize] } else { src };
        }
        if !in_span_gf9(&ech, &pivs, &shifted) {
            return Err(format!("code is NOT closed under the {} shift (row {})", if twist { "twisted" } else { "plain" }, ri));
        }
    }
    Ok((ech, pivs))
}

fn pack_root_basis9(rows: &[Vec<u8>]) -> Vec<u64> {
    let k = rows.len();
    let n = rows[0].len();
    let mut out = Vec::with_capacity(k * 8);
    for r in 0..k {
        let mut p = [0u64; 8];
        for j in 0..n {
            let d = rows[r][j];
            let c0 = d % 3;
            let c1 = d / 3;
            let hi = if j >= 64 { 2 } else { 0 };
            let bit = 1u64 << (j & 63);
            if c0 == 1 { p[0 + hi] |= bit; }
            else if c0 == 2 { p[1 + hi] |= bit; }
            if c1 == 1 { p[4 + hi] |= bit; }
            else if c1 == 2 { p[5 + hi] |= bit; }
        }
        out.extend_from_slice(&p);
    }
    out
}

fn unpack_vec9(v: &[u64; 8], n: usize) -> Vec<u8> {
    let mut out = vec![0u8; n];
    for j in 0..n {
        let hi = if j >= 64 { 2 } else { 0 };
        let bit = 1u64 << (j & 63);
        let c0 = if (v[0 + hi] & bit) != 0 { 1 } else if (v[1 + hi] & bit) != 0 { 2 } else { 0 };
        let c1 = if (v[4 + hi] & bit) != 0 { 1 } else if (v[5 + hi] & bit) != 0 { 2 } else { 0 };
        out[j] = c0 + 3 * c1;
    }
    out
}

// Host-side split generator (exact mirror of kernel's left-to-right prefix replay!)
fn gen_split_jobs9(rows: &[Vec<u8>], f: usize, t: usize, split: usize) -> (Vec<u64>, Vec<u32>, Option<(u32, Vec<u8>)>) {
    let n = rows[0].len();
    let mut paths = Vec::new();
    let mut plens = Vec::new();
    let mut wit: Option<(u32, Vec<u8>)> = None;

    fn rec(
        basis: Vec<Vec<u8>>, done: usize, s: usize, path: u64, plen: u32,
        n: usize, f: usize, t: usize, split: usize,
        paths: &mut Vec<u64>, plens: &mut Vec<u32>, wit: &mut Option<(u32, Vec<u8>)>,
    ) {
        if wit.is_some() { return; }
        let d = basis.len();
        let mut cur_done = done;
        let mut cur_s = s;
        let mut cur_path = path;
        let mut cur_plen = plen;
        loop {
            if d <= t || cur_done == n {
                for lead in 0..d {
                    let rest = d - lead - 1;
                    let mut tot = 1u64;
                    for _ in 0..rest { tot *= 9; }
                    for code in 0..tot {
                        let mut w = basis[lead].clone();
                        let mut x = code;
                        for i in 0..rest {
                            let a = (x % 9) as u8;
                            x /= 9;
                            if a != 0 {
                                for j in 0..n {
                                    w[j] = GF9_ADD[w[j] as usize][GF9_MUL[a as usize][basis[lead + 1 + i][j] as usize] as usize];
                                }
                            }
                        }
                        let wt = w.iter().filter(|&&c| c != 0).count() as u32;
                        if wt > 0 && (wt as usize) <= f {
                            *wit = Some((wt, w));
                            return;
                        }
                    }
                }
                return;
            }
            if cur_done >= split {
                paths.push(cur_path);
                plens.push(cur_plen);
                return;
            }
            let j = cur_done;
            let Some(piv) = (0..d).find(|&i| basis[i][j] != 0) else {
                cur_done += 1;
                continue;
            };
            // Branch 0: restrict vanishing at j
            let pinv = GF9_INV[basis[piv][j] as usize];
            let mut sub = Vec::with_capacity(d - 1);
            for i in 0..d {
                if i == piv { continue; }
                let mut v = basis[i].clone();
                let c = v[j];
                if c != 0 {
                    let a = GF9_NEG[GF9_MUL[c as usize][pinv as usize] as usize];
                    for col in 0..n {
                        v[col] = GF9_ADD[v[col] as usize][GF9_MUL[a as usize][basis[piv][col] as usize] as usize];
                    }
                }
                sub.push(v);
            }
            assert!(cur_plen < 63);
            rec(sub, cur_done + 1, cur_s, cur_path, cur_plen + 1, n, f, t, split, paths, plens, wit);
            if wit.is_some() { return; }
            // Branch 1: nonzero at j
            if (cur_s + 1) * n > f * (cur_done + 1) {
                return;
            }
            cur_path |= 1u64 << cur_plen;
            cur_plen += 1;
            cur_s += 1;
            cur_done += 1;
        }
    }

    rec(rows.to_vec(), 0, 0, 0, 0, n, f, t, split, &mut paths, &mut plens, &mut wit);
    (paths, plens, wit)
}

struct CudaProverGF9 {
    cu_sync: CuCtxSyncFn,
    cu_alloc: CuMemAllocFn,
    cu_free: CuMemFreeFn,
    cu_htod: CuMemcpyHtoDFn,
    cu_dtoh: CuMemcpyDtoHFn,
    cu_launch: CuLaunchKernelFn,
    fn_dfs: *mut c_void,
}

impl CudaProverGF9 {
    fn init(quiet: bool) -> Self {
        unsafe {
            let dirs = [
                ".venv\\Lib\\site-packages\\nvidia\\cuda_nvrtc\\bin",
                "..\\.venv\\Lib\\site-packages\\nvidia\\cuda_nvrtc\\bin",
            ];
            let mut nvrtc_path = String::new();
            for d in &dirs {
                let p = Path::new(d).join("nvrtc64_120_0.dll");
                if p.exists() {
                    let abs_dir = fs::canonicalize(d).unwrap();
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
            let cu_dev_name: CuDeviceGetNameFn = load_sym(h_cuda, "cuDeviceGetName");
            let cu_dev_attr: CuDeviceGetAttrFn = load_sym(h_cuda, "cuDeviceGetAttribute");
            let cu_ctx_create: CuCtxCreateFn = load_sym(h_cuda, "cuCtxCreate_v2");
            let cu_sync: CuCtxSyncFn = load_sym(h_cuda, "cuCtxSynchronize");
            let cu_mod_load: CuModuleLoadDataFn = load_sym(h_cuda, "cuModuleLoadData");
            let cu_mod_fn: CuModuleGetFnFn = load_sym(h_cuda, "cuModuleGetFunction");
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
            let mut nbuf = [0u8; 128];
            cu_dev_name(nbuf.as_mut_ptr() as *mut c_char, 128, dev);
            let gpu_name = std::ffi::CStr::from_ptr(nbuf.as_ptr() as *const c_char).to_string_lossy().to_string();
            let (mut cmaj, mut cmin, mut sm) = (0i32, 0i32, 0i32);
            cu_dev_attr(&mut cmaj, 75, dev);
            cu_dev_attr(&mut cmin, 76, dev);
            cu_dev_attr(&mut sm, 16, dev);
            let mut ctx: *mut c_void = std::ptr::null_mut();
            assert_eq!(cu_ctx_create(&mut ctx, 0, dev), 0);

            let c_src = CString::new(CUDA_SRC_GF9).unwrap();
            let c_fn = CString::new("skew_gpu_prover_gf9.cu").unwrap();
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
            let mut fn_dfs: *mut c_void = std::ptr::null_mut();
            assert_eq!(cu_mod_fn(&mut fn_dfs, module, CString::new("skew_dfs_gf9_kernel").unwrap().as_ptr()), 0);
            if !quiet {
                println!("[CUDA] GF(9) Skew/Cyclic Prover Ready: {} (CC {}.{}, {} SMs, PTX {} bytes)", gpu_name, cmaj, cmin, sm, psz);
            }
            Self { cu_sync, cu_alloc, cu_free, cu_htod, cu_dtoh, cu_launch, fn_dfs }
        }
    }

    fn prove_file(&self, rows_path: &str, f: usize, t: usize, split: usize, twist: bool, chunk_sz: usize, quiet: bool) -> Result<bool, String> {
        let t0 = Instant::now();
        let text = fs::read_to_string(rows_path).map_err(|e| format!("cannot read {}: {}", rows_path, e))?;
        let mut rows: Vec<Vec<u8>> = Vec::new();
        for line in text.lines() {
            let digits: Vec<u8> = line.bytes().filter(|b| b.is_ascii_digit()).map(|b| b - b'0').collect();
            if !digits.is_empty() {
                if digits.iter().any(|&x| x >= 9) {
                    return Err("digit >= 9 in GF(9) rows file".to_string());
                }
                rows.push(digits);
            }
        }
        let k = rows.len();
        if k == 0 || k > 32 { return Err(format!("invalid k={}", k)); }
        let n = rows[0].len();
        if n < 2 || n > 128 || rows.iter().any(|r| r.len() != n) {
            return Err(format!("invalid or unequal row lengths (n={})", n));
        }
        if t < 1 || t > 4 {
            return Err(format!("leaf threshold T must be in 1..=4 (got {})", t));
        }
        let (ech, pivs) = verify_closure_gf9(&rows, twist)?;

        let (mut paths, mut plens, early_wit) = gen_split_jobs9(&rows, f, t, split);
        if let Some((wt, w)) = early_wit {
            assert!(in_span_gf9(&ech, &pivs, &w), "Internal error: witness not in span!");
            let ws: String = w.iter().map(|&c| (b'0' + c) as char).collect();
            if !quiet {
                println!("WITNESS file={} [{},{}] F={} wt={} (early before split) word={}", rows_path, n, k, f, wt, ws);
            }
            return Ok(false);
        }

        let n_jobs = paths.len();
        let mut st = 0x9E3779B97F4A7C15u64;
        for i in (1..n_jobs).rev() {
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            let j = (st as usize) % (i + 1);
            paths.swap(i, j);
            plens.swap(i, j);
        }
        if !quiet {
            println!("START file={} q=9 [{},{}] F={} T={} split={} twist={} jobs={} (split_gen={:.2}s)",
                rows_path, n, k, f, t, split, if twist { 1 } else { 0 }, n_jobs, t0.elapsed().as_secs_f64());
        }

        let root_packed = pack_root_basis9(&rows);
        let (mut tot_words, mut tot_nodes, mut tot_leaves, mut tot_done_jobs) = (0u64, 0u64, 0u64, 0u64);
        let mut found_wit: Option<(u32, Vec<u8>)> = None;

        if n_jobs > 0 {
            unsafe {
                let (mut d_root, mut d_paths, mut d_plens) = (0u64, 0u64, 0u64);
                let (mut d_found, mut d_wit_wt, mut d_wit_vec) = (0u64, 0u64, 0u64);
                let (mut d_words, mut d_nodes, mut d_leaves, mut d_done_jobs) = (0u64, 0u64, 0u64, 0u64);
                let max_c = chunk_sz.min(n_jobs);
                assert_eq!((self.cu_alloc)(&mut d_root, root_packed.len() * 8), 0);
                assert_eq!((self.cu_alloc)(&mut d_paths, max_c * 8), 0);
                assert_eq!((self.cu_alloc)(&mut d_plens, max_c * 4), 0);
                assert_eq!((self.cu_alloc)(&mut d_found, 4), 0);
                assert_eq!((self.cu_alloc)(&mut d_wit_wt, 4), 0);
                assert_eq!((self.cu_alloc)(&mut d_wit_vec, 8 * 8), 0);
                assert_eq!((self.cu_alloc)(&mut d_words, 8), 0);
                assert_eq!((self.cu_alloc)(&mut d_nodes, 8), 0);
                assert_eq!((self.cu_alloc)(&mut d_leaves, 8), 0);
                assert_eq!((self.cu_alloc)(&mut d_done_jobs, 8), 0);

                assert_eq!((self.cu_htod)(d_root, root_packed.as_ptr() as *const c_void, root_packed.len() * 8), 0);
                let zero_i32 = 0i32;
                let zero_u64 = 0u64;
                assert_eq!((self.cu_htod)(d_found, &zero_i32 as *const i32 as *const c_void, 4), 0);
                assert_eq!((self.cu_htod)(d_words, &zero_u64 as *const u64 as *const c_void, 8), 0);
                assert_eq!((self.cu_htod)(d_nodes, &zero_u64 as *const u64 as *const c_void, 8), 0);
                assert_eq!((self.cu_htod)(d_leaves, &zero_u64 as *const u64 as *const c_void, 8), 0);
                assert_eq!((self.cu_htod)(d_done_jobs, &zero_u64 as *const u64 as *const c_void, 8), 0);

                let mut last_log = Instant::now();
                let mut offset = 0usize;
                while offset < n_jobs {
                    let cnt = (n_jobs - offset).min(max_c);
                    assert_eq!((self.cu_htod)(d_paths, paths[offset..offset + cnt].as_ptr() as *const c_void, cnt * 8), 0);
                    assert_eq!((self.cu_htod)(d_plens, plens[offset..offset + cnt].as_ptr() as *const c_void, cnt * 4), 0);

                    let mut nj_i = cnt as i32;
                    let (mut n_i, mut k_i, mut f_i, mut t_i, mut sp_i) = (n as i32, k as i32, f as i32, t as i32, split as i32);
                    let mut params: [*mut c_void; 16] = [
                        &mut d_root as *mut u64 as *mut c_void,
                        &mut d_paths as *mut u64 as *mut c_void,
                        &mut d_plens as *mut u64 as *mut c_void,
                        &mut nj_i as *mut i32 as *mut c_void,
                        &mut n_i as *mut i32 as *mut c_void,
                        &mut k_i as *mut i32 as *mut c_void,
                        &mut f_i as *mut i32 as *mut c_void,
                        &mut t_i as *mut i32 as *mut c_void,
                        &mut sp_i as *mut i32 as *mut c_void,
                        &mut d_found as *mut u64 as *mut c_void,
                        &mut d_wit_wt as *mut u64 as *mut c_void,
                        &mut d_wit_vec as *mut u64 as *mut c_void,
                        &mut d_words as *mut u64 as *mut c_void,
                        &mut d_nodes as *mut u64 as *mut c_void,
                        &mut d_leaves as *mut u64 as *mut c_void,
                        &mut d_done_jobs as *mut u64 as *mut c_void,
                    ];
                    let warps_per_blk = 4usize;
                    let blocks = ((cnt + warps_per_blk - 1) / warps_per_blk) as u32;
                    assert_eq!((self.cu_launch)(self.fn_dfs, blocks, 1, 1, (warps_per_blk * 32) as u32, 1, 1, 0, std::ptr::null_mut(), params.as_mut_ptr(), std::ptr::null_mut()), 0);
                    assert_eq!((self.cu_sync)(), 0);

                    offset += cnt;
                    let mut h_found = 0i32;
                    assert_eq!((self.cu_dtoh)(&mut h_found as *mut i32 as *mut c_void, d_found, 4), 0);
                    assert_eq!((self.cu_dtoh)(&mut tot_words as *mut u64 as *mut c_void, d_words, 8), 0);
                    if h_found != 0 {
                        let mut wt = 0u32;
                        let mut wv = [0u64; 8];
                        assert_eq!((self.cu_dtoh)(&mut wt as *mut u32 as *mut c_void, d_wit_wt, 4), 0);
                        assert_eq!((self.cu_dtoh)(wv.as_mut_ptr() as *mut c_void, d_wit_vec, 8 * 8), 0);
                        let w = unpack_vec9(&wv, n);
                        assert!(in_span_gf9(&ech, &pivs, &w), "GPU witness failed host span check!");
                        let host_wt = w.iter().filter(|&&c| c != 0).count() as u32;
                        assert_eq!(host_wt, wt);
                        found_wit = Some((wt, w));
                        break;
                    }
                    if !quiet && (last_log.elapsed().as_secs_f64() >= 10.0 || offset == n_jobs) {
                        let dt = t0.elapsed().as_secs_f64();
                        let rate = (tot_words as f64) / dt.max(1e-6) / 1e9;
                        println!("  [{:6.1}s] jobs {:7}/{:7} ({:5.1}%) | words={:14} ({:.2} B/s)",
                            dt, offset, n_jobs, 100.0 * (offset as f64) / (n_jobs as f64), tot_words, rate);
                        last_log = Instant::now();
                    }
                }
                assert_eq!((self.cu_dtoh)(&mut tot_nodes as *mut u64 as *mut c_void, d_nodes, 8), 0);
                assert_eq!((self.cu_dtoh)(&mut tot_leaves as *mut u64 as *mut c_void, d_leaves, 8), 0);
                assert_eq!((self.cu_dtoh)(&mut tot_done_jobs as *mut u64 as *mut c_void, d_done_jobs, 8), 0);

                (self.cu_free)(d_root); (self.cu_free)(d_paths); (self.cu_free)(d_plens);
                (self.cu_free)(d_found); (self.cu_free)(d_wit_wt); (self.cu_free)(d_wit_vec);
                (self.cu_free)(d_words); (self.cu_free)(d_nodes); (self.cu_free)(d_leaves);
                (self.cu_free)(d_done_jobs);
            }
        }

        let dt = t0.elapsed().as_secs_f64();
        let rate = (tot_words as f64) / dt.max(1e-6) / 1e9;
        if let Some((wt, w)) = found_wit {
            let ws: String = w.iter().map(|&c| (b'0' + c) as char).collect();
            if !quiet {
                println!("WITNESS file={} q=9 [{},{}] F={} wt={} words={} ({:.2}s, {:.2} B/s) word={}",
                    rows_path, n, k, f, wt, tot_words, dt, rate, ws);
            }
            Ok(false)
        } else {
            assert_eq!(tot_done_jobs, n_jobs as u64, "Incomplete GPU execution: done_jobs={} != n_jobs={}", tot_done_jobs, n_jobs);
            if !quiet {
                println!("PROVED file={} q=9 [{},{}] no nonzero word of weight <= {} | jobs_done={}/{} nodes={} leaves={} words={} ({:.2}s, {:.2} B/s)",
                    rows_path, n, k, f, tot_done_jobs, n_jobs, tot_nodes, tot_leaves, tot_words, dt, rate);
            }
            Ok(true)
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: skew_gpu_prover_gf9 <rows.txt> <F> [T=3] [split=20] [twist=1] [chunk=16384]");
        eprintln!("   or: skew_gpu_prover_gf9 --batch <manifest.txt>");
        std::process::exit(2);
    }
    if args[1] == "--batch" {
        // Batch validation mode: each line is `path F T split twist expect` (expect: PROVED | WITNESS | REJECT)
        let gpu = CudaProverGF9::init(false);
        let text = fs::read_to_string(&args[2]).expect("cannot read batch manifest");
        let mut total = 0usize;
        let mut fails = 0usize;
        let t0 = Instant::now();
        for line in text.lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() < 6 { continue; }
            let path = parts[0];
            let f: usize = parts[1].parse().unwrap();
            let t: usize = parts[2].parse().unwrap();
            let split: usize = parts[3].parse().unwrap();
            let twist: bool = parts[4] != "0";
            let expect = parts[5];
            total += 1;
            let res = gpu.prove_file(path, f, t, split, twist, 4096, true);
            let ok = match (expect, &res) {
                ("PROVED", Ok(true)) => true,
                ("WITNESS", Ok(false)) => true,
                ("REJECT", Err(_)) => true,
                _ => false,
            };
            if !ok {
                fails += 1;
                eprintln!("FAIL: {} F={} T={} split={} twist={} expect={} got={:?}", path, f, t, split, twist, expect, res);
            }
        }
        println!("[BATCH VALIDATION] tests={} failures={} ({:.2}s)", total, fails, t0.elapsed().as_secs_f64());
        std::process::exit(if fails == 0 { 0 } else { 1 });
    }
    let gpu = CudaProverGF9::init(false);
    let rows_path = &args[1];
    let f: usize = args[2].parse().unwrap();
    let t: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(3);
    let split: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(20);
    let twist: bool = args.get(5).map(|s| s != "0").unwrap_or(true);
    let chunk: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(16384);
    match gpu.prove_file(rows_path, f, t, split, twist, chunk, false) {
        Ok(proved) => std::process::exit(if proved { 0 } else { 1 }),
        Err(msg) => {
            eprintln!("ERROR: {}", msg);
            std::process::exit(2);
        }
    }
}
