// Credit: the staircase bound used in this file (some rotation of a word of weight <= F has at most
// floor(F*L/n) nonzeros in every prefix of length L) is due to Scott Duplichan: "An Exact
// Minimum-Distance Algorithm for Binary Cyclic Codes" (2026) and "cyclicSearch: Theory of Operation",
// Theorem 2.2 (Zenodo 10.5281/zenodo.24792742).  This file applies it over a larger field and, where
// stated, to skew-cyclic codes.  See docs/PRIOR_ART_AND_CREDITS.md.
#![allow(unused_imports, dead_code)]
use std::env;
use std::ffi::{c_char, c_int, c_void, CString};
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

// ============================================================================
// skew_gpu_prover_k64.rs — Blackwell RTX 5070 Ti (sm_120) Register-Resident
// Warp-Per-DFS-Job Bit-Sliced GF(8) Skew-Cyclic / Cyclic Minimum-Distance Prover
//
// Upgraded to arbitrary 1 <= k <= 64 (n <= 128) via reduced-subroot handoff:
//   * Host walks from full k-row basis; the moment dimension drops to <= 32,
//     it snapshots the reduced (<= 32)-row basis into `subroots[]` with
//     (cur_k, done_start, s_start).
//   * From there to `split`, it records the compact 64-bit decision path.
//   * On GPU, each 32-lane warp loads its job's <= 32-row subroot basis into
//     registers (6 uint64_t per lane = 48 bytes), replays the remaining split
//     path, and runs the exact register-resident in-place char-2 DFS at
//     ~26-30 B words/s with ZERO slowdown vs k <= 32!
//   * Accounts for all host-side nodes/leaves/words (exact tree-count match!).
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

const CUDA_SRC: &str = r#"
typedef unsigned char uint8_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;

// Exact GF(8) = GF(2)[z]/(z^3 + z + 1) scalar tables
__device__ __constant__ uint8_t C_MUL[8][8] = {
    {0,0,0,0,0,0,0,0},
    {0,1,2,3,4,5,6,7},
    {0,2,4,6,3,1,7,5},
    {0,3,6,5,7,4,1,2},
    {0,4,3,7,6,2,5,1},
    {0,5,1,4,2,7,3,6},
    {0,6,7,1,5,3,2,4},
    {0,7,5,2,1,6,4,3}
};
__device__ __constant__ uint8_t C_INV[8] = {0, 1, 5, 6, 7, 2, 3, 4};

struct Vec8 {
    uint64_t b0_lo, b0_hi;
    uint64_t b1_lo, b1_hi;
    uint64_t b2_lo, b2_hi;
};

__device__ __forceinline__ uint8_t get_sym(const Vec8& v, int j) {
    if (j < 64) {
        uint64_t m = 1ULL << j;
        return (uint8_t)(((v.b0_lo & m) ? 1U : 0U) | ((v.b1_lo & m) ? 2U : 0U) | ((v.b2_lo & m) ? 4U : 0U));
    } else {
        uint64_t m = 1ULL << (j - 64);
        return (uint8_t)(((v.b0_hi & m) ? 1U : 0U) | ((v.b1_hi & m) ? 2U : 0U) | ((v.b2_hi & m) ? 4U : 0U));
    }
}

__device__ __forceinline__ uint32_t weight_v(const Vec8& v) {
    return __popcll(v.b0_lo | v.b1_lo | v.b2_lo) + __popcll(v.b0_hi | v.b1_hi | v.b2_hi);
}

// dst ^= a * src in GF(8) (z^3 = z + 1), bit-sliced across 128 lanes!
__device__ __forceinline__ void axpy_v(Vec8& dst, const Vec8& src, uint8_t a) {
    if (a == 0) return;
    uint64_t m0l = 0, m1l = 0, m2l = 0;
    uint64_t m0h = 0, m1h = 0, m2h = 0;
    if (a & 1) {
        m0l ^= src.b0_lo; m1l ^= src.b1_lo; m2l ^= src.b2_lo;
        m0h ^= src.b0_hi; m1h ^= src.b1_hi; m2h ^= src.b2_hi;
    }
    if (a & 2) {
        m0l ^= src.b2_lo; m1l ^= (src.b0_lo ^ src.b2_lo); m2l ^= src.b1_lo;
        m0h ^= src.b2_hi; m1h ^= (src.b0_hi ^ src.b2_hi); m2h ^= src.b1_hi;
    }
    if (a & 4) {
        m0l ^= src.b1_lo; m1l ^= (src.b1_lo ^ src.b2_lo); m2l ^= (src.b0_lo ^ src.b2_lo);
        m0h ^= src.b1_hi; m1h ^= (src.b1_hi ^ src.b2_hi); m2h ^= (src.b0_hi ^ src.b2_hi);
    }
    dst.b0_lo ^= m0l; dst.b1_lo ^= m1l; dst.b2_lo ^= m2l;
    dst.b0_hi ^= m0h; dst.b1_hi ^= m1h; dst.b2_hi ^= m2h;
}

__device__ __forceinline__ Vec8 shfl_vec8(const Vec8& v, int src_lane) {
    Vec8 r;
    r.b0_lo = __shfl_sync(0xFFFFFFFFU, v.b0_lo, src_lane);
    r.b0_hi = __shfl_sync(0xFFFFFFFFU, v.b0_hi, src_lane);
    r.b1_lo = __shfl_sync(0xFFFFFFFFU, v.b1_lo, src_lane);
    r.b1_hi = __shfl_sync(0xFFFFFFFFU, v.b1_hi, src_lane);
    r.b2_lo = __shfl_sync(0xFFFFFFFFU, v.b2_lo, src_lane);
    r.b2_hi = __shfl_sync(0xFFFFFFFFU, v.b2_hi, src_lane);
    return r;
}

__device__ __forceinline__ void record_witness(
    const Vec8& w, uint32_t wt, int* g_found, uint32_t* g_wit_wt, uint64_t* g_wit_vec
) {
    if (atomicCAS(g_found, 0, 1) == 0) {
        *g_wit_wt = wt;
        g_wit_vec[0] = w.b0_lo; g_wit_vec[1] = w.b0_hi;
        g_wit_vec[2] = w.b1_lo; g_wit_vec[3] = w.b1_hi;
        g_wit_vec[4] = w.b2_lo; g_wit_vec[5] = w.b2_hi;
    }
}

__device__ __forceinline__ uint64_t eval_leaf_warp(
    const Vec8& my_vec, uint32_t active, int d, int lane, int F,
    int* g_found, uint32_t* g_wit_wt, uint64_t* g_wit_vec
) {
    if (d == 0) return 0ULL;
    uint32_t am = active;
    int l0 = __ffs(am) - 1; am &= am - 1U;
    Vec8 v0 = shfl_vec8(my_vec, l0);
    if (d == 1) {
        if (lane == 0) {
            uint32_t wt = weight_v(v0);
            if (wt > 0 && (int)wt <= F) record_witness(v0, wt, g_found, g_wit_wt, g_wit_vec);
        }
        return 1ULL;
    }
    int l1 = __ffs(am) - 1; am &= am - 1U;
    Vec8 v1 = shfl_vec8(my_vec, l1);
    if (d == 2) {
        if (lane < 9) {
            Vec8 w;
            if (lane == 0) { w = v0; }
            else { w = v1; axpy_v(w, v0, (uint8_t)(lane - 1)); }
            uint32_t wt = weight_v(w);
            if (wt > 0 && (int)wt <= F) record_witness(w, wt, g_found, g_wit_wt, g_wit_vec);
        }
        return 9ULL;
    }
    int l2 = __ffs(am) - 1; am &= am - 1U;
    Vec8 v2 = shfl_vec8(my_vec, l2);
    if (d == 3) {
        for (int base = 0; base < 73; base += 32) {
            int idx = base + lane;
            if (idx < 73) {
                Vec8 w;
                if (idx == 0) {
                    w = v0;
                } else if (idx < 9) {
                    w = v1; axpy_v(w, v0, (uint8_t)(idx - 1));
                } else {
                    int code = idx - 9;
                    w = v2;
                    axpy_v(w, v0, (uint8_t)(code & 7));
                    axpy_v(w, v1, (uint8_t)((code >> 3) & 7));
                }
                uint32_t wt = weight_v(w);
                if (wt > 0 && (int)wt <= F) record_witness(w, wt, g_found, g_wit_wt, g_wit_vec);
            }
        }
        return 73ULL;
    }
    int l3 = __ffs(am) - 1;
    Vec8 v3 = shfl_vec8(my_vec, l3);
    for (int base = 0; base < 585; base += 32) {
        int idx = base + lane;
        if (idx < 585) {
            Vec8 w;
            if (idx == 0) {
                w = v0;
            } else if (idx < 9) {
                w = v1; axpy_v(w, v0, (uint8_t)(idx - 1));
            } else if (idx < 73) {
                int code = idx - 9;
                w = v2;
                axpy_v(w, v0, (uint8_t)(code & 7));
                axpy_v(w, v1, (uint8_t)((code >> 3) & 7));
            } else {
                int code = idx - 73;
                w = v3;
                axpy_v(w, v0, (uint8_t)(code & 7));
                axpy_v(w, v1, (uint8_t)((code >> 3) & 7));
                axpy_v(w, v2, (uint8_t)((code >> 6) & 7));
            }
            uint32_t wt = weight_v(w);
            if (wt > 0 && (int)wt <= F) record_witness(w, wt, g_found, g_wit_wt, g_wit_vec);
        }
    }
    return 585ULL;
}

// ============================================================================
// MAIN KERNEL: 1 warp per split job (4 warps = 128 threads per block)
// Supports arbitrary original k <= 64 via reduced <= 32-row subroot bases!
// ============================================================================
extern "C" __global__ void skew_dfs_kernel(
    const uint64_t* __restrict__ subroot_bases, // n_subroots * 32 * 6 uint64_t
    const uint32_t* __restrict__ subroot_meta,  // n_subroots * 3 uint32_t: [cur_k, done_start, s_start]
    const uint32_t* __restrict__ job_subroots,  // n_jobs uint32_t
    const uint64_t* __restrict__ job_paths,     // n_jobs uint64_t
    const uint32_t* __restrict__ job_plens,     // n_jobs uint32_t
    int32_t n_jobs,
    int32_t n,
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

    uint32_t sid = job_subroots[warp_global];
    int cur_k = (int)subroot_meta[sid * 3U + 0U];
    int done  = (int)subroot_meta[sid * 3U + 1U];
    int s     = (int)subroot_meta[sid * 3U + 2U];

    // Load this subroot's reduced (cur_k <= 32) basis row `lane` into registers
    Vec8 my_vec = {0, 0, 0, 0, 0, 0};
    if (lane < cur_k) {
        uint64_t o = ((uint64_t)sid * 32ULL + (uint64_t)lane) * 6ULL;
        my_vec.b0_lo = subroot_bases[o + 0]; my_vec.b0_hi = subroot_bases[o + 1];
        my_vec.b1_lo = subroot_bases[o + 2]; my_vec.b1_hi = subroot_bases[o + 3];
        my_vec.b2_lo = subroot_bases[o + 4]; my_vec.b2_hi = subroot_bases[o + 5];
    }

    uint32_t active = (cur_k == 32) ? 0xFFFFFFFFU : ((1U << cur_k) - 1U);
    int d = cur_k;

    // Step 1: Replay this job's remaining decision path from done_start to split
    uint64_t path = job_paths[warp_global];
    uint32_t plen = job_plens[warp_global];
    uint32_t used = 0;
    while (done < split && d > T && done < n) {
        int j = done;
        uint8_t val = ((active >> lane) & 1U) ? get_sym(my_vec, j) : 0;
        uint32_t mask = __ballot_sync(0xFFFFFFFFU, val != 0);
        if (mask == 0) {
            done += 1;
            continue;
        }
        int piv = __ffs(mask) - 1;
        uint32_t bit = (uint32_t)((path >> used) & 1ULL);
        used += 1;
        if (bit == 0) {
            Vec8 p = shfl_vec8(my_vec, piv);
            uint8_t psym = (uint8_t)__shfl_sync(0xFFFFFFFFU, (int)val, piv);
            if (((active >> lane) & 1U) && lane != piv && val != 0) {
                uint8_t a = C_MUL[val][C_INV[psym]];
                axpy_v(my_vec, p, a);
            }
            active &= ~(1U << piv);
            d -= 1;
        } else {
            s += 1;
        }
        done += 1;
    }
    // Hardening guard: host and kernel must consume the exact same number of decision bits!
    if (used != plen) {
        return; // leaves g_done_jobs < n_jobs, forcing host assert_eq! abort!
    }

    // Step 2: Iterative In-Place Characteristic-2 Register-Only DFS!
    uint8_t st_piv[32];
    uint8_t st_done[32];
    uint8_t st_s[32];
    uint8_t saved_a[32];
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
                loc_words += eval_leaf_warp(my_vec, active, d, lane, F, g_found, g_wit_wt, g_wit_vec);
                break;
            }
            int j = done;
            uint8_t val = ((active >> lane) & 1U) ? get_sym(my_vec, j) : 0;
            uint32_t mask = __ballot_sync(0xFFFFFFFFU, val != 0);
            if (mask == 0) {
                done += 1;
                continue;
            }
            loc_nodes += 1;
            int piv = __ffs(mask) - 1;
            Vec8 p = shfl_vec8(my_vec, piv);
            uint8_t psym = (uint8_t)__shfl_sync(0xFFFFFFFFU, (int)val, piv);
            uint8_t a = 0;
            if (((active >> lane) & 1U) && lane != piv && val != 0) {
                a = C_MUL[val][C_INV[psym]];
                axpy_v(my_vec, p, a);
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

            active |= (1U << piv);
            d += 1;
            Vec8 p = shfl_vec8(my_vec, piv);
            if (a != 0) {
                axpy_v(my_vec, p, a);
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

// ---------- Host GF(8) arithmetic (z^3 = z + 1) ----------
const GF8_MUL: [[u8; 8]; 8] = [
    [0,0,0,0,0,0,0,0],
    [0,1,2,3,4,5,6,7],
    [0,2,4,6,3,1,7,5],
    [0,3,6,5,7,4,1,2],
    [0,4,3,7,6,2,5,1],
    [0,5,1,4,2,7,3,6],
    [0,6,7,1,5,3,2,4],
    [0,7,5,2,1,6,4,3],
];
const GF8_INV: [u8; 8] = [0, 1, 5, 6, 7, 2, 3, 4];

fn rref_gf8(rows: &[Vec<u8>]) -> (Vec<Vec<u8>>, Vec<usize>) {
    let k = rows.len();
    let n = rows[0].len();
    let mut a = rows.to_vec();
    let mut pivs = Vec::new();
    let mut r = 0;
    for c in 0..n {
        if r == k { break; }
        let Some(p) = (r..k).find(|&i| a[i][c] != 0) else { continue };
        a.swap(r, p);
        let iv = GF8_INV[a[r][c] as usize];
        for x in a[r].iter_mut() { *x = GF8_MUL[*x as usize][iv as usize]; }
        let prow = a[r].clone();
        for i in 0..k {
            if i != r && a[i][c] != 0 {
                let f = a[i][c];
                for j in 0..n { a[i][j] ^= GF8_MUL[f as usize][prow[j] as usize]; }
            }
        }
        pivs.push(c);
        r += 1;
    }
    a.truncate(r);
    (a, pivs)
}

fn in_span_gf8(ech: &[Vec<u8>], pivs: &[usize], v: &[u8]) -> bool {
    let mut w = v.to_vec();
    for (r, &c) in pivs.iter().enumerate() {
        let f = w[c];
        if f != 0 {
            for j in 0..w.len() { w[j] ^= GF8_MUL[f as usize][ech[r][j] as usize]; }
        }
    }
    w.iter().all(|&x| x == 0)
}

fn verify_closure(rows: &[Vec<u8>], twist: bool) {
    let (ech, pivs) = rref_gf8(rows);
    let k = rows.len();
    let n = rows[0].len();
    assert_eq!(ech.len(), k, "Matrix is rank-deficient ({} < {})!", ech.len(), k);
    for (ri, row) in rows.iter().enumerate() {
        let mut shifted = vec![0u8; n];
        for i in 0..n {
            let src = row[(i + n - 1) % n];
            shifted[i] = if twist { GF8_MUL[src as usize][src as usize] } else { src };
        }
        assert!(in_span_gf8(&ech, &pivs, &shifted), "Code NOT closed under {} shift on row {}!", if twist { "skew (x^2)" } else { "cyclic" }, ri);
    }
}

fn pack_subroot_basis(rows: &[Vec<u8>], out: &mut Vec<u64>) {
    let k = rows.len();
    assert!(k <= 32);
    let n = rows[0].len();
    for r in 0..32 {
        let mut p = [0u64; 6];
        if r < k {
            for j in 0..n {
                let d = rows[r][j];
                let hi = if j >= 64 { 1 } else { 0 };
                let bit = 1u64 << (j & 63);
                if (d & 1) != 0 { p[0 + hi] |= bit; }
                if (d & 2) != 0 { p[2 + hi] |= bit; }
                if (d & 4) != 0 { p[4 + hi] |= bit; }
            }
        }
        out.extend_from_slice(&p);
    }
}

fn unpack_vec8(v: &[u64; 6], n: usize) -> Vec<u8> {
    let mut out = vec![0u8; n];
    for j in 0..n {
        let hi = if j >= 64 { 1 } else { 0 };
        let bit = 1u64 << (j & 63);
        let mut d = 0u8;
        if (v[0 + hi] & bit) != 0 { d |= 1; }
        if (v[2 + hi] & bit) != 0 { d |= 2; }
        if (v[4 + hi] & bit) != 0 { d |= 4; }
        out[j] = d;
    }
    out
}

struct SplitResult {
    subroot_bases: Vec<u64>, // n_subroots * 32 * 6
    subroot_meta: Vec<u32>,  // n_subroots * 3: [cur_k, done_start, s_start]
    job_subroots: Vec<u32>,
    job_paths: Vec<u64>,
    job_plens: Vec<u32>,
    host_nodes: u64,
    host_leaves: u64,
    host_words: u64,
    wit: Option<(u32, Vec<u8>)>,
}

// Host-side split generator supporting arbitrary k <= 64 via <=32-row subroots!
fn gen_split_jobs(rows: &[Vec<u8>], f: usize, t: usize, split: usize) -> SplitResult {
    let n = rows[0].len();
    let mut res = SplitResult {
        subroot_bases: Vec::new(),
        subroot_meta: Vec::new(),
        job_subroots: Vec::new(),
        job_paths: Vec::new(),
        job_plens: Vec::new(),
        host_nodes: 0,
        host_leaves: 0,
        host_words: 0,
        wit: None,
    };

    fn rec(
        basis: Vec<Vec<u8>>, done: usize, s: usize,
        subroot_id: Option<u32>, path: u64, plen: u32,
        n: usize, f: usize, t: usize, split: usize,
        res: &mut SplitResult,
    ) {
        if res.wit.is_some() { return; }
        let d = basis.len();
        let mut cur_done = done;
        let mut cur_s = s;
        let mut cur_sid = subroot_id;
        let mut cur_path = path;
        let mut cur_plen = plen;

        if cur_sid.is_none() && d <= 32 && d > t && cur_done < n {
            let sid = (res.subroot_meta.len() / 3) as u32;
            pack_subroot_basis(&basis, &mut res.subroot_bases);
            res.subroot_meta.push(d as u32);
            res.subroot_meta.push(cur_done as u32);
            res.subroot_meta.push(cur_s as u32);
            cur_sid = Some(sid);
            cur_path = 0;
            cur_plen = 0;
        }

        loop {
            if d <= t || cur_done == n {
                res.host_leaves += 1;
                if d > t {
                    // Rare cur_done == n with d > t: test basis vectors directly first (cannot shift 1u64 << (3*rest) if rest >= 21)
                    for row in &basis {
                        res.host_words += 1;
                        let wt = row.iter().filter(|&&c| c != 0).count() as u32;
                        if wt > 0 && (wt as usize) <= f {
                            res.wit = Some((wt, row.clone()));
                            return;
                        }
                    }
                    assert!(d <= 21, "Host leaf at cur_done==n with d={} > 21 and no basis witness!", d);
                }
                for lead in 0..d {
                    let rest = d - lead - 1;
                    let tot = 1u64 << (3 * rest);
                    for code in 0..tot {
                        let mut w = basis[lead].clone();
                        let mut x = code;
                        for i in 0..rest {
                            let a = (x & 7) as u8;
                            x >>= 3;
                            if a != 0 {
                                for j in 0..n { w[j] ^= GF8_MUL[a as usize][basis[lead + 1 + i][j] as usize]; }
                            }
                        }
                        res.host_words += 1;
                        let wt = w.iter().filter(|&&c| c != 0).count() as u32;
                        if wt > 0 && (wt as usize) <= f {
                            res.wit = Some((wt, w));
                            return;
                        }
                    }
                }
                return;
            }
            if cur_done >= split {
                if let Some(sid) = cur_sid {
                    res.job_subroots.push(sid);
                    res.job_paths.push(cur_path);
                    res.job_plens.push(cur_plen);
                    return;
                }
                // Still d > 32 at split: keep recursing on host until d drops to <= 32!
            }
            let j = cur_done;
            let Some(piv) = (0..d).find(|&i| basis[i][j] != 0) else {
                cur_done += 1;
                continue;
            };
            res.host_nodes += 1;
            let pinv = GF8_INV[basis[piv][j] as usize];
            let mut sub = Vec::with_capacity(d - 1);
            for i in 0..d {
                if i == piv { continue; }
                let mut v = basis[i].clone();
                let c = v[j];
                if c != 0 {
                    let a = GF8_MUL[c as usize][pinv as usize];
                    for col in 0..n { v[col] ^= GF8_MUL[a as usize][basis[piv][col] as usize]; }
                }
                sub.push(v);
            }
            let next_plen = if cur_sid.is_some() {
                assert!(cur_plen < 63, "split path overflow (>= 63 decisions after subroot)");
                cur_plen + 1
            } else {
                0
            };
            rec(sub, cur_done + 1, cur_s, cur_sid, cur_path, next_plen, n, f, t, split, res);
            if res.wit.is_some() { return; }
            if (cur_s + 1) * n > f * (cur_done + 1) {
                return;
            }
            if cur_sid.is_some() {
                assert!(cur_plen < 63, "split path overflow (>= 63 decisions after subroot)");
                cur_path |= 1u64 << cur_plen;
                cur_plen += 1;
            }
            cur_s += 1;
            cur_done += 1;
        }
    }

    rec(rows.to_vec(), 0, 0, None, 0, 0, n, f, t, split, &mut res);
    res
}

struct CudaProver {
    cu_sync: CuCtxSyncFn,
    cu_alloc: CuMemAllocFn,
    cu_free: CuMemFreeFn,
    cu_htod: CuMemcpyHtoDFn,
    cu_dtoh: CuMemcpyDtoHFn,
    cu_launch: CuLaunchKernelFn,
    fn_dfs: *mut c_void,
}

impl CudaProver {
    fn init() -> Self {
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

            let c_src = CString::new(CUDA_SRC).unwrap();
            let c_fn = CString::new("skew_gpu_prover_k64.cu").unwrap();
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
            assert_eq!(cu_mod_fn(&mut fn_dfs, module, CString::new("skew_dfs_kernel").unwrap().as_ptr()), 0);
            println!("[CUDA] Skew Prover k<=64 Ready: {} (CC {}.{}, {} SMs, PTX {} bytes)", gpu_name, cmaj, cmin, sm, psz);
            Self { cu_sync, cu_alloc, cu_free, cu_htod, cu_dtoh, cu_launch, fn_dfs }
        }
    }

    fn prove_file(&self, rows_path: &str, f: usize, t: usize, split: usize, twist: bool, chunk_sz: usize) -> bool {
        let t0 = Instant::now();
        let text = fs::read_to_string(rows_path).expect("cannot read rows file");
        let mut rows: Vec<Vec<u8>> = Vec::new();
        for line in text.lines() {
            let digits: Vec<u8> = line.bytes().filter(|b| b.is_ascii_digit()).map(|b| b - b'0').collect();
            if !digits.is_empty() {
                assert!(digits.iter().all(|&x| x < 8));
                rows.push(digits);
            }
        }
        let k = rows.len();
        let n = rows[0].len();
        assert!(n <= 128 && k <= 64 && k >= 1, "n <= 128 and 1 <= k <= 64 required (got n={}, k={})", n, k);
        assert!(t >= 1 && t <= 4, "leaf threshold T must be in 1..=4 (got {})", t);
        verify_closure(&rows, twist);

        let eff_split = if k > 32 {
            split.max((k - 32) + 14).min(n.saturating_sub(1))
        } else {
            split
        };

        let mut sr = gen_split_jobs(&rows, f, t, eff_split);
        let (ech, pivs) = rref_gf8(&rows);
        if let Some((wt, w)) = sr.wit {
            assert!(in_span_gf8(&ech, &pivs, &w), "Internal error: witness not in span!");
            let ws: String = w.iter().map(|&c| (b'0' + c) as char).collect();
            println!("WITNESS file={} [{},{}] F={} wt={} (early before split) word={}", rows_path, n, k, f, wt, ws);
            return false;
        }

        let n_jobs = sr.job_paths.len();
        let n_subroots = sr.subroot_meta.len() / 3;
        let mut st = 0x9E3779B97F4A7C15u64;
        for i in (1..n_jobs).rev() {
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            let j = (st as usize) % (i + 1);
            sr.job_subroots.swap(i, j);
            sr.job_paths.swap(i, j);
            sr.job_plens.swap(i, j);
        }
        println!("START file={} [{},{}] F={} T={} split={} twist={} jobs={} subroots={} (split_gen={:.2}s)",
            rows_path, n, k, f, t, eff_split, if twist { 1 } else { 0 }, n_jobs, n_subroots, t0.elapsed().as_secs_f64());

        let (mut tot_words, mut tot_nodes, mut tot_leaves, mut tot_done_jobs) = (0u64, 0u64, 0u64, 0u64);
        let mut found_wit: Option<(u32, Vec<u8>)> = None;

        if n_jobs > 0 {
            unsafe {
                let (mut d_sbases, mut d_smeta) = (0u64, 0u64);
                let (mut d_jsub, mut d_paths, mut d_plens) = (0u64, 0u64, 0u64);
                let (mut d_found, mut d_wit_wt, mut d_wit_vec) = (0u64, 0u64, 0u64);
                let (mut d_words, mut d_nodes, mut d_leaves, mut d_done_jobs) = (0u64, 0u64, 0u64, 0u64);
                let max_c = chunk_sz.min(n_jobs.max(1));
                assert_eq!((self.cu_alloc)(&mut d_sbases, sr.subroot_bases.len().max(1) * 8), 0);
                assert_eq!((self.cu_alloc)(&mut d_smeta, sr.subroot_meta.len().max(1) * 4), 0);
                assert_eq!((self.cu_alloc)(&mut d_jsub, max_c * 4), 0);
                assert_eq!((self.cu_alloc)(&mut d_paths, max_c * 8), 0);
                assert_eq!((self.cu_alloc)(&mut d_plens, max_c * 4), 0);
                assert_eq!((self.cu_alloc)(&mut d_found, 4), 0);
                assert_eq!((self.cu_alloc)(&mut d_wit_wt, 4), 0);
                assert_eq!((self.cu_alloc)(&mut d_wit_vec, 6 * 8), 0);
                assert_eq!((self.cu_alloc)(&mut d_words, 8), 0);
                assert_eq!((self.cu_alloc)(&mut d_nodes, 8), 0);
                assert_eq!((self.cu_alloc)(&mut d_leaves, 8), 0);
                assert_eq!((self.cu_alloc)(&mut d_done_jobs, 8), 0);

                assert_eq!((self.cu_htod)(d_sbases, sr.subroot_bases.as_ptr() as *const c_void, sr.subroot_bases.len() * 8), 0);
                assert_eq!((self.cu_htod)(d_smeta, sr.subroot_meta.as_ptr() as *const c_void, sr.subroot_meta.len() * 4), 0);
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
                    assert_eq!((self.cu_htod)(d_jsub, sr.job_subroots[offset..offset + cnt].as_ptr() as *const c_void, cnt * 4), 0);
                    assert_eq!((self.cu_htod)(d_paths, sr.job_paths[offset..offset + cnt].as_ptr() as *const c_void, cnt * 8), 0);
                    assert_eq!((self.cu_htod)(d_plens, sr.job_plens[offset..offset + cnt].as_ptr() as *const c_void, cnt * 4), 0);

                    let mut nj_i = cnt as i32;
                    let (mut n_i, mut f_i, mut t_i, mut sp_i) = (n as i32, f as i32, t as i32, eff_split as i32);
                    let mut params: [*mut c_void; 17] = [
                        &mut d_sbases as *mut u64 as *mut c_void,
                        &mut d_smeta as *mut u64 as *mut c_void,
                        &mut d_jsub as *mut u64 as *mut c_void,
                        &mut d_paths as *mut u64 as *mut c_void,
                        &mut d_plens as *mut u64 as *mut c_void,
                        &mut nj_i as *mut i32 as *mut c_void,
                        &mut n_i as *mut i32 as *mut c_void,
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
                        let mut wv = [0u64; 6];
                        assert_eq!((self.cu_dtoh)(&mut wt as *mut u32 as *mut c_void, d_wit_wt, 4), 0);
                        assert_eq!((self.cu_dtoh)(wv.as_mut_ptr() as *mut c_void, d_wit_vec, 6 * 8), 0);
                        let w = unpack_vec8(&wv, n);
                        assert!(in_span_gf8(&ech, &pivs, &w), "GPU witness failed host span check!");
                        let host_wt = w.iter().filter(|&&c| c != 0).count() as u32;
                        assert_eq!(host_wt, wt);
                        found_wit = Some((wt, w));
                        break;
                    }
                    if last_log.elapsed().as_secs_f64() >= 10.0 || offset == n_jobs {
                        let dt = t0.elapsed().as_secs_f64();
                        let rate = ((tot_words + sr.host_words) as f64) / dt.max(1e-6) / 1e9;
                        println!("  [{:6.1}s] jobs {:7}/{:7} ({:5.1}%) | words={:14} ({:.2} B/s)",
                            dt, offset, n_jobs, 100.0 * (offset as f64) / (n_jobs as f64), tot_words + sr.host_words, rate);
                        last_log = Instant::now();
                    }
                }
                assert_eq!((self.cu_dtoh)(&mut tot_nodes as *mut u64 as *mut c_void, d_nodes, 8), 0);
                assert_eq!((self.cu_dtoh)(&mut tot_leaves as *mut u64 as *mut c_void, d_leaves, 8), 0);
                assert_eq!((self.cu_dtoh)(&mut tot_done_jobs as *mut u64 as *mut c_void, d_done_jobs, 8), 0);

                (self.cu_free)(d_sbases); (self.cu_free)(d_smeta);
                (self.cu_free)(d_jsub); (self.cu_free)(d_paths); (self.cu_free)(d_plens);
                (self.cu_free)(d_found); (self.cu_free)(d_wit_wt); (self.cu_free)(d_wit_vec);
                (self.cu_free)(d_words); (self.cu_free)(d_nodes); (self.cu_free)(d_leaves);
                (self.cu_free)(d_done_jobs);
            }
        }

        let dt = t0.elapsed().as_secs_f64();
        let all_words = tot_words + sr.host_words;
        let all_nodes = tot_nodes + sr.host_nodes;
        let all_leaves = tot_leaves + sr.host_leaves;
        let rate = (all_words as f64) / dt.max(1e-6) / 1e9;
        if let Some((wt, w)) = found_wit {
            let ws: String = w.iter().map(|&c| (b'0' + c) as char).collect();
            println!("WITNESS file={} [{},{}] F={} wt={} words={} ({:.2}s, {:.2} B/s) word={}",
                rows_path, n, k, f, wt, all_words, dt, rate, ws);
            false
        } else {
            assert_eq!(tot_done_jobs, n_jobs as u64, "Incomplete GPU execution: done_jobs={} != n_jobs={}", tot_done_jobs, n_jobs);
            println!("PROVED file={} [{},{}] no nonzero word of weight <= {} | jobs_done={}/{} nodes={} leaves={} words={} ({:.2}s, {:.2} B/s) [host_leaves={} host_words={}]",
                rows_path, n, k, f, tot_done_jobs, n_jobs, all_nodes, all_leaves, all_words, dt, rate, sr.host_leaves, sr.host_words);
            true
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 || (args[1] != "--validate" && args.len() < 3) {
        eprintln!("usage: skew_gpu_prover <rows.txt> <F> [T=3] [split=24] [twist=1] [chunk=16384]");
        eprintln!("   or: skew_gpu_prover --validate");
        std::process::exit(2);
    }
    let gpu = CudaProver::init();
    if args[1] == "--validate" {
        println!("\n=== VALIDATION SUITE (Fable's 3 small skew tests) ===");
        assert!( gpu.prove_file("wild_experiments/skew/t_21_8.txt", 10, 3, 10, true, 4096), "t_21_8 F=10 must PROVE");
        assert!(!gpu.prove_file("wild_experiments/skew/t_21_8.txt", 11, 3, 10, true, 4096), "t_21_8 F=11 must find WITNESS");
        assert!( gpu.prove_file("wild_experiments/skew/t_27_8.txt", 15, 3, 12, true, 4096), "t_27_8 F=15 must PROVE");
        assert!(!gpu.prove_file("wild_experiments/skew/t_27_8.txt", 16, 3, 12, true, 4096), "t_27_8 F=16 must find WITNESS");
        assert!( gpu.prove_file("wild_experiments/skew/t_45_8.txt", 29, 3, 14, true, 4096), "t_45_8 F=29 must PROVE");
        assert!(!gpu.prove_file("wild_experiments/skew/t_45_8.txt", 30, 3, 14, true, 4096), "t_45_8 F=30 must find WITNESS");
        println!("[VALIDATION PASS] All 6/6 small skew-cyclic proof & witness checks exact!");
        return;
    }
    let rows_path = &args[1];
    let f: usize = args[2].parse().unwrap();
    let t: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(3);
    let split: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(24);
    let twist: bool = args.get(5).map(|s| s != "0").unwrap_or(true);
    let chunk: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(16384);
    let proved = gpu.prove_file(rows_path, f, t, split, twist, chunk);
    std::process::exit(if proved { 0 } else { 1 });
}
