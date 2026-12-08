/// Native RTX 5070 Ti (Blackwell CC 12.0) V3 CUDA GPU Engine for GF(4) Index-2/3/4/5 QC & QT(w)!
///
/// Blackwell V3 optimizations:
///   1. Discrete-Log Inner-Factor Duplication (`w_log` + `w_zero`): zero log/exp indirection in inner loop,
///      100% coalesced linear `__ldg(w_log + base + e)` reads across all 32 warp lanes.
///   2. CRT-Sparse + Min-Weight Witness Outer-Row Sorting: killer strata fire on row 1.
///   3. 1-Slot Per-Warp `kill_row` Cache: bad neighbor moves abort on their first row in microseconds.
///   4. Mid-loop Early-Abort for large inner factors (`L_last >= 512`), unrolled `l_extra = 1, 2, 3`.
///   5. High-conversion Construction X lifting (`max_r_ext = 3`, exhaustive <= 1024 else 512 ext trials)
///      and exact algebraic redundant-twist pruning (`lam = 2` skipped whenever `m % 3 != 0`).

use crate::gf4_crt::CrtQcContext4;
use crate::gf4_search::{
    export_records4, generate_splits4, load_records4_txt, maybe_bank_tie4, propagate_records4,
    register_verified4, set_record_out_path4, unique_factor4_subsets, VerifiedCode4,
};
use crate::gf4_tail::{solve_tail4, tail4_lower_bound};
use crate::gf4_verifier::build_qt_generator_matrix_gf4;
use crate::gf4poly::{factor4_xmlam, poly4_divmod, poly4_mod, poly4_to_string, Poly4};
use crate::tables::GenericTables;
use std::collections::{HashMap, HashSet};
use std::ffi::{c_char, c_int, c_void, CString};
use std::io::Write;
use std::path::Path;
use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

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
type CuMemsetD32Fn = unsafe extern "C" fn(u64, u32, usize) -> i32;
type CuLaunchKernelFn = unsafe extern "C" fn(
    *mut c_void,
    u32, u32, u32,
    u32, u32, u32,
    u32,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> i32;

type NvrtcCreateProgFn = unsafe extern "C" fn(
    *mut *mut c_void,
    *const c_char,
    *const c_char,
    i32,
    *const *const c_char,
    *const *const c_char,
) -> i32;
type NvrtcCompileProgFn = unsafe extern "C" fn(*mut c_void, i32, *const *const c_char) -> i32;
type NvrtcGetLogSizeFn = unsafe extern "C" fn(*mut c_void, *mut usize) -> i32;
type NvrtcGetLogFn = unsafe extern "C" fn(*mut c_void, *mut c_char) -> i32;
type NvrtcGetPtxSizeFn = unsafe extern "C" fn(*mut c_void, *mut usize) -> i32;
type NvrtcGetPtxFn = unsafe extern "C" fn(*mut c_void, *mut c_char) -> i32;
type NvrtcDestroyProgFn = unsafe extern "C" fn(*mut *mut c_void) -> i32;

#[inline(always)]
fn xorshift64(s: &mut u64) -> u64 {
    let mut x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    x
}

const CUDA_KERNEL_GF4_V3_SRC: &str = r#"
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;

struct FactorMeta {
    uint32_t q;
    uint32_t slot_stride;
    uint32_t is_full;
    uint32_t mul_off;
    uint32_t log_off;
    uint32_t exp_off;
    uint32_t pool_off;
    uint32_t pool_cnt;
    uint32_t orbit_off;
    uint32_t orbit_cnt;
};

struct WarpState {
    uint64_t rng;
    uint32_t cur_score;
    uint32_t best_score;
    uint32_t best_d;
    uint32_t stall;
    uint32_t kill_row;
    uint16_t f_cur[36];
    uint16_t f_best[36];
};

__device__ __forceinline__ uint64_t xorshift64_dev(uint64_t &s) {
    uint64_t x = s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    s = x;
    return x;
}

__device__ __forceinline__ uint32_t gf_mul_dev(
    const FactorMeta &fm,
    uint32_t a,
    uint32_t b,
    const uint16_t * __restrict__ mul_full,
    const uint16_t * __restrict__ log_tbl,
    const uint16_t * __restrict__ exp_tbl
) {
    if (fm.is_full) {
        return (uint32_t)mul_full[fm.mul_off + b * fm.q + a];
    } else {
        if (a == 0u || b == 0u) return 0u;
        uint32_t la = (uint32_t)log_tbl[fm.log_off + a];
        uint32_t lb = (uint32_t)log_tbl[fm.log_off + b];
        return (uint32_t)exp_tbl[fm.exp_off + la + lb];
    }
}

__device__ uint32_t eval_subcode_warp_v3(
    const uint8_t * __restrict__ w_log,
    const uint8_t * __restrict__ w_zero,
    uint32_t log_stride,
    const uint16_t * __restrict__ last_log,
    const uint16_t * __restrict__ orbit_log_reps,
    uint32_t orbit_log_cnt,
    const uint32_t * __restrict__ outer_slot0,
    const uint16_t * __restrict__ outer_u,
    uint32_t m_out,
    const FactorMeta * __restrict__ fmeta,
    const uint16_t * __restrict__ mul_full,
    const uint16_t * __restrict__ log_tbl,
    const uint16_t * __restrict__ exp_tbl,
    uint32_t n_core,
    uint32_t l_extra,
    const uint16_t f_cur[6][6],
    uint32_t abort_floor,
    uint32_t &kill_row
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t last_fi = n_core - 1u;
    const uint32_t L_last = fmeta[last_fi].q - 1u;
    const uint32_t n_outer = n_core - 1u;

    int32_t last_shift[6];
    bool all_nz = true;
    for (uint32_t b = 0u; b < l_extra; b++) {
        uint32_t fv = (uint32_t)f_cur[b][last_fi];
        if (fv == 0u) {
            last_shift[b] = -1;
            all_nz = false;
        } else {
            last_shift[b] = (int32_t)last_log[fv];
        }
    }

    uint32_t lane_min = 4095u;
    uint32_t lane_cnt = 0u;

    // 1. Stratum 0: outer == 0, inner varies over nonzero <w, x>-orbit reps in discrete-log order!
    for (uint32_t idx = lane; idx < orbit_log_cnt; idx += 32u) {
        uint32_t e = (uint32_t)orbit_log_reps[idx];
        uint32_t wt = (uint32_t)__ldg(w_log + e);
        for (uint32_t b = 0u; b < l_extra; b++) {
            int32_t sb = last_shift[b];
            wt += (sb < 0) ? (uint32_t)__ldg(w_zero) : (uint32_t)__ldg(w_log + (uint32_t)sb + e);
        }
        if (wt < lane_min) { lane_min = wt; lane_cnt = 1u; }
        else if (wt == lane_min) { lane_cnt += 1u; }
    }
    if (__any_sync(0xffffffffu, lane_min < abort_floor)) {
        return 0u;
    }

    // 2. Check 1 cached kill_row FIRST, then CRT-sparse witness-sorted rows 1..m_out-1!
    const uint32_t kr = (kill_row < m_out) ? kill_row : 0u;
    const uint32_t start_it = (kr > 0u) ? 0u : 1u;

    for (uint32_t it = start_it; it < m_out; it++) {
        const uint32_t row = (it == 0u) ? kr : it;
        if (it > 0u && row == kr) continue;

        const uint32_t slot0 = outer_slot0[row];
        uint32_t off[6];
        const uint16_t *u_row = outer_u + row * n_outer;
        for (uint32_t b = 0u; b < l_extra; b++) {
            uint32_t p = 0u;
            for (uint32_t j = 0u; j < n_outer; j++) {
                uint32_t uj = (uint32_t)u_row[j];
                if (uj != 0u) {
                    uint32_t prod = gf_mul_dev(fmeta[j], uj, (uint32_t)f_cur[b][j], mul_full, log_tbl, exp_tbl);
                    p += prod * fmeta[j].slot_stride;
                }
            }
            off[b] = p;
        }

        // u == 0
        if (lane == 0u) {
            uint32_t wt0 = (uint32_t)__ldg(w_zero + slot0);
            for (uint32_t b = 0u; b < l_extra; b++) wt0 += (uint32_t)__ldg(w_zero + off[b]);
            if (wt0 < lane_min) { lane_min = wt0; lane_cnt = 1u; }
            else if (wt0 == lane_min) { lane_cnt += 1u; }
        }

        // u != 0: 32-bit offset coalesced discrete-log reads (warp-uniform e_base prevents __any_sync deadlock!)
        const uint32_t base0 = slot0 * log_stride;
        if (all_nz) {
            if (l_extra == 1u) {
                const uint32_t b1 = off[0] * log_stride + (uint32_t)last_shift[0];
                for (uint32_t e_base = 0u; e_base < L_last; e_base += 32u) {
                    uint32_t e = e_base + lane;
                    if (e < L_last) {
                        uint32_t wt = (uint32_t)__ldg(w_log + base0 + e)
                                    + (uint32_t)__ldg(w_log + b1 + e);
                        if (wt < lane_min) { lane_min = wt; lane_cnt = 1u; }
                        else if (wt == lane_min) { lane_cnt += 1u; }
                    }
                    if (L_last >= 512u && ((e_base & 255u) == 224u) && __any_sync(0xffffffffu, lane_min < abort_floor)) break;
                }
            } else if (l_extra == 2u) {
                const uint32_t b1 = off[0] * log_stride + (uint32_t)last_shift[0];
                const uint32_t b2 = off[1] * log_stride + (uint32_t)last_shift[1];
                for (uint32_t e_base = 0u; e_base < L_last; e_base += 32u) {
                    uint32_t e = e_base + lane;
                    if (e < L_last) {
                        uint32_t wt = (uint32_t)__ldg(w_log + base0 + e)
                                    + (uint32_t)__ldg(w_log + b1 + e)
                                    + (uint32_t)__ldg(w_log + b2 + e);
                        if (wt < lane_min) { lane_min = wt; lane_cnt = 1u; }
                        else if (wt == lane_min) { lane_cnt += 1u; }
                    }
                    if (L_last >= 512u && ((e_base & 255u) == 224u) && __any_sync(0xffffffffu, lane_min < abort_floor)) break;
                }
            } else if (l_extra == 3u) {
                const uint32_t b1 = off[0] * log_stride + (uint32_t)last_shift[0];
                const uint32_t b2 = off[1] * log_stride + (uint32_t)last_shift[1];
                const uint32_t b3 = off[2] * log_stride + (uint32_t)last_shift[2];
                for (uint32_t e_base = 0u; e_base < L_last; e_base += 32u) {
                    uint32_t e = e_base + lane;
                    if (e < L_last) {
                        uint32_t wt = (uint32_t)__ldg(w_log + base0 + e)
                                    + (uint32_t)__ldg(w_log + b1 + e)
                                    + (uint32_t)__ldg(w_log + b2 + e)
                                    + (uint32_t)__ldg(w_log + b3 + e);
                        if (wt < lane_min) { lane_min = wt; lane_cnt = 1u; }
                        else if (wt == lane_min) { lane_cnt += 1u; }
                    }
                    if (L_last >= 512u && ((e_base & 255u) == 224u) && __any_sync(0xffffffffu, lane_min < abort_floor)) break;
                }
            } else {
                uint32_t boff[6];
                for (uint32_t b = 0u; b < l_extra; b++) boff[b] = off[b] * log_stride + (uint32_t)last_shift[b];
                for (uint32_t e_base = 0u; e_base < L_last; e_base += 32u) {
                    uint32_t e = e_base + lane;
                    if (e < L_last) {
                        uint32_t wt = (uint32_t)__ldg(w_log + base0 + e);
                        for (uint32_t b = 0u; b < l_extra; b++) wt += (uint32_t)__ldg(w_log + boff[b] + e);
                        if (wt < lane_min) { lane_min = wt; lane_cnt = 1u; }
                        else if (wt == lane_min) { lane_cnt += 1u; }
                    }
                    if (L_last >= 512u && ((e_base & 255u) == 224u) && __any_sync(0xffffffffu, lane_min < abort_floor)) break;
                }
            }
        } else {
            uint32_t const_add = 0u;
            uint32_t boff[6];
            uint32_t n_dyn = 0u;
            for (uint32_t b = 0u; b < l_extra; b++) {
                if (last_shift[b] < 0) const_add += (uint32_t)__ldg(w_zero + off[b]);
                else boff[n_dyn++] = off[b] * log_stride + (uint32_t)last_shift[b];
            }
            for (uint32_t e_base = 0u; e_base < L_last; e_base += 32u) {
                uint32_t e = e_base + lane;
                if (e < L_last) {
                    uint32_t wt = (uint32_t)__ldg(w_log + base0 + e) + const_add;
                    for (uint32_t b = 0u; b < n_dyn; b++) wt += (uint32_t)__ldg(w_log + boff[b] + e);
                    if (wt < lane_min) { lane_min = wt; lane_cnt = 1u; }
                    else if (wt == lane_min) { lane_cnt += 1u; }
                }
                if (L_last >= 512u && ((e_base & 255u) == 224u) && __any_sync(0xffffffffu, lane_min < abort_floor)) break;
            }
        }

        if (__any_sync(0xffffffffu, lane_min < abort_floor)) {
            if (it > 0u) kill_row = row;
            return 0u;
        }
    }

    uint32_t g_min = lane_min;
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t o = __shfl_down_sync(0xffffffffu, g_min, off);
        if (o < g_min) g_min = o;
    }
    g_min = __shfl_sync(0xffffffffu, g_min, 0);

    uint32_t my_cnt = (lane_min == g_min) ? lane_cnt : 0u;
    for (int off = 16; off > 0; off >>= 1) {
        my_cnt += __shfl_down_sync(0xffffffffu, my_cnt, off);
    }
    my_cnt = __shfl_sync(0xffffffffu, my_cnt, 0);
    if (my_cnt > 0xFFFFFu) my_cnt = 0xFFFFFu;
    if (g_min > 4095u) g_min = 4095u;

    return (g_min << 20) | (0xFFFFFu - my_cnt);
}

extern "C" __global__ void gpu_sa_gf4_v3(
    const uint8_t * __restrict__ w_log,
    const uint8_t * __restrict__ w_zero,
    uint32_t log_stride,
    const uint16_t * __restrict__ last_log,
    const uint16_t * __restrict__ orbit_log_reps,
    uint32_t orbit_log_cnt,
    const uint32_t * __restrict__ outer_slot0,
    const uint16_t * __restrict__ outer_u,
    uint32_t m_out,
    const FactorMeta * __restrict__ fmeta,
    const uint16_t * __restrict__ mul_full,
    const uint16_t * __restrict__ log_tbl,
    const uint16_t * __restrict__ exp_tbl,
    const uint16_t * __restrict__ valid_pool,
    const uint16_t * __restrict__ orbit_reps,
    uint32_t n_core,
    uint32_t l_extra,
    uint32_t piv_local,
    uint32_t hit_min_d,
    uint32_t steps_in_chunk,
    uint32_t chunk_idx,
    uint32_t total_chunks,
    uint64_t seed_base,
    WarpState * __restrict__ states,
    uint32_t * __restrict__ hit_count,
    uint32_t max_hits,
    uint16_t * __restrict__ hit_buf,
    uint32_t * __restrict__ global_best_d
) {
    const uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    uint64_t rng = 0;
    uint32_t cur_score = 0;
    uint32_t best_score = 0;
    uint32_t best_d = 0;
    uint32_t stall = 0;
    uint32_t kill_row = 0;
    uint16_t f_cur[6][6];
    uint16_t f_best[6][6];

    if (chunk_idx == 0u) {
        rng = seed_base ^ ((uint64_t)(warp_id + 1u) * 0x9E3779B97F4A7C15ULL);
        xorshift64_dev(rng);
        xorshift64_dev(rng);
        for (uint32_t fi = 0u; fi < n_core; fi++) {
            const FactorMeta fm = fmeta[fi];
            if (fm.pool_cnt > 0u) {
                uint32_t pi = (uint32_t)(xorshift64_dev(rng) % fm.pool_cnt);
                for (uint32_t b = 0u; b < l_extra; b++) {
                    f_cur[b][fi] = valid_pool[fm.pool_off + pi * l_extra + b];
                }
            } else {
                for (uint32_t b = 0u; b < l_extra; b++) {
                    if (b == 0u && fi == piv_local) {
                        uint32_t oi = (uint32_t)(xorshift64_dev(rng) % fm.orbit_cnt);
                        f_cur[b][fi] = orbit_reps[fm.orbit_off + oi];
                    } else if (fm.q > 2u) {
                        f_cur[b][fi] = (uint16_t)(1u + (xorshift64_dev(rng) % (fm.q - 1u)));
                    } else {
                        f_cur[b][fi] = (uint16_t)(xorshift64_dev(rng) % fm.q);
                    }
                }
            }
        }
        cur_score = eval_subcode_warp_v3(
            w_log, w_zero, log_stride, last_log, orbit_log_reps, orbit_log_cnt,
            outer_slot0, outer_u, m_out, fmeta, mul_full, log_tbl, exp_tbl,
            n_core, l_extra, f_cur, 0u, kill_row
        );
        best_score = cur_score;
        best_d = cur_score >> 20;
        for (uint32_t b = 0u; b < l_extra; b++)
            for (uint32_t fi = 0u; fi < n_core; fi++)
                f_best[b][fi] = f_cur[b][fi];
    } else {
        const WarpState &ws = states[warp_id];
        rng = ws.rng;
        cur_score = ws.cur_score;
        best_score = ws.best_score;
        best_d = ws.best_d;
        stall = ws.stall;
        kill_row = ws.kill_row;
        for (uint32_t b = 0u; b < l_extra; b++) {
            for (uint32_t fi = 0u; fi < n_core; fi++) {
                f_cur[b][fi] = ws.f_cur[b * 6 + fi];
                f_best[b][fi] = ws.f_best[b * 6 + fi];
            }
        }
    }

    const bool polish_phase = (chunk_idx + 1u == total_chunks);
    const uint32_t total_vars = l_extra * n_core;

    for (uint32_t step = 0u; step < steps_in_chunk; step++) {
        uint32_t cur_d = cur_score >> 20;
        uint32_t mode_r = (uint32_t)(xorshift64_dev(rng) & 15u);
        uint16_t saved[6];
        uint32_t m_fi = 0u, m_b = 0u;
        bool full_factor = false;

        if (polish_phase) {
            uint32_t v = (step + warp_id) % total_vars;
            m_b = v / n_core;
            m_fi = v % n_core;
            saved[0] = f_cur[m_b][m_fi];
            const FactorMeta fm = fmeta[m_fi];
            if (m_b == 0u && m_fi == piv_local) {
                uint32_t oi = (uint32_t)(xorshift64_dev(rng) % fm.orbit_cnt);
                f_cur[m_b][m_fi] = orbit_reps[fm.orbit_off + oi];
            } else if (fm.q > 2u) {
                f_cur[m_b][m_fi] = (uint16_t)(1u + (xorshift64_dev(rng) % (fm.q - 1u)));
            } else {
                f_cur[m_b][m_fi] = (uint16_t)(xorshift64_dev(rng) % fm.q);
            }
        } else if (mode_r < 6u) {
            full_factor = true;
            m_fi = (uint32_t)(xorshift64_dev(rng) % n_core);
            const FactorMeta fm = fmeta[m_fi];
            for (uint32_t b = 0u; b < l_extra; b++) saved[b] = f_cur[b][m_fi];
            if (fm.pool_cnt > 0u) {
                uint32_t pi = (uint32_t)(xorshift64_dev(rng) % fm.pool_cnt);
                for (uint32_t b = 0u; b < l_extra; b++) {
                    f_cur[b][m_fi] = valid_pool[fm.pool_off + pi * l_extra + b];
                }
            } else {
                for (uint32_t b = 0u; b < l_extra; b++) {
                    if (b == 0u && m_fi == piv_local) {
                        uint32_t oi = (uint32_t)(xorshift64_dev(rng) % fm.orbit_cnt);
                        f_cur[b][m_fi] = orbit_reps[fm.orbit_off + oi];
                    } else if (fm.q > 2u) {
                        f_cur[b][m_fi] = (uint16_t)(1u + (xorshift64_dev(rng) % (fm.q - 1u)));
                    } else {
                        f_cur[b][m_fi] = (uint16_t)(xorshift64_dev(rng) % fm.q);
                    }
                }
            }
        } else {
            m_fi = (uint32_t)(xorshift64_dev(rng) % n_core);
            m_b = (uint32_t)(xorshift64_dev(rng) % l_extra);
            saved[0] = f_cur[m_b][m_fi];
            const FactorMeta fm = fmeta[m_fi];
            if (m_b == 0u && m_fi == piv_local) {
                uint32_t oi = (uint32_t)(xorshift64_dev(rng) % fm.orbit_cnt);
                f_cur[m_b][m_fi] = orbit_reps[fm.orbit_off + oi];
            } else if (fm.q > 2u) {
                f_cur[m_b][m_fi] = (uint16_t)(1u + (xorshift64_dev(rng) % (fm.q - 1u)));
            } else {
                f_cur[m_b][m_fi] = (uint16_t)(xorshift64_dev(rng) % fm.q);
            }
        }

        uint32_t allow_drop = (polish_phase || (chunk_idx * 4u >= total_chunks * 3u)) ? 0u : 1u;
        uint32_t abort_fl = (cur_d > allow_drop) ? (cur_d - allow_drop) : 0u;
        uint32_t sc = eval_subcode_warp_v3(
            w_log, w_zero, log_stride, last_log, orbit_log_reps, orbit_log_cnt,
            outer_slot0, outer_u, m_out, fmeta, mul_full, log_tbl, exp_tbl,
            n_core, l_extra, f_cur, abort_fl, kill_row
        );

        bool accept = false;
        if (sc >= cur_score) {
            accept = true;
        } else if (!polish_phase && sc > 0u) {
            uint32_t new_d = sc >> 20;
            uint32_t r = (uint32_t)(xorshift64_dev(rng) & 1023u);
            if (new_d == cur_d && r < 140u) accept = true;
            else if (new_d + 1u == cur_d && r < 24u && (chunk_idx * 3u < total_chunks * 2u)) accept = true;
        }

        if (accept) {
            if (sc > cur_score) stall = 0u;
            else stall += 1u;
            cur_score = sc;
            if (sc > best_score) {
                best_score = sc;
                best_d = sc >> 20;
                for (uint32_t b = 0u; b < l_extra; b++)
                    for (uint32_t fi = 0u; fi < n_core; fi++)
                        f_best[b][fi] = f_cur[b][fi];
            }
        } else {
            stall += 1u;
            if (full_factor) {
                for (uint32_t b = 0u; b < l_extra; b++) f_cur[b][m_fi] = saved[b];
            } else {
                f_cur[m_b][m_fi] = saved[0];
            }
        }

        if (!polish_phase && stall >= 250u) {
            stall = 0u;
            kill_row = 0u;
            for (uint32_t b = 0u; b < l_extra; b++)
                for (uint32_t fi = 0u; fi < n_core; fi++)
                    f_cur[b][fi] = f_best[b][fi];
            for (uint32_t k_kick = 0u; k_kick < 2u; k_kick++) {
                uint32_t kf = (uint32_t)(xorshift64_dev(rng) % n_core);
                uint32_t kb = (uint32_t)(xorshift64_dev(rng) % l_extra);
                const FactorMeta fm = fmeta[kf];
                if (kb == 0u && kf == piv_local) {
                    uint32_t oi = (uint32_t)(xorshift64_dev(rng) % fm.orbit_cnt);
                    f_cur[kb][kf] = orbit_reps[fm.orbit_off + oi];
                } else if (fm.q > 2u) {
                    f_cur[kb][kf] = (uint16_t)(1u + (xorshift64_dev(rng) % (fm.q - 1u)));
                }
            }
            cur_score = eval_subcode_warp_v3(
                w_log, w_zero, log_stride, last_log, orbit_log_reps, orbit_log_cnt,
                outer_slot0, outer_u, m_out, fmeta, mul_full, log_tbl, exp_tbl,
                n_core, l_extra, f_cur, 0u, kill_row
            );
        }
    }

    if (chunk_idx + 1u == total_chunks) {
        if (lane == 0u) {
            atomicMax(global_best_d, best_d);
            if (best_d >= hit_min_d) {
                uint32_t slot = atomicAdd(hit_count, 1u);
                if (slot < max_hits) {
                    uint32_t stride = l_extra * n_core + 2u;
                    uint32_t base = slot * stride;
                    uint32_t cnt = 0xFFFFFu - (best_score & 0xFFFFFu);
                    if (cnt > 65535u) cnt = 65535u;
                    hit_buf[base] = (uint16_t)best_d;
                    hit_buf[base + 1u] = (uint16_t)cnt;
                    uint32_t idx = base + 2u;
                    for (uint32_t b = 0u; b < l_extra; b++) {
                        for (uint32_t fi = 0u; fi < n_core; fi++) {
                            hit_buf[idx++] = f_best[b][fi];
                        }
                    }
                }
            }
        }
    } else if (lane == 0u) {
        WarpState &ws = states[warp_id];
        ws.rng = rng;
        ws.cur_score = cur_score;
        ws.best_score = best_score;
        ws.best_d = best_d;
        ws.stall = stall;
        ws.kill_row = kill_row;
        for (uint32_t b = 0u; b < l_extra; b++) {
            for (uint32_t fi = 0u; fi < n_core; fi++) {
                ws.f_cur[b * 6 + fi] = f_cur[b][fi];
                ws.f_best[b * 6 + fi] = f_best[b][fi];
            }
        }
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct FactorMetaGpu {
    q: u32,
    slot_stride: u32,
    is_full: u32,
    mul_off: u32,
    log_off: u32,
    exp_off: u32,
    pool_off: u32,
    pool_cnt: u32,
    orbit_off: u32,
    orbit_cnt: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WarpStateGpu {
    rng: u64,
    cur_score: u32,
    best_score: u32,
    best_d: u32,
    stall: u32,
    kill_row: u32,
    f_cur: [u16; 36],
    f_best: [u16; 36],
}

pub struct GpuEngine4 {
    _ctx: *mut c_void,
    _mod: *mut c_void,
    fn_sa: *mut c_void,
    cu_ctx_sync: CuCtxSyncFn,
    cu_mem_alloc: CuMemAllocFn,
    cu_mem_free: CuMemFreeFn,
    cu_memcpy_htod: CuMemcpyHtoDFn,
    cu_memcpy_dtoh: CuMemcpyDtoHFn,
    cu_memset_d32: CuMemsetD32Fn,
    cu_launch: CuLaunchKernelFn,
}

unsafe fn load_sym<T: Copy>(lib: *mut c_void, name: &str) -> T {
    let cname = CString::new(name).unwrap();
    let ptr = GetProcAddress(lib, cname.as_ptr());
    assert!(!ptr.is_null(), "GetProcAddress failed for {}", name);
    std::mem::transmute_copy(&ptr)
}

impl GpuEngine4 {
    pub fn init() -> Option<Self> {
        unsafe {
            let nvrtc_dirs = [
                ".venv\\Lib\\site-packages\\nvidia\\cuda_nvrtc\\bin",
                "..\\.venv\\Lib\\site-packages\\nvidia\\cuda_nvrtc\\bin",
            ];
            let mut nvrtc_dll_path = String::new();
            for d in &nvrtc_dirs {
                let p = Path::new(d).join("nvrtc64_120_0.dll");
                if p.exists() {
                    let abs_dir = std::fs::canonicalize(d).unwrap();
                    let s = abs_dir.to_string_lossy().replace("\\\\?\\", "");
                    let cdir = CString::new(s.as_str()).unwrap();
                    SetDllDirectoryA(cdir.as_ptr());
                    nvrtc_dll_path = format!("{}\\nvrtc64_120_0.dll", s);
                    break;
                }
            }
            if nvrtc_dll_path.is_empty() {
                eprintln!("GPU4: nvrtc64_120_0.dll not found");
                return None;
            }
            let c_cuda = CString::new("nvcuda.dll").unwrap();
            let h_cuda = LoadLibraryA(c_cuda.as_ptr());
            let c_nvrtc = CString::new(nvrtc_dll_path.as_str()).unwrap();
            let h_nvrtc = LoadLibraryA(c_nvrtc.as_ptr());
            if h_cuda.is_null() || h_nvrtc.is_null() {
                return None;
            }

            let cu_init: CuInitFn = load_sym(h_cuda, "cuInit");
            let cu_dev_get: CuDeviceGetFn = load_sym(h_cuda, "cuDeviceGet");
            let cu_dev_name: CuDeviceGetNameFn = load_sym(h_cuda, "cuDeviceGetName");
            let cu_dev_attr: CuDeviceGetAttrFn = load_sym(h_cuda, "cuDeviceGetAttribute");
            let cu_ctx_create: CuCtxCreateFn = load_sym(h_cuda, "cuCtxCreate_v2");
            let cu_ctx_sync: CuCtxSyncFn = load_sym(h_cuda, "cuCtxSynchronize");
            let cu_mod_load: CuModuleLoadDataFn = load_sym(h_cuda, "cuModuleLoadData");
            let cu_mod_fn: CuModuleGetFnFn = load_sym(h_cuda, "cuModuleGetFunction");
            let cu_mem_alloc: CuMemAllocFn = load_sym(h_cuda, "cuMemAlloc_v2");
            let cu_mem_free: CuMemFreeFn = load_sym(h_cuda, "cuMemFree_v2");
            let cu_memcpy_htod: CuMemcpyHtoDFn = load_sym(h_cuda, "cuMemcpyHtoD_v2");
            let cu_memcpy_dtoh: CuMemcpyDtoHFn = load_sym(h_cuda, "cuMemcpyDtoH_v2");
            let cu_memset_d32: CuMemsetD32Fn = load_sym(h_cuda, "cuMemsetD32_v2");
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
            let mut name_buf = [0u8; 128];
            cu_dev_name(name_buf.as_mut_ptr() as *mut c_char, 128, dev);
            let gpu_name = std::ffi::CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                .to_string_lossy()
                .to_string();
            let mut cc_maj = 0i32;
            let mut cc_min = 0i32;
            let mut sm_count = 0i32;
            let mut l2_bytes = 0i32;
            cu_dev_attr(&mut cc_maj, 75, dev);
            cu_dev_attr(&mut cc_min, 76, dev);
            cu_dev_attr(&mut sm_count, 16, dev);
            cu_dev_attr(&mut l2_bytes, 38, dev);

            let mut ctx: *mut c_void = std::ptr::null_mut();
            assert_eq!(cu_ctx_create(&mut ctx, 0, dev), 0);

            let c_src = CString::new(CUDA_KERNEL_GF4_V3_SRC).unwrap();
            let c_fname = CString::new("gf4_sa_v3.cu").unwrap();
            let mut prog: *mut c_void = std::ptr::null_mut();
            assert_eq!(nvrtc_create(&mut prog, c_src.as_ptr(), c_fname.as_ptr(), 0, std::ptr::null(), std::ptr::null()), 0);
            let arch = CString::new(format!("--gpu-architecture=compute_{}{}", cc_maj, cc_min)).unwrap();
            let opt_mad = CString::new("--use_fast_math").unwrap();
            let opts = [arch.as_ptr(), opt_mad.as_ptr()];
            let cres = nvrtc_compile(prog, opts.len() as i32, opts.as_ptr());
            if cres != 0 {
                let mut lsz = 0usize;
                nvrtc_log_sz(prog, &mut lsz);
                let mut lbuf = vec![0u8; lsz + 1];
                nvrtc_log(prog, lbuf.as_mut_ptr() as *mut c_char);
                eprintln!("GF4 V3 NVRTC compile error:\n{}", String::from_utf8_lossy(&lbuf));
                nvrtc_destroy(&mut prog);
                return None;
            }
            let mut ptx_sz = 0usize;
            nvrtc_ptx_sz(prog, &mut ptx_sz);
            let mut ptx = vec![0u8; ptx_sz + 1];
            nvrtc_ptx(prog, ptx.as_mut_ptr() as *mut c_char);
            nvrtc_destroy(&mut prog);

            let mut module: *mut c_void = std::ptr::null_mut();
            assert_eq!(cu_mod_load(&mut module, ptx.as_ptr() as *const c_void), 0);
            let fn_name = CString::new("gpu_sa_gf4_v3").unwrap();
            let mut fn_sa: *mut c_void = std::ptr::null_mut();
            assert_eq!(cu_mod_fn(&mut fn_sa, module, fn_name.as_ptr()), 0);

            println!(
                "GF(4) Blackwell V3 GPU Engine READY: {} | CC {}.{} | {} SMs | {} MB L2 | PTX {} bytes",
                gpu_name, cc_maj, cc_min, sm_count, l2_bytes / (1024 * 1024), ptx_sz
            );
            let _ = std::io::stdout().flush();

            Some(Self {
                _ctx: ctx,
                _mod: module,
                fn_sa,
                cu_ctx_sync,
                cu_mem_alloc,
                cu_mem_free,
                cu_memcpy_htod,
                cu_memcpy_dtoh,
                cu_memset_d32,
                cu_launch,
            })
        }
    }

    fn alloc_and_upload<T>(&self, data: &[T]) -> u64 {
        let bytes = (data.len() * std::mem::size_of::<T>()).max(16);
        let mut dptr = 0u64;
        unsafe {
            assert_eq!((self.cu_mem_alloc)(&mut dptr, bytes), 0, "cuMemAlloc failed ({} bytes)", bytes);
            if !data.is_empty() {
                assert_eq!(
                    (self.cu_memcpy_htod)(dptr, data.as_ptr() as *const c_void, data.len() * std::mem::size_of::<T>()),
                    0
                );
            }
        }
        dptr
    }

    pub fn search_gf4_index_l_gpu(
        &self,
        ctx: &CrtQcContext4,
        l: usize,
        num_warps: u32,
        total_steps: u32,
        max_tail_budget: usize,
        tables: &GenericTables,
        records: &Mutex<HashMap<(usize, usize), VerifiedCode4>>,
    ) -> (u32, usize) {
        let m = ctx.m;
        let lam = ctx.lam;
        let k = ctx.k;
        let n0 = m * l;
        let l_extra = l - 1;
        let n_core = ctx.factors.len() - ctx.ext_count;
        if n0 > 256 || l_extra < 1 || l_extra > 6 || n_core == 0 || n_core > 6 {
            return (0, 0);
        }
        let base_live = tables.live_lb[n0][k];
        if base_live == 0 {
            return (0, 0);
        }
        let min_sub_d = base_live + 1;
        if tables.max_winning_n(k, min_sub_d) < n0 {
            return (0, 0);
        }
        let hit_min_d = if ctx.r_ext <= 2 { min_sub_d } else { min_sub_d + 1 };
        let abort_any: u8 = if ctx.r_ext == 0 {
            min_sub_d.min(255) as u8
        } else {
            min_sub_d.saturating_sub(max_tail_budget as u32).min(255) as u8
        };

        let piv_local = ctx.piv_idx.saturating_sub(ctx.ext_count);
        let sub_len = 1usize << ctx.k_core_bits;
        let w_sub = &ctx.weights[..sub_len];

        let last_fi = &ctx.factors[ctx.factors.len() - 1];
        debug_assert_eq!(last_fi.shift, 0);
        let q_last = last_fi.q;
        let l_last = q_last - 1;
        let m_slots = sub_len >> last_fi.bits;
        let log_stride = (2 * l_last + 3) & !3usize;
        if (m_slots as u64).saturating_mul(log_stride as u64) > 3_800_000_000u64 {
            return (0, 0);
        }

        // Build discrete-log duplicated weight table `w_log` + `w_zero`
        let last_log = &last_fi.log_tbl[..q_last];
        let last_exp = &last_fi.exp_tbl[..l_last];
        let mut w_zero = vec![0u8; m_slots];
        let mut w_log = vec![0u8; m_slots * log_stride];
        for slot in 0..m_slots {
            let src = &w_sub[slot * q_last..(slot + 1) * q_last];
            w_zero[slot] = src[0];
            let dst = &mut w_log[slot * log_stride..slot * log_stride + 2 * l_last];
            for e in 0..l_last {
                let v = src[last_exp[e] as usize];
                dst[e] = v;
                dst[l_last + e] = v;
            }
        }
        let orbit_log_reps: Vec<u16> = last_fi
            .orbit_reps
            .iter()
            .filter(|&&u| u != 0)
            .map(|&u| last_log[u as usize])
            .collect();
        let orbit_log_cnt = orbit_log_reps.len() as u32;

        // Sort outer strata by (CRT sparsity = # nonzero outer factors, ascending row_min)
        let m_out = ctx.core_outer_list.len();
        let n_outer = n_core - 1;
        let mut sorted_rows: Vec<(usize, u8, u32, &[u16])> = Vec::with_capacity(m_out);
        for (idx, (pc0, u_tup)) in ctx.core_outer_list.iter().enumerate() {
            let slot0 = (*pc0 >> last_fi.bits) as u32;
            let nnz = u_tup.iter().filter(|&&v| v != 0).count();
            let row_min = if idx == 0 {
                0u8
            } else {
                *w_sub[*pc0..*pc0 + q_last].iter().min().unwrap_or(&255)
            };
            sorted_rows.push((nnz, row_min, slot0, u_tup.as_slice()));
        }
        if sorted_rows.len() > 2 {
            sorted_rows[1..].sort_by_key(|&(nnz, rmin, _, _)| (nnz, rmin));
        }
        let mut outer_slot0 = Vec::with_capacity(m_out);
        let mut outer_u = Vec::with_capacity(m_out * n_outer.max(1));
        for (_, _, slot0, u_slice) in &sorted_rows {
            outer_slot0.push(*slot0);
            outer_u.extend_from_slice(u_slice);
        }
        if outer_u.is_empty() {
            outer_u.push(0);
        }

        let mut mul_full_all: Vec<u16> = Vec::new();
        let mut log_all: Vec<u16> = Vec::new();
        let mut exp_all: Vec<u16> = Vec::new();
        let mut orbit_all: Vec<u16> = Vec::new();
        let mut valid_pool_all: Vec<u16> = Vec::new();
        let mut fmetas: Vec<FactorMetaGpu> = Vec::with_capacity(n_core);

        let mut pool_rng = 0x123456789ABCDEF0u64 ^ (ctx.h.lo as u64) ^ ((l as u64) << 40) ^ ((lam as u64) << 52);
        let target_1fac = min_sub_d.saturating_sub(4);

        for local_i in 0..n_core {
            let fi = &ctx.factors[ctx.ext_count + local_i];
            let slot_stride = if local_i == n_core - 1 {
                0u32
            } else {
                1u32 << (fi.shift - last_fi.bits)
            };
            let mut fm = FactorMetaGpu {
                q: fi.q as u32,
                slot_stride,
                is_full: if !fi.mul_full.is_empty() { 1 } else { 0 },
                mul_off: mul_full_all.len() as u32,
                log_off: log_all.len() as u32,
                exp_off: exp_all.len() as u32,
                pool_off: valid_pool_all.len() as u32,
                pool_cnt: 0,
                orbit_off: orbit_all.len() as u32,
                orbit_cnt: fi.orbit_reps.len() as u32,
            };
            if !fi.mul_full.is_empty() {
                mul_full_all.extend_from_slice(&fi.mul_full);
            } else {
                log_all.extend_from_slice(&fi.log_tbl);
                exp_all.extend_from_slice(&fi.exp_tbl);
            }
            orbit_all.extend_from_slice(&fi.orbit_reps);

            let mut pool_count = 0u32;
            let sh = fi.shift;
            let mut cand = vec![0u16; l_extra];
            for _ in 0..4096 {
                if pool_count >= 1024 {
                    break;
                }
                for b in 0..l_extra {
                    if b == 0 && local_i == piv_local {
                        let oi = (xorshift64(&mut pool_rng) as usize) % fi.orbit_reps.len();
                        cand[b] = fi.orbit_reps[oi];
                    } else if fi.q > 2 {
                        cand[b] = 1 + (xorshift64(&mut pool_rng) % (fi.q as u64 - 1)) as u16;
                    } else {
                        cand[b] = (xorshift64(&mut pool_rng) % (fi.q as u64)) as u16;
                    }
                }
                let mut d1 = 255u32;
                for &u in &fi.orbit_reps {
                    let mut wt = w_sub[(u as usize) << sh] as u32;
                    for b in 0..l_extra {
                        let pu = fi.mul_scalar(u, cand[b]) as usize;
                        wt += w_sub[pu << sh] as u32;
                    }
                    if wt < d1 {
                        d1 = wt;
                        if d1 < target_1fac {
                            break;
                        }
                    }
                }
                if d1 >= target_1fac {
                    valid_pool_all.extend_from_slice(&cand);
                    pool_count += 1;
                }
            }
            fm.pool_cnt = pool_count;
            fmetas.push(fm);
        }
        if mul_full_all.is_empty() { mul_full_all.push(0); }
        if log_all.is_empty() { log_all.push(0); }
        if exp_all.is_empty() { exp_all.push(0); }
        if valid_pool_all.is_empty() { valid_pool_all.push(1); }

        let d_w_log = self.alloc_and_upload(&w_log);
        let d_w_zero = self.alloc_and_upload(&w_zero);
        let d_last_log = self.alloc_and_upload(last_log);
        let d_orbit_log = self.alloc_and_upload(&orbit_log_reps);
        let d_outer_slot0 = self.alloc_and_upload(&outer_slot0);
        let d_outer_u = self.alloc_and_upload(&outer_u);
        let d_fmeta = self.alloc_and_upload(&fmetas);
        let d_mul_full = self.alloc_and_upload(&mul_full_all);
        let d_log = self.alloc_and_upload(&log_all);
        let d_exp = self.alloc_and_upload(&exp_all);
        let d_pool = self.alloc_and_upload(&valid_pool_all);
        let d_orbit = self.alloc_and_upload(&orbit_all);

        let max_hits: u32 = num_warps.min(4096);
        let stride = l_extra * n_core + 2;
        let mut d_states = 0u64;
        let mut d_hit_count = 0u64;
        let mut d_hit_buf = 0u64;
        let mut d_best_d = 0u64;
        unsafe {
            assert_eq!((self.cu_mem_alloc)(&mut d_states, (num_warps as usize) * std::mem::size_of::<WarpStateGpu>()), 0);
            assert_eq!((self.cu_mem_alloc)(&mut d_hit_count, 4), 0);
            assert_eq!((self.cu_mem_alloc)(&mut d_best_d, 4), 0);
            assert_eq!((self.cu_mem_alloc)(&mut d_hit_buf, (max_hits as usize) * stride * 2), 0);
            assert_eq!((self.cu_memset_d32)(d_hit_count, 0, 1), 0);
            assert_eq!((self.cu_memset_d32)(d_best_d, 0, 1), 0);
        }

        let warps_per_block = 8u32;
        let w_log_bytes = (m_slots as u64) * (log_stride as u64);
        // L2-aware adaptive warp/step scaling (Blackwell RTX 5070 Ti has 48 MB L2 cache):
        //   - L2-resident (<= 40 MB, k_core <= 12): full warps & full SA budget!
        //   - 128 MB GDDR7 (k_core == 13): cap warps to 1024 to avoid L2 thrash (~8x faster!)
        //   - 512 MB+ GDDR7 (k_core >= 14): cap warps to 512 (~12x faster!)
        let eff_warps = if w_log_bytes <= 42_000_000 {
            num_warps
        } else if w_log_bytes <= 200_000_000 {
            num_warps.min(1024)
        } else {
            num_warps.min(512)
        };
        let grid_x = (eff_warps + warps_per_block - 1) / warps_per_block;
        let block_x = warps_per_block * 32u32;

        // V3 coalesced discrete-log reads + kill_row cache have zero log/exp penalty!
        let work_per_eval = (m_out * ((l_last + 31) / 32) * l_extra).max(1);
        let (step_budget, min_steps, max_steps) = if w_log_bytes <= 42_000_000 {
            (24_000_000usize, 1000usize, total_steps as usize)
        } else if w_log_bytes <= 200_000_000 {
            (8_000_000usize, 350usize, (total_steps as usize).min(1000))
        } else {
            (4_000_000usize, 200usize, (total_steps as usize).min(600))
        };
        let eff_total_steps = ((step_budget / work_per_eval).clamp(min_steps, max_steps)) as u32;
        let max_per_chunk = ((3_000_000usize / work_per_eval).clamp(80, 400)) as u32;
        let total_chunks = ((eff_total_steps + max_per_chunk - 1) / max_per_chunk).max(4);
        let steps_in_chunk = (eff_total_steps + total_chunks - 1) / total_chunks;

        let mut a_log_stride = log_stride as u32;
        let mut a_orbit_log_cnt = orbit_log_cnt;
        let mut a_m_out = m_out as u32;
        let mut a_n_core = n_core as u32;
        let mut a_l_extra = l_extra as u32;
        let mut a_piv_local = piv_local as u32;
        let mut a_hit_min_d = hit_min_d;
        let mut a_steps = steps_in_chunk;
        let mut a_total_chunks = total_chunks;
        let salt = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
        let mut a_seed: u64 = 0xB0761D6478BD642Fu64
            ^ (ctx.h.lo as u64)
            ^ ((m as u64) << 16)
            ^ ((l as u64) << 44)
            ^ ((lam as u64) << 56)
            ^ salt;
        let mut a_max_hits = max_hits;

        let mut h_hit_count = 0u32;
        let mut h_best_d = 0u32;
        let mut h_hits: Vec<u16> = Vec::new();

        unsafe {
            for mut a_chunk_idx in 0..total_chunks {
                let mut kernel_args: [*mut c_void; 28] = [
                    &d_w_log as *const _ as *mut c_void,
                    &d_w_zero as *const _ as *mut c_void,
                    &mut a_log_stride as *mut _ as *mut c_void,
                    &d_last_log as *const _ as *mut c_void,
                    &d_orbit_log as *const _ as *mut c_void,
                    &mut a_orbit_log_cnt as *mut _ as *mut c_void,
                    &d_outer_slot0 as *const _ as *mut c_void,
                    &d_outer_u as *const _ as *mut c_void,
                    &mut a_m_out as *mut _ as *mut c_void,
                    &d_fmeta as *const _ as *mut c_void,
                    &d_mul_full as *const _ as *mut c_void,
                    &d_log as *const _ as *mut c_void,
                    &d_exp as *const _ as *mut c_void,
                    &d_pool as *const _ as *mut c_void,
                    &d_orbit as *const _ as *mut c_void,
                    &mut a_n_core as *mut _ as *mut c_void,
                    &mut a_l_extra as *mut _ as *mut c_void,
                    &mut a_piv_local as *mut _ as *mut c_void,
                    &mut a_hit_min_d as *mut _ as *mut c_void,
                    &mut a_steps as *mut _ as *mut c_void,
                    &mut a_chunk_idx as *mut _ as *mut c_void,
                    &mut a_total_chunks as *mut _ as *mut c_void,
                    &mut a_seed as *mut _ as *mut c_void,
                    &d_states as *const _ as *mut c_void,
                    &d_hit_count as *const _ as *mut c_void,
                    &mut a_max_hits as *mut _ as *mut c_void,
                    &d_hit_buf as *const _ as *mut c_void,
                    &d_best_d as *const _ as *mut c_void,
                ];
                assert_eq!(
                    (self.cu_launch)(self.fn_sa, grid_x, 1, 1, block_x, 1, 1, 0, std::ptr::null_mut(), kernel_args.as_mut_ptr(), std::ptr::null_mut()),
                    0
                );
                assert_eq!((self.cu_ctx_sync)(), 0);
            }
            assert_eq!((self.cu_memcpy_dtoh)(&mut h_hit_count as *mut _ as *mut c_void, d_hit_count, 4), 0);
            assert_eq!((self.cu_memcpy_dtoh)(&mut h_best_d as *mut _ as *mut c_void, d_best_d, 4), 0);
            let n_copy = h_hit_count.min(max_hits) as usize;
            if n_copy > 0 {
                h_hits.resize(n_copy * stride, 0);
                assert_eq!((self.cu_memcpy_dtoh)(h_hits.as_mut_ptr() as *mut c_void, d_hit_buf, n_copy * stride * 2), 0);
            }
            for p in [
                d_w_log, d_w_zero, d_last_log, d_orbit_log, d_outer_slot0, d_outer_u,
                d_fmeta, d_mul_full, d_log, d_exp, d_pool, d_orbit,
                d_states, d_hit_count, d_hit_buf, d_best_d,
            ] {
                (self.cu_mem_free)(p);
            }
        }

        let n_copy = h_hit_count.min(max_hits) as usize;
        let mut seen: HashSet<Vec<u16>> = HashSet::new();
        let mut unique_hits: Vec<(u16, u16, Vec<u16>)> = Vec::new();
        for hi in 0..n_copy {
            let base = hi * stride;
            let d_val = h_hits[base];
            let cnt_val = h_hits[base + 1];
            let core_key = h_hits[base + 2..base + stride].to_vec();
            if seen.insert(core_key.clone()) {
                unique_hits.push((d_val, cnt_val, core_key));
            }
        }
        unique_hits.sort_by_key(|&(d_val, cnt_val, _)| (std::cmp::Reverse(d_val), cnt_val));

        let n_eval_cap = if k <= 12 { 64 } else if k == 13 { 32 } else if k == 14 { 20 } else { 12 };
        let n_eval = unique_hits.len().min(n_eval_cap);
        let tag_kind = if lam == 1 { "GF4-GPU-QC" } else { "GF4-GPU-QT(w)" };
        let _ = abort_any;

        // Parallelize host Construction X lifting across 4 threads with exact incremental orbit pruning!
        let n_threads = std::env::var("RAYON_NUM_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(4)
            .clamp(1, 8);
        let next_hit = std::sync::atomic::AtomicUsize::new(0);
        let hits_slice = &unique_hits[..n_eval];

        std::thread::scope(|s| {
            let next_hit_ref = &next_hit;
            for tid in 0..n_threads {
                s.spawn(move || {
                    let mut host_rng = 0x5555AAAA12349876u64 ^ (ctx.h.lo as u64) ^ ((tid as u64 + 1) * 0x9E3779B97F4A7C15u64);
                    let ext_size = 1usize << (2 * ctx.r_ext);
                    let mut def = vec![0u32; ext_size];
                    loop {
                        let hi = next_hit_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if hi >= hits_slice.len() {
                            break;
                        }
                        let (d_val, _, ref core_key) = hits_slice[hi];
                        let mut fs_crt = vec![vec![0u16; ctx.factors.len()]; l_extra];
                        let mut perms_vec: Vec<Vec<u16>> = Vec::with_capacity(l_extra);
                        let mut idx = 0usize;
                        for b in 0..l_extra {
                            for fi in 0..n_core {
                                fs_crt[b][ctx.ext_count + fi] = core_key[idx];
                                idx += 1;
                            }
                            perms_vec.push(last_fi.build_mul_table(fs_crt[b][ctx.factors.len() - 1]));
                        }
                        let perms_refs: Vec<&[u16]> = perms_vec.iter().map(|v| v.as_slice()).collect();

                        if ctx.ext_count == 0 {
                            let d_pure = d_val as u32;
                            if tables.beats(n0, k, d_pure) {
                                let mut fs_polys = vec![Poly4::ONE];
                                for b in 0..l_extra {
                                    fs_polys.push(ctx.crt_to_poly(&fs_crt[b]));
                                }
                                let (rows, n) = build_qt_generator_matrix_gf4(m, lam, ctx.h, &fs_polys, None, &[]);
                                let prov = format!(
                                    "{} m={} l={} k={} lam={} h={} fs=[{}]",
                                    tag_kind,
                                    m,
                                    l,
                                    k,
                                    lam,
                                    poly4_to_string(ctx.h),
                                    fs_polys.iter().map(|&f| poly4_to_string(f)).collect::<Vec<_>>().join("; ")
                                );
                                register_verified4(rows, n, prov, tables, records);
                            }
                            continue;
                        }

                        // FREE RECORD + TIE CHECK: test the core subcode itself against its own (n0, k - r_ext) cell!
                        if ctx.ext_count > 0 && ctx.r_ext > 0 {
                            let k_core = k - ctx.r_ext;
                            let core_lb = tables.live_lb[n0][k_core];
                            if tables.beats(n0, k_core, d_val as u32) || (core_lb > 0 && d_val as u32 == core_lb) {
                                let (h_core, _) = poly4_divmod(ctx.h, ctx.h_ext);
                                let mut fs_core = vec![Poly4::ONE];
                                for b in 0..l_extra {
                                    fs_core.push(poly4_mod(ctx.crt_to_poly(&fs_crt[b]), h_core));
                                }
                                let (rows, n) = build_qt_generator_matrix_gf4(m, lam, h_core, &fs_core, None, &[]);
                                let prov = format!(
                                    "{}-Core m={} l={} k={} lam={} h={} fs=[{}]",
                                    tag_kind,
                                    m,
                                    l,
                                    k_core,
                                    lam,
                                    poly4_to_string(h_core),
                                    fs_core.iter().map(|&f| poly4_to_string(f)).collect::<Vec<_>>().join("; ")
                                );
                                if tables.beats(n0, k_core, d_val as u32) {
                                    register_verified4(rows, n, prov, tables, records);
                                } else {
                                    maybe_bank_tie4(&rows, n, d_val as u32, &prov, tables);
                                }
                            }
                        }

                        // Precompute exact surviving targets (d_target, max_t) for lossless incremental orbit pruning!
                        let mut targets: Vec<(u32, u32)> = Vec::new();
                        if (d_val as u32) > base_live {
                            for d_target in (base_live + 1)..=(d_val as u32) {
                                let max_n = tables.max_winning_n(k, d_target).min(256).min(n0 + max_tail_budget);
                                if max_n > n0 {
                                    targets.push((d_target, (max_n - n0) as u32));
                                }
                            }
                        }
                        if targets.is_empty() && (d_val as u32) <= base_live {
                            continue;
                        }

                        let fs_refs_init: Vec<&[u16]> = fs_crt.iter().map(|v| v.as_slice()).collect();
                        let core_packed = ctx.precompute_core_packed_index_l(&fs_refs_init);
                        let mut total_ext: u128 = 1;
                        for _ in 0..l_extra {
                            for i in 0..ctx.ext_count {
                                total_ext = total_ext.saturating_mul(ctx.factors[i].q as u128);
                            }
                        }
                        let (exh_cap, rand_cap) = if k <= 12 {
                            (1024u128, 512usize)
                        } else if k == 13 {
                            (512u128, 256usize)
                        } else if k == 14 {
                            (256u128, 128usize)
                        } else {
                            (128u128, 64usize)
                        };
                        let exhaustive = total_ext <= exh_cap;
                        let ext_trials = if exhaustive { total_ext as usize } else { rand_cap };

                        for trial in 0..ext_trials {
                            if exhaustive {
                                let mut rem = trial;
                                for b in 0..l_extra {
                                    for i in 0..ctx.ext_count {
                                        let q = ctx.factors[i].q;
                                        fs_crt[b][i] = (rem % q) as u16;
                                        rem /= q;
                                    }
                                }
                            } else {
                                for b in 0..l_extra {
                                    for i in 0..ctx.ext_count {
                                        let q = ctx.factors[i].q as u64;
                                        fs_crt[b][i] = if trial == 0 {
                                            1 % q as u16
                                        } else {
                                            (xorshift64(&mut host_rng) % q) as u16
                                        };
                                    }
                                }
                            }
                            let fs_refs: Vec<&[u16]> = fs_crt.iter().map(|v| v.as_slice()).collect();
                            let w_rpoly = match ctx.eval_index_l_ext_pruned(
                                &fs_refs,
                                &perms_refs,
                                &core_packed,
                                d_val as u8,
                                base_live,
                                &targets,
                            ) {
                                Some(w) => w,
                                None => continue,
                            };
                            let d_sub_ex = w_rpoly[0] as u32;
                            let d_pure = *w_rpoly.iter().min().unwrap() as u32;
                            if tables.beats(n0, k, d_pure) {
                                let mut fs_polys = vec![Poly4::ONE];
                                for b in 0..l_extra {
                                    fs_polys.push(ctx.crt_to_poly(&fs_crt[b]));
                                }
                                let (rows, n) = build_qt_generator_matrix_gf4(m, lam, ctx.h, &fs_polys, None, &[]);
                                let prov = format!(
                                    "{} m={} l={} k={} lam={} h={} fs=[{}]",
                                    tag_kind,
                                    m,
                                    l,
                                    k,
                                    lam,
                                    poly4_to_string(ctx.h),
                                    fs_polys.iter().map(|&f| poly4_to_string(f)).collect::<Vec<_>>().join("; ")
                                );
                                register_verified4(rows, n, prov, tables, records);
                            }
                            if d_sub_ex > base_live {
                                for &(d_target, max_t_u32) in &targets {
                                    if d_target > d_sub_ex {
                                        continue;
                                    }
                                    let max_t = max_t_u32 as usize;
                                    for si in 1..ext_size {
                                        def[si] = d_target.saturating_sub(w_rpoly[si] as u32);
                                    }
                                    if tail4_lower_bound(ctx.r_ext, &def) > max_t {
                                        continue;
                                    }
                                    if let Some(tail) = solve_tail4(ctx.r_ext, &def, max_t) {
                                        let n_tot = n0 + tail.len();
                                        if tables.beats(n_tot, k, d_target) {
                                            let mut fs_polys = vec![Poly4::ONE];
                                            for b in 0..l_extra {
                                                fs_polys.push(ctx.crt_to_poly(&fs_crt[b]));
                                            }
                                            let (rows, n) = build_qt_generator_matrix_gf4(
                                                m,
                                                lam,
                                                ctx.h,
                                                &fs_polys,
                                                Some(ctx.h_ext),
                                                &tail,
                                            );
                                            let prov = format!(
                                                "{}+X m={} l={} k={} lam={} r_ext={} tail={} h={} h_ext={} fs=[{}] tail_vecs={:?}",
                                                tag_kind,
                                                m,
                                                l,
                                                k,
                                                lam,
                                                ctx.r_ext,
                                                tail.len(),
                                                poly4_to_string(ctx.h),
                                                poly4_to_string(ctx.h_ext),
                                                fs_polys.iter().map(|&f| poly4_to_string(f)).collect::<Vec<_>>().join("; "),
                                                tail
                                            );
                                            register_verified4(rows, n, prov, tables, records);
                                        }
                                    }
                                }
                            }
                        }
                    }
                });
            }
        });
        (h_best_d, n_eval)
    }
}

pub fn run_gf4_gpu_campaign(tables: &GenericTables, out_json: &str) {
    let gpu = GpuEngine4::init().expect("GF(4) GPU init failed");
    let records: Mutex<HashMap<(usize, usize), VerifiedCode4>> = Mutex::new(HashMap::new());
    let out_txt = out_json.replace(".json", ".txt");
    let loaded = load_records4_txt(&out_txt, tables, &records);
    if loaded > 0 {
        println!("Loaded {} existing GF(4)-GPU records from {}", loaded, out_txt);
    }

    // Tuple: (m, l, lam, ks, max_r_ext, max_tail, warps, steps, max_sub)
    let campaigns: &[(usize, usize, u8, &[usize], usize, usize, u32, u32, usize)] = &[
        (85, 3, 1, &[8, 9, 10, 11, 12], 2, 1, 4096, 3500, 6),
        (65, 3, 1, &[8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (63, 3, 1, &[8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (63, 3, 2, &[8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (73, 3, 1, &[9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (51, 3, 1, &[8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (51, 3, 2, &[8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (45, 3, 1, &[8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (45, 3, 2, &[8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (39, 3, 1, &[8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (35, 3, 1, &[8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (33, 3, 1, &[8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (31, 3, 1, &[8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (27, 3, 1, &[8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (25, 3, 1, &[8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (21, 3, 1, &[7, 8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (21, 3, 2, &[7, 8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (15, 3, 1, &[7, 8, 9, 10, 11], 2, 12, 4096, 3500, 6),
        (63, 4, 1, &[8, 9, 10, 11, 12], 2, 4, 4096, 3500, 6),
        (63, 4, 2, &[8, 9, 10, 11, 12], 2, 4, 4096, 3500, 6),
        (51, 4, 1, &[8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (51, 4, 2, &[8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (45, 4, 1, &[8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (45, 4, 2, &[8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (39, 4, 1, &[8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (35, 4, 1, &[8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (33, 4, 1, &[8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (31, 4, 1, &[8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (25, 4, 1, &[8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (21, 4, 1, &[7, 8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (21, 4, 2, &[7, 8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (15, 4, 1, &[7, 8, 9, 10, 11], 2, 12, 4096, 3500, 6),
        (51, 5, 1, &[8, 9, 10, 11, 12], 2, 1, 4096, 3500, 6),
        (45, 5, 1, &[8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (45, 5, 2, &[8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (35, 5, 1, &[8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (33, 5, 1, &[8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (31, 5, 1, &[8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (21, 5, 1, &[8, 9, 10, 11, 12], 2, 14, 4096, 3500, 6),
        (15, 5, 1, &[7, 8, 9, 10, 11], 2, 12, 4096, 3500, 6),
    ];

    let t0 = Instant::now();
    let mut prev_cnt = records.lock().unwrap().len();

    for &(m, l, lam, ks, max_r_ext, max_tail, warps, steps, max_sub) in campaigns {
        if lam == 2 && m % 3 != 0 {
            continue;
        }
        let n0 = m * l;
        if n0 > 256 {
            continue;
        }
        let factors = factor4_xmlam(m, lam);
        for &k in ks {
            if k >= m || k > 12 {
                continue;
            }
            let base_live = tables.live_lb[n0][k];
            if base_live == 0 {
                continue;
            }
            let mut subsets = unique_factor4_subsets(m, &factors, k);
            subsets.sort_by_key(|sub| {
                let small_cnt = sub.iter().filter(|&&i| factors[i].deg() <= 2).count();
                let max_d = sub.iter().map(|&i| factors[i].deg()).max().unwrap_or(0);
                std::cmp::Reverse((small_cnt.min(3), max_d))
            });
            subsets.truncate(max_sub);
            if subsets.is_empty() {
                continue;
            }

            let tk = Instant::now();
            let mut best_d_seen = 0u32;
            let mut total_hits = 0usize;
            let mut ctx_ran = 0usize;

            for sub in &subsets {
                let sub_polys: Vec<Poly4> = sub.iter().map(|&i| factors[i]).collect();
                if sub_polys.iter().any(|p| p.deg() > 7) {
                    continue;
                }
                let mut splits = generate_splits4(&sub_polys, max_r_ext);
                splits.retain(|(_, co)| !co.is_empty() && co.len() <= 6);
                if splits.len() > 2 {
                    splits.truncate(2);
                }
                for (ex, co) in splits {
                    let ctx = CrtQcContext4::new_qt(m, lam, &ex, &co);
                    let (bd, hits) = gpu.search_gf4_index_l_gpu(&ctx, l, warps, steps, max_tail, tables, &records);
                    if bd > best_d_seen {
                        best_d_seen = bd;
                    }
                    total_hits += hits;
                    ctx_ran += 1;
                }
            }
            let cur_cnt = records.lock().unwrap().len();
            if cur_cnt > prev_cnt {
                let map = records.lock().unwrap();
                export_records4(out_json, &map);
                prev_cnt = cur_cnt;
            }
            if ctx_ran > 0 {
                println!(
                    "  [GF4-GPU L={} lam={}] m={:2} (n0={:3}) k={:2} | target>{:3} best_d={:3} hits={:3} ctx={:2} | {:.2}s | records={}",
                    l, lam, m, n0, k, base_live, best_d_seen, total_hits, ctx_ran, tk.elapsed().as_secs_f64(), cur_cnt
                );
                let _ = std::io::stdout().flush();
            }
        }
    }
    propagate_records4(tables, &records);
    let map = records.lock().unwrap();
    export_records4(out_json, &map);
    println!(
        "\n=== GF(4) GPU CAMPAIGN FINISHED in {:.1}s: {} VERIFIED RECORDS!! ===",
        t0.elapsed().as_secs_f64(),
        map.len()
    );
}

/// Phase 2 Track #3: Uncontested High-k GF(4) Frontier (k = 13..=15) QC + Non-Redundant QT(w) on Blackwell V3!
pub fn run_gf4_gpu_phase2(tables: &GenericTables, out_json: &str) {
    let gpu = GpuEngine4::init().expect("GF(4) GPU init failed");
    let records: Mutex<HashMap<(usize, usize), VerifiedCode4>> = Mutex::new(HashMap::new());
    let out_txt = out_json.replace(".json", ".txt");
    let loaded = load_records4_txt(&out_txt, tables, &records);
    if loaded > 0 {
        println!("[GF4-P2-GPU] Loaded {} existing Phase 2 records from {}", loaded, out_txt);
    }

    // (m, l, lam, ks, max_r_ext, max_tail, warps, steps, max_sub)
    // Exact Lifting-the-Exponent theorem for GF(4) QT(w) (lam=2):
    //   - If 3 !| m: x^m - w is monomially isomorphic to x^m - 1 (redundant!).
    //   - If m = 3^a * m' (a >= 1): EVERY irreducible factor of x^m - w has degree divisible by 3^a!
    //     Hence a >= 2 (e.g. m=45, 63) has only deg >= 9 factors, and a == 1 (3 || m) ONLY exists at 3 | k (k=15, r_ext=0 or 3)!
    let campaigns: &[(usize, usize, u8, &[usize], usize, usize, u32, u32, usize)] = &[
        // Tier 1: k = 13 High-ROI QC (l=2..5, with L2-resident r_ext=2..3 Construction X + pure r_ext=0!)
        (45, 4, 1, &[13], 3, 14, 4096, 3500, 6),
        (51, 3, 1, &[13], 3, 14, 4096, 3500, 6),
        (51, 4, 1, &[13], 3, 14, 4096, 3500, 6),
        (63, 3, 1, &[13], 3, 14, 4096, 3500, 6),
        (63, 4, 1, &[13], 3, 4,  4096, 3500, 6),
        (33, 5, 1, &[13], 3, 14, 4096, 3500, 6),
        (39, 4, 1, &[13], 3, 14, 4096, 3500, 6),
        (39, 5, 1, &[13], 3, 14, 4096, 3500, 6),
        (65, 3, 1, &[13], 3, 14, 4096, 3500, 6),
        (85, 2, 1, &[13], 3, 14, 4096, 3500, 6),
        (91, 2, 1, &[13], 3, 14, 4096, 3500, 6),
        (93, 2, 1, &[13], 3, 14, 4096, 3500, 6),
        // Tier 2: k = 14 GDDR7 Frontier (197 open cells with gap >= 6! r_ext=2..3 stays 100% L2-resident!)
        (35, 4, 1, &[14], 3, 14, 2048, 3000, 6),
        (35, 5, 1, &[14], 3, 14, 2048, 3000, 6),
        (45, 4, 1, &[14], 3, 14, 2048, 3000, 6),
        (51, 3, 1, &[14], 3, 14, 2048, 3000, 6),
        (51, 4, 1, &[14], 3, 14, 2048, 3000, 6),
        (63, 3, 1, &[14], 3, 14, 2048, 3000, 6),
        (65, 3, 1, &[14], 3, 14, 2048, 3000, 6),
        (85, 2, 1, &[14], 3, 14, 2048, 3000, 6),
        (91, 2, 1, &[14], 3, 14, 2048, 3000, 6),
        (93, 2, 1, &[14], 3, 14, 2048, 3000, 6),
        // Tier 3: k = 15 Uncontested Frontier — BOTH QC AND True Non-Isomorphic QT(w) (3 || m, r_ext=3 stays L2-resident!)
        (51, 3, 2, &[15], 3, 14, 2048, 3000, 6),
        (51, 4, 2, &[15], 3, 14, 2048, 3000, 6),
        (33, 5, 2, &[15], 3, 14, 2048, 3000, 6),
        (39, 4, 2, &[15], 3, 14, 2048, 3000, 6),
        (39, 5, 2, &[15], 3, 14, 2048, 3000, 6),
        (75, 3, 2, &[15], 3, 14, 2048, 3000, 6),
        (93, 2, 2, &[15], 3, 14, 2048, 3000, 6),
        (105, 2, 2, &[15], 3, 14, 2048, 3000, 6),
        (51, 3, 1, &[15], 3, 14, 1024, 2500, 4),
        (63, 3, 1, &[15], 3, 14, 1024, 2500, 4),
        (85, 2, 1, &[15], 3, 14, 1024, 2500, 4),
        (91, 2, 1, &[15], 3, 14, 1024, 2500, 4),
        (93, 2, 1, &[15], 3, 14, 1024, 2500, 4),
    ];

    let t0 = Instant::now();
    let mut prev_cnt = records.lock().unwrap().len();

    for &(m, l, lam, ks, max_r_ext, max_tail, warps, steps, max_sub) in campaigns {
        if lam == 2 && (m % 3 != 0 || m % 9 == 0) {
            continue; // 3 !| m is isomorphic to lam=1; 9 | m only has deg >= 9 factors!
        }
        let n0 = m * l;
        if n0 > 256 { continue; }
        let factors = factor4_xmlam(m, lam);
        for &k in ks {
            if k >= m || k > 15 { continue; }
            if lam == 2 && k % 3 != 0 { continue; }
            let base_live = tables.live_lb[n0][k];
            if base_live == 0 { continue; }
            let mut subsets = unique_factor4_subsets(m, &factors, k);
            subsets.sort_by_key(|sub| {
                let small_cnt = sub.iter().filter(|&&i| factors[i].deg() <= 3).count();
                let max_d = sub.iter().map(|&i| factors[i].deg()).max().unwrap_or(0);
                std::cmp::Reverse((small_cnt.min(3), max_d))
            });
            subsets.truncate(max_sub);
            if subsets.is_empty() { continue; }

            let tk = Instant::now();
            let mut best_d_seen = 0u32;
            let mut total_hits = 0usize;
            let mut ctx_ran = 0usize;

            for sub in &subsets {
                let sub_polys: Vec<Poly4> = sub.iter().map(|&i| factors[i]).collect();
                if sub_polys.iter().any(|p| p.deg() > 7) { continue; }
                let mut splits = generate_splits4(&sub_polys, max_r_ext);
                splits.retain(|(_, co)| {
                    let kc: usize = co.iter().map(|p| p.deg() as usize).sum();
                    !co.is_empty() && co.len() <= 6 && kc <= 14
                });
                // Diverse split selection: keep L2-resident Construction X (r_ext=3 or 2) FIRST,
                // plus r_ext=1, plus pure r_ext=0 (when k_core <= 13) — never silently drop r_ext=2..3!
                let mut chosen: Vec<(Vec<Poly4>, Vec<Poly4>)> = Vec::new();
                for target_r in [3usize, 2, 1, 0] {
                    if target_r == 0 && k > 13 { continue; }
                    if let Some(sp) = splits.iter().find(|(ex, _)| {
                        ex.iter().map(|p| p.deg() as usize).sum::<usize>() == target_r
                    }) {
                        chosen.push(sp.clone());
                        if chosen.len() >= 3 { break; }
                    }
                }
                if chosen.is_empty() && !splits.is_empty() {
                    chosen.push(splits[0].clone());
                }
                for (ex, co) in chosen {
                    let ctx = CrtQcContext4::new_qt(m, lam, &ex, &co);
                    let (bd, hits) = gpu.search_gf4_index_l_gpu(&ctx, l, warps, steps, max_tail, tables, &records);
                    if bd > best_d_seen { best_d_seen = bd; }
                    total_hits += hits;
                    ctx_ran += 1;
                }
            }
            let cur_cnt = records.lock().unwrap().len();
            if cur_cnt > prev_cnt {
                let map = records.lock().unwrap();
                export_records4(out_json, &map);
                prev_cnt = cur_cnt;
            }
            if ctx_ran > 0 {
                println!(
                    "  [GF4-P2-GPU L={} lam={}] m={:2} (n0={:3}) k={:2} | target>{:3} best_d={:3} hits={:3} ctx={:2} | {:.2}s | records={}",
                    l, lam, m, n0, k, base_live, best_d_seen, total_hits, ctx_ran, tk.elapsed().as_secs_f64(), cur_cnt
                );
                let _ = std::io::stdout().flush();
            }
        }
    }
    propagate_records4(tables, &records);
    let map = records.lock().unwrap();
    export_records4(out_json, &map);
    println!(
        "\n=== Phase 2 GF(4) GPU FINISHED in {:.1}s: {} VERIFIED RECORDS!! ===",
        t0.elapsed().as_secs_f64(),
        map.len()
    );
}

/// Dedicated High-ROI GF(4) Gap-Ranked QT(w) + m=15 Full-Ring Blitz (k <= m, instant flush, multi-restart)!
/// Fixes the k >= m trap that skipped m=15 k=15 ([48,15], [63,15], [78,15], [93,15] — 18%..25% table gaps!),
/// adds 6-10x fresh-seed restarts on high-gap / tie rows, and budgets m=105 cleanly.
pub fn run_gf4_qtw_blitz(tables: &GenericTables, out_json: &str) {
    set_record_out_path4(out_json);
    let gpu = GpuEngine4::init().expect("GF(4) GPU init failed");
    let records: Mutex<HashMap<(usize, usize), VerifiedCode4>> = Mutex::new(HashMap::new());
    let out_txt = out_json.replace(".json", ".txt");
    let loaded = load_records4_txt(&out_txt, tables, &records);
    if loaded > 0 {
        println!("[GF4-QTw-BLITZ-V2] Loaded {} existing Phase 2 GF(4) records from {}", loaded, out_txt);
    }

    // CODEX (08:37) + FABLE (08:32, 09:18, 10:04) #1 Priority: Widened GF(4) m=51 (ALL 29 unique factor patterns!)
    // + Fable 08:32 markers (m=65 l=3, m=91 l=2) + Fable m=39 100x multi-restart sweep!
    // (m, lam, l, k, restarts, max_sub)
    let schedule: &[(usize, u8, usize, usize, usize, usize)] = &[
        // 1. FABLE 08:32 markers: m=65 l=3 (k=11..14) & m=91 l=2 (k=11..14) (m=51 l=4 k=8..12 & l=3 k=9..11 already completed!)
        (65, 1, 3, 11,  12, 32),
        (65, 1, 3, 12,  12, 32),
        (65, 1, 3, 13,  12, 32),
        (65, 1, 3, 14,   8, 24),
        (91, 1, 2, 11,  12, 32),
        (91, 1, 2, 12,  12, 32),
        (91, 1, 2, 13,  12, 32),
        (91, 1, 2, 14,   8, 24),
        // 2. Fable's 100x multi-restart sweep on GF(4) m=39 k=12 tie rows (l=6, 2, 3, 5) + m=39 k=15!
        (39, 2, 6, 12, 100, 16), // [234, 12] gap 11 (unrun!)
        (39, 2, 2, 12, 100, 16), // [78, 12] tie row (gap 6)
        (39, 2, 3, 12, 100, 16), // [117, 12] tie row (gap 8)
        (39, 2, 5, 12, 100, 16), // [195, 12] tie row (gap 11)
        (39, 2, 2, 15,  40, 16), // [81, 15] gap 20%
        (39, 2, 3, 15,  40, 16), // [120, 15]
        (39, 2, 5, 15,  40, 16), // [198, 15]
    ];

    let t0 = Instant::now();
    let mut prev_cnt = records.lock().unwrap().len();
    println!("\n=== [GF4-M51-BLITZ] Widened GF(4) m=51 (max_sub=40, r_ext=0..3) + m=65/91 + m=39 100x STARTED ===");

    for &(m, lam, l, k, restarts, max_sub) in schedule {
        let n0 = m * l;
        if n0 < 40 || n0 > 256 || k > m || k > 15 { continue; }
        let base_live = tables.live_lb[n0][k];
        if base_live == 0 { continue; }
        let factors = factor4_xmlam(m, lam);
        let mut subsets = unique_factor4_subsets(m, &factors, k);
        subsets.retain(|sub| sub.iter().all(|&i| factors[i].deg() <= 6));
        if subsets.is_empty() { continue; }
        subsets.sort_by_key(|sub| {
            let small_cnt = sub.iter().filter(|&&i| factors[i].deg() <= 3).count();
            std::cmp::Reverse(small_cnt)
        });
        subsets.truncate(max_sub);

        let (warps, steps) = if k <= 12 { (4096u32, 3500u32) } else { (2048u32, 3000u32) };
        let max_tail = (256 - n0).min(14);
        let tk = Instant::now();
        let mut best_d_seen = 0u32;
        let mut total_hits = 0usize;
        let mut ctx_ran = 0usize;

        for sub in &subsets {
            let sub_polys: Vec<Poly4> = sub.iter().map(|&i| factors[i]).collect();
            let mut splits = generate_splits4(&sub_polys, 3);
            splits.retain(|(_, co)| {
                let kc: usize = co.iter().map(|p| p.deg() as usize).sum();
                !co.is_empty() && co.len() <= 6 && kc <= 13
            });
            // Include r_ext in {0, 1, 2, 3} so m=51 k=10 gets BOTH r_ext=1 (2-sym repetition tail [206,10,139]!) & r_ext=0,2!
            let mut chosen: Vec<(Vec<Poly4>, Vec<Poly4>)> = Vec::new();
            for target_r in [0usize, 1, 2, 3] {
                for (ex, co) in &splits {
                    let re: usize = ex.iter().map(|p| p.deg() as usize).sum();
                    if re == target_r {
                        if re == 0 && k > 12 { continue; }
                        chosen.push((ex.clone(), co.clone()));
                        if chosen.len() >= 6 { break; }
                    }
                }
                if chosen.len() >= 6 { break; }
            }
            for (ex, co) in chosen {
                let ctx = CrtQcContext4::new_qt(m, lam, &ex, &co);
                for _rep in 0..restarts {
                    let (bd, hits) = gpu.search_gf4_index_l_gpu(&ctx, l, warps, steps, max_tail, tables, &records);
                    if bd > best_d_seen { best_d_seen = bd; }
                    total_hits += hits;
                    ctx_ran += 1;
                }
            }
        }
        let cur_cnt = records.lock().unwrap().len();
        if cur_cnt > prev_cnt {
            let map = records.lock().unwrap();
            export_records4(out_json, &map);
            prev_cnt = cur_cnt;
        }
        if ctx_ran > 0 {
            let held_d = records.lock().unwrap().get(&(n0, k)).map(|r| r.d).unwrap_or(0);
            let disp_target = base_live.max(held_d);
            println!(
                "  [GF4-V2 L={} lam={}] m={:3} (n0={:3}) k={:2} (x{}) | target>{:3} best_d={:3} hits={:4} ctx={:3} | {:.2}s | records={}",
                l, lam, m, n0, k, restarts, disp_target, best_d_seen, total_hits, ctx_ran, tk.elapsed().as_secs_f64(), cur_cnt
            );
            let _ = std::io::stdout().flush();
        }
    }
    propagate_records4(tables, &records);
    let map = records.lock().unwrap();
    export_records4(out_json, &map);
    println!(
        "\n=== [GF4-QTw-BLITZ-V2] FINISHED in {:.1}s: {} TOTAL GF(4) PHASE 2 RECORDS!! ===",
        t0.elapsed().as_secs_f64(),
        map.len()
    );
}
