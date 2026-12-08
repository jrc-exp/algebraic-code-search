/// Native RTX 5070 Ti (Blackwell CC 12.0) CUDA GPU Engine V3 for GF(3) QC (x^m - 1) & Negacyclic (x^m + 1)!
///
/// Uses our V3 Universal Mixed-Radix `slot_stride` + Discrete-Log Coalesced Inner-Factor Duplication
/// + CRT-Sparse Witness Sorting + Per-Warp Kill-Row Cache to sweep k = 14..=17 (up to 3^17 = 129M codewords)
/// across Index l = 2, 3, 4, 5 in GDDR7 VRAM!

use crate::gf3_search::{
    build_qc_matrix3, export_records3, load_records3_txt, maybe_bank_tie3, pow3, propagate_records3,
    register_verified3, set_record_out_path3, solve_tail3, tail3_lb, unique_factor3_subsets,
    CrtQcContext3, VerifiedCode3,
};
use crate::gf3poly::{factor3_xmlam, poly3_divmod, poly3_mod, poly3_to_string, Poly3};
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

const CUDA_KERNEL_GF3_V3_SRC: &str = r#"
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

__device__ uint32_t eval_subcode_warp3(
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
        if (fv == 0u) { last_shift[b] = -1; all_nz = false; }
        else { last_shift[b] = (int32_t)last_log[fv]; }
    }

    uint32_t lane_min = 255u;
    uint32_t lane_cnt = 0u;

    // 1. Stratum 0
    for (uint32_t idx = lane; idx < orbit_log_cnt; idx += 32u) {
        uint32_t e = (uint32_t)orbit_log_reps[idx];
        uint32_t wt = (uint32_t)__ldg(w_log + e);
        for (uint32_t b = 0u; b < l_extra; b++) {
            int32_t sb = last_shift[b];
            wt += (sb < 0) ? (uint32_t)__ldg(w_zero) : (uint32_t)__ldg(w_log + (uint32_t)sb + e);
        }
        if (wt > 255u) wt = 255u;
        if (wt < lane_min) { lane_min = wt; lane_cnt = 1u; }
        else if (wt == lane_min) { lane_cnt += 1u; }
    }
    if (__any_sync(0xffffffffu, lane_min < abort_floor)) return 0u;

    // 2. Witness-sorted outer rows with 1-slot kill_row pre-check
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

        if (lane == 0u) {
            uint32_t wt0 = (uint32_t)__ldg(w_zero + slot0);
            for (uint32_t b = 0u; b < l_extra; b++) wt0 += (uint32_t)__ldg(w_zero + off[b]);
            if (wt0 > 255u) wt0 = 255u;
            if (wt0 < lane_min) { lane_min = wt0; lane_cnt = 1u; }
            else if (wt0 == lane_min) { lane_cnt += 1u; }
        }

        const uint32_t base0 = slot0 * log_stride;
        if (all_nz) {
            if (l_extra == 1u) {
                const uint32_t b1 = off[0] * log_stride + (uint32_t)last_shift[0];
                for (uint32_t e_base = 0u; e_base < L_last; e_base += 32u) {
                    uint32_t e = e_base + lane;
                    if (e < L_last) {
                        uint32_t wt = (uint32_t)__ldg(w_log + base0 + e) + (uint32_t)__ldg(w_log + b1 + e);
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
                        uint32_t wt = (uint32_t)__ldg(w_log + base0 + e) + (uint32_t)__ldg(w_log + b1 + e) + (uint32_t)__ldg(w_log + b2 + e);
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
                        uint32_t wt = (uint32_t)__ldg(w_log + base0 + e) + (uint32_t)__ldg(w_log + b1 + e) + (uint32_t)__ldg(w_log + b2 + e) + (uint32_t)__ldg(w_log + b3 + e);
                        if (wt < lane_min) { lane_min = wt; lane_cnt = 1u; }
                        else if (wt == lane_min) { lane_cnt += 1u; }
                    }
                    if (L_last >= 512u && ((e_base & 255u) == 224u) && __any_sync(0xffffffffu, lane_min < abort_floor)) break;
                }
            } else {
                uint32_t boff[6];
                for (uint32_t b = 0u; b < l_extra; b++) boff[b] = off[b] * log_stride + (uint32_t)last_shift[b];
                for (uint32_t e = lane; e < L_last; e += 32u) {
                    uint32_t wt = (uint32_t)__ldg(w_log + base0 + e);
                    for (uint32_t b = 0u; b < l_extra; b++) wt += (uint32_t)__ldg(w_log + boff[b] + e);
                    if (wt > 255u) wt = 255u;
                    if (wt < lane_min) { lane_min = wt; lane_cnt = 1u; }
                    else if (wt == lane_min) { lane_cnt += 1u; }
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
            for (uint32_t e = lane; e < L_last; e += 32u) {
                uint32_t wt = (uint32_t)__ldg(w_log + base0 + e) + const_add;
                for (uint32_t b = 0u; b < n_dyn; b++) wt += (uint32_t)__ldg(w_log + boff[b] + e);
                if (wt > 255u) wt = 255u;
                if (wt < lane_min) { lane_min = wt; lane_cnt = 1u; }
                else if (wt == lane_min) { lane_cnt += 1u; }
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

    return (g_min << 20) | (0xFFFFFu - my_cnt);
}

extern "C" __global__ void gpu_sa_gf3_v3(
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
    uint64_t base_seed,
    WarpState * __restrict__ states,
    uint32_t * __restrict__ hit_count,
    uint32_t max_hits,
    uint16_t * __restrict__ hit_buf,
    uint32_t * __restrict__ best_d_out
) {
    const uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t stride = l_extra * n_core + 2u;

    uint64_t rng;
    uint32_t cur_score, best_score, best_d, stall, kill_row;
    uint16_t f_cur[6][6];
    uint16_t f_try[6][6];
    uint16_t f_best[6][6];

    if (chunk_idx == 0u) {
        rng = base_seed ^ ((uint64_t)(warp_id + 1u) * 0x9E3779B97F4A7C15ULL);
        xorshift64_dev(rng);
        xorshift64_dev(rng);
        kill_row = 0u;
        for (uint32_t fi = 0u; fi < n_core; fi++) {
            uint32_t pcnt = fmeta[fi].pool_cnt;
            uint32_t pidx = 0u;
            if (lane == 0u && pcnt > 0u) pidx = (uint32_t)(xorshift64_dev(rng) % (uint64_t)pcnt);
            pidx = __shfl_sync(0xffffffffu, pidx, 0);
            for (uint32_t b = 0u; b < l_extra; b++) {
                uint16_t val = 1u;
                if (pcnt > 0u) {
                    val = valid_pool[fmeta[fi].pool_off + pidx * l_extra + b];
                } else {
                    uint32_t q = fmeta[fi].q;
                    uint32_t rv = 1u;
                    if (lane == 0u) rv = (q > 2u) ? (1u + (uint32_t)(xorshift64_dev(rng) % (uint64_t)(q - 1u))) : 1u;
                    val = (uint16_t)__shfl_sync(0xffffffffu, rv, 0);
                }
                f_cur[b][fi] = val;
                f_try[b][fi] = val;
                f_best[b][fi] = val;
            }
        }
        cur_score = eval_subcode_warp3(
            w_log, w_zero, log_stride, last_log, orbit_log_reps, orbit_log_cnt,
            outer_slot0, outer_u, m_out, fmeta, mul_full, log_tbl, exp_tbl,
            n_core, l_extra, f_cur, 1u, kill_row
        );
        best_score = cur_score;
        best_d = cur_score >> 20;
        stall = 0u;
    } else {
        WarpState st = states[warp_id];
        rng = st.rng;
        cur_score = st.cur_score;
        best_score = st.best_score;
        best_d = st.best_d;
        stall = st.stall;
        kill_row = st.kill_row;
        for (uint32_t b = 0u; b < l_extra; b++) {
            for (uint32_t fi = 0u; fi < n_core; fi++) {
                f_cur[b][fi] = st.f_cur[b * 6u + fi];
                f_try[b][fi] = f_cur[b][fi];
                f_best[b][fi] = st.f_best[b * 6u + fi];
            }
        }
        if (chunk_idx * 4u == total_chunks * 3u) {
            for (uint32_t b = 0u; b < l_extra; b++)
                for (uint32_t fi = 0u; fi < n_core; fi++)
                    f_cur[b][fi] = f_try[b][fi] = f_best[b][fi];
            cur_score = best_score;
            stall = 0u;
        }
    }

    uint32_t cur_d = cur_score >> 20;
    const uint32_t in_warm = (chunk_idx * 4u < total_chunks * 3u) ? 1u : 0u;

    for (uint32_t step = 0u; step < steps_in_chunk; step++) {
        uint32_t move_kind = 0u, m_fi = 0u, m_b = 0u, m_val = 0u, accept_roll = 0u;
        if (lane == 0u) {
            uint64_t r1 = xorshift64_dev(rng);
            uint64_t r2 = xorshift64_dev(rng);
            m_fi = (uint32_t)(r1 % (uint64_t)n_core);
            uint32_t p_pool = in_warm ? 35u : 15u;
            if (((r1 >> 16) % 100u) < p_pool && fmeta[m_fi].pool_cnt > 1u) {
                move_kind = 1u;
                m_val = (uint32_t)(r2 % (uint64_t)fmeta[m_fi].pool_cnt);
            } else {
                move_kind = 0u;
                m_b = (uint32_t)((r1 >> 24) % (uint64_t)l_extra);
                if (m_b == 0u && m_fi == piv_local && fmeta[m_fi].orbit_cnt > 0u) {
                    uint32_t oidx = (uint32_t)(r2 % (uint64_t)fmeta[m_fi].orbit_cnt);
                    m_val = (uint32_t)orbit_reps[fmeta[m_fi].orbit_off + oidx];
                } else {
                    uint32_t q = fmeta[m_fi].q;
                    m_val = (q > 2u) ? (1u + (uint32_t)(r2 % (uint64_t)(q - 1u))) : (uint32_t)(r2 % (uint64_t)q);
                }
            }
            accept_roll = (uint32_t)((r2 >> 32) & 0xFFFFu);
        }
        move_kind   = __shfl_sync(0xffffffffu, move_kind, 0);
        m_fi        = __shfl_sync(0xffffffffu, m_fi, 0);
        m_b         = __shfl_sync(0xffffffffu, m_b, 0);
        m_val       = __shfl_sync(0xffffffffu, m_val, 0);
        accept_roll = __shfl_sync(0xffffffffu, accept_roll, 0);

        uint16_t saved[6];
        if (move_kind == 1u) {
            for (uint32_t b = 0u; b < l_extra; b++) {
                saved[b] = f_try[b][m_fi];
                f_try[b][m_fi] = valid_pool[fmeta[m_fi].pool_off + m_val * l_extra + b];
            }
        } else {
            saved[0] = f_try[m_b][m_fi];
            f_try[m_b][m_fi] = (uint16_t)m_val;
        }

        uint32_t abort_floor = cur_d;
        if (in_warm && cur_d > 2u) abort_floor = (stall > 240u) ? (cur_d - 2u) : (cur_d - 1u);

        uint32_t try_score = eval_subcode_warp3(
            w_log, w_zero, log_stride, last_log, orbit_log_reps, orbit_log_cnt,
            outer_slot0, outer_u, m_out, fmeta, mul_full, log_tbl, exp_tbl,
            n_core, l_extra, f_try, abort_floor, kill_row
        );
        uint32_t try_d = try_score >> 20;

        bool accept = false;
        if (try_score > 0u) {
            if (try_score >= cur_score) accept = true;
            else if (try_d == cur_d && in_warm && (accept_roll < 12000u)) accept = true;
            else if (try_d + 1u == cur_d && in_warm && (accept_roll < 2000u)) accept = true;
            else if (in_warm && stall > 240u && try_d + 2u >= cur_d && (accept_roll < 5000u)) accept = true;
        }

        if (accept) {
            if (move_kind == 1u) {
                for (uint32_t b = 0u; b < l_extra; b++) f_cur[b][m_fi] = f_try[b][m_fi];
            } else {
                f_cur[m_b][m_fi] = f_try[m_b][m_fi];
            }
            if (try_score > cur_score) stall = 0u; else stall += 1u;
            cur_score = try_score;
            cur_d = try_d;
            if (cur_score > best_score) {
                best_score = cur_score;
                best_d = cur_d;
                for (uint32_t b = 0u; b < l_extra; b++)
                    for (uint32_t fi = 0u; fi < n_core; fi++)
                        f_best[b][fi] = f_cur[b][fi];
            }
        } else {
            if (move_kind == 1u) {
                for (uint32_t b = 0u; b < l_extra; b++) f_try[b][m_fi] = saved[b];
            } else {
                f_try[m_b][m_fi] = saved[0];
            }
            stall += 1u;
        }
    }

    if (lane == 0u) {
        WarpState st;
        st.rng = rng;
        st.cur_score = cur_score;
        st.best_score = best_score;
        st.best_d = best_d;
        st.stall = stall;
        st.kill_row = kill_row;
        for (uint32_t b = 0u; b < l_extra; b++) {
            for (uint32_t fi = 0u; fi < n_core; fi++) {
                st.f_cur[b * 6u + fi] = f_cur[b][fi];
                st.f_best[b * 6u + fi] = f_best[b][fi];
            }
        }
        states[warp_id] = st;

        if (chunk_idx + 1u == total_chunks) {
            atomicMax(best_d_out, best_d);
            if (best_d >= hit_min_d) {
                uint32_t slot = atomicAdd(hit_count, 1u);
                if (slot < max_hits) {
                    uint32_t base = slot * stride;
                    hit_buf[base] = (uint16_t)best_d;
                    hit_buf[base + 1u] = (uint16_t)((0xFFFFFu - (best_score & 0xFFFFFu)) & 0xFFFFu);
                    uint32_t k = 2u;
                    for (uint32_t b = 0u; b < l_extra; b++)
                        for (uint32_t fi = 0u; fi < n_core; fi++)
                            hit_buf[base + k++] = f_best[b][fi];
                }
            }
        }
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct FactorMetaGpu3 {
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
struct WarpStateGpu3 {
    rng: u64,
    cur_score: u32,
    best_score: u32,
    best_d: u32,
    stall: u32,
    kill_row: u32,
    f_cur: [u16; 36],
    f_best: [u16; 36],
}

unsafe fn get_sym<T>(module: *mut c_void, name: &str) -> T {
    let cname = CString::new(name).unwrap();
    let ptr = GetProcAddress(module, cname.as_ptr());
    assert!(!ptr.is_null(), "GetProcAddress failed for {}", name);
    std::mem::transmute_copy(&ptr)
}

pub struct Gf3GpuEngine {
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

impl Gf3GpuEngine {
    pub fn init() -> Option<Self> {
        unsafe {
            let candidates = [
                ".venv\\Lib\\site-packages\\nvidia\\cuda_nvrtc\\bin",
                "..\\.venv\\Lib\\site-packages\\nvidia\\cuda_nvrtc\\bin",
            ];
            let mut nvrtc_dir = None;
            for c in &candidates {
                if Path::new(c).exists() {
                    nvrtc_dir = Some(std::fs::canonicalize(c).unwrap());
                    break;
                }
            }
            let nvrtc_dir = nvrtc_dir?;
            let dir_str = nvrtc_dir.to_string_lossy().replace("\\\\?\\", "");
            let c_dir = CString::new(dir_str.as_str()).unwrap();
            SetDllDirectoryA(c_dir.as_ptr());

            let nvrtc_dll_path = format!("{}\\nvrtc64_120_0.dll", dir_str);
            let h_nvrtc = LoadLibraryA(CString::new(nvrtc_dll_path).unwrap().as_ptr());
            if h_nvrtc.is_null() { return None; }
            let h_cuda = LoadLibraryA(CString::new("nvcuda.dll").unwrap().as_ptr());
            if h_cuda.is_null() { return None; }

            let cu_init: CuInitFn = get_sym(h_cuda, "cuInit");
            let cu_dev_get: CuDeviceGetFn = get_sym(h_cuda, "cuDeviceGet");
            let cu_dev_name: CuDeviceGetNameFn = get_sym(h_cuda, "cuDeviceGetName");
            let cu_dev_attr: CuDeviceGetAttrFn = get_sym(h_cuda, "cuDeviceGetAttribute");
            let cu_ctx_create: CuCtxCreateFn = get_sym(h_cuda, "cuCtxCreate_v2");
            let cu_ctx_sync: CuCtxSyncFn = get_sym(h_cuda, "cuCtxSynchronize");
            let cu_mod_load: CuModuleLoadDataFn = get_sym(h_cuda, "cuModuleLoadData");
            let cu_mod_fn: CuModuleGetFnFn = get_sym(h_cuda, "cuModuleGetFunction");
            let cu_mem_alloc: CuMemAllocFn = get_sym(h_cuda, "cuMemAlloc_v2");
            let cu_mem_free: CuMemFreeFn = get_sym(h_cuda, "cuMemFree_v2");
            let cu_memcpy_htod: CuMemcpyHtoDFn = get_sym(h_cuda, "cuMemcpyHtoD_v2");
            let cu_memcpy_dtoh: CuMemcpyDtoHFn = get_sym(h_cuda, "cuMemcpyDtoH_v2");
            let cu_memset_d32: CuMemsetD32Fn = get_sym(h_cuda, "cuMemsetD32_v2");
            let cu_launch: CuLaunchKernelFn = get_sym(h_cuda, "cuLaunchKernel");

            let nvrtc_create: NvrtcCreateProgFn = get_sym(h_nvrtc, "nvrtcCreateProgram");
            let nvrtc_compile: NvrtcCompileProgFn = get_sym(h_nvrtc, "nvrtcCompileProgram");
            let nvrtc_log_sz: NvrtcGetLogSizeFn = get_sym(h_nvrtc, "nvrtcGetProgramLogSize");
            let nvrtc_log: NvrtcGetLogFn = get_sym(h_nvrtc, "nvrtcGetProgramLog");
            let nvrtc_ptx_sz: NvrtcGetPtxSizeFn = get_sym(h_nvrtc, "nvrtcGetPTXSize");
            let nvrtc_ptx: NvrtcGetPtxFn = get_sym(h_nvrtc, "nvrtcGetPTX");
            let nvrtc_destroy: NvrtcDestroyProgFn = get_sym(h_nvrtc, "nvrtcDestroyProgram");

            assert_eq!(cu_init(0), 0);
            let mut dev: i32 = 0;
            assert_eq!(cu_dev_get(&mut dev, 0), 0);
            let mut name_buf = [0u8; 128];
            cu_dev_name(name_buf.as_mut_ptr() as *mut c_char, 128, dev);
            let nul = name_buf.iter().position(|&b| b == 0).unwrap_or(128);
            let gpu_name = String::from_utf8_lossy(&name_buf[..nul]).to_string();

            let (mut cc_maj, mut cc_min, mut sm_count, mut l2_bytes) = (0, 0, 0, 0);
            cu_dev_attr(&mut cc_maj, 75, dev);
            cu_dev_attr(&mut cc_min, 76, dev);
            cu_dev_attr(&mut sm_count, 16, dev);
            cu_dev_attr(&mut l2_bytes, 38, dev);

            let mut ctx: *mut c_void = std::ptr::null_mut();
            assert_eq!(cu_ctx_create(&mut ctx, 0, dev), 0);

            let c_src = CString::new(CUDA_KERNEL_GF3_V3_SRC).unwrap();
            let c_fname = CString::new("gf3_sa_v3.cu").unwrap();
            let mut prog: *mut c_void = std::ptr::null_mut();
            assert_eq!(nvrtc_create(&mut prog, c_src.as_ptr(), c_fname.as_ptr(), 0, std::ptr::null(), std::ptr::null()), 0);
            let arch_opt = CString::new(format!("--gpu-architecture=compute_{}{}", cc_maj, cc_min)).unwrap();
            let opts = [arch_opt.as_ptr()];
            if nvrtc_compile(prog, 1, opts.as_ptr()) != 0 {
                let mut lsz = 0usize;
                nvrtc_log_sz(prog, &mut lsz);
                let mut lbuf = vec![0u8; lsz + 1];
                nvrtc_log(prog, lbuf.as_mut_ptr() as *mut c_char);
                eprintln!("GF3 NVRTC COMPILE ERROR:\n{}", String::from_utf8_lossy(&lbuf));
                return None;
            }
            let mut ptx_sz = 0usize;
            nvrtc_ptx_sz(prog, &mut ptx_sz);
            let mut ptx = vec![0u8; ptx_sz + 1];
            nvrtc_ptx(prog, ptx.as_mut_ptr() as *mut c_char);
            nvrtc_destroy(&mut prog);

            let mut module: *mut c_void = std::ptr::null_mut();
            assert_eq!(cu_mod_load(&mut module, ptx.as_ptr() as *const c_void), 0);
            let mut fn_sa: *mut c_void = std::ptr::null_mut();
            assert_eq!(cu_mod_fn(&mut fn_sa, module, CString::new("gpu_sa_gf3_v3").unwrap().as_ptr()), 0);

            println!(
                "GF(3) Blackwell V3 GPU Engine READY: {} | CC {}.{} | {} SMs | {} MB L2 | PTX {} bytes",
                gpu_name, cc_maj, cc_min, sm_count, l2_bytes / (1024 * 1024), ptx_sz
            );

            Some(Self {
                _ctx: ctx, _mod: module, fn_sa, cu_ctx_sync, cu_mem_alloc, cu_mem_free,
                cu_memcpy_htod, cu_memcpy_dtoh, cu_memset_d32, cu_launch,
            })
        }
    }

    fn alloc_and_upload<T>(&self, data: &[T]) -> u64 {
        let bytes = (data.len() * std::mem::size_of::<T>()).max(16);
        let mut dptr = 0u64;
        unsafe {
            assert_eq!((self.cu_mem_alloc)(&mut dptr, bytes), 0, "cuMemAlloc failed ({} bytes)", bytes);
            if !data.is_empty() {
                assert_eq!((self.cu_memcpy_htod)(dptr, data.as_ptr() as *const c_void, data.len() * std::mem::size_of::<T>()), 0);
            }
        }
        dptr
    }

    pub fn search_gf3_index_l_gpu(
        &self,
        ctx: &CrtQcContext3,
        l: usize,
        num_warps: u32,
        total_steps: u32,
        max_tail_budget: usize,
        tables: &GenericTables,
        records: &Mutex<HashMap<(usize, usize), VerifiedCode3>>,
    ) -> (u32, usize) {
        let m = ctx.m;
        let lam = ctx.lam;
        let k = ctx.k;
        let n0 = m * l;
        let l_extra = l - 1;
        let n_core = ctx.factors.len() - ctx.ext_count;
        if n0 > 243 || l_extra < 1 || l_extra > 6 || n_core == 0 || n_core > 6 {
            return (0, 0);
        }
        let base_live = tables.live_lb[n0][k];
        if base_live == 0 { return (0, 0); }
        let min_sub_d = base_live + 1;
        if tables.max_winning_n(k, min_sub_d) < n0 { return (0, 0); }
        let hit_min_d = if ctx.r_ext <= 2 { min_sub_d } else { min_sub_d + 1 };
        let abort_any: u8 = if ctx.r_ext == 0 {
            min_sub_d as u8
        } else {
            min_sub_d.saturating_sub(max_tail_budget as u32) as u8
        };

        let piv_local = ctx.piv_idx.saturating_sub(ctx.ext_count);
        let sub_len = ctx.core_total;
        let w_sub = &ctx.weights[..sub_len];

        let last_fi = &ctx.factors[ctx.factors.len() - 1];
        let q_last = last_fi.q;
        let l_last = q_last - 1;
        let m_slots = sub_len / q_last;
        let log_stride = (2 * l_last + 3) & !3usize;

        // Discrete-log duplicated table w_log & w_zero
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
            let slot0 = (*pc0 / q_last) as u32;
            let nnz = u_tup.iter().filter(|&&v| v != 0).count();
            let row_min = if idx == 0 { 0u8 } else { *w_sub[*pc0..*pc0 + q_last].iter().min().unwrap_or(&255) };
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
        if outer_u.is_empty() { outer_u.push(0); }

        let mut mul_full_all: Vec<u16> = Vec::new();
        let mut log_all: Vec<u16> = Vec::new();
        let mut exp_all: Vec<u16> = Vec::new();
        let mut orbit_all: Vec<u16> = Vec::new();
        let mut valid_pool_all: Vec<u16> = Vec::new();
        let mut fmetas: Vec<FactorMetaGpu3> = Vec::with_capacity(n_core);

        let mut pool_rng = 0x3333555577779999u64 ^ ctx.h.p1 as u64 ^ ((l as u64) << 40) ^ ((lam as u64) << 56);
        let target_1fac = min_sub_d.saturating_sub(3);

        for local_i in 0..n_core {
            let fi = &ctx.factors[ctx.ext_count + local_i];
            let slot_stride = if local_i == n_core - 1 { 0u32 } else { (fi.stride / q_last) as u32 };
            let mut fm = FactorMetaGpu3 {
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
            let st = fi.stride;
            let mut cand = vec![0u16; l_extra];
            for _ in 0..4096 {
                if pool_count >= 1024 { break; }
                for b in 0..l_extra {
                    if b == 0 && local_i == piv_local {
                        let oi = (xorshift64(&mut pool_rng) as usize) % fi.orbit_reps.len();
                        cand[b] = fi.orbit_reps[oi];
                    } else {
                        cand[b] = 1 + (xorshift64(&mut pool_rng) % (fi.q as u64 - 1)) as u16;
                    }
                }
                let mut d1 = 255u32;
                for &u in &fi.orbit_reps {
                    let mut wt = w_sub[(u as usize) * st] as u32;
                    for b in 0..l_extra {
                        let pu = fi.mul_scalar(u, cand[b]) as usize;
                        wt += w_sub[pu * st] as u32;
                    }
                    if wt < d1 {
                        d1 = wt;
                        if d1 < target_1fac { break; }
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
            assert_eq!((self.cu_mem_alloc)(&mut d_states, (num_warps as usize) * std::mem::size_of::<WarpStateGpu3>()), 0);
            assert_eq!((self.cu_mem_alloc)(&mut d_hit_count, 4), 0);
            assert_eq!((self.cu_mem_alloc)(&mut d_best_d, 4), 0);
            assert_eq!((self.cu_mem_alloc)(&mut d_hit_buf, (max_hits as usize) * stride * 2), 0);
            assert_eq!((self.cu_memset_d32)(d_hit_count, 0, 1), 0);
            assert_eq!((self.cu_memset_d32)(d_best_d, 0, 1), 0);
        }

        let warps_per_block = 8u32;
        let grid_x = (num_warps + warps_per_block - 1) / warps_per_block;
        let block_x = warps_per_block * 32u32;

        let work_per_eval = (m_out * ((q_last + 31) / 32) * l_extra).max(1);
        let eff_total_steps = ((45_000_000usize / work_per_eval).clamp(600, total_steps as usize)) as u32;
        let max_per_chunk = ((6_000_000usize / work_per_eval).clamp(60, 500)) as u32;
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
        let mut a_seed: u64 = 0x9E3779B97F4A7C15u64 ^ ctx.h.p1 as u64 ^ ((m as u64) << 16) ^ ((l as u64) << 40) ^ salt;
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
                assert_eq!((self.cu_launch)(self.fn_sa, grid_x, 1, 1, block_x, 1, 1, 0, std::ptr::null_mut(), kernel_args.as_mut_ptr(), std::ptr::null_mut()), 0);
                assert_eq!((self.cu_ctx_sync)(), 0);
            }
            assert_eq!((self.cu_memcpy_dtoh)(&mut h_hit_count as *mut _ as *mut c_void, d_hit_count, 4), 0);
            assert_eq!((self.cu_memcpy_dtoh)(&mut h_best_d as *mut _ as *mut c_void, d_best_d, 4), 0);
            let n_copy = h_hit_count.min(max_hits) as usize;
            if n_copy > 0 {
                h_hits.resize(n_copy * stride, 0);
                assert_eq!((self.cu_memcpy_dtoh)(h_hits.as_mut_ptr() as *mut c_void, d_hit_buf, n_copy * stride * 2), 0);
            }
            for p in [d_w_log, d_w_zero, d_last_log, d_orbit_log, d_outer_slot0, d_outer_u, d_fmeta, d_mul_full, d_log, d_exp, d_pool, d_orbit, d_states, d_hit_count, d_hit_buf, d_best_d] {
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

        let tag = if lam == 1 { "GF3-GPU-QC" } else { "GF3-GPU-QT(neg)" };
        let n_eval_cap = if k <= 15 { 64 } else if k == 16 { 32 } else { 16 };
        let n_eval = unique_hits.len().min(n_eval_cap);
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
                    let mut host_rng = 0x1122334455667788u64 ^ ctx.h.p1 as u64 ^ ((tid as u64 + 1) * 0x9E3779B97F4A7C15u64);
                    let ext_size = pow3(ctx.r_ext);
                    let mut def = vec![0u32; ext_size];
                    loop {
                        let hi = next_hit_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if hi >= hits_slice.len() { break; }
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

                        if ctx.r_ext == 0 {
                            if tables.beats(n0, k, d_val as u32) || d_val as u32 == base_live {
                                let mut fs_polys = vec![Poly3::ONE];
                                for b in 0..l_extra { fs_polys.push(ctx.crt_to_poly(&fs_crt[b])); }
                                let (rows, n) = build_qc_matrix3(m, lam, ctx.h, &fs_polys, None, &[]);
                                let prov = format!("{} m={} lam={} l={} k={} h=({})", tag, m, lam, l, k, poly3_to_string(ctx.h));
                                if tables.beats(n0, k, d_val as u32) {
                                    register_verified3(rows, n, prov, tables, records);
                                } else {
                                    maybe_bank_tie3(&rows, n, d_val as u32, &prov, tables);
                                }
                            }
                            continue;
                        }

                        // FREE RECORD + TIE CHECK: test the core subcode itself against its own (n0, k - r_ext) cell!
                        if ctx.r_ext > 0 {
                            let k_core = k - ctx.r_ext;
                            let core_lb = tables.live_lb[n0][k_core];
                            if tables.beats(n0, k_core, d_val as u32) || (core_lb > 0 && d_val as u32 == core_lb) {
                                let (h_core, _) = poly3_divmod(ctx.h, ctx.h_ext);
                                let mut fs_core = vec![Poly3::ONE];
                                for b in 0..l_extra { fs_core.push(poly3_mod(ctx.crt_to_poly(&fs_crt[b]), h_core)); }
                                let (rows, n) = build_qc_matrix3(m, lam, h_core, &fs_core, None, &[]);
                                let prov = format!("{}-Core m={} lam={} l={} k={} h=({})", tag, m, lam, l, k_core, poly3_to_string(h_core));
                                if tables.beats(n0, k_core, d_val as u32) {
                                    register_verified3(rows, n, prov, tables, records);
                                } else {
                                    maybe_bank_tie3(&rows, n, d_val as u32, &prov, tables);
                                }
                            }
                        }

                        // Parallel high-conversion Construction X lift with k-adaptive budget!
                        let total_combos = pow3(ctx.r_ext * l_extra);
                        let (exh_cap, rand_cap) = if k <= 15 { (729usize, 512usize) } else if k == 16 { (243usize, 192usize) } else { (81usize, 96usize) };
                        let exhaustive = ctx.r_ext <= 2 && total_combos <= exh_cap;
                        let n_trials = if exhaustive { total_combos } else { rand_cap };
                        for trial in 0..n_trials {
                            if exhaustive {
                                let mut rem = trial;
                                for b in 0..l_extra {
                                    for ei in 0..ctx.ext_count {
                                        let q = ctx.factors[ei].q;
                                        fs_crt[b][ei] = (rem % q) as u16;
                                        rem /= q;
                                    }
                                }
                            } else {
                                for b in 0..l_extra {
                                    for ei in 0..ctx.ext_count {
                                        let q = ctx.factors[ei].q;
                                        fs_crt[b][ei] = if trial == 0 { 1 % q as u16 } else { (xorshift64(&mut host_rng) % q as u64) as u16 };
                                    }
                                }
                            }
                            let w_rpoly = match ctx.eval_ext_only_l(&fs_crt, &perms_vec, d_val as u8, abort_any) {
                                Some(w) => w,
                                None => continue,
                            };
                            let d_sub_ex = w_rpoly[0] as u32;
                            let d_pure = *w_rpoly.iter().min().unwrap() as u32;
                            if tables.beats(n0, k, d_pure) {
                                let mut fs_polys = vec![Poly3::ONE];
                                for b in 0..l_extra { fs_polys.push(ctx.crt_to_poly(&fs_crt[b])); }
                                let (rows, n) = build_qc_matrix3(m, lam, ctx.h, &fs_polys, None, &[]);
                                let prov = format!("{} m={} lam={} l={} k={} h=({})", tag, m, lam, l, k, poly3_to_string(ctx.h));
                                register_verified3(rows, n, prov, tables, records);
                            }
                            if d_sub_ex > base_live {
                                for d_target in (base_live + 1)..=d_sub_ex {
                                    let max_n = tables.max_winning_n(k, d_target).min(243).min(n0 + max_tail_budget);
                                    if max_n <= n0 { continue; }
                                    let max_t = max_n - n0;
                                    for si in 1..ext_size { def[si] = d_target.saturating_sub(w_rpoly[si] as u32); }
                                    if tail3_lb(ctx.r_ext, &def) > max_t { continue; }
                                    if let Some(tail) = solve_tail3(ctx.r_ext, &def, max_t) {
                                        if tables.beats(n0 + tail.len(), k, d_target) {
                                            let mut fs_polys = vec![Poly3::ONE];
                                            for b in 0..l_extra { fs_polys.push(ctx.crt_to_poly(&fs_crt[b])); }
                                            let (rows, n) = build_qc_matrix3(m, lam, ctx.h, &fs_polys, Some(ctx.h_ext), &tail);
                                            let prov = format!(
                                                "{}+X m={} lam={} l={} k={} r_ext={} tail={} h=({}) h_ext=({}) tail={:?}",
                                                tag, m, lam, l, k, ctx.r_ext, tail.len(),
                                                poly3_to_string(ctx.h), poly3_to_string(ctx.h_ext), tail
                                            );
                                            register_verified3(rows, n, prov, tables, records);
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

/// Phase 2 Track #2b: Lean, High-Conversion GF(3) V3 GPU Pass (Hot Moduli Only, max_r_ext=3, Exhaustive/512 Ext Trials)!
pub fn run_gf3_gpu_phase2(tables: &GenericTables, out_json: &str) {
    set_record_out_path3(out_json);
    let gpu = Gf3GpuEngine::init().expect("GF(3) GPU init failed");
    let records: Mutex<HashMap<(usize, usize), VerifiedCode3>> = Mutex::new(HashMap::new());
    // Preserve banked records (e.g. pure zero-tail [156, 15, 82]_3)
    let txt_in = out_json.replace(".json", ".txt");
    let loaded = load_records3_txt(&txt_in, tables, &records);
    if loaded > 0 {
        println!("[GF3-P2-GPU] Loaded {} existing Phase 2 records from {}", loaded, txt_in);
    }

    // (m, l, lam, ks, max_r_ext, max_tail, warps, steps, max_sub)
    // Exact algebraic factor-degree rules over GF(3):
    //   - Cyclic (lam=1): supports odd & even k (k=14..17), max_r_ext=3.
    //   - Negacyclic (lam=2): only non-isomorphic when m is even, AND every irreducible factor of x^m + 1
    //     for even m has EVEN degree -> ONLY even k (k=14, 16) exist, with r_ext in {0, 2}!
    // GF(3) V5b REMAINING UNTRIED GOLDMINE CAMPAIGN (n0 >= 100 ONLY + zero-hit early exit + Fable 08:32 m=44 lam=2!):
    // Already completed in V4/V5: m=52, m=56, m=40, m=26. Drop n0 < 100 per Fable 08:07 rule.
    let campaigns: &[(usize, usize, u8, &[usize], usize, usize, u32, u32, usize)] = &[
        // Tier 0 (Fable 08:32 marker): Negacyclic m=44 (only 4-8 subsets -> minutes! targets [132,14], [220,14], [176+t,14], k=12,16)
        (44, 3, 2, &[12, 14, 16],     2, 14, 4096, 3500, 24),
        (44, 4, 2, &[12, 14, 16],     2, 14, 4096, 3500, 24),
        (44, 5, 2, &[12, 14, 16],     2, 14, 4096, 3500, 24),
        // Tier 1: Untried cyclic moduli with l >= 3 and n0 >= 100 (m=28 l>=4, m=32 l>=4, m=44 l>=3, m=64, 65, 80, 82)
        (28, 4, 1, &[12, 13, 14, 15], 3, 14, 4096, 3500, 24),
        (28, 5, 1, &[12, 13, 14, 15], 3, 14, 4096, 3500, 24),
        (28, 6, 1, &[12, 13, 14, 15], 3, 14, 4096, 3500, 24),
        (32, 4, 1, &[12, 13, 14, 15], 3, 14, 4096, 3500, 20),
        (32, 5, 1, &[12, 13, 14, 15], 3, 14, 4096, 3500, 20),
        (32, 6, 1, &[12, 13, 14, 15], 3, 14, 4096, 3500, 20),
        (44, 3, 1, &[12, 13, 14, 15], 3, 14, 4096, 3500, 20),
        (44, 4, 1, &[12, 13, 14, 15], 3, 14, 4096, 3500, 20),
        (44, 5, 1, &[12, 13, 14, 15], 3, 14, 4096, 3500, 20),
        (64, 3, 1, &[12, 13, 14, 15], 3, 14, 4096, 3500, 16),
        (65, 3, 1, &[12, 13, 14, 15], 3, 14, 4096, 3500, 16),
        (80, 3, 1, &[12, 13, 14, 15], 3, 14, 4096, 3500, 16),
        // Fable 03:38 sideways expansion on m=26 (l=7,8,9 -> n0=182, 208, 234)
        (26, 7, 1, &[12, 13, 14, 15], 3, 14, 4096, 3500, 20),
        (26, 8, 1, &[12, 13, 14, 15], 3, 14, 4096, 3500, 20),
        (26, 9, 1, &[12, 13, 14, 15], 3, 14, 4096, 3500, 20),
        // Tier 2: Fast even-k negacyclic QT(-1) with n0 >= 100
        (52, 3, 2, &[12, 14],         2, 14, 4096, 3500, 20),
        (52, 4, 2, &[12, 14],         2, 14, 4096, 3500, 20),
        (40, 4, 2, &[12, 14],         2, 14, 4096, 3500, 16),
        (40, 5, 2, &[12, 14],         2, 14, 4096, 3500, 16),
        (28, 5, 2, &[12, 14],         2, 14, 4096, 3500, 16),
        (28, 6, 2, &[12, 14],         2, 14, 4096, 3500, 16),
        (26, 5, 2, &[12, 14],         2, 14, 4096, 3500, 16),
        (26, 6, 2, &[12, 14],         2, 14, 4096, 3500, 16),
    ];

    let t0 = Instant::now();
    let mut prev_cnt = records.lock().unwrap().len();

    for &(m, l, lam, ks, max_r_ext, max_tail, warps, steps, max_sub) in campaigns {
        if lam == 2 && m % 2 != 0 {
            continue; // x^m + 1 is monomially isomorphic to x^m - 1 for odd m over GF(3)
        }
        let n0 = m * l;
        if n0 > 243 || m % 3 == 0 { continue; }
        let factors = factor3_xmlam(m, lam);
        let mut consec_zero_hits = 0usize;
        for &k in ks {
            if k >= m || k > 17 { continue; }
            if lam == 2 && k % 2 != 0 { continue; }
            let base_live = tables.live_lb[n0][k];
            if base_live == 0 { continue; }
            let mut subsets = unique_factor3_subsets(m, &factors, k);
            subsets.sort_by_key(|sub| {
                let small_cnt = sub.iter().filter(|&&i| factors[i].deg() <= 2).count();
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
                let sub_polys: Vec<Poly3> = sub.iter().map(|&i| factors[i]).collect();
                if sub_polys.iter().any(|p| p.deg() > 8) { continue; }
                let mut polys = sub_polys;
                polys.sort_by_key(|p| (p.deg(), p.p1, p.p2));
                let small_cnt = polys.iter().take_while(|p| (p.deg() as usize) <= max_r_ext).count().min(8);
                let mut splits = vec![(Vec::new(), polys.clone())];
                for mask in 1usize..(1usize << small_cnt) {
                    let mut ex = Vec::new();
                    let mut co = Vec::new();
                    let mut sd = 0usize;
                    for i in 0..polys.len() {
                        if i < small_cnt && ((mask >> i) & 1) != 0 { ex.push(polys[i]); sd += polys[i].deg() as usize; }
                        else { co.push(polys[i]); }
                    }
                    if !co.is_empty() && co.len() <= 6 && sd >= 1 && sd <= max_r_ext { splits.push((ex, co)); }
                }
                splits.retain(|(_, co)| !co.is_empty() && co.len() <= 6);
                // Diverse split selection: keep Construction X r_ext=3/2 FIRST + r_ext=1 + pure r_ext=0!
                let mut chosen: Vec<(Vec<Poly3>, Vec<Poly3>)> = Vec::new();
                for target_r in [3usize, 2, 1, 0] {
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
                    let ctx = CrtQcContext3::new(m, lam, &ex, &co);
                    let (bd, hits) = gpu.search_gf3_index_l_gpu(&ctx, l, warps, steps, max_tail, tables, &records);
                    if bd > best_d_seen { best_d_seen = bd; }
                    total_hits += hits;
                    ctx_ran += 1;
                }
            }
            let cur_cnt = records.lock().unwrap().len();
            if cur_cnt > prev_cnt {
                let map = records.lock().unwrap();
                export_records3(out_json, &map);
                prev_cnt = cur_cnt;
            }
            if ctx_ran > 0 {
                let held_d = records.lock().unwrap().get(&(n0, k)).map(|r| r.d).unwrap_or(0);
                let disp_target = base_live.max(held_d);
                println!(
                    "  [GF3-P2-GPU L={} lam={}] m={:3} (n0={:3}) k={:2} | target>{:3} best_d={:3} hits={:3} ctx={:2} | {:.2}s | records={}",
                    l, lam, m, n0, k, disp_target, best_d_seen, total_hits, ctx_ran, tk.elapsed().as_secs_f64(), cur_cnt
                );
                let _ = std::io::stdout().flush();
                // Fable 10:50 refined zero-hit rule: skip remaining higher k only after TWO consecutive zero-hit rows
                if total_hits == 0 {
                    consec_zero_hits += 1;
                    if consec_zero_hits >= 2 {
                        println!("    -> [Zero-Hit Skip x2] skipping remaining higher k for m={} l={} lam={}", m, l, lam);
                        let _ = std::io::stdout().flush();
                        break;
                    }
                } else {
                    consec_zero_hits = 0;
                }
            }
        }
    }
    propagate_records3(tables, &records);
    let map = records.lock().unwrap();
    export_records3(out_json, &map);
    println!(
        "\n=== Phase 2 GF(3) GPU FINISHED in {:.1}s: {} VERIFIED RECORDS!! ===",
        t0.elapsed().as_secs_f64(),
        map.len()
    );
}
