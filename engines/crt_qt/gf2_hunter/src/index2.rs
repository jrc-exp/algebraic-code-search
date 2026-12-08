/// Ultra-fast AVX-512 + Hierarchical Factor-Pruning Exhaustive Index-2 QC + Construction X/XX Engine!

use crate::crt_qc::{CrtQcContext, FactorInfo};
use crate::gf2poly::{factor_automorphism_perm, factor_xm1, poly_deg, poly_to_string};
use crate::phase2::{export_records, register_verified, VerifiedCode};
use crate::tables::CodeTables;
use crate::tail_opt::{solve_tail, tail_lower_bound};
use crate::verifier::build_qc_generator_matrix;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

pub fn unique_factor_subsets(m: usize, factors: &[u128], target_k: usize) -> Vec<Vec<usize>> {
    let mut perms = Vec::new();
    for a in 1..m {
        if gcd(a, m) == 1 {
            perms.push(factor_automorphism_perm(m, factors, a));
        }
    }
    let degs: Vec<usize> = factors.iter().map(|&p| poly_deg(p) as usize).collect();
    let mut seen: HashSet<u64> = HashSet::new();
    let mut out = Vec::new();
    fn dfs(
        idx: usize,
        cur_k: usize,
        target_k: usize,
        mask: u64,
        degs: &[usize],
        perms: &[Vec<usize>],
        seen: &mut HashSet<u64>,
        out: &mut Vec<Vec<usize>>,
    ) {
        if cur_k == target_k {
            let mut canon = mask;
            for perm in perms {
                let mut m2 = 0u64;
                for i in 0..degs.len() {
                    if (mask >> i) & 1 != 0 {
                        m2 |= 1u64 << perm[i];
                    }
                }
                if m2 < canon {
                    canon = m2;
                }
            }
            if seen.insert(canon) {
                let idxs: Vec<usize> = (0..degs.len()).filter(|&i| (canon >> i) & 1 != 0).collect();
                out.push(idxs);
            }
            return;
        }
        if idx == degs.len() || cur_k > target_k {
            return;
        }
        let rem: usize = degs[idx..].iter().sum();
        if cur_k + rem < target_k {
            return;
        }
        dfs(idx + 1, cur_k + degs[idx], target_k, mask | (1u64 << idx), degs, perms, seen, out);
        dfs(idx + 1, cur_k, target_k, mask, degs, perms, seen, out);
    }
    dfs(0, 0, target_k, 0, &degs, &perms, &mut seen, &mut out);
    out
}

/// Evaluate all ext_tuples for a surviving core `f2_crt` (with exact subcode distance `d_sub`).
fn evaluate_surviving_core(
    ctx: &CrtQcContext,
    f2_crt: &mut [u16],
    perm_last: &[u16],
    d_sub: u8,
    ext_tuples: &[Vec<u16>],
    abort_any: u8,
    max_tail_budget: usize,
    tables: &CodeTables,
    records: &Mutex<HashMap<(usize, usize), VerifiedCode>>,
) {
    let m = ctx.m;
    let k = ctx.k;
    let n0 = 2 * m;
    let base_post = tables.post_lb[n0][k];

    if ctx.r_ext == 0 {
        if tables.beats_post(n0, k, d_sub as u32) {
            let f2p = ctx.crt_to_poly(f2_crt);
            let (rows, n) = build_qc_generator_matrix(m, ctx.h, &[1, f2p], None, &[]);
            let prov = format!(
                "QC m={} l=2 k={} h={} f2={}",
                m,
                k,
                poly_to_string(ctx.h),
                poly_to_string(f2p)
            );
            register_verified(rows, n, prov, tables, records);
        }
        return;
    }

    let ext_size = 1usize << ctx.r_ext;
    let mut def = vec![0u32; ext_size];
    for et in ext_tuples {
        for (j, &v) in et.iter().enumerate() {
            f2_crt[j] = v;
        }
        let w_rpoly = match ctx.eval_index2_ext_only(f2_crt, perm_last, d_sub, abort_any) {
            Some(w) => w,
            None => continue,
        };
        let d_sub_exact = w_rpoly[0] as u32;
        let d_pure = *w_rpoly.iter().min().unwrap() as u32;

        if tables.beats_post(n0, k, d_pure) {
            let f2p = ctx.crt_to_poly(f2_crt);
            let (rows, n) = build_qc_generator_matrix(m, ctx.h, &[1, f2p], None, &[]);
            let prov = format!(
                "QC m={} l=2 k={} h={} f2={}",
                m,
                k,
                poly_to_string(ctx.h),
                poly_to_string(f2p)
            );
            register_verified(rows, n, prov, tables, records);
        }

        if d_sub_exact > base_post {
            for d_target in (base_post + 1)..=d_sub_exact {
                let max_n = tables.max_winning_n(k, d_target).min(256).min(n0 + max_tail_budget);
                if max_n <= n0 {
                    continue;
                }
                let max_t = max_n - n0;
                for s_i in 1..ext_size {
                    def[s_i] = d_target.saturating_sub(w_rpoly[s_i] as u32);
                }
                if tail_lower_bound(ctx.r_ext, &def) > max_t {
                    continue;
                }
                if let Some(tail) = solve_tail(ctx.r_ext, &def, max_t) {
                    let n_tot = n0 + tail.len();
                    if tables.beats_post(n_tot, k, d_target) {
                        let f2p = ctx.crt_to_poly(f2_crt);
                        let (rows, n) =
                            build_qc_generator_matrix(m, ctx.h, &[1, f2p], Some(ctx.h_ext), &tail);
                        let prov = format!(
                            "QC+X m={} l=2 k={} r_ext={} tail={} h={} h_ext={} f2={} tail_vecs={:?}",
                            m,
                            k,
                            ctx.r_ext,
                            tail.len(),
                            poly_to_string(ctx.h),
                            poly_to_string(ctx.h_ext),
                            poly_to_string(f2p),
                            tail
                        );
                        register_verified(rows, n, prov, tables, records);
                    }
                }
            }
        }
    }
}

/// Recursive hierarchical factor-by-factor Index-2 search (using pre-permuted AVX-512 table!).
fn recurse_core_factors(
    ctx: &CrtQcContext,
    depth: usize,
    cur_d: u8,
    f2_crt: &mut [u16],
    perm_last: &[u16],
    w_sub_perm: Option<&[u8]>,
    choices: &[Vec<u16>],
    ext_tuples: &[Vec<u16>],
    min_sub_d: u8,
    abort_any: u8,
    max_tail_budget: usize,
    tables: &CodeTables,
    records: &Mutex<HashMap<(usize, usize), VerifiedCode>>,
    deadline: Option<Instant>,
    stop_flag: &AtomicBool,
    ticks: &mut u32,
    checked_nodes: &mut u64,
) {
    let n_fac = ctx.factors.len();
    let n_outer = ctx.strata.len();
    if depth == n_outer {
        evaluate_surviving_core(
            ctx,
            f2_crt,
            perm_last,
            cur_d,
            ext_tuples,
            abort_any,
            max_tail_budget,
            tables,
            records,
        );
        return;
    }

    let fi_idx = n_fac - 2 - depth;
    for &val in &choices[fi_idx] {
        *ticks = ticks.wrapping_add(1);
        if (*ticks & 1023) == 0 {
            if stop_flag.load(Ordering::Relaxed) {
                return;
            }
            if let Some(dl) = deadline {
                if Instant::now() >= dl {
                    stop_flag.store(true, Ordering::Relaxed);
                    return;
                }
            }
        }
        f2_crt[fi_idx] = val;
        *checked_nodes += 1;
        let d_st = if let Some(wp) = w_sub_perm {
            ctx.eval_stratum_index2_permuted(depth, f2_crt, wp, min_sub_d)
        } else {
            ctx.eval_stratum_index2_gather(depth, f2_crt, perm_last, min_sub_d)
        };
        if d_st < min_sub_d {
            continue;
        }
        let next_d = cur_d.min(d_st);
        recurse_core_factors(
            ctx,
            depth + 1,
            next_d,
            f2_crt,
            perm_last,
            w_sub_perm,
            choices,
            ext_tuples,
            min_sub_d,
            abort_any,
            max_tail_budget,
            tables,
            records,
            deadline,
            stop_flag,
            ticks,
            checked_nodes,
        );
    }
}

/// Blazing-fast AVX-512 + Hierarchical Pruning Exhaustive Index-2 Search!
/// Returns `(completed_exhaustively, total_nodes_checked)`.
pub fn search_index2_hierarchical(
    ctx: &CrtQcContext,
    tables: &CodeTables,
    records: &Mutex<HashMap<(usize, usize), VerifiedCode>>,
    max_tail_budget: usize,
    budget_ms: u64,
) -> (bool, u64) {
    let m = ctx.m;
    let k = ctx.k;
    let n0 = 2 * m;
    if n0 > 256 {
        return (true, 0);
    }
    let n_fac = ctx.factors.len();
    let piv = ctx.piv_idx;
    let base_post = tables.post_lb[n0][k];
    let min_sub_d = (base_post + 1) as u8;
    let max_win_any = tables.max_winning_n(k, base_post + 1);
    if max_win_any < n0 {
        return (true, 0);
    }
    let abort_any = if ctx.r_ext == 0 {
        min_sub_d
    } else {
        (base_post + 1).saturating_sub(max_tail_budget as u32) as u8
    };

    let mut choices: Vec<Vec<u16>> = Vec::with_capacity(n_fac);
    for (i, fi) in ctx.factors.iter().enumerate() {
        if i == piv {
            choices.push(fi.orbit_reps.clone());
        } else if i < ctx.ext_count {
            choices.push((0..fi.q as u16).collect());
        } else if fi.deg == 1 {
            // For deg 1 (x+1), weight is m which can exceed min_sub_d even if f2_crt == 0!
            choices.push((0..fi.q as u16).collect());
        } else {
            choices.push((1..fi.q as u16).collect());
        }
    }

    // Build ext_tuples
    let mut ext_tuples: Vec<Vec<u16>> = Vec::new();
    {
        let ext_ch = &choices[..ctx.ext_count];
        let mut cur = vec![0u16; ext_ch.len()];
        fn build_e(pos: usize, ch: &[Vec<u16>], cur: &mut Vec<u16>, out: &mut Vec<Vec<u16>>) {
            if pos == ch.len() {
                out.push(cur.clone());
                return;
            }
            for &v in &ch[pos] {
                cur[pos] = v;
                build_e(pos + 1, ch, cur, out);
            }
        }
        build_e(0, ext_ch, &mut cur, &mut ext_tuples);
    }

    let last_fi = &ctx.factors[n_fac - 1];
    let last_choices = &choices[n_fac - 1];
    let n_outer = ctx.strata.len();

    // First pre-filter valid f_last values via 1-factor subcode check (takes microseconds!)
    let mut valid_last: Vec<(u16, u8)> = Vec::new();
    for &f_last in last_choices {
        let perm_last = last_fi.build_mul_table(f_last);
        let d0 = ctx.eval_last_factor_only_index2(&perm_last, min_sub_d);
        if d0 >= min_sub_d {
            valid_last.push((f_last, d0));
        }
    }
    if valid_last.is_empty() {
        return (true, last_choices.len() as u64);
    }

    let deadline = if budget_ms > 0 {
        Some(Instant::now() + std::time::Duration::from_millis(budget_ms))
    } else {
        None
    };
    let stop_flag = AtomicBool::new(false);
    let total_nodes = AtomicU64::new(last_choices.len() as u64);
    let num_threads = std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or_else(|| std::thread::available_parallelism().map(|v| v.get()).unwrap_or(8));

    // Choose L3-optimal parallelization strategy!
    // Strategy A (shared w_sub_perm): when k_core >= 20 AND n_outer >= 1 AND choices[n_fac - 2].len() >= 32,
    //   we build ONE shared w_sub_perm per f_last in parallel across all 16 threads (stays 100% inside 9800X3D 96MB L3!)
    //   and parallelize choices[n_fac - 2] across all 16 threads!
    // Strategy B (per-thread w_sub_perm): when k_core <= 19 (<= 512 KB per thread -> <= 8 MB total in L3!)
    //   we parallelize valid_last across all 16 threads!
    let use_shared_perm =
        ctx.k_core >= 20 && n_outer >= 1 && choices[n_fac - 2].len() >= num_threads * 2;
    let use_per_thread_perm = ctx.k_core <= 19 && n_outer >= 1 && choices[n_fac - 2].len() >= 8;

    if use_shared_perm {
        let mut shared_w_perm: Vec<u8> = Vec::new();
        let depth0_choices = &choices[n_fac - 2];
        let chunk_sz = (depth0_choices.len() + num_threads - 1) / num_threads;

        for &(f_last, d0) in &valid_last {
            if stop_flag.load(Ordering::Relaxed) {
                break;
            }
            if let Some(dl) = deadline {
                if Instant::now() >= dl {
                    stop_flag.store(true, Ordering::Relaxed);
                    break;
                }
            }
            let perm_last = last_fi.build_mul_table(f_last);
            ctx.build_permuted_sub_table_par(&perm_last, &mut shared_w_perm);
            let wp_ref: &[u8] = &shared_w_perm;
            let pl_ref: &[u16] = &perm_last;

            std::thread::scope(|s| {
                for chunk in depth0_choices.chunks(chunk_sz.max(1)) {
                    let choices = &choices;
                    let ext_tuples = &ext_tuples;
                    let stop_flag = &stop_flag;
                    let total_nodes = &total_nodes;
                    s.spawn(move || {
                        let mut f2_crt = vec![0u16; n_fac];
                        f2_crt[n_fac - 1] = f_last;
                        let mut ticks = 0u32;
                        let mut local_nodes = 0u64;
                        for &val0 in chunk {
                            ticks = ticks.wrapping_add(1);
                            if (ticks & 255) == 0 {
                                if stop_flag.load(Ordering::Relaxed) {
                                    break;
                                }
                                if let Some(dl) = deadline {
                                    if Instant::now() >= dl {
                                        stop_flag.store(true, Ordering::Relaxed);
                                        break;
                                    }
                                }
                            }
                            f2_crt[n_fac - 2] = val0;
                            local_nodes += 1;
                            let d_st = ctx.eval_stratum_index2_permuted(0, &f2_crt, wp_ref, min_sub_d);
                            if d_st < min_sub_d {
                                continue;
                            }
                            recurse_core_factors(
                                ctx,
                                1,
                                d0.min(d_st),
                                &mut f2_crt,
                                pl_ref,
                                Some(wp_ref),
                                choices,
                                ext_tuples,
                                min_sub_d,
                                abort_any,
                                max_tail_budget,
                                tables,
                                records,
                                deadline,
                                stop_flag,
                                &mut ticks,
                                &mut local_nodes,
                            );
                        }
                        total_nodes.fetch_add(local_nodes, Ordering::Relaxed);
                    });
                }
            });
        }
    } else {
        // Strategy B: parallelize over valid_last (or if valid_last is tiny, over depth0_choices)
        if valid_last.len() < num_threads && n_outer >= 1 && choices[n_fac - 2].len() >= num_threads * 2 {
            let depth0_choices = &choices[n_fac - 2];
            let chunk_sz = (depth0_choices.len() + num_threads - 1) / num_threads;
            let mut shared_w_perm: Vec<u8> = Vec::new();
            for &(f_last, d0) in &valid_last {
                if stop_flag.load(Ordering::Relaxed) {
                    break;
                }
                let perm_last = last_fi.build_mul_table(f_last);
                let wp_opt = if ctx.k_core <= 24 {
                    ctx.build_permuted_sub_table_par(&perm_last, &mut shared_w_perm);
                    Some(shared_w_perm.as_slice())
                } else {
                    None
                };
                let pl_ref: &[u16] = &perm_last;
                std::thread::scope(|s| {
                    for chunk in depth0_choices.chunks(chunk_sz.max(1)) {
                        let choices = &choices;
                        let ext_tuples = &ext_tuples;
                        let stop_flag = &stop_flag;
                        let total_nodes = &total_nodes;
                        s.spawn(move || {
                            let mut f2_crt = vec![0u16; n_fac];
                            f2_crt[n_fac - 1] = f_last;
                            let mut ticks = 0u32;
                            let mut local_nodes = 0u64;
                            for &val0 in chunk {
                                if stop_flag.load(Ordering::Relaxed) {
                                    break;
                                }
                                f2_crt[n_fac - 2] = val0;
                                local_nodes += 1;
                                let d_st = if let Some(wp) = wp_opt {
                                    ctx.eval_stratum_index2_permuted(0, &f2_crt, wp, min_sub_d)
                                } else {
                                    ctx.eval_stratum_index2_gather(0, &f2_crt, pl_ref, min_sub_d)
                                };
                                if d_st < min_sub_d {
                                    continue;
                                }
                                recurse_core_factors(
                                    ctx,
                                    1,
                                    d0.min(d_st),
                                    &mut f2_crt,
                                    pl_ref,
                                    wp_opt,
                                    choices,
                                    ext_tuples,
                                    min_sub_d,
                                    abort_any,
                                    max_tail_budget,
                                    tables,
                                    records,
                                    deadline,
                                    stop_flag,
                                    &mut ticks,
                                    &mut local_nodes,
                                );
                            }
                            total_nodes.fetch_add(local_nodes, Ordering::Relaxed);
                        });
                    }
                });
            }
        } else {
            let chunk_sz = (valid_last.len() + num_threads - 1) / num_threads;
            std::thread::scope(|s| {
                for chunk in valid_last.chunks(chunk_sz.max(1)) {
                    let choices = &choices;
                    let ext_tuples = &ext_tuples;
                    let stop_flag = &stop_flag;
                    let total_nodes = &total_nodes;
                    s.spawn(move || {
                        let mut f2_crt = vec![0u16; n_fac];
                        let mut w_sub_perm: Vec<u8> = Vec::new();
                        let mut ticks = 0u32;
                        let mut local_nodes = 0u64;
                        for &(f_last, d0) in chunk {
                            if stop_flag.load(Ordering::Relaxed) {
                                break;
                            }
                            if let Some(dl) = deadline {
                                if Instant::now() >= dl {
                                    stop_flag.store(true, Ordering::Relaxed);
                                    break;
                                }
                            }
                            let perm_last = last_fi.build_mul_table(f_last);
                            f2_crt[n_fac - 1] = f_last;
                            let wp_opt = if use_per_thread_perm {
                                ctx.build_permuted_sub_table(&perm_last, &mut w_sub_perm);
                                Some(w_sub_perm.as_slice())
                            } else {
                                None
                            };
                            recurse_core_factors(
                                ctx,
                                0,
                                d0,
                                &mut f2_crt,
                                &perm_last,
                                wp_opt,
                                choices,
                                ext_tuples,
                                min_sub_d,
                                abort_any,
                                max_tail_budget,
                                tables,
                                records,
                                deadline,
                                stop_flag,
                                &mut ticks,
                                &mut local_nodes,
                            );
                        }
                        total_nodes.fetch_add(local_nodes, Ordering::Relaxed);
                    });
                }
            });
        }
    }

    (!stop_flag.load(Ordering::Relaxed), total_nodes.load(Ordering::Relaxed))
}

/// Generate all smart (ext, core) splits of a factor subset `sub_polys` for Generalized Construction X/XX!
/// Supports `r_ext` up to `max_r_ext` (default 7 or 8), ordered from smallest `r_ext` upward.
pub fn generate_splits(sub_polys: &[u128], max_r_ext: usize) -> Vec<(Vec<u128>, Vec<u128>)> {
    let mut splits: Vec<(Vec<u128>, Vec<u128>)> = Vec::new();
    let n = sub_polys.len();
    // Sort by degree ascending so small factors come first
    let mut polys = sub_polys.to_vec();
    polys.sort_by_key(|&p| (poly_deg(p), p));

    // Identify candidates that can go into ext (deg <= max_r_ext)
    let small_cnt = polys.iter().take_while(|&&p| (poly_deg(p) as usize) <= max_r_ext).count();
    let cap_small = small_cnt.min(12);

    // Always include pure QC (r_ext = 0) if core isn't empty
    splits.push((Vec::new(), polys.clone()));

    for mask in 1usize..(1usize << cap_small) {
        let mut ex = Vec::new();
        let mut co = Vec::new();
        let mut sd = 0usize;
        for i in 0..n {
            if i < cap_small && ((mask >> i) & 1) != 0 {
                ex.push(polys[i]);
                sd += poly_deg(polys[i]) as usize;
            } else {
                co.push(polys[i]);
            }
        }
        if !co.is_empty() && sd >= 1 && sd <= max_r_ext {
            splits.push((ex, co));
        }
    }

    // Deduplicate identical (h_ext) splits? Different factor subsets of same degree produce different h_ext,
    // so all masks are distinct. Sort by (r_ext ascending, core complexity ascending)
    splits.sort_by_key(|(ex, co)| {
        let r_e: usize = ex.iter().map(|&p| poly_deg(p) as usize).sum();
        let max_c = co.iter().map(|&p| poly_deg(p) as usize).max().unwrap_or(0);
        (r_e, std::cmp::Reverse(max_c))
    });
    splits
}

/// Run Track #1: Comprehensive Exhaustive + Deep Index-2 Classification across ALL odd m in [41, 127]!
pub fn run_index2_campaign(
    tables: &CodeTables,
    records: &Mutex<HashMap<(usize, usize), VerifiedCode>>,
    out_json: &str,
    m_list: &[usize],
    k_range: std::ops::RangeInclusive<usize>,
    max_r_ext: usize,
    max_tail: usize,
    budget_ms_per_ctx: u64,
) {
    let t0 = Instant::now();
    let mut prev_count = records.lock().unwrap().len();

    for &m in m_list {
        let n0 = 2 * m;
        if n0 > 256 {
            continue;
        }
        let factors = factor_xm1(m);
        for k in k_range.clone() {
            if k >= m || k > 26 {
                continue;
            }
            // Skip (m, k) if codetables gap at n0..n0+max_tail is 0!
            let mut has_gap = false;
            for nn in n0..=(n0 + max_tail).min(256) {
                if tables.live_ub[nn][k] > tables.post_lb[nn][k] {
                    has_gap = true;
                    break;
                }
            }
            if !has_gap {
                continue;
            }

            let subsets = unique_factor_subsets(m, &factors, k);
            // Keep subsets whose all factors have degree <= 16
            let valid_subsets: Vec<Vec<u128>> = subsets
                .into_iter()
                .map(|sub| sub.into_iter().map(|i| factors[i]).collect::<Vec<u128>>())
                .filter(|sp| sp.iter().all(|&p| poly_deg(p) <= 16))
                .collect();
            if valid_subsets.is_empty() {
                continue;
            }

            let tk = Instant::now();
            let mut ctx_done = 0usize;
            let mut ctx_exhaustive = 0usize;

            for sub_polys in &valid_subsets {
                let mut splits = generate_splits(sub_polys, max_r_ext);
                // If there are tons of splits (e.g. m=127 with 18 deg-7 factors or m=105), prioritize best splits
                if splits.len() > 8 {
                    splits.truncate(8);
                }
                for (ex, co) in splits {
                    // Estimate core search space size after x_order symmetry breaking
                    let mut est_core: u128 = 1;
                    let mut max_ord = 1usize;
                    for &p in &co {
                        let fi = FactorInfo::new(p, 0);
                        est_core = est_core.saturating_mul(fi.q as u128);
                        if fi.x_order > max_ord {
                            max_ord = fi.x_order;
                        }
                    }
                    est_core /= max_ord as u128;
                    // With hierarchical pruning, even est_core up to 2^30 finishes if inner factors prune!
                    // Only skip when 2-factor inner product alone is hopeless (> 2^26) and budget is 0
                    if budget_ms_per_ctx == 0 && est_core > 50_000_000 {
                        continue;
                    }
                    let ctx = CrtQcContext::new(m, &ex, &co);
                    let (exh, _nodes) =
                        search_index2_hierarchical(&ctx, tables, records, max_tail, budget_ms_per_ctx);
                    ctx_done += 1;
                    if exh {
                        ctx_exhaustive += 1;
                    }
                }
            }

            let cur_count = records.lock().unwrap().len();
            if cur_count > prev_count {
                let map = records.lock().unwrap();
                export_records(out_json, &map);
                prev_count = cur_count;
            }
            println!(
                "  [Index-2] m={:3} (n0={:3}) k={:2} | subs={:3} ctx={:3} (exh={:3}) | {:.2}s | records={}",
                m,
                n0,
                k,
                valid_subsets.len(),
                ctx_done,
                ctx_exhaustive,
                tk.elapsed().as_secs_f64(),
                cur_count
            );
        }
    }
    println!(
        "=== Index-2 campaign finished in {:.1}s (total records: {}) ===",
        t0.elapsed().as_secs_f64(),
        records.lock().unwrap().len()
    );
}
