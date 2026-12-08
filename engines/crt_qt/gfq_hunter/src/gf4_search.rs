/// Track #3a: Exhaustive AVX-512 + Hierarchical Pruning GF(4) Index-2 QC + Construction X Engine
/// + Smart Propagation + Verified Matrix Export!

use crate::gf4_crt::{CrtQcContext4, FactorInfo4};
use crate::gf4_tail::{solve_tail4, tail4_lower_bound};
use crate::gf4_verifier::{
    build_qt_generator_matrix_gf4, collect_low_weight_gf4, exact_min_distance_gf4, gf4_rank,
    puncture_matrix4, shorten_matrix4, Word256x4,
};
use crate::gf4poly::{
    factor4_xmlam, poly4_to_string, try_factor4_automorphism_perm, Poly4,
};
use crate::tables::GenericTables;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::Instant;

#[derive(Clone)]
pub struct VerifiedCode4 {
    pub n: usize,
    pub k: usize,
    pub d: u32,
    pub ad: u64,
    pub prev_live: u32,
    pub rows: Vec<Word256x4>,
    pub provenance: String,
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

pub fn unique_factor4_subsets(m: usize, factors: &[Poly4], target_k: usize) -> Vec<Vec<usize>> {
    let mut perms = Vec::new();
    for a in 1..m {
        if gcd(a, m) == 1 {
            if let Some(p) = try_factor4_automorphism_perm(m, factors, a, false) {
                perms.push(p);
            }
            if let Some(p) = try_factor4_automorphism_perm(m, factors, a, true) {
                perms.push(p);
            }
        }
    }
    let degs: Vec<usize> = factors.iter().map(|p| p.deg() as usize).collect();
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
    if factors.len() <= 63 {
        dfs(0, 0, target_k, 0, &degs, &perms, &mut seen, &mut out);
    }
    out
}

pub fn maybe_bank_tie4(rows: &[Word256x4], n: usize, d_est: u32, prov: &str, tables: &GenericTables) {
    let k = rows.len();
    if n > 255 || k == 0 || k > 14 { return; }
    let lb = tables.live_lb[n][k];
    if lb == 0 || d_est != lb { return; }
    let liftable = (k > 1 && tables.live_lb[n][k - 1] <= lb)
        || (1..=6usize).any(|t| n + t <= 256 && tables.live_lb[n + t][k] <= lb + (t as u32) - 1);
    if !liftable { return; }
    static TIE4_SEEN: std::sync::OnceLock<Mutex<HashMap<(usize, usize), (HashSet<u64>, u64)>>> = std::sync::OnceLock::new();
    let bank = TIE4_SEEN.get_or_init(|| Mutex::new(HashMap::new()));
    if gf4_rank(rows, n) != k { return; }
    let (d, ad) = exact_min_distance_gf4(rows, n);
    if d != lb { return; }
    let mut map = bank.lock().unwrap();
    let entry = map.entry((n, k)).or_insert_with(|| (HashSet::new(), u64::MAX));
    // Bank if < 40 distinct ties for this cell OR strictly lower A_d than anything banked so far!
    if (entry.0.len() >= 40 && ad >= entry.1) || !entry.0.insert(ad) { return; }
    if ad < entry.1 { entry.1 = ad; }
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open("ties_gf4.jsonl") {
        let mut rstrs = Vec::with_capacity(k);
        for r in rows {
            let mut s = String::with_capacity(n);
            for c in 0..n { s.push((b'0' + r.get_sym(c)) as char); }
            rstrs.push(format!("{:?}", s));
        }
        let _ = writeln!(f, "{{\"q\":4,\"n\":{},\"k\":{},\"d\":{},\"A_d\":{},\"prev_live\":{},\"provenance\":{:?},\"rows\":[{}]}}", n, k, d, ad, lb, prov, rstrs.join(","));
    }
}

static RECORD4_OUT_PATH: std::sync::OnceLock<Mutex<Option<String>>> = std::sync::OnceLock::new();

pub fn set_record_out_path4(path: &str) {
    let m = RECORD4_OUT_PATH.get_or_init(|| Mutex::new(None));
    *m.lock().unwrap() = Some(path.to_string());
}

pub fn register_verified4(
    rows: Vec<Word256x4>,
    n: usize,
    provenance: String,
    tables: &GenericTables,
    records: &Mutex<HashMap<(usize, usize), VerifiedCode4>>,
) -> Option<(u32, u64)> {
    let k = rows.len();
    if n > 256 || k == 0 || k > 15 {
        return None;
    }
    if gf4_rank(&rows, n) != k {
        return None;
    }
    let (d, ad) = exact_min_distance_gf4(&rows, n);
    if !tables.beats(n, k, d) {
        return None;
    }
    let mut map = records.lock().unwrap();
    let better = match map.get(&(n, k)) {
        None => true,
        Some(prev) => d > prev.d || (d == prev.d && ad < prev.ad),
    };
    if better {
        let prev_live = tables.live_lb[n][k];
        let tag = if map.contains_key(&(n, k)) { "GF4 IMPROVED" } else { "GF4 RECORD  " };
        println!(
            "*** {} *** [{:3}, {:2}, {:3}]_4 (A_d={:7}) | live {:3} (+{}) | {}",
            tag,
            n,
            k,
            d,
            ad,
            prev_live,
            d - prev_live,
            provenance
        );
        let _ = std::io::stdout().flush();
        map.insert(
            (n, k),
            VerifiedCode4 { n, k, d, ad, prev_live, rows, provenance },
        );
        if let Some(m) = RECORD4_OUT_PATH.get() {
            if let Some(ref p) = *m.lock().unwrap() {
                export_records4(p, &map);
            }
        }
        return Some((d, ad));
    }
    None
}

fn eval_surviving_core4(
    ctx: &CrtQcContext4,
    f2_crt: &mut [u16],
    perm_last: &[u16],
    d_sub: u8,
    ext_tuples: &[Vec<u16>],
    abort_any: u8,
    max_tail_budget: usize,
    tables: &GenericTables,
    records: &Mutex<HashMap<(usize, usize), VerifiedCode4>>,
) {
    let m = ctx.m;
    let lam = ctx.lam;
    let tag = if lam == 1 { "GF4-QC" } else { "GF4-QT" };
    let k = ctx.k;
    let n0 = 2 * m;
    let base_live = tables.live_lb[n0][k];

    if ctx.r_ext == 0 {
        if tables.beats(n0, k, d_sub as u32) {
            let f2p = ctx.crt_to_poly(f2_crt);
            let (rows, n) = build_qt_generator_matrix_gf4(m, lam, ctx.h, &[Poly4::ONE, f2p], None, &[]);
            let prov = format!(
                "{} m={} lam={} l=2 k={} h=({}) f2=({})",
                tag, m, lam, k, poly4_to_string(ctx.h), poly4_to_string(f2p)
            );
            register_verified4(rows, n, prov, tables, records);
        }
        return;
    }

    let ext_size = 1usize << (2 * ctx.r_ext);
    let mut def = vec![0u32; ext_size];
    for et in ext_tuples {
        for (j, &v) in et.iter().enumerate() {
            f2_crt[j] = v;
        }
        let w_rpoly = match ctx.eval_index2_ext_only(f2_crt, perm_last, d_sub, abort_any) {
            Some(w) => w,
            None => continue,
        };
        let d_sub_ex = w_rpoly[0] as u32;
        let d_pure = *w_rpoly.iter().min().unwrap() as u32;

        if tables.beats(n0, k, d_pure) {
            let f2p = ctx.crt_to_poly(f2_crt);
            let (rows, n) = build_qt_generator_matrix_gf4(m, lam, ctx.h, &[Poly4::ONE, f2p], None, &[]);
            let prov = format!(
                "{} m={} lam={} l=2 k={} h=({}) f2=({})",
                tag, m, lam, k, poly4_to_string(ctx.h), poly4_to_string(f2p)
            );
            register_verified4(rows, n, prov, tables, records);
        }

        if d_sub_ex > base_live {
            for d_target in (base_live + 1)..=d_sub_ex {
                let max_n = tables.max_winning_n(k, d_target).min(256).min(n0 + max_tail_budget);
                if max_n <= n0 {
                    continue;
                }
                let max_t = max_n - n0;
                for s_i in 1..ext_size {
                    def[s_i] = d_target.saturating_sub(w_rpoly[s_i] as u32);
                }
                if tail4_lower_bound(ctx.r_ext, &def) > max_t {
                    continue;
                }
                if let Some(tail) = solve_tail4(ctx.r_ext, &def, max_t) {
                    let n_tot = n0 + tail.len();
                    if tables.beats(n_tot, k, d_target) {
                        let f2p = ctx.crt_to_poly(f2_crt);
                        let (rows, n) = build_qt_generator_matrix_gf4(
                            m,
                            lam,
                            ctx.h,
                            &[Poly4::ONE, f2p],
                            Some(ctx.h_ext),
                            &tail,
                        );
                        let prov = format!(
                            "{}+X m={} lam={} l=2 k={} r_ext={} tail={} h=({}) h_ext=({}) f2=({}) tail={:?}",
                            tag,
                            m,
                            lam,
                            k,
                            ctx.r_ext,
                            tail.len(),
                            poly4_to_string(ctx.h),
                            poly4_to_string(ctx.h_ext),
                            poly4_to_string(f2p),
                            tail
                        );
                        register_verified4(rows, n, prov, tables, records);
                    }
                }
            }
        }
    }
}

fn recurse_core4(
    ctx: &CrtQcContext4,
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
    tables: &GenericTables,
    records: &Mutex<HashMap<(usize, usize), VerifiedCode4>>,
    deadline: Option<Instant>,
    stop_flag: &AtomicBool,
    ticks: &mut u32,
) {
    let n_fac = ctx.factors.len();
    let n_outer = ctx.strata.len();
    if depth == n_outer {
        eval_surviving_core4(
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
        let d_st = if let Some(wp) = w_sub_perm {
            ctx.eval_stratum_index2_permuted(depth, f2_crt, wp, min_sub_d)
        } else {
            ctx.eval_stratum_index2_gather(depth, f2_crt, perm_last, min_sub_d)
        };
        if d_st < min_sub_d {
            continue;
        }
        recurse_core4(
            ctx,
            depth + 1,
            cur_d.min(d_st),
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
        );
    }
}

pub fn search_gf4_index2(
    ctx: &CrtQcContext4,
    tables: &GenericTables,
    records: &Mutex<HashMap<(usize, usize), VerifiedCode4>>,
    max_tail_budget: usize,
    budget_ms: u64,
) -> bool {
    let m = ctx.m;
    let k = ctx.k;
    let n0 = 2 * m;
    if n0 > 256 || tables.live_lb[n0][k] == 0 {
        return true;
    }
    let n_fac = ctx.factors.len();
    let piv = ctx.piv_idx;
    let base_live = tables.live_lb[n0][k];
    let min_sub_d = (base_live + 1) as u8;
    if tables.max_winning_n(k, base_live + 1) < n0 {
        return true;
    }
    let abort_any = if ctx.r_ext == 0 {
        min_sub_d
    } else {
        (base_live + 1).saturating_sub(max_tail_budget as u32) as u8
    };

    let mut choices: Vec<Vec<u16>> = Vec::with_capacity(n_fac);
    for (i, fi) in ctx.factors.iter().enumerate() {
        if i == piv {
            choices.push(fi.orbit_reps.clone());
        } else if i < ctx.ext_count {
            choices.push((0..fi.q as u16).collect());
        } else {
            choices.push((1..fi.q as u16).collect());
        }
    }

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
    let mut valid_last: Vec<(u16, u8)> = Vec::new();
    for &f_last in last_choices {
        let perm_last = last_fi.build_mul_table(f_last);
        let d0 = ctx.eval_last_factor_only_index2(&perm_last, min_sub_d);
        if d0 >= min_sub_d {
            valid_last.push((f_last, d0));
        }
    }
    if valid_last.is_empty() {
        return true;
    }

    let deadline = if budget_ms > 0 {
        Some(Instant::now() + std::time::Duration::from_millis(budget_ms))
    } else {
        None
    };
    let stop_flag = AtomicBool::new(false);
    let num_threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(8);
    let n_outer = ctx.strata.len();
    let use_per_thread_perm = ctx.k_core_bits <= 19 && n_outer >= 1 && choices[n_fac - 2].len() >= 8;

    let chunk_sz = (valid_last.len() + num_threads - 1) / num_threads;
    std::thread::scope(|s| {
        for chunk in valid_last.chunks(chunk_sz.max(1)) {
            let choices = &choices;
            let ext_tuples = &ext_tuples;
            let stop_flag = &stop_flag;
            s.spawn(move || {
                let mut f2_crt = vec![0u16; n_fac];
                let mut w_sub_perm: Vec<u8> = Vec::new();
                let mut ticks = 0u32;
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
                    recurse_core4(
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
                    );
                }
            });
        }
    });
    !stop_flag.load(Ordering::Relaxed)
}

pub fn generate_splits4(sub_polys: &[Poly4], max_r_ext: usize) -> Vec<(Vec<Poly4>, Vec<Poly4>)> {
    let mut polys = sub_polys.to_vec();
    polys.sort_by_key(|p| (p.deg(), p.lo, p.hi));
    let n = polys.len();
    let small_cnt = polys.iter().take_while(|p| (p.deg() as usize) <= max_r_ext).count().min(10);
    let mut splits = vec![(Vec::new(), polys.clone())];
    for mask in 1usize..(1usize << small_cnt) {
        let mut ex = Vec::new();
        let mut co = Vec::new();
        let mut sd = 0usize;
        for i in 0..n {
            if i < small_cnt && ((mask >> i) & 1) != 0 {
                ex.push(polys[i]);
                sd += polys[i].deg() as usize;
            } else {
                co.push(polys[i]);
            }
        }
        if !co.is_empty() && sd >= 1 && sd <= max_r_ext {
            splits.push((ex, co));
        }
    }
    splits.sort_by_key(|(ex, co)| {
        let r_e: usize = ex.iter().map(|p| p.deg() as usize).sum();
        let max_c = co.iter().map(|p| p.deg() as usize).max().unwrap_or(0);
        (r_e, std::cmp::Reverse(max_c))
    });
    splits
}

pub fn propagate_records4(
    tables: &GenericTables,
    records: &Mutex<HashMap<(usize, usize), VerifiedCode4>>,
) {
    println!("\n=== Running GF(4) Smart Propagation Engine ===");
    let mut processed: HashSet<(usize, usize, u32, u64)> = HashSet::new();
    for round in 1..=10 {
        let snap: Vec<VerifiedCode4> = records.lock().unwrap().values().cloned().collect();
        let mut added = 0usize;
        for code in snap {
            if !processed.insert((code.n, code.k, code.d, code.ad)) {
                continue;
            }
            let (n, k, d) = (code.n, code.k, code.d);
            // Zero-padding [n+1, k, d]_4
            if n < 256 && tables.beats(n + 1, k, d) {
                if register_verified4(
                    code.rows.clone(),
                    n + 1,
                    format!("Pad4([{}, {}, {}]_4)", n, k, d),
                    tables,
                    records,
                )
                .is_some()
                {
                    added += 1;
                }
            }
            // Low-weight analysis for puncturing & shortening (NOW supports k <= 13 via parallel Gray code!!)
            let low = if k <= 13 {
                collect_low_weight_gf4(&code.rows, d + 1, 100_000)
            } else {
                Vec::new()
            };
            let mut hits_d = vec![0usize; n];
            let mut total_d = 0usize;
            for &(w, cw) in &low {
                if w == d {
                    total_d += 1;
                    for col in 0..n {
                        if cw.get_sym(col) != 0 {
                            hits_d[col] += 1;
                        }
                    }
                }
            }
            // Smart 1-col & 2-col puncture
            if n > k {
                let mut cols: Vec<usize> = (0..n).collect();
                cols.sort_by_key(|&c| hits_d[c]);
                for &c in cols.iter().take(3) {
                    let exp_d = if !low.is_empty() && hits_d[c] == 0 { d } else { d - 1 };
                    if tables.beats(n - 1, k, exp_d) {
                        let (pr, pn) = puncture_matrix4(&code.rows, n, &[c]);
                        if register_verified4(
                            pr,
                            pn,
                            format!("Puncture4([{}, {}, {}]_4, col={})", n, k, d, c),
                            tables,
                            records,
                        )
                        .is_some()
                        {
                            added += 1;
                        }
                    }
                }
                // Smart 2-col puncture
                if n > k + 1 && !low.is_empty() && tables.beats(n - 2, k, d - 1) {
                    let top = &cols[..16.min(n)];
                    let mut best_pair = (top[0], top[1]);
                    let mut best_both = usize::MAX;
                    'p2: for i in 0..top.len() {
                        for j in (i + 1)..top.len() {
                            let (c1, c2) = (top[i], top[j]);
                            let mut both = 0usize;
                            for &(w, cw) in &low {
                                if w == d && cw.get_sym(c1) != 0 && cw.get_sym(c2) != 0 {
                                    both += 1;
                                    if both >= best_both { break; }
                                }
                            }
                            if both < best_both {
                                best_both = both;
                                best_pair = (c1, c2);
                                if both == 0 { break 'p2; }
                            }
                        }
                    }
                    if best_both == 0 {
                        let (pr, pn) = puncture_matrix4(&code.rows, n, &[best_pair.0, best_pair.1]);
                        if register_verified4(
                            pr,
                            pn,
                            format!("SmartPuncture2_4([{}, {}, {}]_4, cols={:?})", n, k, d, best_pair),
                            tables,
                            records,
                        )
                        .is_some()
                        {
                            added += 1;
                        }
                    }
                }
            }
            // Smart 1-col shorten (top 3!)
            if k > 1 && n > k {
                let mut cols: Vec<usize> = (0..n).collect();
                cols.sort_by_key(|&c| std::cmp::Reverse(hits_d[c]));
                for &c in cols.iter().take(3) {
                    let exp_d = if !low.is_empty() && total_d > 0 && hits_d[c] == total_d {
                        d + 1
                    } else {
                        d
                    };
                    if tables.beats(n - 1, k - 1, exp_d) || tables.beats(n - 1, k - 1, d) {
                        let (sr, sn) = shorten_matrix4(&code.rows, n, c);
                        if sr.len() == k - 1 {
                            if register_verified4(
                                sr,
                                sn,
                                format!("Shorten4([{}, {}, {}]_4, col={})", n, k, d, c),
                                tables,
                                records,
                            )
                            .is_some()
                            {
                                added += 1;
                            }
                        }
                    }
                }
            }
        }
        println!("  GF(4) propagation round {}: +{} cells", round, added);
        if added == 0 {
            break;
        }
    }
}

pub fn export_records4(json_path: &str, records: &HashMap<(usize, usize), VerifiedCode4>) {
    let mut keys: Vec<(usize, usize)> = records.keys().copied().collect();
    keys.sort_by_key(|&(n, k)| (k, n));
    let mut f = File::create(json_path).unwrap();
    let txt_path = json_path.replace(".json", ".txt");
    let mut ft = File::create(&txt_path).unwrap();
    writeln!(f, "[").unwrap();
    for (idx, key) in keys.iter().enumerate() {
        let r = &records[key];
        writeln!(ft, "{} {} {} {}", r.n, r.k, r.d, r.ad).unwrap();
        writeln!(f, "  {{").unwrap();
        writeln!(f, "    \"n\": {}, \"k\": {}, \"d\": {}, \"A_d\": {}, \"prev_live\": {},", r.n, r.k, r.d, r.ad, r.prev_live).unwrap();
        writeln!(f, "    \"provenance\": {:?},", r.provenance).unwrap();
        writeln!(f, "    \"rows\": [").unwrap();
        for (ri, row) in r.rows.iter().enumerate() {
            let mut syms = String::with_capacity(r.n);
            for c in 0..r.n {
                syms.push((b'0' + row.get_sym(c)) as char);
            }
            writeln!(ft, "{}", syms).unwrap();
            let comma = if ri + 1 < r.rows.len() { "," } else { "" };
            writeln!(f, "      \"{}\"{}", syms, comma).unwrap();
        }
        writeln!(f, "    ]").unwrap();
        let comma = if idx + 1 < keys.len() { "," } else { "" };
        writeln!(f, "  }}{}", comma).unwrap();
    }
    writeln!(f, "]").unwrap();
}

pub fn load_records4_txt(
    txt_path: &str,
    tables: &GenericTables,
    records: &Mutex<HashMap<(usize, usize), VerifiedCode4>>,
) -> usize {
    let Ok(text) = std::fs::read_to_string(txt_path) else { return 0; };
    let mut lines = text.lines().map(|l| l.trim()).filter(|l| !l.is_empty());
    let mut loaded = 0usize;
    while let Some(hdr) = lines.next() {
        let parts: Vec<&str> = hdr.split_whitespace().collect();
        if parts.len() < 4 { break; }
        let n: usize = parts[0].parse().unwrap();
        let k: usize = parts[1].parse().unwrap();
        let d: u32 = parts[2].parse().unwrap();
        let ad: u64 = parts[3].parse().unwrap();
        let mut rows = vec![Word256x4::default(); k];
        for i in 0..k {
            let syms = lines.next().expect("EOF in gf4 txt");
            for (c, ch) in syms.bytes().enumerate() {
                let s = ch - b'0';
                if s != 0 { rows[i].set_sym(c, s); }
            }
        }
        if tables.beats(n, k, d) {
            let mut map = records.lock().unwrap();
            let better = map.get(&(n, k)).map_or(true, |p| d > p.d || (d == p.d && ad < p.ad));
            if better {
                map.insert((n, k), VerifiedCode4 { n, k, d, ad, prev_live: tables.live_lb[n][k], rows, provenance: format!("LoadedFrom({})", txt_path) });
                loaded += 1;
            }
        }
    }
    loaded
}

pub fn run_gf4_campaign_lam(
    tables: &GenericTables,
    records: &Mutex<HashMap<(usize, usize), VerifiedCode4>>,
    out_json: &str,
    lam: u8,
) {
    let t0 = Instant::now();
    // All rich odd m for GF(4) Index-2 (lam=1: QC x^m-1; lam=2: Quasi-Twisted x^m-w!)
    let mut m_list: Vec<usize> = vec![
        105, 85, 93, 63, 117, 91, 65, 51, 45, 73, 119, 75, 77, 89,
        99, 95, 111, 123, 125, 115, 121, 87, 81, 69, 57, 55, 39, 35, 33, 31, 27, 25, 21, 19, 17, 15,
    ];
    if lam == 1 {
        m_list.push(127);
    }
    let mut prev_cnt = records.lock().unwrap().len();
    let tag = if lam == 1 { "GF4-QC" } else { "GF4-QT(w)" };

    for &m in &m_list {
        let n0 = 2 * m;
        if n0 > 256 || (lam != 1 && m > 125) {
            continue;
        }
        let factors = factor4_xmlam(m, lam);
        for k in 7..=13 {
            if k >= m {
                continue;
            }
            let mut has_gap = false;
            for nn in n0..=(n0 + 18).min(256) {
                if tables.live_ub[nn][k] > tables.live_lb[nn][k] && tables.live_lb[nn][k] > 0 {
                    has_gap = true;
                    break;
                }
            }
            if !has_gap {
                continue;
            }
            let subsets = unique_factor4_subsets(m, &factors, k);
            let valid: Vec<Vec<Poly4>> = subsets
                .into_iter()
                .map(|sub| sub.into_iter().map(|i| factors[i]).collect::<Vec<Poly4>>())
                .filter(|sp| sp.iter().all(|p| p.deg() <= 7))
                .collect();
            if valid.is_empty() {
                continue;
            }

            let tk = Instant::now();
            let mut ctx_done = 0usize;
            let mut ctx_exh = 0usize;
            let mut valid_sorted = valid;
            valid_sorted.sort_by_key(|sp| (sp.len(), std::cmp::Reverse(sp.iter().map(|p| p.deg()).max().unwrap_or(0))));
            let sub_cap = if k <= 10 { 400 } else if k <= 12 { 250 } else { 50 };

            for sub_polys in valid_sorted.iter().take(sub_cap) {
                let mut splits = generate_splits4(sub_polys, 3);
                if splits.len() > 8 {
                    splits.truncate(8);
                }
                for (ex, co) in splits {
                    let mut est_core: u128 = 1;
                    let mut max_ord = 1usize;
                    for &p in &co {
                        let fi = FactorInfo4::new(p, 0);
                        est_core = est_core.saturating_mul(fi.q as u128);
                        if fi.orb_order > max_ord {
                            max_ord = fi.orb_order;
                        }
                    }
                    est_core /= max_ord as u128;
                    if est_core > 25_000_000 {
                        continue;
                    }
                    let ctx = CrtQcContext4::new_qt(m, lam, &ex, &co);
                    let exh = search_gf4_index2(&ctx, tables, records, 18, 900);
                    ctx_done += 1;
                    if exh {
                        ctx_exh += 1;
                    }
                }
            }
            let cur_cnt = records.lock().unwrap().len();
            if cur_cnt > prev_cnt {
                let map = records.lock().unwrap();
                export_records4(out_json, &map);
                prev_cnt = cur_cnt;
            }
            if ctx_done > 0 {
                println!(
                    "  [{}] m={:3} (n0={:3}) k={:2} | subs={:3} ctx={:3} (exh={:3}) | {:.2}s | records={}",
                    tag,
                    m,
                    n0,
                    k,
                    valid_sorted.len(),
                    ctx_done,
                    ctx_exh,
                    tk.elapsed().as_secs_f64(),
                    cur_cnt
                );
                let _ = std::io::stdout().flush();
            }
        }
    }
    propagate_records4(tables, records);
    let map = records.lock().unwrap();
    export_records4(out_json, &map);
    println!(
        "\n=== {} CAMPAIGN FINISHED in {:.1}s: {} cells above the table snapshot over GF(4) ===",
        tag,
        t0.elapsed().as_secs_f64(),
        map.len()
    );
}

pub fn run_gf4_campaign(
    tables: &GenericTables,
    records: &Mutex<HashMap<(usize, usize), VerifiedCode4>>,
    out_json: &str,
) {
    run_gf4_campaign_lam(tables, records, out_json, 1);
}

pub fn merge_propagate4(tables: &GenericTables, files: &[&str], out_json: &str) {
    let records: Mutex<HashMap<(usize, usize), VerifiedCode4>> = Mutex::new(HashMap::new());
    for f in files {
        let c = load_records4_txt(f, tables, &records);
        if c > 0 {
            println!("Loaded {} GF(4) records from {}", c, f);
        }
    }
    propagate_records4(tables, &records);
    let map = records.lock().unwrap();
    export_records4(out_json, &map);
    println!("GF(4) merged + propagated total: {} records", map.len());
}
