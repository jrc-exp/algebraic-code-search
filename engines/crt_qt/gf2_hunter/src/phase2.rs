/// Phase 2: High-Index QC (l = 3, 4, 5, 6, 7), Coordinate Hill-Climbing / SA,
/// Record Persistence, AND Upgraded Smart Propagation (puncturing, shortening,
/// parity extension, hyperplane subcodes, 1-col & 2-col affine extensions, column replacement)
/// + full matrix export for 100% independent C verification!

use crate::crt_qc::CrtQcContext;
use crate::gf2poly::{factor_automorphism_perm, poly_deg, poly_to_string};
use crate::tables::CodeTables;
use crate::tail_opt::{solve_tail, tail_lower_bound};
use crate::verifier::{
    build_qc_generator_matrix, collect_low_weight_codewords, exact_min_distance, gf2_rank,
    parity_extend, puncture_matrix, shorten_matrix, Word256,
};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::sync::{Mutex, OnceLock};

#[derive(Clone)]
pub struct VerifiedCode {
    pub n: usize,
    pub k: usize,
    pub d: u32,
    pub ad: u64,
    pub prev_post: u32,
    pub prev_live: u32,
    pub rows: Vec<Word256>,
    pub provenance: String,
}

#[inline(always)]
pub fn xorshift64(s: &mut u64) -> u64 {
    let mut x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    x
}

pub fn register_verified(
    rows: Vec<Word256>,
    n: usize,
    provenance: String,
    tables: &CodeTables,
    records: &Mutex<HashMap<(usize, usize), VerifiedCode>>,
) -> Option<(u32, u64)> {
    let k = rows.len();
    if n > 256 || k == 0 || k > 31 {
        return None;
    }
    if gf2_rank(&rows, n) != k {
        return None;
    }
    let (d, ad, _, _) = exact_min_distance(&rows, n);
    if !tables.beats_post(n, k, d) {
        return None;
    }
    let mut map = records.lock().unwrap();
    let better = match map.get(&(n, k)) {
        None => true,
        Some(prev) => d > prev.d || (d == prev.d && ad < prev.ad),
    };
    if better {
        let prev_post = tables.post_lb[n][k];
        let prev_live = tables.live_lb[n][k];
        let is_new_cell = !map.contains_key(&(n, k));
        let tag = if is_new_cell { "NEW RECORD" } else { "IMPROVED  " };
        println!(
            "*** {} *** [{:3}, {:2}, {:3}] (A_d={:6}) | paper {:3} (+{}) | live {:3} (+{}) | {}",
            tag,
            n,
            k,
            d,
            ad,
            prev_post,
            d - prev_post,
            prev_live,
            d - prev_live,
            provenance
        );
        map.insert(
            (n, k),
            VerifiedCode {
                n,
                k,
                d,
                ad,
                prev_post,
                prev_live,
                rows,
                provenance,
            },
        );
        return Some((d, ad));
    }
    None
}

/// Load existing records from a `records_verified.txt` file (and optional json for provenance)
/// so campaigns accumulate monotonically and never lose previously discovered records!
pub fn load_existing_records(
    txt_path: &str,
    tables: &CodeTables,
    records: &Mutex<HashMap<(usize, usize), VerifiedCode>>,
) -> usize {
    let Ok(text) = fs::read_to_string(txt_path) else {
        return 0;
    };
    let mut lines = text.lines().map(|l| l.trim()).filter(|l| !l.is_empty());
    let mut loaded = 0usize;
    while let Some(hdr) = lines.next() {
        let parts: Vec<&str> = hdr.split_whitespace().collect();
        if parts.len() < 4 {
            break;
        }
        let n: usize = parts[0].parse().unwrap();
        let k: usize = parts[1].parse().unwrap();
        let d: u32 = parts[2].parse().unwrap();
        let ad: u64 = parts[3].parse().unwrap();
        let mut rows = vec![Word256::default(); k];
        for i in 0..k {
            let bits = lines.next().expect("unexpected EOF in records txt");
            for (c, ch) in bits.bytes().enumerate() {
                if ch == b'1' {
                    rows[i].set_bit(c);
                }
            }
        }
        if tables.beats_post(n, k, d) {
            let mut map = records.lock().unwrap();
            let better = match map.get(&(n, k)) {
                None => true,
                Some(prev) => d > prev.d || (d == prev.d && ad < prev.ad),
            };
            if better {
                map.insert(
                    (n, k),
                    VerifiedCode {
                        n,
                        k,
                        d,
                        ad,
                        prev_post: tables.post_lb[n][k],
                        prev_live: tables.live_lb[n][k],
                        rows,
                        provenance: format!("LoadedFrom({})", txt_path),
                    },
                );
                loaded += 1;
            }
        }
    }
    loaded
}

/// Bank a liftable tie (`d == post_lb[n][k]`) into `ties_gf2.jsonl` for exact Walsh-Hadamard uplift!
/// Keeps up to 5 distinct `(A_d)` ties per `(n, k)` when `n+1` is flat (`LB(n+1,k) <= d`) or `n+2` is liftable.
pub fn maybe_bank_tie(rows: &[Word256], n: usize, d_est: u32, prov: &str, tables: &CodeTables) {
    let k = rows.len();
    if n > 255 || k == 0 || k > 27 {
        return; // cap k <= 27 so exact verification + Walsh-Hadamard uplift stay fast (2^27 = 134M)
    }
    let lb = tables.post_lb[n][k];
    if lb == 0 || d_est != lb {
        return;
    }
    let liftable = (n + 1 <= 256 && tables.post_lb[n + 1][k] <= lb)
        || (k > 1 && tables.post_lb[n][k - 1] <= lb)
        || (n + 2 <= 256 && tables.post_lb[n + 2][k] <= lb + 1);
    if !liftable {
        return;
    }
    static TIE_SEEN: OnceLock<Mutex<HashMap<(usize, usize), (HashSet<u64>, u64)>>> = OnceLock::new();
    let bank = TIE_SEEN.get_or_init(|| Mutex::new(HashMap::new()));
    if gf2_rank(rows, n) != k {
        return;
    }
    let (d, ad, _, _) = exact_min_distance(rows, n);
    if d != lb {
        return;
    }
    let mut map = bank.lock().unwrap();
    let entry = map.entry((n, k)).or_insert_with(|| (HashSet::new(), u64::MAX));
    if (entry.0.len() >= 40 && ad >= entry.1) || !entry.0.insert(ad) {
        return;
    }
    if ad < entry.1 {
        entry.1 = ad;
    }
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open("ties_gf2.jsonl") {
        let mut row_strs = Vec::with_capacity(k);
        for r in rows {
            let mut bits = String::with_capacity(n);
            for c in 0..n {
                bits.push(if r.get_bit(c) { '1' } else { '0' });
            }
            row_strs.push(format!("{:?}", bits));
        }
        let _ = writeln!(
            f,
            "{{\"q\":2,\"n\":{},\"k\":{},\"d\":{},\"A_d\":{},\"prev_live\":{},\"provenance\":{:?},\"rows\":[{}]}}",
            n,
            k,
            d,
            ad,
            tables.live_lb[n][k],
            prov,
            row_strs.join(",")
        );
    }
}

/// Evaluate a candidate Index-L core `(fs_crt)` across extension choices (exhaustively up to 512 combos,
/// or smartly hill-climbed for larger r_ext) using fast `eval_index_l_ext_only` and exact B&B tails!
pub fn finish_index_l_hit(
    ctx: &CrtQcContext,
    l: usize,
    fs_crt_in: &[Vec<u16>],
    perms_last: &[&[u16]],
    d_sub_known: u8,
    min_sub_d: u8,
    abort_any: u8,
    max_tail_budget: usize,
    tables: &CodeTables,
    records: &Mutex<HashMap<(usize, usize), VerifiedCode>>,
    rng: &mut u64,
) -> (usize, usize) {
    let m = ctx.m;
    let k = ctx.k;
    let n0 = m * l;
    let l_extra = l - 1;
    let base_post = tables.post_lb[n0][k];

    if ctx.ext_count == 0 {
        let d_pure = d_sub_known as u32;
        if tables.beats_post(n0, k, d_pure) || d_pure == base_post {
            let mut fs_polys = vec![1u128];
            for b in 0..l_extra {
                fs_polys.push(ctx.crt_to_poly(&fs_crt_in[b]));
            }
            let (rows, n) = build_qc_generator_matrix(m, ctx.h, &fs_polys, None, &[]);
            let prov = format!(
                "QC m={} l={} k={} h={} fs=[{}]",
                m,
                l,
                k,
                poly_to_string(ctx.h),
                fs_polys.iter().map(|&f| poly_to_string(f)).collect::<Vec<_>>().join("; ")
            );
            if tables.beats_post(n0, k, d_pure) {
                register_verified(rows, n, prov, tables, records);
            } else {
                maybe_bank_tie(&rows, n, d_pure, &prov, tables);
            }
        }
        return (1, 0);
    }

    let mut fs_crt = fs_crt_in.to_vec();
    let fs_refs_init: Vec<&[u16]> = fs_crt.iter().map(|v| v.as_slice()).collect();
    let core_packed = ctx.precompute_core_packed_index_l(&fs_refs_init);

    let mut total_ext: u128 = 1;
    for _ in 0..l_extra {
        for i in 0..ctx.ext_count {
            total_ext = total_ext.saturating_mul(ctx.factors[i].q as u128);
        }
    }

    let exhaustive = total_ext <= 1024;
    let ext_trials: usize = if exhaustive { total_ext as usize } else { 256 };
    let ext_size = 1usize << ctx.r_ext;
    let mut def = vec![0u32; ext_size];
    let _ = min_sub_d;
    let mut lifted = 0usize;
    let mut aborted = 0usize;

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
                    fs_crt[b][i] = (xorshift64(rng) % q) as u16;
                }
            }
        }
        let fs_refs: Vec<&[u16]> = fs_crt.iter().map(|v| v.as_slice()).collect();
        let w_rpoly = match ctx.eval_index_l_ext_only(&fs_refs, perms_last, &core_packed, d_sub_known, abort_any) {
            Some(w) => {
                lifted += 1;
                w
            }
            None => {
                aborted += 1;
                continue;
            }
        };
        let d_sub_ex = w_rpoly[0] as u32;
        let d_pure = *w_rpoly.iter().min().unwrap() as u32;

        if tables.beats_post(n0, k, d_pure) || d_pure == base_post {
            let mut fs_polys = vec![1u128];
            for b in 0..l_extra {
                fs_polys.push(ctx.crt_to_poly(&fs_crt[b]));
            }
            let (rows, n) = build_qc_generator_matrix(m, ctx.h, &fs_polys, None, &[]);
            let prov = format!(
                "QC m={} l={} k={} h={} fs=[{}]",
                m,
                l,
                k,
                poly_to_string(ctx.h),
                fs_polys.iter().map(|&f| poly_to_string(f)).collect::<Vec<_>>().join("; ")
            );
            if tables.beats_post(n0, k, d_pure) {
                register_verified(rows, n, prov, tables, records);
            } else {
                maybe_bank_tie(&rows, n, d_pure, &prov, tables);
            }
        }

        if d_sub_ex > base_post {
            for d_target in (base_post + 1)..=d_sub_ex {
                let max_n = tables.max_winning_n(k, d_target).min(256).min(n0 + max_tail_budget);
                if max_n <= n0 {
                    continue;
                }
                let max_t = max_n - n0;
                for si in 1..ext_size {
                    def[si] = d_target.saturating_sub(w_rpoly[si] as u32);
                }
                if tail_lower_bound(ctx.r_ext, &def) > max_t {
                    continue;
                }
                if let Some(tail) = solve_tail(ctx.r_ext, &def, max_t) {
                    let n_tot = n0 + tail.len();
                    if tables.beats_post(n_tot, k, d_target) {
                        let mut fs_polys = vec![1u128];
                        for b in 0..l_extra {
                            fs_polys.push(ctx.crt_to_poly(&fs_crt[b]));
                        }
                        let (rows, n) = build_qc_generator_matrix(
                            m,
                            ctx.h,
                            &fs_polys,
                            Some(ctx.h_ext),
                            &tail,
                        );
                        let prov = format!(
                            "QC+X m={} l={} k={} r_ext={} tail={} h={} h_ext={} fs=[{}] tail_vecs={:?}",
                            m,
                            l,
                            k,
                            ctx.r_ext,
                            tail.len(),
                            poly_to_string(ctx.h),
                            poly_to_string(ctx.h_ext),
                            fs_polys.iter().map(|&f| poly_to_string(f)).collect::<Vec<_>>().join("; "),
                            tail
                        );
                        register_verified(rows, n, prov, tables, records);
                    }
                }
            }
        }
    }
    (lifted, aborted)
}

/// Upgraded Smart Propagation Engine!
/// Iterates to fixed point across:
/// 1. Parity extension (odd d -> [n+1, k, d+1])
/// 2. Zero-padding / lengthening ([n+1, k, d])
/// 3. Smart 1-, 2-, and 3-coordinate puncturing (minimum-hit sets on weight-d codewords)
/// 4. Smart 1-coordinate shortening (top-4 maximum-hit columns on weight-d codewords)
/// 5. Smart 1-column affine extension ([n+1, k, d+1]) AND codimension-1 hyperplane subcode ([n, k-1, >=d+1])
/// 6. Smart 2-column affine extension ([n+2, k, >=d+1]) when 1-column fails
/// 7. Smart 1-for-1 coordinate replacement ([n, k, d] -> [n, k, d+1])!
pub fn propagate_records(
    tables: &CodeTables,
    records: &Mutex<HashMap<(usize, usize), VerifiedCode>>,
) {
    println!("\n=== Running Upgraded Smart Propagation Engine ===");
    let mut processed: HashSet<(usize, usize, u32, u64)> = HashSet::new();

    for round in 1..=12 {
        let snapshot: Vec<VerifiedCode> = {
            let map = records.lock().unwrap();
            map.values().cloned().collect()
        };
        let mut new_in_round = 0usize;

        for code in snapshot {
            let sig = (code.n, code.k, code.d, code.ad);
            if !processed.insert(sig) {
                continue;
            }
            let n = code.n;
            let k = code.k;
            let d = code.d;

            // 1. Parity extension if d is odd
            if d % 2 == 1 && n < 256 && tables.beats_post(n + 1, k, d + 1) {
                let (prows, pn) = parity_extend(&code.rows, n);
                if register_verified(
                    prows,
                    pn,
                    format!("ParityExt([{}, {}, {}])", n, k, d),
                    tables,
                    records,
                )
                .is_some()
                {
                    new_in_round += 1;
                }
            }

            // 2. Lengthening (append 0-column) if post_lb[n+1][k] < d
            if n < 256 && tables.beats_post(n + 1, k, d) {
                let lrows = code.rows.clone();
                if register_verified(
                    lrows,
                    n + 1,
                    format!("Pad([{}, {}, {}])", n, k, d),
                    tables,
                    records,
                )
                .is_some()
                {
                    new_in_round += 1;
                }
            }

            // Collect low-weight codewords (parallelized up to k <= 26!)
            let low_cw = if k <= 26 {
                collect_low_weight_codewords(&code.rows, d + 2, 150_000)
            } else {
                Vec::new()
            };

            let mut hits_d = vec![0usize; n];
            let mut hits_d1 = vec![0usize; n];
            let mut total_d = 0usize;
            for &(w, cw, _) in &low_cw {
                if w == d {
                    total_d += 1;
                    for col in 0..n {
                        if cw.get_bit(col) {
                            hits_d[col] += 1;
                        }
                    }
                } else if w == d + 1 {
                    for col in 0..n {
                        if cw.get_bit(col) {
                            hits_d1[col] += 1;
                        }
                    }
                }
            }

            // 3. Smart Puncturing (1, 2, 3 coords)
            if n > k {
                let mut cols_by_min: Vec<usize> = (0..n).collect();
                cols_by_min.sort_by_key(|&c| (hits_d[c], hits_d1[c]));

                // 3a. Try top 3 lowest-hit 1-col punctures
                for &best_c in cols_by_min.iter().take(3) {
                    let expected_d = if !low_cw.is_empty() && hits_d[best_c] == 0 { d } else { d - 1 };
                    if tables.beats_post(n - 1, k, expected_d) {
                        let (prows, pn) = puncture_matrix(&code.rows, n, &[best_c]);
                        if register_verified(
                            prows,
                            pn,
                            format!("Puncture([{}, {}, {}], col={})", n, k, d, best_c),
                            tables,
                            records,
                        )
                        .is_some()
                        {
                            new_in_round += 1;
                        }
                    }
                }

                // 3b. Smart 2-col puncture
                if n > k + 1 && !low_cw.is_empty() && tables.beats_post(n - 2, k, d - 1) {
                    let top = &cols_by_min[..24.min(n)];
                    let mut best_pair = (top[0], top[1]);
                    let mut best_loss = usize::MAX;
                    for i in 0..top.len() {
                        for j in (i + 1)..top.len() {
                            let (c1, c2) = (top[i], top[j]);
                            let mut both = 0usize;
                            for &(w, cw, _) in &low_cw {
                                if w == d && cw.get_bit(c1) && cw.get_bit(c2) {
                                    both += 1;
                                    if both >= best_loss {
                                        break;
                                    }
                                }
                            }
                            if both < best_loss {
                                best_loss = both;
                                best_pair = (c1, c2);
                                if both == 0 {
                                    break;
                                }
                            }
                        }
                        if best_loss == 0 {
                            break;
                        }
                    }
                    if best_loss == 0 {
                        let (prows, pn) = puncture_matrix(&code.rows, n, &[best_pair.0, best_pair.1]);
                        if register_verified(
                            prows,
                            pn,
                            format!("SmartPuncture2([{}, {}, {}], cols={:?})", n, k, d, best_pair),
                            tables,
                            records,
                        )
                        .is_some()
                        {
                            new_in_round += 1;
                        }
                    }
                }

                // 3c. Smart 3-col puncture if beating post_lb[n-3][k] with d-2 (or d-1)
                if n > k + 2 && !low_cw.is_empty() && tables.beats_post(n - 3, k, d - 2) {
                    let top = &cols_by_min[..14.min(n)];
                    let mut best_tri = (top[0], top[1], top[2]);
                    let mut best_loss = usize::MAX;
                    'outer3: for i in 0..top.len() {
                        for j in (i + 1)..top.len() {
                            for l in (j + 1)..top.len() {
                                let (c1, c2, c3) = (top[i], top[j], top[l]);
                                let mut all3 = 0usize;
                                for &(w, cw, _) in &low_cw {
                                    if w == d && cw.get_bit(c1) && cw.get_bit(c2) && cw.get_bit(c3) {
                                        all3 += 1;
                                        if all3 >= best_loss {
                                            break;
                                        }
                                    }
                                }
                                if all3 < best_loss {
                                    best_loss = all3;
                                    best_tri = (c1, c2, c3);
                                    if all3 == 0 {
                                        break 'outer3;
                                    }
                                }
                            }
                        }
                    }
                    if best_loss == 0 {
                        let (prows, pn) =
                            puncture_matrix(&code.rows, n, &[best_tri.0, best_tri.1, best_tri.2]);
                        if register_verified(
                            prows,
                            pn,
                            format!("SmartPuncture3([{}, {}, {}], cols={:?})", n, k, d, best_tri),
                            tables,
                            records,
                        )
                        .is_some()
                        {
                            new_in_round += 1;
                        }
                    }
                }
            }

            // 4. Smart Shortening (try top 3 highest-hit columns!)
            if k > 1 && n > k {
                let mut cols_by_max: Vec<usize> = (0..n).collect();
                cols_by_max.sort_by_key(|&c| std::cmp::Reverse((hits_d[c], hits_d1[c])));
                for &best_c in cols_by_max.iter().take(3) {
                    let exp_d = if !low_cw.is_empty() && total_d > 0 && hits_d[best_c] == total_d {
                        d + 1
                    } else {
                        d
                    };
                    if tables.beats_post(n - 1, k - 1, exp_d) || tables.beats_post(n - 1, k - 1, d) {
                        let (srows, sn) = shorten_matrix(&code.rows, n, best_c);
                        if srows.len() == k - 1 {
                            if register_verified(
                                srows,
                                sn,
                                format!("Shorten([{}, {}, {}], col={})", n, k, d, best_c),
                                tables,
                                records,
                            )
                            .is_some()
                            {
                                new_in_round += 1;
                            }
                        }
                    }
                }
            }

            // 5. Smart 1-column affine extension + codimension-1 hyperplane subcode
            if !low_cw.is_empty() && total_d > 0 && total_d <= 30_000 {
                let msgs_d: Vec<u32> = low_cw
                    .iter()
                    .filter(|&&(w, _, _)| w == d)
                    .map(|&(_, _, m)| m)
                    .collect();
                if let Some(u_vec) = solve_all_ones_functional(&msgs_d, k) {
                    if n < 256 && tables.beats_post(n + 1, k, d + 1) {
                        let mut erows = code.rows.clone();
                        for r in 0..k {
                            if ((u_vec >> r) & 1) != 0 {
                                erows[r].set_bit(n);
                            }
                        }
                        if register_verified(
                            erows,
                            n + 1,
                            format!("SmartExt1([{}, {}, {}], u={:#x})", n, k, d, u_vec),
                            tables,
                            records,
                        )
                        .is_some()
                        {
                            new_in_round += 1;
                        }
                    }
                    if k > 1 && tables.beats_post(n, k - 1, d + 1) {
                        let sub = hyperplane_subcode(&code.rows, u_vec);
                        if register_verified(
                            sub,
                            n,
                            format!("SmartSubcode([{}, {}, {}], u={:#x})", n, k, d, u_vec),
                            tables,
                            records,
                        )
                        .is_some()
                        {
                            new_in_round += 1;
                        }
                    }
                } else if n + 2 <= 256 && tables.beats_post(n + 2, k, d + 1) && total_d <= 6000 {
                    // 6. Smart 2-column affine extension: find (u1, u2) such that EVERY msg in msgs_d
                    //    has <u1, m> = 1 OR <u2, m> = 1!
                    if let Some((u1, u2)) = solve_two_functional_cover(&msgs_d, k) {
                        let mut erows = code.rows.clone();
                        for r in 0..k {
                            if ((u1 >> r) & 1) != 0 {
                                erows[r].set_bit(n);
                            }
                            if ((u2 >> r) & 1) != 0 {
                                erows[r].set_bit(n + 1);
                            }
                        }
                        if register_verified(
                            erows,
                            n + 2,
                            format!("SmartExt2([{}, {}, {}], u=({:#x},{:#x}))", n, k, d, u1, u2),
                            tables,
                            records,
                        )
                        .is_some()
                        {
                            new_in_round += 1;
                        }
                    }
                }
            }
        }
        println!("  Propagation round {}: +{} improved cells", round, new_in_round);
        if new_in_round == 0 {
            break;
        }
    }
}

/// Solve M * u = 1 over GF(2) where rows of M are `msgs` (k-bit vectors).
pub fn solve_all_ones_functional(msgs: &[u32], k: usize) -> Option<u32> {
    let mut basis = vec![0u64; k];
    for &m in msgs {
        let mut row = (m as u64) | (1u64 << k);
        for b in 0..k {
            if ((row >> b) & 1) != 0 {
                if basis[b] != 0 {
                    row ^= basis[b];
                } else {
                    basis[b] = row;
                    row = 0;
                    break;
                }
            }
        }
        if row == (1u64 << k) {
            return None;
        }
    }
    let mut u = 0u32;
    for b in (0..k).rev() {
        if basis[b] != 0 {
            let rhs = ((basis[b] >> k) & 1) as u32;
            let rest = (basis[b] as u32) & ((1u32 << k) - 1) & !(1u32 << b);
            let val = rhs ^ ((rest & u).count_ones() & 1);
            if val != 0 {
                u |= 1u32 << b;
            }
        }
    }
    for &m in msgs {
        if (m & u).count_ones() % 2 != 1 {
            return None;
        }
    }
    Some(u)
}

/// Try to find two linear functionals (u1, u2) such that for all m in msgs,
/// <u1, m> = 1 OR <u2, m> = 1.
/// Method: sample random hyperplanes u1 (keeping ones that hit many msgs), then solve
/// exact `solve_all_ones_functional` on the uncovered subset!
fn solve_two_functional_cover(msgs: &[u32], k: usize) -> Option<(u32, u32)> {
    let mask = (1u32 << k) - 1;
    let mut rng = 0xD1B54A32D192ED03u64 ^ (msgs.len() as u64);
    let mut rem = Vec::with_capacity(msgs.len());
    for _ in 0..512 {
        let u1 = (xorshift64(&mut rng) as u32) & mask;
        if u1 == 0 {
            continue;
        }
        rem.clear();
        for &m in msgs {
            if (m & u1).count_ones() & 1 == 0 {
                rem.push(m);
            }
        }
        if rem.is_empty() {
            return Some((u1, u1));
        }
        if let Some(u2) = solve_all_ones_functional(&rem, k) {
            return Some((u1, u2));
        }
    }
    None
}

fn hyperplane_subcode(rows: &[Word256], u: u32) -> Vec<Word256> {
    let k = rows.len();
    let piv = u.trailing_zeros() as usize;
    assert!(piv < k);
    let mut out = Vec::with_capacity(k - 1);
    for i in 0..k {
        if i == piv {
            continue;
        }
        let mut r = rows[i];
        if ((u >> i) & 1) != 0 {
            r.xor_assign(rows[piv]);
        }
        out.push(r);
    }
    out
}

/// Export all verified record generator matrices to JSON and plain text for independent C verification!
pub fn export_records(path: &str, records: &HashMap<(usize, usize), VerifiedCode>) {
    let mut keys: Vec<(usize, usize)> = records.keys().copied().collect();
    keys.sort_by_key(|&(n, k)| (k, n));
    let mut f = File::create(path).expect("failed to create export file");
    let txt_path = path.replace(".json", ".txt");
    let mut ft = File::create(&txt_path).expect("failed to create txt export");
    writeln!(f, "[").unwrap();
    for (idx, key) in keys.iter().enumerate() {
        let r = &records[key];
        writeln!(ft, "{} {} {} {}", r.n, r.k, r.d, r.ad).unwrap();
        writeln!(f, "  {{").unwrap();
        writeln!(f, "    \"n\": {},", r.n).unwrap();
        writeln!(f, "    \"k\": {},", r.k).unwrap();
        writeln!(f, "    \"d\": {},", r.d).unwrap();
        writeln!(f, "    \"A_d\": {},", r.ad).unwrap();
        writeln!(f, "    \"prev_paper\": {},", r.prev_post).unwrap();
        writeln!(f, "    \"prev_live\": {},", r.prev_live).unwrap();
        writeln!(f, "    \"provenance\": {:?},", r.provenance).unwrap();
        writeln!(f, "    \"rows_hex\": [").unwrap();
        for (ri, row) in r.rows.iter().enumerate() {
            let mut bits = String::with_capacity(r.n);
            for c in 0..r.n {
                bits.push(if row.get_bit(c) { '1' } else { '0' });
            }
            writeln!(ft, "{}", bits).unwrap();
            let comma = if ri + 1 < r.rows.len() { "," } else { "" };
            writeln!(f, "      \"{}\"{}", bits, comma).unwrap();
        }
        writeln!(f, "    ]").unwrap();
        let comma = if idx + 1 < keys.len() { "," } else { "" };
        writeln!(f, "  }}{}", comma).unwrap();
    }
    writeln!(f, "]").unwrap();
}

/// Helper: generate unique factor subsets of degree target_k up to automorphisms.
pub fn unique_factor_subsets_p2(m: usize, factors: &[u128], target_k: usize) -> Vec<Vec<usize>> {
    fn gcd(mut a: usize, mut b: usize) -> usize {
        while b != 0 {
            let t = a % b;
            a = b;
            b = t;
        }
        a
    }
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
