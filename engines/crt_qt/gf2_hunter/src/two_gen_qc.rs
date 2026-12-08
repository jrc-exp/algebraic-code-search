/// 2-Generator Binary Quasi-Cyclic (2-gen QC) Code Search Engine!
///
/// Searches genuinely non-1-generator binary QC codes (where irreducible factors of x^m - 1
/// appear with multiplicity 2!) across Index-2, Index-3, and Index-4 (k = 16..=21).
/// Uses parallel multi-worker Simulated Annealing + 4-bit-unrolled Gray code with instant
/// early-abort, plus exact 1-column parity & affine extension checks on near-misses!

use crate::gf2poly::{factor_xm1, poly_divmod, poly_mul, poly_mulmod_xm1, poly_to_string};
use crate::phase2::{
    export_records, propagate_records, register_verified, solve_all_ones_functional, xorshift64,
    VerifiedCode,
};
use crate::tables::CodeTables;
use crate::verifier::{collect_low_weight_codewords, gf2_rank, Word256};
use std::collections::HashMap;
use std::io::Write;
use std::sync::Mutex;
use std::time::Instant;

/// Fast single-thread Gray-code minimum distance with instant early-abort!
/// Returns (min_d, A_d) if min_d >= abort_floor, else (0, 0).
#[inline]
fn fast_gray_eval(rows: &[Word256], abort_floor: u32) -> (u32, u64) {
    let k = rows.len();
    if k == 0 {
        return (0, 0);
    }
    if k <= 4 {
        let mut d = 256u32;
        let mut ad = 0u64;
        for m in 1usize..(1usize << k) {
            let mut cw = Word256::default();
            for i in 0..k {
                if (m >> i) & 1 != 0 {
                    cw.xor_assign(rows[i]);
                }
            }
            let w = cw.weight();
            if w < abort_floor {
                return (0, 0);
            }
            if w < d {
                d = w;
                ad = 1;
            } else if w == d {
                ad += 1;
            }
        }
        return (d, ad);
    }

    let r0 = rows[0];
    let r1 = rows[1];
    let r2 = rows[2];
    let r3 = rows[3];
    let mut c16 = [Word256::default(); 16];
    for i in 1..16 {
        let mut c = Word256::default();
        if i & 1 != 0 { c.xor_assign(r0); }
        if i & 2 != 0 { c.xor_assign(r1); }
        if i & 4 != 0 { c.xor_assign(r2); }
        if i & 8 != 0 { c.xor_assign(r3); }
        c16[i] = c;
    }

    let mut d = 256u32;
    let mut ad = 0u64;
    // Block 0 (hi = 0): check i = 1..16
    for i in 1..16 {
        let w = c16[i].weight();
        if w < abort_floor {
            return (0, 0);
        }
        if w < d {
            d = w;
            ad = 1;
        } else if w == d {
            ad += 1;
        }
    }

    let hi_bits = k - 4;
    let hi_rows = &rows[4..];
    let total_hi = 1usize << hi_bits;
    let mut cur = Word256::default();

    for step in 1..total_hi {
        let bit = step.trailing_zeros() as usize;
        cur.xor_assign(hi_rows[bit]);
        // Evaluate all 16 combinations cur ^ c16[0..16]
        for i in 0..16 {
            let mut cw = cur;
            cw.xor_assign(c16[i]);
            let w = cw.weight();
            if w < abort_floor {
                return (0, 0);
            }
            if w < d {
                d = w;
                ad = 1;
            } else if w == d {
                ad += 1;
            }
        }
    }
    (d, ad)
}

fn build_2gen_matrix(
    m: usize,
    l: usize,
    g1: u128,
    k1: usize,
    f1s: &[u128],
    g2: u128,
    k2: usize,
    f2s: &[u128],
    nested: bool,
) -> Vec<Word256> {
    let mut rows = vec![Word256::default(); k1 + k2];
    for r in 0..k1 {
        let xr = 1u128 << r;
        for b in 0..l {
            let fb = if b == 0 { 1u128 } else { f1s[b - 1] };
            let prod = poly_mulmod_xm1(poly_mulmod_xm1(xr, fb, m), g1, m);
            let mut p = prod;
            while p != 0 {
                let bit = p.trailing_zeros() as usize;
                rows[r].set_bit(b * m + bit);
                p &= p - 1;
            }
        }
    }
    for r in 0..k2 {
        let xr = 1u128 << r;
        for b in 0..l {
            let fb = if nested {
                if b == 0 { 0u128 } else if b == 1 { 1u128 } else { f2s[b - 2] }
            } else {
                if b == 0 { 1u128 } else { f2s[b - 1] }
            };
            if fb == 0 { continue; }
            let prod = poly_mulmod_xm1(poly_mulmod_xm1(xr, fb, m), g2, m);
            let mut p = prod;
            while p != 0 {
                let bit = p.trailing_zeros() as usize;
                rows[k1 + r].set_bit(b * m + bit);
                p &= p - 1;
            }
        }
    }
    rows
}

fn rand_poly_lt(rng: &mut u64, deg_lim: usize) -> u128 {
    let lo = xorshift64(rng) as u128;
    let hi = xorshift64(rng) as u128;
    let mask = if deg_lim >= 128 { u128::MAX } else { (1u128 << deg_lim) - 1 };
    let v = (lo | (hi << 64)) & mask;
    if v == 0 { 1 } else { v }
}

fn flip_poly_bit(rng: &mut u64, p: u128, deg_lim: usize) -> u128 {
    let b = (xorshift64(rng) as usize) % deg_lim.max(1);
    let q = p ^ (1u128 << b);
    if q == 0 { p } else { q }
}

pub fn run_two_gen_campaign(
    tables: &CodeTables,
    records: &Mutex<HashMap<(usize, usize), VerifiedCode>>,
    out_json: &str,
) {
    let t0 = Instant::now();
    println!("\n=== Starting 2-Generator Binary QC Campaign (Index-2, 3, 4 | k = 16..=20) ===");
    let n_threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(8);

    // High-ROI (m, l, nested, target_ks, secs_per_pair)
    let targets: &[(usize, usize, bool, &[usize], u64)] = &[
        // Index-3 & Index-4 Nested 2-gen QC (guaranteed full rank, wide-open gaps!)
        (63, 3, true, &[18, 19, 20], 18),
        (65, 3, true, &[16, 17, 18, 20], 15),
        (51, 4, true, &[16, 17, 18, 19, 20], 18),
        (45, 4, true, &[17, 18, 19, 20], 18),
        (73, 3, true, &[18, 19], 18),
        (85, 3, true, &[16, 17, 20], 18),
        (63, 4, true, &[18, 19, 20], 18),
        (75, 3, true, &[16, 17, 18, 20], 15),
        // Index-2 General 2-gen QC (factors with multiplicity 2!)
        (105, 2, false, &[16, 17, 18, 19, 20], 18),
        (93, 2, false, &[18, 19, 20], 18),
        (85, 2, false, &[16, 17, 18, 20], 18),
        (117, 2, false, &[18, 19, 20], 18),
        (127, 2, false, &[16, 17, 18, 19, 20], 18),
    ];

    let mut prev_cnt = records.lock().unwrap().len();

    for &(m, l, nested, ks, secs) in targets {
        let n0 = m * l;
        if n0 > 256 { continue; }
        let factors = factor_xm1(m);
        let xm1 = (1u128 << m) ^ 1u128;

        // Build small list of distinct divisor polynomials h of degree 4..=16
        let mut by_deg: HashMap<usize, Vec<u128>> = HashMap::new();
        let nf = factors.len().min(14);
        for mask in 1usize..(1usize << nf) {
            let mut h = 1u128;
            let mut dsum = 0usize;
            for i in 0..nf {
                if (mask >> i) & 1 != 0 {
                    let deg = 127 - factors[i].leading_zeros() as usize;
                    dsum += deg;
                    if dsum > 16 { break; }
                    h = poly_mul(h, factors[i]);
                }
            }
            if dsum >= 4 && dsum <= 16 {
                let entry = by_deg.entry(dsum).or_default();
                if entry.len() < 6 && !entry.contains(&h) {
                    entry.push(h);
                }
            }
        }

        for &k in ks {
            let base_post = tables.post_lb[n0][k];
            if tables.max_winning_n(k, base_post + 1) < n0 { continue; }
            let target_d = base_post + 1;

            // Collect up to 4 promising (h1, k1, h2, k2) pairs where h2 | h1 (nested) or gcd(h1,h2) != 1 (general)
            let mut pairs: Vec<(u128, usize, u128, usize)> = Vec::new();
            for k2 in 4..=(k / 2) {
                let k1 = k - k2;
                let (Some(list1), Some(list2)) = (by_deg.get(&k1), by_deg.get(&k2)) else { continue; };
                for &h1 in list1 {
                    for &h2 in list2 {
                        let (_, rem) = poly_divmod(h1, h2);
                        if nested {
                            if rem == 0 {
                                pairs.push((h1, k1, h2, k2));
                                if pairs.len() >= 4 { break; }
                            }
                        } else {
                            // Prefer genuine multiplicity-2 (h2 | h1) or overlapping factors
                            if rem == 0 {
                                pairs.push((h1, k1, h2, k2));
                                if pairs.len() >= 4 { break; }
                            }
                        }
                    }
                    if pairs.len() >= 4 { break; }
                }
                if pairs.len() >= 4 { break; }
            }
            if pairs.is_empty() { continue; }

            let tk = Instant::now();
            let mut best_d_overall = 0u32;
            let per_pair_ms = (secs * 1000) / (pairs.len() as u64).max(1);

            for &(h1, k1, h2, k2) in &pairs {
                let (g1, r1) = poly_divmod(xm1, h1);
                let (g2, r2) = poly_divmod(xm1, h2);
                if r1 != 0 || r2 != 0 { continue; }
                let n_f1 = l - 1;
                let n_f2 = if nested { l - 2 } else { l - 1 };

                let pair_best = Mutex::new(0u32);
                std::thread::scope(|s| {
                    for tid in 0..n_threads {
                        let pb = &pair_best;
                        s.spawn(move || {
                            let mut rng = 0x9E3779B97F4A7C15u64
                                ^ ((tid as u64 + 1) * 0xBF58476D1CE4E5B9u64)
                                ^ (h1 as u64)
                                ^ ((h2 as u64) << 17);
                            let mut f1s: Vec<u128> = (0..n_f1).map(|_| rand_poly_lt(&mut rng, k1)).collect();
                            let mut f2s: Vec<u128> = (0..n_f2).map(|_| rand_poly_lt(&mut rng, k2)).collect();
                            let mut cur_d = 0u32;
                            let mut cur_ad = u64::MAX;
                            let mut stall = 0u32;
                            let t_pair = Instant::now();

                            let mut iter = 0u64;
                            while (iter & 15) != 0 || (t_pair.elapsed().as_millis() as u64) < per_pair_ms {
                                iter += 1;
                                // Propose move: flip 1 bit or resample 1 polynomial
                                let mut nf1s = f1s.clone();
                                let mut nf2s = f2s.clone();
                                let total_p = n_f1 + n_f2;
                                let which = (xorshift64(&mut rng) as usize) % total_p.max(1);
                                let full_resamp = (xorshift64(&mut rng) & 7) == 0 || stall >= 80;
                                if full_resamp {
                                    if stall >= 80 {
                                        for j in 0..n_f1 { nf1s[j] = rand_poly_lt(&mut rng, k1); }
                                        for j in 0..n_f2 { nf2s[j] = rand_poly_lt(&mut rng, k2); }
                                        cur_d = 0;
                                        cur_ad = u64::MAX;
                                        stall = 0;
                                    } else if which < n_f1 {
                                        nf1s[which] = rand_poly_lt(&mut rng, k1);
                                    } else {
                                        nf2s[which - n_f1] = rand_poly_lt(&mut rng, k2);
                                    }
                                } else if which < n_f1 {
                                    nf1s[which] = flip_poly_bit(&mut rng, nf1s[which], k1);
                                } else {
                                    nf2s[which - n_f1] = flip_poly_bit(&mut rng, nf2s[which - n_f1], k2);
                                }

                                let rows = build_2gen_matrix(m, l, g1, k1, &nf1s, g2, k2, &nf2s, nested);
                                if !nested && gf2_rank(&rows, n0) != k {
                                    continue;
                                }
                                // Quick subcode filters (k2 rows and k1 rows)
                                let abort_fl = cur_d.saturating_sub(1);
                                let (d2, _) = fast_gray_eval(&rows[k1..], abort_fl);
                                if d2 == 0 { stall += 1; continue; }
                                let (d1, _) = fast_gray_eval(&rows[..k1], abort_fl);
                                if d1 == 0 { stall += 1; continue; }

                                let (d, ad) = fast_gray_eval(&rows, abort_fl);
                                if d == 0 {
                                    stall += 1;
                                    continue;
                                }
                                if d > cur_d || (d == cur_d && ad <= cur_ad) {
                                    cur_d = d;
                                    cur_ad = ad;
                                    f1s = nf1s;
                                    f2s = nf2s;
                                    stall = 0;
                                    let mut g = pb.lock().unwrap();
                                    if d > *g { *g = d; }
                                    drop(g);

                                    if d >= target_d {
                                        let prov = format!(
                                            "2GenQC m={} l={} k={}+{} nested={} h1={} h2={} f1s=[{}] f2s=[{}]",
                                            m, l, k1, k2, nested,
                                            poly_to_string(h1), poly_to_string(h2),
                                            f1s.iter().map(|&f| poly_to_string(f)).collect::<Vec<_>>().join(";"),
                                            f2s.iter().map(|&f| poly_to_string(f)).collect::<Vec<_>>().join(";")
                                        );
                                        register_verified(rows.clone(), n0, prov, tables, records);
                                    } else if d == base_post && n0 < 256 && tables.beats_post(n0 + 1, k, d + 1) && ad <= 8000 {
                                        // Near-miss: check 1-col affine extension [n0+1, k, d+1]!
                                        let low = collect_low_weight_codewords(&rows, d, 12000);
                                        let msgs: Vec<u32> = low.iter().filter(|&&(w, _, _)| w == d).map(|&(_, _, mm)| mm).collect();
                                        if let Some(u_vec) = solve_all_ones_functional(&msgs, k) {
                                            let mut erows = rows.clone();
                                            for rr in 0..k {
                                                if ((u_vec >> rr) & 1) != 0 {
                                                    erows[rr].set_bit(n0);
                                                }
                                            }
                                            let prov = format!(
                                                "2GenQC+Ext1 m={} l={} k={}+{} nested={} h1={} h2={} u={:#x}",
                                                m, l, k1, k2, nested, poly_to_string(h1), poly_to_string(h2), u_vec
                                            );
                                            register_verified(erows, n0 + 1, prov, tables, records);
                                        }
                                    }
                                } else {
                                    stall += 1;
                                }
                            }
                        });
                    }
                });
                let bd = *pair_best.lock().unwrap();
                if bd > best_d_overall { best_d_overall = bd; }
            }

            let cur_cnt = records.lock().unwrap().len();
            if cur_cnt > prev_cnt {
                let map = records.lock().unwrap();
                export_records(out_json, &map);
                prev_cnt = cur_cnt;
            }
            println!(
                "  [2Gen-QC L={}] m={:3} (n0={:3}) k={:2} | target>{:2} best_d={:2} pairs={} | {:.1}s | records={}",
                l, m, n0, k, base_post, best_d_overall, pairs.len(), tk.elapsed().as_secs_f64(), cur_cnt
            );
            let _ = std::io::stdout().flush();
        }
    }

    propagate_records(tables, records);
    let map = records.lock().unwrap();
    export_records(out_json, &map);
    println!(
        "\n=== 2-GEN QC CAMPAIGN FINISHED in {:.1}s: {} VERIFIED RECORDS ===",
        t0.elapsed().as_secs_f64(),
        map.len()
    );
}
