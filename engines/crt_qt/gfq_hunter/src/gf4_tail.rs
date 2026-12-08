/// Optimal GF(4)-linear tail solver for Generalized Construction X over GF(4)!
///
/// Given a quotient space GF(4)^r (1 <= r <= 3) and deficits def[s] for s in 1..(4^r),
/// since <c, a*s> != 0 iff <c, s> != 0 for all a in GF(4)*, we reduce to projective points
/// P(GF(4)^r) of size:
///   r = 1:  1 projective point,  1 projective column  (hits 1/1 = 100%)
///   r = 2:  5 projective points, 5 projective columns (each hits 4/5 = 80%)
///   r = 3: 21 projective points, 21 projective columns (each hits 16/21 = 76%)
/// Every column hits >= 75% of all cosets -> Construction X tails over GF(4) are ultra-short!

use crate::gf4poly::GF4_MUL;

#[inline(always)]
pub fn gf4_dot_nz(c: u32, s: u32, r: usize) -> u32 {
    let mut acc = 0u8;
    for i in 0..r {
        let ci = ((c >> (2 * i)) & 3) as usize;
        let si = ((s >> (2 * i)) & 3) as usize;
        acc ^= GF4_MUL[ci][si];
    }
    if acc != 0 { 1 } else { 0 }
}

/// Canonicalize a nonzero vector in GF(4)^r by scaling so its highest nonzero coordinate is 1.
pub fn proj_reps(r: usize) -> Vec<u32> {
    let m = 1usize << (2 * r);
    let mut reps = Vec::new();
    for v in 1..m {
        // Find highest nonzero 2-bit digit
        let mut top = 0u8;
        for i in (0..r).rev() {
            let d = ((v >> (2 * i)) & 3) as u8;
            if d != 0 {
                top = d;
                break;
            }
        }
        if top == 1 {
            reps.push(v as u32);
        }
    }
    reps
}

/// Compute exact Plotkin + projective-line lower bound for GF(4)^r (1 <= r <= 3).
pub fn tail4_lower_bound(r: usize, def: &[u32]) -> usize {
    let reps = proj_reps(r);
    let mut max_d = 0u32;
    let mut sum_d = 0u64;
    for &s in &reps {
        // Take max deficit across the 3 scalar multiples of s (should already be equal after <w,x> orbit min!)
        let d = def[s as usize];
        if d > max_d {
            max_d = d;
        }
        sum_d += d as u64;
    }
    if max_d == 0 {
        return 0;
    }
    // Each projective column hits 4^(r-1) of the (4^r - 1)/3 projective points!
    let hits_per_col = 1u64 << (2 * (r - 1));
    let lb_sum = (sum_d + hits_per_col - 1) / hits_per_col;
    (max_d as usize).max(lb_sum as usize)
}

/// Exact / near-exact minimal GF(4)-linear tail solver for r in 1..=3.
pub fn solve_tail4(r: usize, def: &[u32], max_t: usize) -> Option<Vec<u32>> {
    assert!(r >= 1 && r <= 3);
    let reps = proj_reps(r);
    let p_len = reps.len();
    let mut pdef = vec![0u32; p_len];
    for (i, &s) in reps.iter().enumerate() {
        pdef[i] = def[s as usize];
    }
    let lb = tail4_lower_bound(r, def);
    if lb > max_t {
        return None;
    }
    if lb == 0 {
        return Some(Vec::new());
    }
    if r == 1 {
        return Some(vec![1u32; pdef[0] as usize]);
    }
    if r == 2 {
        // Exact closed-form for r=2!
        // Each of the 5 projective columns misses EXACTLY ONE projective point (bijection)!
        // Let x_i = # of times column missing point i is used. Total t = sum x_i.
        // Coverage of point i is t - x_i >= pdef[i]  <=>  x_i <= t - pdef[i].
        // Feasible iff sum_i (t - pdef[i]) >= t  <=>  4*t >= sum pdef  and  t >= max pdef,
        // which is LITERALLY our lower bound `lb`! So `lb` is 100% EXACT for r=2!!
        let t = lb as u32;
        let mut cols = Vec::with_capacity(lb);
        // Find for each point i the unique column c that misses point i
        let mut miss_col = [0u32; 5];
        for (i, &s) in reps.iter().enumerate() {
            for &c in &reps {
                if gf4_dot_nz(c, s, 2) == 0 {
                    miss_col[i] = c;
                    break;
                }
            }
        }
        let mut rem_t = t;
        for i in 0..5 {
            let cap = (t - pdef[i]).min(rem_t);
            for _ in 0..cap {
                cols.push(miss_col[i]);
            }
            rem_t -= cap;
        }
        debug_assert_eq!(cols.len(), lb);
        return Some(cols);
    }

    // r == 3: 21 projective points, 21 projective columns!
    // Precompute hit bitmask (u32) for each of the 21 columns
    let mut hit_mask = [0u32; 21];
    for (ci, &c) in reps.iter().enumerate() {
        let mut msk = 0u32;
        for (si, &s) in reps.iter().enumerate() {
            if gf4_dot_nz(c, s, 3) == 1 {
                msk |= 1u32 << si;
            }
        }
        hit_mask[ci] = msk;
    }

    // Multi-strategy greedy first (super fast: only 21 cols x 21 points!)
    let mut best: Option<Vec<u32>> = None;
    for mode in 0..8u64 {
        let mut rem = pdef.clone();
        let mut cols = Vec::with_capacity(max_t + 2);
        let mut rng = 0x517cc1b727220a95u64 ^ (mode.wrapping_mul(0x9e3779b97f4a7c15));
        let lim = best.as_ref().map(|v| v.len()).unwrap_or(max_t + 1);
        loop {
            let max_r = *rem.iter().max().unwrap();
            if max_r == 0 || cols.len() >= lim {
                break;
            }
            let mut best_ci = 0usize;
            let mut best_sc = 0u64;
            for ci in 0..21 {
                let mut sc = 0u64;
                let mut msk = hit_mask[ci];
                while msk != 0 {
                    let si = msk.trailing_zeros() as usize;
                    msk &= msk - 1;
                    let rv = rem[si];
                    if rv > 0 {
                        sc += match mode {
                            0 => rv as u64,
                            1 => (rv as u64) * (rv as u64),
                            2 => (rv as u64) * (rv as u64) * (rv as u64),
                            3 => if rv == max_r { 10000 } else { rv as u64 },
                            _ => (rv as u64) * (rv as u64),
                        };
                    }
                }
                if mode >= 4 {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    sc = (sc << 8) + (rng >> 56);
                }
                if sc > best_sc {
                    best_sc = sc;
                    best_ci = ci;
                }
            }
            cols.push(reps[best_ci]);
            let mut msk = hit_mask[best_ci];
            while msk != 0 {
                let si = msk.trailing_zeros() as usize;
                msk &= msk - 1;
                if rem[si] > 0 {
                    rem[si] -= 1;
                }
            }
        }
        if rem.iter().all(|&v| v == 0) {
            if best.as_ref().map_or(true, |b| cols.len() < b.len()) {
                best = Some(cols);
                if best.as_ref().unwrap().len() == lb {
                    return best;
                }
            }
        }
    }

    // Exact Branch-and-Bound for r=3 to beat greedy / reach max_t!
    let target_hi = best.as_ref().map(|v| v.len() - 1).unwrap_or(max_t).min(max_t);
    if target_hi >= lb {
        let init_sum: u64 = pdef.iter().map(|&v| v as u64).sum();
        fn dfs3(
            hit_mask: &[u32; 21],
            rem: &mut [u32; 21],
            sum_rem: u64,
            b_left: usize,
            min_ci: usize,
            chosen: &mut Vec<usize>,
            nodes: &mut usize,
        ) -> bool {
            if sum_rem == 0 {
                return true;
            }
            if b_left == 0 || *nodes >= 25_000 {
                return false;
            }
            *nodes += 1;
            if sum_rem > (b_left as u64) * 16 {
                return false;
            }
            let mut max_r = 0u32;
            let mut max_si = 0usize;
            for si in 0..21 {
                if rem[si] > max_r {
                    max_r = rem[si];
                    max_si = si;
                }
            }
            if (max_r as usize) > b_left {
                return false;
            }
            let must_hit = (max_r as usize) == b_left;
            let mut cands = [(0u64, 0usize); 21];
            let mut nc = 0usize;
            for ci in min_ci..21 {
                let msk = hit_mask[ci];
                if must_hit && ((msk >> max_si) & 1) == 0 {
                    continue;
                }
                let mut sc = 0u64;
                let mut m2 = msk;
                while m2 != 0 {
                    let si = m2.trailing_zeros() as usize;
                    m2 &= m2 - 1;
                    let rv = rem[si];
                    if rv > 0 {
                        sc += (rv as u64) * (rv as u64);
                    }
                }
                if sc > 0 {
                    cands[nc] = (sc, ci);
                    nc += 1;
                }
            }
            cands[..nc].sort_unstable_by(|a, b| b.0.cmp(&a.0));
            for idx in 0..nc {
                let ci = cands[idx].1;
                let msk = hit_mask[ci];
                let mut dec_mask = 0u32;
                let mut m2 = msk;
                let mut dec_cnt = 0u64;
                while m2 != 0 {
                    let si = m2.trailing_zeros() as usize;
                    m2 &= m2 - 1;
                    if rem[si] > 0 {
                        rem[si] -= 1;
                        dec_mask |= 1u32 << si;
                        dec_cnt += 1;
                    }
                }
                chosen.push(ci);
                if dfs3(hit_mask, rem, sum_rem - dec_cnt, b_left - 1, ci, chosen, nodes) {
                    return true;
                }
                chosen.pop();
                let mut dm = dec_mask;
                while dm != 0 {
                    let si = dm.trailing_zeros() as usize;
                    dm &= dm - 1;
                    rem[si] += 1;
                }
                if *nodes >= 25_000 {
                    return false;
                }
            }
            false
        }

        for target_t in lb..=target_hi {
            let mut rem = [0u32; 21];
            rem.copy_from_slice(&pdef);
            let mut chosen = Vec::with_capacity(target_t);
            let mut nodes = 0usize;
            if dfs3(&hit_mask, &mut rem, init_sum, target_t, 0, &mut chosen, &mut nodes) {
                let res: Vec<u32> = chosen.into_iter().map(|ci| reps[ci]).collect();
                return Some(res);
            }
        }
    }

    best.filter(|v| v.len() <= max_t)
}
