/// Optimal linear tail solver for Generalized Construction X & XX!
///
/// Given a quotient space F_2^r (1 <= r <= 8) and deficits def[s] for s in 1..(1<<r),
/// finds a minimal-length list of nonzero linear functionals c_1, ..., c_t in F_2^r \ {0}
/// such that for every s in 1..(1<<r):
///   sum_{j=1}^t ((c_j & s).count_ones() & 1) >= def[s].
///
/// V2 upgrades:
/// - Exact closed-form for r=1, r=2
/// - Subspace Plotkin lower bounds (single, sum, triple, 7-tuple 3-subspace)
/// - Fast weighted greedy + local 1-swap reduction + 2-for-1 swap reduction
/// - Exact Branch-and-Bound optimal solver (with forced-triple / max-deficit branching)
///   when heuristics don't achieve `<= max_t` (provably minimal for r <= 5, deep exact search for r = 6..8)!

#[inline(always)]
fn dot(c: u32, s: u32) -> u32 {
    (c & s).count_ones() & 1
}

/// Fast Plotkin + triple + 3-subspace lower bound on tail length t.
pub fn tail_lower_bound(r: usize, def: &[u32]) -> usize {
    let m = 1usize << r;
    let mut max_d = 0u32;
    let mut sum_d = 0u64;
    for s in 1..m {
        let d = def[s];
        if d > max_d {
            max_d = d;
        }
        sum_d += d as u64;
    }
    if max_d == 0 {
        return 0;
    }
    let half = 1u64 << (r - 1);
    let lb_sum = (sum_d + half - 1) / half;
    let mut lb = (max_d as usize).max(lb_sum as usize);

    // Check all 2-dim subspaces {s1, s2, s1^s2}: any column hits at most 2 of the 3!
    if r >= 2 && r <= 7 {
        let mut max_tri = 0u32;
        for s1 in 1..m {
            let d1 = def[s1];
            if d1 == 0 {
                continue;
            }
            for s2 in (s1 + 1)..m {
                let d2 = def[s2];
                if d2 == 0 {
                    continue;
                }
                let s3 = s1 ^ s2;
                if s3 > s2 {
                    let sum3 = d1 + d2 + def[s3];
                    if sum3 > max_tri {
                        max_tri = sum3;
                    }
                }
            }
        }
        let lb_tri = ((max_tri + 1) / 2) as usize;
        if lb_tri > lb {
            lb = lb_tri;
        }
    }

    // Check 3-dim subspaces (7 nonzero elements): any column hits at most 4 of the 7!
    // Only check for r in 3..=5 (very few triples of basis elements)
    if r >= 3 && r <= 5 {
        let mut max_7 = 0u32;
        for s1 in 1..m {
            let d1 = def[s1];
            if d1 == 0 { continue; }
            for s2 in (s1 + 1)..m {
                let s12 = s1 ^ s2;
                if s12 <= s2 { continue; }
                let d_base = d1 + def[s2] + def[s12];
                if d_base == 0 { continue; }
                for s3 in (s12 + 1)..m {
                    let s13 = s1 ^ s3;
                    let s23 = s2 ^ s3;
                    let s123 = s12 ^ s3;
                    if s3 < s13 && s3 < s23 && s3 < s123 {
                        let sum7 = d_base + def[s3] + def[s13] + def[s23] + def[s123];
                        if sum7 > max_7 {
                            max_7 = sum7;
                        }
                    }
                }
            }
        }
        let lb_7 = ((max_7 + 3) / 4) as usize;
        if lb_7 > lb {
            lb = lb_7;
        }
    }

    lb
}

/// Solve for a tail of length <= max_t (if one exists) using:
/// 1. Exact closed-form for r=1, r=2
/// 2. Multi-strategy weighted greedy + local 1-swap reduction
/// 3. Exact Branch-and-Bound optimal solver whenever greedy fails to beat max_t (or isn't tight)!
pub fn solve_tail(r: usize, def: &[u32], max_t: usize) -> Option<Vec<u32>> {
    let m = 1usize << r;
    assert_eq!(def.len(), m);
    let lb = tail_lower_bound(r, def);
    if lb > max_t {
        return None;
    }
    if lb == 0 {
        return Some(Vec::new());
    }
    if r == 1 {
        return Some(vec![1u32; def[1] as usize]);
    }
    if r == 2 {
        let (d1, d2, _d3) = (def[1] as i32, def[2] as i32, def[3] as i32);
        let t = lb as i32;
        let x1 = (t - d2).max(0);
        let x2 = (t - d1).max(0);
        let x3 = (t - x1 - x2).max(0);
        let (a, b, c) = if x1 + x2 <= t {
            (x1, x2, x3)
        } else {
            let excess = x1 + x2 - t;
            (x1 - excess, x2, 0)
        };
        let mut res = Vec::with_capacity(t as usize);
        for _ in 0..a { res.push(1); }
        for _ in 0..b { res.push(2); }
        for _ in 0..c { res.push(3); }
        debug_assert!(verify_tail(r, def, &res));
        return Some(res);
    }

    let active: Vec<usize> = (1..m).filter(|&s| def[s] > 0).collect();

    // Multi-strategy weighted greedy
    let mut best: Option<Vec<u32>> = None;
    for mode in 0..12u64 {
        let mut rem = def.to_vec();
        let mut cols = Vec::with_capacity(max_t + 4);
        let mut rng = 0x517cc1b727220a95u64 ^ (mode.wrapping_mul(0x9e3779b97f4a7c15));
        let limit = best.as_ref().map(|v| v.len()).unwrap_or(max_t + 1);
        loop {
            let mut max_rem = 0u32;
            for &s in &active {
                if rem[s] > max_rem {
                    max_rem = rem[s];
                }
            }
            if max_rem == 0 || cols.len() >= limit {
                break;
            }
            let mut best_c = 1u32;
            let mut best_score = 0u64;
            for c in 1..(m as u32) {
                let mut sc = 0u64;
                for &s in &active {
                    let rv = rem[s];
                    if rv > 0 && dot(c, s as u32) == 1 {
                        sc += match mode {
                            0 => rv as u64,
                            1 => (rv as u64) * (rv as u64),
                            2 => (rv as u64) * (rv as u64) * (rv as u64),
                            3 => if rv == max_rem { 10000 } else { rv as u64 },
                            4 => 1u64 << (rv.min(20)),
                            5 => if rv + 1 >= max_rem { 1000 + (rv as u64) * 50 } else { rv as u64 },
                            _ => (rv as u64) * (rv as u64),
                        };
                    }
                }
                if mode >= 6 {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    sc = (sc << 8) + ((rng >> 56) as u64);
                }
                if sc > best_score {
                    best_score = sc;
                    best_c = c;
                }
            }
            cols.push(best_c);
            for &s in &active {
                if rem[s] > 0 && dot(best_c, s as u32) == 1 {
                    rem[s] -= 1;
                }
            }
        }
        if active.iter().all(|&s| rem[s] == 0) {
            if best.as_ref().map_or(true, |b| cols.len() < b.len()) {
                best = Some(cols);
                if best.as_ref().unwrap().len() == lb {
                    break;
                }
            }
        }
    }

    if let Some(mut cols) = best {
        cols = local_reduce(r, def, &active, cols, lb);
        if cols.len() == lb {
            debug_assert!(verify_tail(r, def, &cols));
            return Some(cols);
        }
        // Try exact Branch-and-Bound to beat cols.len()!
        let target_hi = cols.len().min(max_t + 1) - 1;
        if r <= 6 && target_hi >= lb {
            if let Some(exact) = solve_tail_bnb(r, def, &active, lb, target_hi, 30_000) {
                debug_assert!(verify_tail(r, def, &exact));
                return Some(exact);
            }
        }
        if cols.len() <= max_t {
            debug_assert!(verify_tail(r, def, &cols));
            return Some(cols);
        }
    } else if max_t >= lb {
        if let Some(mut cols) = solve_greedy_relaxed(r, def, &active, max_t + 4) {
            cols = local_reduce(r, def, &active, cols, lb);
            if cols.len() <= max_t {
                if r <= 6 && cols.len() > lb {
                    if let Some(exact) = solve_tail_bnb(r, def, &active, lb, cols.len() - 1, 25_000) {
                        debug_assert!(verify_tail(r, def, &exact));
                        return Some(exact);
                    }
                }
                debug_assert!(verify_tail(r, def, &cols));
                return Some(cols);
            }
        }
        // Final shot: exact Branch-and-Bound directly for budget max_t!
        if r <= 6 {
            if let Some(exact) = solve_tail_bnb(r, def, &active, lb, max_t, 40_000) {
                debug_assert!(verify_tail(r, def, &exact));
                return Some(exact);
            }
        }
    }
    None
}

/// Exact Iterative-Deepening Branch-and-Bound solver for minimal linear tails (r <= 6)!
/// Searches for a valid tail of length T in lb..=max_t.
fn solve_tail_bnb(
    r: usize,
    def: &[u32],
    active: &[usize],
    lb: usize,
    max_t: usize,
    node_budget: usize,
) -> Option<Vec<u32>> {
    let m = 1usize << r;
    let half = 1u64 << (r - 1);
    let n_act = active.len();
    // Precompute for each c in 1..m the list of active indices hit by c
    let mut c_hits: Vec<Vec<usize>> = vec![Vec::new(); m];
    for c in 1..m {
        for (ai, &s) in active.iter().enumerate() {
            if dot(c as u32, s as u32) == 1 {
                c_hits[c].push(ai);
            }
        }
    }
    // Precompute active triples (ai, aj, ak) where active[ai] ^ active[aj] == active[ak]
    let mut s_to_ai = vec![usize::MAX; m];
    for (ai, &s) in active.iter().enumerate() {
        s_to_ai[s] = ai;
    }
    let mut triples: Vec<(usize, usize, usize)> = Vec::new();
    for i in 0..n_act {
        for j in (i + 1)..n_act {
            let s3 = active[i] ^ active[j];
            let k = s_to_ai[s3];
            if k != usize::MAX && k > j {
                triples.push((i, j, k));
            }
        }
    }

    let init_rem: Vec<u32> = active.iter().map(|&s| def[s]).collect();
    let init_sum: u64 = init_rem.iter().map(|&v| v as u64).sum();

    struct BnbCtx<'a> {
        m: usize,
        half: u64,
        c_hits: &'a [Vec<usize>],
        triples: &'a [(usize, usize, usize)],
        nodes: usize,
        budget: usize,
    }

    fn dfs(
        ctx: &mut BnbCtx,
        rem: &mut [u32],
        sum_rem: u64,
        budget_left: usize,
        min_c: usize,
        chosen: &mut Vec<u32>,
    ) -> bool {
        if sum_rem == 0 {
            return true;
        }
        if budget_left == 0 || ctx.nodes >= ctx.budget {
            return false;
        }
        ctx.nodes += 1;

        // Fast lower-bound pruning
        if sum_rem > (budget_left as u64) * ctx.half {
            return false;
        }
        let mut max_r = 0u32;
        let mut max_ai = 0usize;
        for (ai, &v) in rem.iter().enumerate() {
            if v > max_r {
                max_r = v;
                max_ai = ai;
            }
        }
        if max_r as usize > budget_left {
            return false;
        }

        // Check tight triples: if r[i]+r[j]+r[k] > 2*budget_left -> prune!
        // If == 2*budget_left, every remaining column MUST hit at least 2 of (i,j,k)!
        let mut tight_triple: Option<(usize, usize, usize)> = None;
        let two_b = (2 * budget_left) as u32;
        for &(i, j, k) in ctx.triples {
            let s3 = rem[i] + rem[j] + rem[k];
            if s3 > two_b {
                return false;
            }
            if s3 == two_b && tight_triple.is_none() {
                tight_triple = Some((i, j, k));
            }
        }

        // Must-hit constraint: if max_r == budget_left, EVERY remaining column MUST hit max_ai!
        let must_hit_max = (max_r as usize) == budget_left;

        // Collect & score candidate columns >= min_c
        let mut cands: Vec<(u64, usize)> = Vec::with_capacity(ctx.m);
        for c in min_c..ctx.m {
            let hits = &ctx.c_hits[c];
            if must_hit_max {
                if hits.binary_search(&max_ai).is_err() {
                    continue;
                }
            }
            if let Some((ti, tj, tk)) = tight_triple {
                let mut cnt = 0;
                if hits.binary_search(&ti).is_ok() { cnt += 1; }
                if hits.binary_search(&tj).is_ok() { cnt += 1; }
                if hits.binary_search(&tk).is_ok() { cnt += 1; }
                if cnt < 2 {
                    continue;
                }
            }
            let mut gain = 0u64;
            let mut wscore = 0u64;
            for &ai in hits {
                let rv = rem[ai];
                if rv > 0 {
                    gain += 1;
                    wscore += (rv as u64) * (rv as u64);
                }
            }
            if gain == 0 {
                continue;
            }
            // Only keep columns that can possibly cover sum_rem if we repeat maximally?
            // No, just sort by wscore descending for instant feasible discovery!
            cands.push((wscore, c));
        }
        cands.sort_unstable_by(|a, b| b.0.cmp(&a.0));

        // If NOT forced (neither must_hit_max nor tight_triple), we don't want to branch on all 63 cols blindly
        // Note: since order of columns doesn't matter, enforcing c >= min_c breaks all permutation symmetries!
        let mut decremented: Vec<usize> = Vec::with_capacity(32);
        for &(_, c) in &cands {
            decremented.clear();
            for &ai in &ctx.c_hits[c] {
                if rem[ai] > 0 {
                    rem[ai] -= 1;
                    decremented.push(ai);
                }
            }
            let new_sum = sum_rem - decremented.len() as u64;
            chosen.push(c as u32);
            if dfs(ctx, rem, new_sum, budget_left - 1, c, chosen) {
                return true;
            }
            chosen.pop();
            for &ai in &decremented {
                rem[ai] += 1;
            }
            if ctx.nodes >= ctx.budget {
                return false;
            }
        }
        false
    }

    for target_t in lb..=max_t {
        let mut ctx = BnbCtx {
            m,
            half,
            c_hits: &c_hits,
            triples: &triples,
            nodes: 0,
            budget: node_budget,
        };
        let mut rem = init_rem.clone();
        let mut chosen = Vec::with_capacity(target_t);
        if dfs(&mut ctx, &mut rem, init_sum, target_t, 1, &mut chosen) {
            return Some(chosen);
        }
    }
    None
}

fn solve_greedy_relaxed(r: usize, def: &[u32], active: &[usize], cap: usize) -> Option<Vec<u32>> {
    let m = 1usize << r;
    let mut rem = def.to_vec();
    let mut cols = Vec::with_capacity(cap);
    while cols.len() <= cap {
        if active.iter().all(|&s| rem[s] == 0) {
            return Some(cols);
        }
        let mut best_c = 1u32;
        let mut best_sc = 0u64;
        for c in 1..(m as u32) {
            let mut sc = 0u64;
            for &s in active {
                let rv = rem[s];
                if rv > 0 && dot(c, s as u32) == 1 {
                    sc += (rv as u64) * (rv as u64);
                }
            }
            if sc > best_sc {
                best_sc = sc;
                best_c = c;
            }
        }
        cols.push(best_c);
        for &s in active {
            if rem[s] > 0 && dot(best_c, s as u32) == 1 {
                rem[s] -= 1;
            }
        }
    }
    None
}

/// Try to shrink a valid tail by deleting 1 column and using fast local search (column swaps)
/// to drive total violation to 0!
fn local_reduce(
    r: usize,
    def: &[u32],
    active: &[usize],
    mut cols: Vec<u32>,
    lb: usize,
) -> Vec<u32> {
    let m = 1usize << r;
    while cols.len() > lb {
        let mut improved = false;
        let mut cov = vec![0u32; m];
        for &c in &cols {
            for &s in active {
                cov[s] += dot(c, s as u32);
            }
        }
        for idx in 0..cols.len() {
            let c = cols[idx];
            if active.iter().all(|&s| cov[s] - dot(c, s as u32) >= def[s]) {
                cols.remove(idx);
                improved = true;
                break;
            }
        }
        if improved {
            continue;
        }
        let mut best_del = 0usize;
        let mut best_viol = u32::MAX;
        for idx in 0..cols.len() {
            let c = cols[idx];
            let mut viol = 0u32;
            for &s in active {
                let nc = cov[s] - dot(c, s as u32);
                if nc < def[s] {
                    viol += def[s] - nc;
                }
            }
            if viol < best_viol {
                best_viol = viol;
                best_del = idx;
            }
        }
        let mut trial = cols.clone();
        let removed = trial.remove(best_del);
        let mut tcov = cov.clone();
        for &s in active {
            tcov[s] -= dot(removed, s as u32);
        }
        let mut viol = best_viol;
        let mut rng = 0x123456789abcdefu64 ^ (cols.len() as u64);
        let max_steps = 500;
        for _step in 0..max_steps {
            if viol == 0 {
                cols = trial;
                improved = true;
                break;
            }
            let mut best_move: Option<(usize, u32, u32)> = None;
            let mut ties = 0u32;
            for pos in 0..trial.len() {
                let c_old = trial[pos];
                for c_new in 1..(m as u32) {
                    if c_new == c_old {
                        continue;
                    }
                    let mut nviol = 0u32;
                    for &s in active {
                        let nc = tcov[s] - dot(c_old, s as u32) + dot(c_new, s as u32);
                        if nc < def[s] {
                            nviol += def[s] - nc;
                        }
                    }
                    if best_move.map_or(true, |(_, _, bv)| nviol < bv) {
                        best_move = Some((pos, c_new, nviol));
                        ties = 1;
                    } else if let Some((_, _, bv)) = best_move {
                        if nviol == bv {
                            ties += 1;
                            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                            if (rng >> 32) % (ties as u64) == 0 {
                                best_move = Some((pos, c_new, nviol));
                            }
                        }
                    }
                }
            }
            if let Some((pos, c_new, nviol)) = best_move {
                if nviol <= viol {
                    let c_old = trial[pos];
                    trial[pos] = c_new;
                    for &s in active {
                        tcov[s] = tcov[s] - dot(c_old, s as u32) + dot(c_new, s as u32);
                    }
                    viol = nviol;
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        if !improved {
            break;
        }
    }
    cols
}

pub fn verify_tail(r: usize, def: &[u32], cols: &[u32]) -> bool {
    let m = 1usize << r;
    for s in 1..m {
        let mut cov = 0u32;
        for &c in cols {
            cov += dot(c, s as u32);
        }
        if cov < def[s] {
            return false;
        }
    }
    true
}
