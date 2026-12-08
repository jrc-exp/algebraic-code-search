/// Fast Exact GF(3) Post-Hoc Uplift Engine:
///   1. Parallel O(3^k) collector of all projective low-weight codewords (w in d..=d+3).
///   2. EXHAUSTIVE scan of all (3^k - 1)/2 projective hyperplanes / extension columns v in P(GF(3)^k):
///      - 1-column affine extension [n+1, k, d+1]_3 (v hits all W_d)
///      - Codimension-1 hyperplane subcode [n, k-1, d']_3 (v hits all W_d..W_{d'-1})
///      - Collects Top-512 best-hitting columns across P(GF(3)^k)
///   3. 2-to-4 column hitting-set affine extension [n+t, k, target]_3 (chasing e.g. 158..160)
///   4. Standard Smart Propagation (puncture / shorten / parity-extend)

use crate::gf3_search::{
    export_records3, load_records3_txt, propagate_records3, register_verified3, VerifiedCode3,
    Word256x3,
};
use crate::tables::GenericTables;
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Instant;

#[derive(Clone, Copy, Default)]
struct Vec3Mask {
    p1: u32,
    p2: u32,
}

impl Vec3Mask {
    #[inline(always)]
    fn dot_nz(self, other: Self) -> bool {
        let c1 = ((self.p1 & other.p1) | (self.p2 & other.p2)).count_ones();
        let c2 = ((self.p1 & other.p2) | (self.p2 & other.p1)).count_ones();
        (c1 + 2 * c2) % 3 != 0
    }

    #[inline(always)]
    fn get_sym(self, i: usize) -> u8 {
        if ((self.p1 >> i) & 1) != 0 {
            1
        } else if ((self.p2 >> i) & 1) != 0 {
            2
        } else {
            0
        }
    }

    fn from_digits(d: &[u8]) -> Self {
        let mut p1 = 0u32;
        let mut p2 = 0u32;
        for (i, &v) in d.iter().enumerate() {
            if v == 1 {
                p1 |= 1u32 << i;
            } else if v == 2 {
                p2 |= 1u32 << i;
            }
        }
        Self { p1, p2 }
    }
}

fn collect_low_weight_projective(
    rows: &[Word256x3],
    d: u32,
    max_delta: usize,
) -> Vec<Vec<Vec3Mask>> {
    let k = rows.len();
    let w_max = d + max_delta as u32;
    let mut buckets: Vec<Vec<Vec3Mask>> = vec![Vec::new(); max_delta + 1];

    // Partition by leading nonzero coordinate `lead` (u[lead] = 1, u[lead+1..k] = 0).
    // Parallelize the top layer (lead == k - 1) across 3^3 = 27 sub-blocks on 4 threads.
    let mut tasks: Vec<(usize, Vec<u8>)> = Vec::new();
    for lead in 0..k {
        if lead >= 4 {
            // Split top 2 digits (lead-1, lead-2) into 9 chunks
            for d1 in 0..3u8 {
                for d2 in 0..3u8 {
                    let mut prefix = vec![0u8; k];
                    prefix[lead] = 1;
                    prefix[lead - 1] = d1;
                    prefix[lead - 2] = d2;
                    tasks.push((lead - 2, prefix));
                }
            }
        } else {
            let mut prefix = vec![0u8; k];
            prefix[lead] = 1;
            tasks.push((lead, prefix));
        }
    }

    let n_threads = std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(4)
        .clamp(1, 16);
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let out_mtx = Mutex::new(buckets);

    std::thread::scope(|s| {
        for _ in 0..n_threads {
            s.spawn(|| {
                let mut local: Vec<Vec<Vec3Mask>> = vec![Vec::new(); max_delta + 1];
                loop {
                    let ti = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if ti >= tasks.len() {
                        break;
                    }
                    let (free_len, ref init_u) = tasks[ti];
                    let mut u = init_u.clone();
                    let mut cur = Word256x3::default();
                    for i in 0..k {
                        match u[i] {
                            1 => cur = cur.add(rows[i]),
                            2 => cur = cur.add(rows[i].neg()),
                            _ => {}
                        }
                    }
                    loop {
                        let w = cur.weight();
                        if w >= d && w <= w_max {
                            local[(w - d) as usize].push(Vec3Mask::from_digits(&u));
                        }
                        // Increment ternary odometer over 0..free_len
                        let mut j = 0usize;
                        while j < free_len {
                            u[j] += 1;
                            cur = cur.add(rows[j]);
                            if u[j] < 3 {
                                break;
                            }
                            u[j] = 0;
                            j += 1;
                        }
                        if j == free_len {
                            break;
                        }
                    }
                }
                let mut g = out_mtx.lock().unwrap();
                for b in 0..=max_delta {
                    g[b].extend_from_slice(&local[b]);
                }
            });
        }
    });

    buckets = out_mtx.into_inner().unwrap();
    buckets
}

fn append_columns(rows: &[Word256x3], n: usize, cols: &[Vec3Mask]) -> (Vec<Word256x3>, usize) {
    let mut out = rows.to_vec();
    for (ci, col) in cols.iter().enumerate() {
        for (ri, r) in out.iter_mut().enumerate() {
            let sym = col.get_sym(ri);
            if sym != 0 {
                r.set_sym(n + ci, sym);
            }
        }
    }
    (out, n + cols.len())
}

fn hyperplane_subcode(rows: &[Word256x3], v: Vec3Mask) -> Vec<Word256x3> {
    let k = rows.len();
    // Find pivot p where v[p] != 0
    let mut piv = 0usize;
    let mut pv = 0u8;
    for i in 0..k {
        let s = v.get_sym(i);
        if s != 0 {
            piv = i;
            pv = s;
            break;
        }
    }
    assert!(pv != 0);
    // For each j != piv, basis vector e_j - (v[j]/v[piv]) * e_piv lies in ker(v)!
    let mut sub = Vec::with_capacity(k - 1);
    for j in 0..k {
        if j == piv {
            continue;
        }
        let vj = v.get_sym(j);
        let coeff = (vj * pv) % 3; // since 1^-1=1, 2^-1=2 in GF(3), v[j]/v[piv] == vj*pv mod 3
        let mut r = rows[j];
        if coeff == 1 {
            r = r.add(rows[piv].neg());
        } else if coeff == 2 {
            r = r.add(rows[piv]);
        }
        sub.push(r);
    }
    sub
}

fn uplift_single_code(
    code: &VerifiedCode3,
    tables: &GenericTables,
    records: &Mutex<HashMap<(usize, usize), VerifiedCode3>>,
) {
    let n = code.n;
    let k = code.k;
    let d = code.d;
    if k > 16 || n >= 243 {
        return;
    }

    let t0 = Instant::now();
    println!(
        "\n=== Uplifting [{}, {}, {}]_3 (A_d={}) ===",
        n, k, d, code.ad
    );
    let max_delta = 3usize;
    let buckets = collect_low_weight_projective(&code.rows, d, max_delta);
    println!(
        "  Collected projective low-weight pool in {:.2}s: W[{}]={}, W[{}]={}, W[{}]={}, W[{}]={}",
        t0.elapsed().as_secs_f64(),
        d,
        buckets[0].len(),
        d + 1,
        buckets[1].len(),
        d + 2,
        buckets[2].len(),
        d + 3,
        buckets[3].len(),
    );
    let w0 = &buckets[0];
    if w0.is_empty() {
        return;
    }

    // 1. EXHAUSTIVE scan of ALL (3^k - 1)/2 projective vectors v in P(GF(3)^k)!
    let t1 = Instant::now();
    let n_threads = std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(4)
        .clamp(1, 16);

    let mut tasks: Vec<(usize, Vec<u8>)> = Vec::new();
    for lead in 0..k {
        if lead >= 4 {
            for d1 in 0..3u8 {
                for d2 in 0..3u8 {
                    let mut p = vec![0u8; k];
                    p[lead] = 1;
                    p[lead - 1] = d1;
                    p[lead - 2] = d2;
                    tasks.push((lead - 2, p));
                }
            }
        } else {
            let mut p = vec![0u8; k];
            p[lead] = 1;
            tasks.push((lead, p));
        }
    }

    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    // Track exact 0-miss hitters of W0, plus best near-perfect hitters (up to top 1024)
    let perfect_mtx: Mutex<Vec<Vec3Mask>> = Mutex::new(Vec::new());
    let best_near_mtx: Mutex<Vec<(u32, Vec3Mask)>> = Mutex::new(Vec::new());
    let min_miss_global = std::sync::atomic::AtomicU32::new(u32::MAX);

    // Build a fast threshold: any column hitting > 80% of W0 is interesting; tighten dynamically!
    let init_cap = ((w0.len() as u32) / 4).max(20);

    std::thread::scope(|s| {
        for _ in 0..n_threads {
            s.spawn(|| {
                let mut local_perf: Vec<Vec3Mask> = Vec::new();
                let mut local_near: Vec<(u32, Vec3Mask)> = Vec::new();
                let mut local_best_miss = u32::MAX;
                loop {
                    let ti = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if ti >= tasks.len() {
                        break;
                    }
                    let (free_len, ref init_v) = tasks[ti];
                    let mut v_dig = init_v.clone();
                    let mut v_mask = Vec3Mask::from_digits(&v_dig);
                    loop {
                        let cutoff = local_best_miss.saturating_add(12).min(init_cap);
                        let mut misses = 0u32;
                        for &u in w0 {
                            if !u.dot_nz(v_mask) {
                                misses += 1;
                                if misses > cutoff {
                                    break;
                                }
                            }
                        }
                        if misses == 0 {
                            local_perf.push(v_mask);
                            local_best_miss = 0;
                        } else if misses <= cutoff {
                            if misses < local_best_miss {
                                local_best_miss = misses;
                            }
                            local_near.push((misses, v_mask));
                            if local_near.len() > 4096 {
                                local_near.sort_unstable_by_key(|&(m, _)| m);
                                local_near.truncate(512);
                            }
                        }

                        // Increment ternary odometer over 0..free_len
                        let mut j = 0usize;
                        while j < free_len {
                            let bit = 1u32 << j;
                            match v_dig[j] {
                                0 => {
                                    v_dig[j] = 1;
                                    v_mask.p1 |= bit;
                                    break;
                                }
                                1 => {
                                    v_dig[j] = 2;
                                    v_mask.p1 &= !bit;
                                    v_mask.p2 |= bit;
                                    break;
                                }
                                _ => {
                                    v_dig[j] = 0;
                                    v_mask.p2 &= !bit;
                                    j += 1;
                                }
                            }
                        }
                        if j == free_len {
                            break;
                        }
                    }
                }
                if local_best_miss < u32::MAX {
                    min_miss_global.fetch_min(local_best_miss, std::sync::atomic::Ordering::Relaxed);
                }
                if !local_perf.is_empty() {
                    perfect_mtx.lock().unwrap().extend_from_slice(&local_perf);
                }
                if !local_near.is_empty() {
                    best_near_mtx.lock().unwrap().extend_from_slice(&local_near);
                }
            });
        }
    });

    let perfect_cols = perfect_mtx.into_inner().unwrap();
    let mut near_cols = best_near_mtx.into_inner().unwrap();
    near_cols.sort_unstable_by_key(|&(m, _)| m);
    near_cols.truncate(1024);
    let best_miss = if !perfect_cols.is_empty() {
        0
    } else {
        near_cols.first().map(|&(m, _)| m).unwrap_or(w0.len() as u32)
    };
    println!(
        "  Exhaustive P(GF(3)^{}) hyperplane scan done in {:.2}s: perfect_W{}_hitters={}, min_misses_on_W{}={}/{}",
        k,
        t1.elapsed().as_secs_f64(),
        d,
        perfect_cols.len(),
        d,
        best_miss,
        w0.len()
    );

    // 2. Test 1-column affine lift [n+1, k, d+1]_3 AND codimension-1 hyperplane subcode [n, k-1, d']_3!
    if !perfect_cols.is_empty() {
        // Pick the perfect column that ALSO misses the fewest vectors in W[d+1], W[d+2], W[d+3]!
        let mut best_for_sub = (0u32, u32::MAX, perfect_cols[0]);
        let mut best_for_ext = (u32::MAX, perfect_cols[0]);
        for &v in &perfect_cols {
            let m1 = buckets[1].iter().filter(|&&u| !u.dot_nz(v)).count() as u32;
            if m1 < best_for_ext.0 {
                best_for_ext = (m1, v);
            }
            let mut d_sub = d + 1;
            let mut rem_m = m1;
            if m1 == 0 {
                d_sub = d + 2;
                let m2 = buckets[2].iter().filter(|&&u| !u.dot_nz(v)).count() as u32;
                rem_m = m2;
                if m2 == 0 {
                    d_sub = d + 3;
                    let m3 = buckets[3].iter().filter(|&&u| !u.dot_nz(v)).count() as u32;
                    rem_m = m3;
                    if m3 == 0 {
                        d_sub = d + 4;
                    }
                }
            }
            if d_sub > best_for_sub.0 || (d_sub == best_for_sub.0 && rem_m < best_for_sub.1) {
                best_for_sub = (d_sub, rem_m, v);
            }
        }
        // Register 1-column affine extension!
        let (rows1, n1) = append_columns(&code.rows, n, &[best_for_ext.1]);
        register_verified3(
            rows1,
            n1,
            format!("AffineLift1([{}, {}, {}]_3)", n, k, d),
            tables,
            records,
        );
        // Register best hyperplane subcode if it beats live LB!
        println!(
            "  Best codimension-1 hyperplane subcode achieves d >= {} (live LB[{}, {}] = {})",
            best_for_sub.0,
            n,
            k - 1,
            tables.live_lb[n][k - 1]
        );
        if tables.beats(n, k - 1, best_for_sub.0) {
            let sub_rows = hyperplane_subcode(&code.rows, best_for_sub.2);
            register_verified3(
                sub_rows,
                n,
                format!("HyperplaneSubcode([{}, {}, {}]_3)", n, k, d),
                tables,
                records,
            );
        }
    }

    // 3. Test 2-to-4 column hitting-set affine extensions!
    // Build candidate pool: all perfect_cols (up to 512) + top near_cols (up to 512)
    let mut pool: Vec<Vec3Mask> = Vec::new();
    for &v in perfect_cols.iter().take(512) {
        pool.push(v);
    }
    for &(_, v) in near_cols.iter().take(512) {
        pool.push(v);
    }
    if pool.is_empty() {
        return;
    }

    // Check t = 2 (target = d+2), t = 3 (target = d+3), t = 4 (target = d+3, d+4)
    // First, exact pair check for t = 2, target = d+2 (requires both cols in perfect_cols!)
    if n + 2 <= 243 && tables.beats(n + 2, k, d + 2) && perfect_cols.len() >= 2 {
        let m_p = perfect_cols.len().min(256);
        'pair_search: for i in 0..m_p {
            // Find vectors in W[d+1] missed by perfect_cols[i]
            let missed1: Vec<Vec3Mask> = buckets[1]
                .iter()
                .copied()
                .filter(|u| !u.dot_nz(perfect_cols[i]))
                .collect();
            for j in (i + 1)..m_p {
                if missed1.iter().all(|u| u.dot_nz(perfect_cols[j])) {
                    let (rows2, n2) = append_columns(&code.rows, n, &[perfect_cols[i], perfect_cols[j]]);
                    register_verified3(
                        rows2,
                        n2,
                        format!("AffineLift2([{}, {}, {}]_3)", n, k, d),
                        tables,
                        records,
                    );
                    break 'pair_search;
                }
            }
        }
    }

    // Check t = 3, 4 (chasing target = d+2, d+3, d+4 via randomized greedy + beam over pool)
    let mut rng = 0xDEADBEEF12345678u64 ^ (n as u64);
    let mut next_r = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    for &(t, target) in &[(2usize, d + 1), (3, d + 2), (3, d + 3), (4, d + 3), (4, d + 4)] {
        if n + t > 243 || !tables.beats(n + t, k, target) {
            continue;
        }
        let max_b = (target - d) as usize;
        // Pre-check feasibility: for each bucket b < max_b, every u needs (max_b - b) hits out of t cols.
        // Try 20,000 fast pool-tuple trials + greedy completions!
        let mut found = false;
        let p_len = pool.len();
        let mut chosen = vec![Vec3Mask::default(); t];
        for trial in 0..40_000usize {
            for c in 0..t {
                let idx = if trial < 5000 && c == 0 {
                    (next_r() as usize) % p_len.min(64)
                } else {
                    (next_r() as usize) % p_len
                };
                chosen[c] = pool[idx];
            }
            let mut ok = true;
            for b in 0..max_b {
                let need = (max_b - b) as u32;
                for &u in &buckets[b] {
                    let mut hits = 0u32;
                    for c in 0..t {
                        if u.dot_nz(chosen[c]) {
                            hits += 1;
                            if hits >= need {
                                break;
                            }
                        }
                    }
                    if hits < need {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
            }
            if ok {
                let (rt, nt) = append_columns(&code.rows, n, &chosen);
                if register_verified3(
                    rt,
                    nt,
                    format!("AffineLift{}([{}, {}, {}]_3)", t, n, k, d),
                    tables,
                    records,
                )
                .is_some()
                {
                    found = true;
                    break;
                }
            }
        }
        if found {
            println!("  >>> UNLOCKED [{}, {}, {}]_3 via {}-col affine lift!!", n + t, k, target, t);
        }
    }
}

pub fn run_gf3_uplift(tables: &GenericTables, in_txt: &str, out_json: &str) {
    let t0 = Instant::now();
    let records: Mutex<HashMap<(usize, usize), VerifiedCode3>> = Mutex::new(HashMap::new());
    let loaded = load_records3_txt(in_txt, tables, &records);
    println!("[GF3-UPLIFT] Loaded {} base records from {}", loaded, in_txt);
    if loaded == 0 {
        return;
    }

    let initial_codes: Vec<VerifiedCode3> = records.lock().unwrap().values().cloned().collect();
    for code in &initial_codes {
        uplift_single_code(code, tables, &records);
    }

    // Run standard Smart Propagation (puncture / shorten / parity-extend) on all uplifted records!
    propagate_records3(tables, &records);

    let map = records.lock().unwrap();
    export_records3(out_json, &map);
    println!(
        "\n=== GF(3) UPLIFT + PROPAGATION COMPLETE in {:.2}s: {} TOTAL VERIFIED RECORDS (was {}) ===",
        t0.elapsed().as_secs_f64(),
        map.len(),
        loaded
    );
}
