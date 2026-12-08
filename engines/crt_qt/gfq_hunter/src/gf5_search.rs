/// Track #3d: Exhaustive AVX-512 + Hierarchical Pruning GF(5) Index-2 QC & Quasi-Twisted (x^m - lam)
/// + Exact Construction X Engine (r_ext = 1, 2) + Parallel 5^k Verifier + Smart Propagation!
/// Fits k <= 11 (5^11 = 48.8 MB) 100% resident in 9800X3D's 96 MB 3D V-Cache!

use crate::tables::GenericTables;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::Instant;

const INV5: [u8; 5] = [0, 1, 3, 2, 4];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Poly5 {
    pub c: [u8; 72],
    pub deg: i32, // -1 for zero
}

impl Poly5 {
    pub const ZERO: Self = Self { c: [0; 72], deg: -1 };

    pub fn one() -> Self {
        let mut p = Self::ZERO;
        p.c[0] = 1;
        p.deg = 0;
        p
    }

    pub fn x() -> Self {
        let mut p = Self::ZERO;
        p.c[1] = 1;
        p.deg = 1;
        p
    }

    pub fn fix_deg(&mut self) {
        let mut d = 71i32;
        while d >= 0 && self.c[d as usize] == 0 {
            d -= 1;
        }
        self.deg = d;
    }

    pub fn is_zero(&self) -> bool {
        self.deg < 0
    }

    pub fn add(&self, o: &Self) -> Self {
        let mut r = Self::ZERO;
        let lim = (self.deg.max(o.deg) + 1).max(0) as usize;
        for i in 0..lim {
            let mut s = self.c[i] + o.c[i];
            if s >= 5 { s -= 5; }
            r.c[i] = s;
        }
        r.fix_deg();
        r
    }

    pub fn sub(&self, o: &Self) -> Self {
        let mut r = Self::ZERO;
        let lim = (self.deg.max(o.deg) + 1).max(0) as usize;
        for i in 0..lim {
            let s = (self.c[i] + 5 - o.c[i]) % 5;
            r.c[i] = s;
        }
        r.fix_deg();
        r
    }

    pub fn scale(&self, a: u8) -> Self {
        let a = a % 5;
        if a == 0 || self.is_zero() {
            return Self::ZERO;
        }
        if a == 1 {
            return *self;
        }
        let mut r = Self::ZERO;
        for i in 0..=(self.deg as usize) {
            r.c[i] = (self.c[i] * a) % 5;
        }
        r.deg = self.deg;
        r
    }

    pub fn make_monic(&self) -> Self {
        if self.is_zero() {
            return *self;
        }
        let lc = self.c[self.deg as usize];
        self.scale(INV5[lc as usize])
    }

    pub fn shl(&self, k: usize) -> Self {
        if self.is_zero() {
            return Self::ZERO;
        }
        let mut r = Self::ZERO;
        for i in 0..=(self.deg as usize) {
            if i + k < 72 {
                r.c[i + k] = self.c[i];
            }
        }
        r.fix_deg();
        r
    }

    pub fn pack(&self, d: usize) -> usize {
        let mut v = 0usize;
        let mut mul = 1usize;
        for i in 0..d {
            v += (self.c[i] as usize) * mul;
            mul *= 5;
        }
        v
    }

    pub fn unpack(mut v: usize, d: usize) -> Self {
        let mut p = Self::ZERO;
        for i in 0..d {
            p.c[i] = (v % 5) as u8;
            v /= 5;
        }
        p.fix_deg();
        p
    }
}

pub fn poly5_to_string(p: &Poly5) -> String {
    if p.is_zero() {
        return "0".to_string();
    }
    let mut terms = Vec::new();
    for i in (0..=(p.deg as usize)).rev() {
        let ci = p.c[i];
        if ci == 0 { continue; }
        let s = match (ci, i) {
            (_, 0) => format!("{}", ci),
            (1, 1) => "x".to_string(),
            (_, 1) => format!("{}*x", ci),
            (1, _) => format!("x^{}", i),
            (_, _) => format!("{}*x^{}", ci, i),
        };
        terms.push(s);
    }
    terms.join(" + ")
}

fn poly5_divmod_wide(mut num: [u8; 144], mut ndeg: i32, b: &Poly5) -> (Poly5, Poly5) {
    assert!(!b.is_zero());
    let db = b.deg;
    let inv_lc = INV5[b.c[db as usize] as usize];
    let mut q = Poly5::ZERO;
    while ndeg >= db {
        let coeff = (num[ndeg as usize] * inv_lc) % 5;
        let sh = (ndeg - db) as usize;
        if sh < 72 {
            q.c[sh] = coeff;
        }
        for i in 0..=(db as usize) {
            let sub = (b.c[i] * coeff) % 5;
            num[i + sh] = (num[i + sh] + 5 - sub) % 5;
        }
        while ndeg >= 0 && num[ndeg as usize] == 0 {
            ndeg -= 1;
        }
    }
    q.fix_deg();
    let mut r = Poly5::ZERO;
    if ndeg >= 0 {
        for i in 0..=(ndeg as usize).min(71) {
            r.c[i] = num[i];
        }
        r.fix_deg();
    }
    (q, r)
}

pub fn poly5_divmod(a: &Poly5, b: &Poly5) -> (Poly5, Poly5) {
    let mut num = [0u8; 144];
    if a.deg >= 0 {
        for i in 0..=(a.deg as usize) {
            num[i] = a.c[i];
        }
    }
    poly5_divmod_wide(num, a.deg, b)
}

pub fn poly5_mod(a: &Poly5, b: &Poly5) -> Poly5 {
    poly5_divmod(a, b).1
}

pub fn poly5_mul(a: &Poly5, b: &Poly5) -> Poly5 {
    if a.is_zero() || b.is_zero() {
        return Poly5::ZERO;
    }
    let mut r = Poly5::ZERO;
    for i in 0..=(a.deg as usize) {
        let ai = a.c[i];
        if ai == 0 { continue; }
        for j in 0..=(b.deg as usize) {
            if i + j < 72 {
                r.c[i + j] = (r.c[i + j] + ai * b.c[j]) % 5;
            }
        }
    }
    r.fix_deg();
    r
}

pub fn poly5_mulmod(a: &Poly5, b: &Poly5, m: &Poly5) -> Poly5 {
    if a.is_zero() || b.is_zero() {
        return Poly5::ZERO;
    }
    let mut prod = [0u8; 144];
    for i in 0..=(a.deg as usize) {
        let ai = a.c[i];
        if ai == 0 { continue; }
        for j in 0..=(b.deg as usize) {
            prod[i + j] = (prod[i + j] + ai * b.c[j]) % 5;
        }
    }
    let mut ndeg = a.deg + b.deg;
    while ndeg >= 0 && prod[ndeg as usize] == 0 {
        ndeg -= 1;
    }
    poly5_divmod_wide(prod, ndeg, m).1
}

pub fn poly5_mulmod_xmlam(a: &Poly5, b: &Poly5, m: usize, lam: u8) -> Poly5 {
    if a.is_zero() || b.is_zero() {
        return Poly5::ZERO;
    }
    let mut r = Poly5::ZERO;
    for i in 0..=(a.deg as usize) {
        let ai = a.c[i];
        if ai == 0 { continue; }
        for j in 0..=(b.deg as usize) {
            let bj = b.c[j];
            if bj == 0 { continue; }
            let mut k = i + j;
            let mut v = (ai * bj) % 5;
            while k >= m {
                k -= m;
                v = (v * lam) % 5;
            }
            r.c[k] = (r.c[k] + v) % 5;
        }
    }
    r.fix_deg();
    r
}

pub fn poly5_powmod(mut base: Poly5, mut exp: u128, m: &Poly5) -> Poly5 {
    let mut res = Poly5::one();
    base = poly5_mod(&base, m);
    while exp > 0 {
        if (exp & 1) != 0 {
            res = poly5_mulmod(&res, &base, m);
        }
        base = poly5_mulmod(&base, &base, m);
        exp >>= 1;
    }
    res
}

pub fn poly5_gcd(mut a: Poly5, mut b: Poly5) -> Poly5 {
    while !b.is_zero() {
        let r = poly5_mod(&a, &b);
        a = b;
        b = r;
    }
    a.make_monic()
}

pub fn poly5_invmod(a: &Poly5, m: &Poly5) -> Poly5 {
    let mut r0 = *m;
    let mut r1 = poly5_mod(a, m);
    let mut t0 = Poly5::ZERO;
    let mut t1 = Poly5::one();
    while !r1.is_zero() {
        let (q, r2) = poly5_divmod(&r0, &r1);
        let t2 = t0.sub(&poly5_mul(&q, &t1));
        r0 = r1;
        r1 = r2;
        t0 = t1;
        t1 = t2;
    }
    assert_eq!(r0.deg, 0, "poly5_invmod: not invertible");
    let inv = INV5[r0.c[0] as usize];
    poly5_mod(&t0.scale(inv), m)
}

fn poly5_frob(a: &Poly5, m: &Poly5) -> Poly5 {
    poly5_powmod(*a, 5, m)
}

fn poly5_edf(f: Poly5, d: usize, rng: &mut u64) -> Vec<Poly5> {
    if (f.deg as usize) == d {
        return vec![f.make_monic()];
    }
    let exp: u128 = (5u128.pow(d as u32) - 1) / 2;
    let mut stack = vec![f.make_monic()];
    let mut out = Vec::new();
    while let Some(cur) = stack.pop() {
        if (cur.deg as usize) == d {
            out.push(cur);
            continue;
        }
        loop {
            let mut r = Poly5::ZERO;
            for i in 0..(cur.deg as usize) {
                *rng ^= *rng << 13;
                *rng ^= *rng >> 7;
                *rng ^= *rng << 17;
                r.c[i] = (*rng % 5) as u8;
            }
            r.fix_deg();
            if r.deg < 1 { continue; }
            let g1 = poly5_gcd(r, cur);
            if g1.deg > 0 && g1.deg < cur.deg {
                let (q, _) = poly5_divmod(&cur, &g1);
                stack.push(g1.make_monic());
                stack.push(q.make_monic());
                break;
            }
            let h = poly5_powmod(r, exp, &cur).sub(&Poly5::one());
            let g2 = poly5_gcd(h, cur);
            if g2.deg > 0 && g2.deg < cur.deg {
                let (q, _) = poly5_divmod(&cur, &g2);
                stack.push(g2.make_monic());
                stack.push(q.make_monic());
                break;
            }
        }
    }
    out
}

pub fn factor5_xmlam(m: usize, lam: u8) -> Vec<Poly5> {
    assert!(m >= 2 && m <= 65 && m % 5 != 0);
    let lam = lam % 5;
    assert!(lam != 0);
    let mut f = Poly5::ZERO;
    f.c[m] = 1;
    f.c[0] = (5 - lam) % 5;
    f.deg = m as i32;

    let mut out = Vec::new();
    let mut cur = f;
    let mut x_pow = Poly5::x();
    let mut d = 1usize;
    let mut rng = 0x517CC1B727220A95u64 ^ ((m as u64) << 16) ^ (lam as u64);

    while cur.deg > 0 && 2 * d <= cur.deg as usize {
        x_pow = poly5_frob(&x_pow, &cur);
        let diff = x_pow.sub(&Poly5::x());
        let g = poly5_gcd(diff, cur);
        if g.deg > 0 {
            let irreds = poly5_edf(g, d, &mut rng);
            for p in irreds {
                out.push(p);
            }
            let (q, _) = poly5_divmod(&cur, &g);
            cur = q.make_monic();
            x_pow = poly5_mod(&x_pow, &cur);
        }
        d += 1;
    }
    if cur.deg > 0 {
        out.push(cur.make_monic());
    }
    out.sort_by_key(|p| (p.deg, p.c));
    out
}

fn poly5_compose_xa(p: &Poly5, a: usize, m: usize, lam: u8) -> Poly5 {
    let mut r = Poly5::ZERO;
    for i in 0..=(p.deg as usize) {
        let ci = p.c[i];
        if ci == 0 { continue; }
        let e = i * a;
        let q = e / m;
        let rem = e % m;
        let mut mul = 1u8;
        for _ in 0..(q % 4) {
            mul = (mul * lam) % 5;
        }
        r.c[rem] = (r.c[rem] + ci * mul) % 5;
    }
    r.fix_deg();
    r
}

fn try_factor5_automorphism_perm(m: usize, lam: u8, factors: &[Poly5], a: usize) -> Option<Vec<usize>> {
    // Only x -> x^a preserves x^m - lam when lam^a == lam (mod 5), i.e., a == 1 mod ord(lam)
    let mut lam_a = 1u8;
    for _ in 0..(a % 4) {
        lam_a = (lam_a * lam) % 5;
    }
    if lam_a != lam {
        return None;
    }
    let mut perm = vec![0usize; factors.len()];
    let mut used = vec![false; factors.len()];
    for (i, p) in factors.iter().enumerate() {
        let comp = poly5_compose_xa(p, a, m, lam);
        let mut found = None;
        for (j, q) in factors.iter().enumerate() {
            if !used[j] && q.deg == p.deg && poly5_mod(&comp, q).is_zero() {
                found = Some(j);
                break;
            }
        }
        let j = found?;
        used[j] = true;
        perm[i] = j;
    }
    Some(perm)
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn unique_factor5_subsets(m: usize, lam: u8, factors: &[Poly5], target_k: usize) -> Vec<Vec<usize>> {
    let mut perms = Vec::new();
    for a in 1..m {
        if gcd(a, m) == 1 {
            if let Some(p) = try_factor5_automorphism_perm(m, lam, factors, a) {
                perms.push(p);
            }
        }
    }
    let degs: Vec<usize> = factors.iter().map(|p| p.deg as usize).collect();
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
                if m2 < canon { canon = m2; }
            }
            if seen.insert(canon) {
                let idxs: Vec<usize> = (0..degs.len()).filter(|&i| (canon >> i) & 1 != 0).collect();
                out.push(idxs);
            }
            return;
        }
        if idx == degs.len() || cur_k > target_k { return; }
        let rem: usize = degs[idx..].iter().sum();
        if cur_k + rem < target_k { return; }
        dfs(idx + 1, cur_k + degs[idx], target_k, mask | (1u64 << idx), degs, perms, seen, out);
        dfs(idx + 1, cur_k, target_k, mask, degs, perms, seen, out);
    }
    if factors.len() <= 63 {
        dfs(0, 0, target_k, 0, &degs, &perms, &mut seen, &mut out);
    }
    out
}

/// Fast stack-allocated GF(5) codeword up to n <= 136!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Word136x5 {
    pub v: [u8; 136],
}

impl Default for Word136x5 {
    fn default() -> Self {
        Self { v: [0u8; 136] }
    }
}

impl Word136x5 {
    #[inline(always)]
    pub fn add(&self, o: &Self) -> Self {
        let mut r = [0u8; 136];
        for i in 0..136 {
            let s = self.v[i] + o.v[i];
            r[i] = if s >= 5 { s - 5 } else { s };
        }
        Self { v: r }
    }

    #[inline(always)]
    pub fn scale(&self, a: u8) -> Self {
        let mut r = [0u8; 136];
        for i in 0..136 {
            r[i] = (self.v[i] * a) % 5;
        }
        Self { v: r }
    }

    #[inline(always)]
    pub fn weight(&self) -> u32 {
        let mut w = 0u32;
        for i in 0..136 {
            w += (self.v[i] != 0) as u32;
        }
        w
    }
}

pub fn gf5_rank(rows: &[Word136x5], n: usize) -> usize {
    let mut mat = rows.to_vec();
    let k = mat.len();
    let mut r = 0usize;
    for col in 0..n {
        let mut piv = None;
        for i in r..k {
            if mat[i].v[col] != 0 {
                piv = Some(i);
                break;
            }
        }
        if let Some(p) = piv {
            mat.swap(r, p);
            let inv = INV5[mat[r].v[col] as usize];
            if inv != 1 {
                mat[r] = mat[r].scale(inv);
            }
            let prow = mat[r];
            for i in (r + 1)..k {
                let ci = mat[i].v[col];
                if ci != 0 {
                    let mul = (5 - ci) % 5;
                    let sub = prow.scale(mul);
                    mat[i] = mat[i].add(&sub);
                }
            }
            r += 1;
            if r == k { break; }
        }
    }
    r
}

/// Parallel exact (5^k - 1) minimum distance & A_d verifier using projective 4x symmetry!
pub fn exact_min_distance_gf5(rows: &[Word136x5], n: usize) -> (u32, u64) {
    let k = rows.len();
    assert!(k >= 1 && k <= 11 && n <= 136);
    assert_eq!(gf5_rank(rows, n), k, "GF(5) matrix not full rank");

    // Precompute multiples 1*r, 2*r, 3*r, 4*r for each row
    let mut r_mul: Vec<[Word136x5; 5]> = Vec::with_capacity(k);
    for r in rows {
        let r2 = r.add(r);
        let r3 = r2.add(r);
        let r4 = r3.add(r);
        r_mul.push([Word136x5::default(), *r, r2, r3, r4]);
    }

    // Generate projective starting tasks: first nonzero coeff is 1!
    // Each task = (first_nz_row, start_idx, base_word)
    let mut tasks: Vec<(usize, Word136x5)> = Vec::new();
    for first in 0..k {
        let rem = k - 1 - first;
        if rem >= 3 {
            // Split 1 extra row (5x) or 2 extra rows (25x) for parallel balance
            if rem >= 7 {
                for c1 in 0..5 {
                    let w1 = r_mul[first][1].add(&r_mul[first + 1][c1]);
                    for c2 in 0..5 {
                        tasks.push((first + 3, w1.add(&r_mul[first + 2][c2])));
                    }
                }
            } else {
                for c1 in 0..5 {
                    tasks.push((first + 2, r_mul[first][1].add(&r_mul[first + 1][c1])));
                }
            }
        } else {
            tasks.push((first + 1, r_mul[first][1]));
        }
    }

    fn dfs(idx: usize, cur: Word136x5, r_mul: &[[Word136x5; 5]], hist: &mut [u64]) {
        if idx == r_mul.len() {
            hist[cur.weight() as usize] += 1;
            return;
        }
        let rm = &r_mul[idx];
        dfs(idx + 1, cur, r_mul, hist);
        dfs(idx + 1, cur.add(&rm[1]), r_mul, hist);
        dfs(idx + 1, cur.add(&rm[2]), r_mul, hist);
        dfs(idx + 1, cur.add(&rm[3]), r_mul, hist);
        dfs(idx + 1, cur.add(&rm[4]), r_mul, hist);
    }

    let n_threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4).min(tasks.len().max(1));
    let mut total_hist = vec![0u64; n + 1];
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        let chunk = (tasks.len() + n_threads - 1) / n_threads;
        for ch in tasks.chunks(chunk.max(1)) {
            let rm_ref = &r_mul;
            handles.push(s.spawn(move || {
                let mut h = vec![0u64; n + 1];
                for &(start_idx, base) in ch {
                    dfs(start_idx, base, rm_ref, &mut h);
                }
                h
            }));
        }
        for h in handles {
            let sub = h.join().unwrap();
            for i in 0..=n {
                total_hist[i] += sub[i];
            }
        }
    });

    for w in 1..=n {
        if total_hist[w] > 0 {
            return (w as u32, total_hist[w] * 4);
        }
    }
    (0, 0)
}

pub fn build_qt_generator_matrix_gf5(
    m: usize,
    lam: u8,
    h: &Poly5,
    fs: &[Poly5],
    h_ext: Option<&Poly5>,
    tail_vecs: &[u32],
) -> (Vec<Word136x5>, usize) {
    let k = h.deg as usize;
    let l = fs.len();
    let n0 = m * l;
    let n = n0 + tail_vecs.len();
    assert!(n <= 136);
    let mut xm_lam = Poly5::ZERO;
    xm_lam.c[m] = 1;
    xm_lam.c[0] = (5 - lam) % 5;
    xm_lam.deg = m as i32;
    let (g, rem) = poly5_divmod(&xm_lam, h);
    assert!(rem.is_zero(), "h does not divide x^m - lam over GF(5)");

    let mut rows = vec![Word136x5::default(); k];
    for r in 0..k {
        let mut xr = Poly5::ZERO;
        xr.c[r] = 1;
        xr.deg = r as i32;
        for (bi, fi) in fs.iter().enumerate() {
            let prod = poly5_mulmod_xmlam(&poly5_mulmod_xmlam(&xr, fi, m, lam), &g, m, lam);
            for j in 0..m {
                rows[r].v[bi * m + j] = prod.c[j];
            }
        }
    }

    if let Some(he) = h_ext {
        let r_ext = he.deg as usize;
        for r in 0..k {
            let mut xr = Poly5::ZERO;
            xr.c[r] = 1;
            xr.deg = r as i32;
            let rem_e = poly5_mod(&xr, he);
            for (ti, &tpack) in tail_vecs.iter().enumerate() {
                let mut dot = 0u8;
                let mut tp = tpack;
                for j in 0..r_ext {
                    let tj = (tp % 5) as u8;
                    tp /= 5;
                    dot = (dot + rem_e.c[j] * tj) % 5;
                }
                rows[r].v[n0 + ti] = dot;
            }
        }
    }
    (rows, n)
}

#[derive(Clone)]
struct FactorInfo5 {
    poly: Poly5,
    deg: usize,
    q: usize,
    stride: usize,
    x_mul: Vec<u16>,
    s2_mul: Vec<u16>,
    orbit_reps: Vec<u16>,
    orb_order: usize,
    mul_full: Vec<u16>,
    log_tbl: Vec<u16>,
    exp_tbl: Vec<u16>,
}

impl FactorInfo5 {
    fn new(poly: Poly5, stride: usize) -> Self {
        let deg = poly.deg as usize;
        assert!(deg >= 1 && deg <= 6, "GF(5) factor deg {} > 6", deg);
        let q = 5usize.pow(deg as u32);
        let p_monic = poly.make_monic();

        let mut x_mul = vec![0u16; q];
        let mut s2_mul = vec![0u16; q];
        for u in 0..q {
            let pu = Poly5::unpack(u, deg);
            x_mul[u] = poly5_mod(&pu.shl(1), &p_monic).pack(deg) as u16;
            s2_mul[u] = pu.scale(2).pack(deg) as u16;
        }

        // <2, x>-orbits (up to 4*m x reduction!)
        let mut seen = vec![false; q];
        let mut orbit_reps = Vec::new();
        let mut orb_order = 1usize;
        for u in 1..q {
            if !seen[u] {
                orbit_reps.push(u as u16);
                let mut stack = vec![u];
                seen[u] = true;
                let mut len = 0usize;
                while let Some(cur) = stack.pop() {
                    len += 1;
                    let nx = x_mul[cur] as usize;
                    if !seen[nx] { seen[nx] = true; stack.push(nx); }
                    let ns = s2_mul[cur] as usize;
                    if !seen[ns] { seen[ns] = true; stack.push(ns); }
                }
                if u == 1 { orb_order = len; }
            }
        }

        let mut fi = Self {
            poly: p_monic,
            deg,
            q,
            stride,
            x_mul,
            s2_mul,
            orbit_reps,
            orb_order,
            mul_full: Vec::new(),
            log_tbl: Vec::new(),
            exp_tbl: Vec::new(),
        };

        if q <= 125 {
            let mut mf = vec![0u16; q * q];
            for f in 0..q {
                let row = fi.build_mul_table(f as u16);
                mf[f * q..(f + 1) * q].copy_from_slice(&row);
            }
            fi.mul_full = mf;
        } else {
            let ord = q - 1;
            let mut pfacs = Vec::new();
            let mut rem = ord;
            let mut d = 2usize;
            while d * d <= rem {
                if rem % d == 0 {
                    pfacs.push(d);
                    while rem % d == 0 { rem /= d; }
                }
                d += 1;
            }
            if rem > 1 { pfacs.push(rem); }
            let mut prim = Poly5::ZERO;
            for cand in 2..q {
                let c = Poly5::unpack(cand, deg);
                let mut ok = true;
                for &pf in &pfacs {
                    if poly5_powmod(c, (ord / pf) as u128, &p_monic) == Poly5::one() {
                        ok = false;
                        break;
                    }
                }
                if ok { prim = c; break; }
            }
            assert!(!prim.is_zero());
            let mut log_tbl = vec![0u16; q];
            let mut exp_tbl = vec![0u16; 2 * ord];
            let mut cur = Poly5::one();
            for e in 0..ord {
                let v = cur.pack(deg) as u16;
                log_tbl[v as usize] = e as u16;
                exp_tbl[e] = v;
                exp_tbl[e + ord] = v;
                cur = poly5_mulmod(&cur, &prim, &p_monic);
            }
            fi.log_tbl = log_tbl;
            fi.exp_tbl = exp_tbl;
        }
        fi
    }

    fn build_mul_table(&self, f: u16) -> Vec<u16> {
        let mut tbl = vec![0u16; self.q];
        if f == 0 { return tbl; }
        let pf = Poly5::unpack(f as usize, self.deg);
        let mut basis = [Poly5::ZERO; 6];
        let mut cur = pf;
        for b in 0..self.deg {
            basis[b] = cur;
            cur = poly5_mod(&cur.shl(1), &self.poly);
        }
        let mut polys = vec![Poly5::ZERO; self.q];
        let mut step = 1usize;
        for b in 0..self.deg {
            let pb = basis[b];
            let pb2 = pb.scale(2);
            let pb3 = pb.scale(3);
            let pb4 = pb.scale(4);
            for prev in 0..step {
                let p0 = polys[prev];
                polys[prev + step] = p0.add(&pb);
                polys[prev + 2 * step] = p0.add(&pb2);
                polys[prev + 3 * step] = p0.add(&pb3);
                polys[prev + 4 * step] = p0.add(&pb4);
            }
            step *= 5;
        }
        for u in 1..self.q {
            tbl[u] = polys[u].pack(self.deg) as u16;
        }
        tbl
    }

    #[inline(always)]
    fn mul_scalar(&self, a: u16, b: u16) -> u16 {
        if !self.mul_full.is_empty() {
            unsafe { *self.mul_full.get_unchecked((b as usize) * self.q + (a as usize)) }
        } else {
            if a == 0 || b == 0 { return 0; }
            unsafe {
                let la = *self.log_tbl.get_unchecked(a as usize) as usize;
                let lb = *self.log_tbl.get_unchecked(b as usize) as usize;
                *self.exp_tbl.get_unchecked(la + lb)
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn min_sum2_avx512_5(r1: *const u8, r2p: *const u8, len: usize, min_sub_d: u8) -> u8 {
    use std::arch::x86_64::*;
    let vthresh = _mm512_set1_epi8(min_sub_d as i8);
    let mut vmin = _mm512_set1_epi8(-1i8);
    let mut i = 0usize;
    while i + 64 <= len {
        let a = _mm512_loadu_si512(r1.add(i) as *const __m512i);
        let b = _mm512_loadu_si512(r2p.add(i) as *const __m512i);
        let s = _mm512_adds_epu8(a, b);
        if _mm512_cmplt_epu8_mask(s, vthresh) != 0 { return 0; }
        vmin = _mm512_min_epu8(vmin, s);
        i += 64;
    }
    let lo256 = _mm512_castsi512_si256(vmin);
    let hi256 = _mm512_extracti64x4_epi64(vmin, 1);
    let m256 = _mm256_min_epu8(lo256, hi256);
    let lo128 = _mm256_castsi256_si128(m256);
    let hi128 = _mm256_extracti128_si256(m256, 1);
    let mut m128 = _mm_min_epu8(lo128, hi128);
    m128 = _mm_min_epu8(m128, _mm_srli_si128(m128, 8));
    m128 = _mm_min_epu8(m128, _mm_srli_si128(m128, 4));
    m128 = _mm_min_epu8(m128, _mm_srli_si128(m128, 2));
    m128 = _mm_min_epu8(m128, _mm_srli_si128(m128, 1));
    let mut best = (_mm_cvtsi128_si32(m128) & 0xFF) as u8;
    while i < len {
        let wt = (*r1.add(i)).saturating_add(*r2p.add(i));
        if wt < min_sub_d { return 0; }
        if wt < best { best = wt; }
        i += 1;
    }
    best
}

#[inline(always)]
fn min_sum2_row5(r1: &[u8], r2p: &[u8], min_sub_d: u8, avx: bool) -> u8 {
    let len = r1.len();
    #[cfg(target_arch = "x86_64")]
    {
        if avx && len >= 64 {
            return unsafe { min_sum2_avx512_5(r1.as_ptr(), r2p.as_ptr(), len, min_sub_d) };
        }
    }
    let mut best = 255u8;
    for u in 0..len {
        let wt = unsafe { (*r1.get_unchecked(u)).saturating_add(*r2p.get_unchecked(u)) };
        if wt < min_sub_d { return 0; }
        if wt < best { best = wt; }
    }
    best
}

struct CrtQcContext5 {
    m: usize,
    lam: u8,
    h: Poly5,
    k: usize,
    factors: Vec<FactorInfo5>,
    ext_count: usize,
    r_ext: usize,
    h_ext: Poly5,
    k_core: usize,
    sub_len: usize,
    idempotents: Vec<Poly5>,
    weights: Vec<u8>,
    sidx_to_rpoly: Vec<usize>,
    ext_orbits: Vec<Vec<usize>>,
    piv_idx: usize,
    core_outer_list: Vec<(usize, Vec<u16>)>,
    strata: Vec<Vec<(usize, Vec<u16>)>>,
    has_avx512: bool,
}

impl CrtQcContext5 {
    fn new(m: usize, lam: u8, ext_polys: &[Poly5], core_polys_in: &[Poly5]) -> Self {
        let mut core_polys = core_polys_in.to_vec();
        if core_polys.len() >= 2 {
            let infos: Vec<(usize, usize, usize)> = core_polys
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let fi = FactorInfo5::new(*p, 0);
                    (i, fi.deg, fi.orb_order)
                })
                .collect();
            let last_pick = infos
                .iter()
                .min_by_key(|&&(_, d, ord)| {
                    let in_sweet = if d >= 3 && d <= 5 { 0usize } else { 1usize };
                    (in_sweet, ord, std::cmp::Reverse(d))
                })
                .unwrap()
                .0;
            let last_p = core_polys.remove(last_pick);
            core_polys.sort_by_key(|p| {
                let fi = FactorInfo5::new(*p, 0);
                std::cmp::Reverse((fi.orb_order, fi.deg))
            });
            core_polys.push(last_p);
        }

        let ext_count = ext_polys.len();
        let all_polys: Vec<Poly5> = ext_polys.iter().chain(core_polys.iter()).copied().collect();
        let n_fac = all_polys.len();

        let mut h = Poly5::one();
        for p in &all_polys {
            h = poly5_mul(&h, p);
        }
        let k = h.deg as usize;
        assert!(k <= 11, "GF(5) CRT k={} > 11", k);

        let mut h_ext = Poly5::one();
        for p in ext_polys {
            h_ext = poly5_mul(&h_ext, p);
        }
        let r_ext = h_ext.deg as usize;
        let k_core = k - r_ext;
        let sub_len = 5usize.pow(k_core as u32);
        let total_len = 5usize.pow(k as u32);

        let mut strides = vec![0usize; n_fac];
        let mut cur_stride = 1usize;
        for i in (ext_count..n_fac).rev() {
            strides[i] = cur_stride;
            cur_stride *= 5usize.pow(all_polys[i].deg as u32);
        }
        assert_eq!(cur_stride, sub_len);
        for i in (0..ext_count).rev() {
            strides[i] = cur_stride;
            cur_stride *= 5usize.pow(all_polys[i].deg as u32);
        }
        assert_eq!(cur_stride, total_len);

        let factors: Vec<FactorInfo5> = all_polys
            .iter()
            .enumerate()
            .map(|(i, &p)| FactorInfo5::new(p, strides[i]))
            .collect();

        let mut idempotents = Vec::with_capacity(n_fac);
        for i in 0..n_fac {
            let (q, rem) = poly5_divmod(&h, &factors[i].poly);
            assert!(rem.is_zero());
            let inv = poly5_invmod(&q, &factors[i].poly);
            idempotents.push(poly5_mod(&poly5_mul(&q, &inv), &h));
        }

        let mut xm_lam = Poly5::ZERO;
        xm_lam.c[m] = 1;
        xm_lam.c[0] = (5 - lam) % 5;
        xm_lam.deg = m as i32;
        let (g, rem) = poly5_divmod(&xm_lam, &h);
        assert!(rem.is_zero());

        let mut basis_cws: Vec<Word136x5> = Vec::with_capacity(k);
        for i in (0..n_fac).rev() {
            let d = factors[i].deg;
            let idem = idempotents[i];
            for b in 0..d {
                let mut xb = Poly5::ZERO;
                xb.c[b] = 1;
                xb.deg = b as i32;
                let u_poly = poly5_mulmod(&xb, &idem, &h);
                let cw_poly = poly5_mulmod_xmlam(&u_poly, &g, m, lam);
                let mut w = Word136x5::default();
                for j in 0..m {
                    w.v[j] = cw_poly.c[j];
                }
                basis_cws.push(w);
            }
        }
        assert_eq!(basis_cws.len(), k);

        // Build full 5^k weight table!
        let mut weights = vec![0u8; total_len];
        let mut step = 1usize;
        let mut cws = vec![Word136x5::default(); total_len];
        for b in 0..k {
            let r1 = basis_cws[b];
            let r2 = r1.add(&r1);
            let r3 = r2.add(&r1);
            let r4 = r3.add(&r1);
            for prev in 0..step {
                let c0 = cws[prev];
                cws[prev + step] = c0.add(&r1);
                cws[prev + 2 * step] = c0.add(&r2);
                cws[prev + 3 * step] = c0.add(&r3);
                cws[prev + 4 * step] = c0.add(&r4);
            }
            step *= 5;
        }
        for i in 0..total_len {
            weights[i] = cws[i].weight() as u8;
        }
        drop(cws);

        let ext_size = 5usize.pow(r_ext as u32);
        let mut sidx_to_rpoly = vec![0usize; ext_size];
        if r_ext > 0 {
            let mut ext_idems = Vec::with_capacity(ext_count);
            for i in 0..ext_count {
                let (q, _) = poly5_divmod(&h_ext, &factors[i].poly);
                let inv = poly5_invmod(&q, &factors[i].poly);
                ext_idems.push(poly5_mod(&poly5_mul(&q, &inv), &h_ext));
            }
            for sidx in 0..ext_size {
                let mut poly = Poly5::ZERO;
                let mut rem_s = sidx;
                for i in (0..ext_count).rev() {
                    let ui = rem_s % factors[i].q;
                    rem_s /= factors[i].q;
                    let up = Poly5::unpack(ui, factors[i].deg);
                    poly = poly.add(&poly5_mulmod(&up, &ext_idems[i], &h_ext));
                }
                sidx_to_rpoly[sidx] = poly5_mod(&poly, &h_ext).pack(r_ext);
            }
        }

        let mut ext_orbits = Vec::new();
        if ext_size > 1 {
            let mut seen = vec![false; ext_size];
            seen[0] = true;
            ext_orbits.push(vec![0]);
            for s in 1..ext_size {
                if !seen[s] {
                    let mut orb = Vec::new();
                    let mut stack = vec![s];
                    seen[s] = true;
                    while let Some(cur) = stack.pop() {
                        orb.push(cur);
                        let mut nx = 0usize;
                        let mut ns = 0usize;
                        let mut rem_c = cur;
                        for i in (0..ext_count).rev() {
                            let ui = rem_c % factors[i].q;
                            rem_c /= factors[i].q;
                            let fac_stride = factors[i].stride / sub_len;
                            nx += (factors[i].x_mul[ui] as usize) * fac_stride;
                            ns += (factors[i].s2_mul[ui] as usize) * fac_stride;
                        }
                        if !seen[nx] { seen[nx] = true; stack.push(nx); }
                        if !seen[ns] { seen[ns] = true; stack.push(ns); }
                    }
                    ext_orbits.push(orb);
                }
            }
        } else {
            ext_orbits.push(vec![0]);
        }

        let piv_idx = ext_count;
        let outer_start = ext_count;
        let outer_end = n_fac - 1;
        let n_outer = outer_end - outer_start;

        let mut core_outer_list: Vec<(usize, Vec<u16>)> = Vec::new();
        core_outer_list.push((0, vec![0; n_outer]));
        for nz_j in 0..n_outer {
            let fi_nz = &factors[outer_start + nz_j];
            let mut sub_tuples: Vec<(usize, Vec<u16>)> = vec![(0, vec![0; n_outer])];
            for j in nz_j..n_outer {
                let fj = &factors[outer_start + j];
                let mut next_tuples = Vec::new();
                if j == nz_j {
                    for &rep in &fi_nz.orbit_reps {
                        for (pc, tup) in &sub_tuples {
                            let mut t2 = tup.clone();
                            t2[j] = rep;
                            next_tuples.push((*pc + (rep as usize) * fj.stride, t2));
                        }
                    }
                } else {
                    for u in 0..fj.q {
                        for (pc, tup) in &sub_tuples {
                            let mut t2 = tup.clone();
                            t2[j] = u as u16;
                            next_tuples.push((*pc + u * fj.stride, t2));
                        }
                    }
                }
                sub_tuples = next_tuples;
            }
            core_outer_list.extend(sub_tuples);
        }

        let mut strata: Vec<Vec<(usize, Vec<u16>)>> = Vec::with_capacity(n_outer);
        for depth in 0..n_outer {
            let active_fi = n_fac - 2 - depth;
            let f_act = &factors[active_fi];
            let mut list: Vec<(usize, Vec<u16>)> = Vec::new();
            for &rep in &f_act.orbit_reps {
                let mut cur_list = vec![((rep as usize) * f_act.stride, vec![rep])];
                for fi_idx in (active_fi + 1)..(n_fac - 1) {
                    let f_in = &factors[fi_idx];
                    let mut nxt = Vec::with_capacity(cur_list.len() * f_in.q);
                    for (pc, tup) in &cur_list {
                        for u in 0..f_in.q {
                            let mut t2 = tup.clone();
                            t2.push(u as u16);
                            nxt.push((*pc + u * f_in.stride, t2));
                        }
                    }
                    cur_list = nxt;
                }
                list.extend(cur_list);
            }
            strata.push(list);
        }

        #[cfg(target_arch = "x86_64")]
        let has_avx512 = std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw");
        #[cfg(not(target_arch = "x86_64"))]
        let has_avx512 = false;

        Self {
            m, lam, h, k, factors, ext_count, r_ext, h_ext, k_core, sub_len,
            idempotents, weights, sidx_to_rpoly, ext_orbits, piv_idx,
            core_outer_list, strata, has_avx512,
        }
    }

    fn permute_sub_weights(&self, perm_last: &[u16], out_buf: &mut [u8]) {
        let q_last = self.factors[self.factors.len() - 1].q;
        let w = &self.weights;
        let mut base = 0usize;
        while base < self.sub_len {
            let src = &w[base..base + q_last];
            let out = &mut out_buf[base..base + q_last];
            for u in 0..q_last {
                unsafe { *out.get_unchecked_mut(u) = *src.get_unchecked(*perm_last.get_unchecked(u) as usize); }
            }
            base += q_last;
        }
    }

    #[inline(always)]
    fn eval_last_factor_only(&self, perm_last: &[u16], min_sub_d: u8) -> u8 {
        let last_fi = &self.factors[self.factors.len() - 1];
        let w = &self.weights;
        let mut d = 255u8;
        for &u in &last_fi.orbit_reps {
            let uu = u as usize;
            let wt = unsafe { *w.get_unchecked(uu) + *w.get_unchecked(*perm_last.get_unchecked(uu) as usize) };
            if wt < min_sub_d { return 0; }
            if wt < d { d = wt; }
        }
        d
    }

    #[inline(always)]
    fn eval_stratum_permuted(&self, depth: usize, f2_crt: &[u16], w_sub_perm: &[u8], min_sub_d: u8) -> u8 {
        let n_fac = self.factors.len();
        let q_last = self.factors[n_fac - 1].q;
        let active_fi = n_fac - 2 - depth;
        let w = &self.weights;
        let avx = self.has_avx512;
        let mut d_min = 255u8;
        for &(pc1, ref u_vals) in &self.strata[depth] {
            let mut pc2 = 0usize;
            for (j, fi_idx) in (active_fi..(n_fac - 1)).enumerate() {
                let prod = self.factors[fi_idx].mul_scalar(u_vals[j], f2_crt[fi_idx]);
                pc2 += (prod as usize) * self.factors[fi_idx].stride;
            }
            let wt = min_sum2_row5(&w[pc1..pc1 + q_last], &w_sub_perm[pc2..pc2 + q_last], min_sub_d, avx);
            if wt < min_sub_d { return 0; }
            if wt < d_min { d_min = wt; }
        }
        d_min
    }

    #[inline]
    fn eval_index2_ext_only(&self, f2_crt: &[u16], perm_last: &[u16], d_sub: u8, abort_any: u8) -> Option<Vec<u8>> {
        let ext_size = 5usize.pow(self.r_ext as u32);
        if ext_size == 1 { return Some(vec![d_sub]); }
        let n_fac = self.factors.len();
        let last_fi = &self.factors[n_fac - 1];
        let q_last = last_fi.q;
        let w = &self.weights;
        let outer_start = self.ext_count;
        let outer_end = n_fac - 1;

        let mut core_pairs = Vec::with_capacity(self.core_outer_list.len());
        for &(pc1, ref u_tup) in &self.core_outer_list {
            let mut pc2 = 0usize;
            for (j, fi_idx) in (outer_start..outer_end).enumerate() {
                let prod = self.factors[fi_idx].mul_scalar(u_tup[j], f2_crt[fi_idx]);
                pc2 += (prod as usize) * self.factors[fi_idx].stride;
            }
            core_pairs.push((pc1, pc2));
        }

        let mut w_sidx = vec![255u8; ext_size];
        w_sidx[0] = d_sub;
        for sidx in 1..ext_size {
            let s_base1 = sidx * self.sub_len;
            let mut s_base2 = 0usize;
            let mut rem = sidx;
            for i in (0..self.ext_count).rev() {
                let ui = (rem % self.factors[i].q) as u16;
                rem /= self.factors[i].q;
                let prod = self.factors[i].mul_scalar(ui, f2_crt[i]);
                s_base2 += (prod as usize) * self.factors[i].stride;
            }
            let mut min_w = 255u8;
            for &(pc1, pc2) in &core_pairs {
                let r1 = &w[s_base1 + pc1..s_base1 + pc1 + q_last];
                let r2 = &w[s_base2 + pc2..s_base2 + pc2 + q_last];
                if pc1 == 0 {
                    let w0 = unsafe { *r1.get_unchecked(0) + *r2.get_unchecked(0) };
                    if w0 < min_w { min_w = w0; }
                    for &u in &last_fi.orbit_reps {
                        let uu = u as usize;
                        let wt = unsafe { *r1.get_unchecked(uu) + *r2.get_unchecked(*perm_last.get_unchecked(uu) as usize) };
                        if wt < min_w { min_w = wt; }
                    }
                } else {
                    for u in 0..q_last {
                        let wt = unsafe { *r1.get_unchecked(u) + *r2.get_unchecked(*perm_last.get_unchecked(u) as usize) };
                        if wt < min_w { min_w = wt; }
                    }
                }
                if min_w < abort_any { return None; }
            }
            w_sidx[sidx] = min_w;
        }

        let mut w_rpoly = vec![255u8; ext_size];
        for orb in &self.ext_orbits {
            let mut mval = 255u8;
            for &s in orb { if w_sidx[s] < mval { mval = w_sidx[s]; } }
            for &s in orb { w_rpoly[self.sidx_to_rpoly[s]] = mval; }
        }
        Some(w_rpoly)
    }

    fn crt_to_poly(&self, f_crt: &[u16]) -> Poly5 {
        let mut poly = Poly5::ZERO;
        for (i, &fi) in f_crt.iter().enumerate() {
            let fp = Poly5::unpack(fi as usize, self.factors[i].deg);
            poly = poly.add(&poly5_mulmod(&fp, &self.idempotents[i], &self.h));
        }
        poly5_mod(&poly, &self.h)
    }
}

/// Exact GF(5) Construction X tail solver for r_ext = 1 or 2!
/// Over GF(5), r_ext=1 has 1 projective functional, r_ext=2 has 6 projective functionals.
fn solve_tail5(r_ext: usize, def: &[u32], max_t: usize) -> Option<Vec<u32>> {
    if r_ext == 0 { return Some(Vec::new()); }
    if r_ext == 1 {
        let mut dmax = 0u32;
        for s in 1..5 { dmax = dmax.max(def[s]); }
        if (dmax as usize) <= max_t {
            return Some(vec![1u32; dmax as usize]);
        }
        return None;
    }
    if r_ext == 2 {
        // 6 projective points in PG(1, 5): (1, 0), (0, 1), (1, 1), (1, 2), (1, 3), (1, 4)
        let pts: [(u8, u8, u32); 6] = [
            (1, 0, 1), (0, 1, 5), (1, 1, 6), (1, 2, 11), (1, 3, 16), (1, 4, 21),
        ];
        // Build 6 projective cosets and their max deficits
        let mut p_def = [0u32; 6];
        for (pi, &(a, b, _)) in pts.iter().enumerate() {
            let mut mx = 0u32;
            for c in 1..5u8 {
                let s = ((a * c) % 5) as usize + 5 * (((b * c) % 5) as usize);
                mx = mx.max(def[s]);
            }
            p_def[pi] = mx;
        }
        let max_d = *p_def.iter().max().unwrap_or(&0) as usize;
        if max_d == 0 { return Some(Vec::new()); }
        // Each column v_j = (x, y) hits 5 of the 6 projective cosets (misses only the 1 orthogonal coset!)
        // Wait: if we pick multiset counts c_0..c_5 >= 0 with sum = t, then coset i gets sum_{j != opp(i)} c_j = t - c_{opp(i)} >= p_def[i]
        // ==> c_{opp(i)} <= t - p_def[i]!
        // Exact closed-form minimum t!
        // We need sum_i c_i = t and 0 <= c_i <= t - p_def[opp(i)] for all i = 0..5.
        // Feasible iff t >= max_i p_def[i] AND sum_i (t - p_def[i]) >= t <=> 5*t >= sum_i p_def[i]!
        let sum_def: usize = p_def.iter().map(|&x| x as usize).sum();
        let t_min = max_d.max((sum_def + 4) / 5);
        if t_min > max_t {
            return None;
        }
        // Construct exact solution of length t_min!
        // For each functional (u0, u1) = pts[j], find which coset i is orthogonal: a*u0 + b*u1 = 0 mod 5.
        let mut opp = [0usize; 6];
        for j in 0..6 {
            let (u0, u1, _) = pts[j];
            for i in 0..6 {
                let (a, b, _) = pts[i];
                if (a * u0 + b * u1) % 5 == 0 {
                    opp[j] = i;
                    break;
                }
            }
        }
        let mut tail = Vec::with_capacity(t_min);
        let mut rem = t_min;
        for j in 0..6 {
            let cap = t_min - (p_def[opp[j]] as usize);
            let take = cap.min(rem);
            for _ in 0..take {
                tail.push(pts[j].2);
            }
            rem -= take;
        }
        assert_eq!(rem, 0);
        return Some(tail);
    }
    None
}

#[derive(Clone)]
pub struct VerifiedCode5 {
    pub n: usize,
    pub k: usize,
    pub d: u32,
    pub ad: u64,
    pub prev_live: u32,
    pub rows: Vec<Word136x5>,
    pub provenance: String,
}

fn register_verified5(
    rows: Vec<Word136x5>,
    n: usize,
    provenance: String,
    tables: &GenericTables,
    records: &Mutex<HashMap<(usize, usize), VerifiedCode5>>,
) -> Option<(u32, u64)> {
    let k = rows.len();
    if n > 130 || k == 0 || k > 11 { return None; }
    if gf5_rank(&rows, n) != k { return None; }
    let (d, ad) = exact_min_distance_gf5(&rows, n);
    if !tables.beats(n, k, d) { return None; }
    let mut map = records.lock().unwrap();
    let better = map.get(&(n, k)).map_or(true, |p| d > p.d || (d == p.d && ad < p.ad));
    if better {
        let prev_live = tables.live_lb[n][k];
        let tag = if map.contains_key(&(n, k)) { "GF5 IMPROVED" } else { "GF5 RECORD  " };
        println!(
            "*** {} *** [{:3}, {:2}, {:3}]_5 (A_d={:7}) | live {:3} (+{}) | {}",
            tag, n, k, d, ad, prev_live, d - prev_live, provenance
        );
        let _ = std::io::stdout().flush();
        map.insert((n, k), VerifiedCode5 { n, k, d, ad, prev_live, rows, provenance });
        return Some((d, ad));
    }
    None
}

fn eval_surviving_core5(
    ctx: &CrtQcContext5,
    f2_crt: &mut [u16],
    perm_last: &[u16],
    d_sub: u8,
    ext_tuples: &[Vec<u16>],
    abort_any: u8,
    max_tail_budget: usize,
    tables: &GenericTables,
    records: &Mutex<HashMap<(usize, usize), VerifiedCode5>>,
) {
    let m = ctx.m;
    let lam = ctx.lam;
    let k = ctx.k;
    let n0 = 2 * m;
    let base_live = tables.live_lb[n0][k];
    let tag = if lam == 1 { "GF5-QC" } else { "GF5-QT" };

    if ctx.ext_count == 0 {
        let d_pure = d_sub as u32;
        if tables.beats(n0, k, d_pure) {
            let f2_poly = ctx.crt_to_poly(f2_crt);
            let (rows, n) = build_qt_generator_matrix_gf5(m, lam, &ctx.h, &[Poly5::one(), f2_poly], None, &[]);
            let prov = format!(
                "{} m={} lam={} k={} h={} f2={}",
                tag, m, lam, k, poly5_to_string(&ctx.h), poly5_to_string(&f2_poly)
            );
            register_verified5(rows, n, prov, tables, records);
        }
        return;
    }

    let ext_size = 5usize.pow(ctx.r_ext as u32);
    let mut def = vec![0u32; ext_size];
    for et in ext_tuples {
        for i in 0..ctx.ext_count { f2_crt[i] = et[i]; }
        let w_rpoly = match ctx.eval_index2_ext_only(f2_crt, perm_last, d_sub, abort_any) {
            Some(w) => w,
            None => continue,
        };
        let d_sub_ex = w_rpoly[0] as u32;
        let d_pure = *w_rpoly.iter().min().unwrap() as u32;
        if tables.beats(n0, k, d_pure) {
            let f2_poly = ctx.crt_to_poly(f2_crt);
            let (rows, n) = build_qt_generator_matrix_gf5(m, lam, &ctx.h, &[Poly5::one(), f2_poly], None, &[]);
            let prov = format!(
                "{} m={} lam={} k={} h={} f2={}",
                tag, m, lam, k, poly5_to_string(&ctx.h), poly5_to_string(&f2_poly)
            );
            register_verified5(rows, n, prov, tables, records);
        }
        if d_sub_ex > base_live {
            for d_target in (base_live + 1)..=d_sub_ex {
                let max_n = tables.max_winning_n(k, d_target).min(130).min(n0 + max_tail_budget);
                if max_n <= n0 { continue; }
                let max_t = max_n - n0;
                for si in 1..ext_size {
                    def[si] = d_target.saturating_sub(w_rpoly[si] as u32);
                }
                if let Some(tail) = solve_tail5(ctx.r_ext, &def, max_t) {
                    let n_tot = n0 + tail.len();
                    if tables.beats(n_tot, k, d_target) {
                        let f2_poly = ctx.crt_to_poly(f2_crt);
                        let (rows, n) = build_qt_generator_matrix_gf5(
                            m, lam, &ctx.h, &[Poly5::one(), f2_poly], Some(&ctx.h_ext), &tail,
                        );
                        let prov = format!(
                            "{}+X m={} lam={} k={} r_ext={} tail={} h={} h_ext={} f2={} tail_vecs={:?}",
                            tag, m, lam, k, ctx.r_ext, tail.len(),
                            poly5_to_string(&ctx.h), poly5_to_string(&ctx.h_ext), poly5_to_string(&f2_poly), tail
                        );
                        register_verified5(rows, n, prov, tables, records);
                    }
                }
            }
        }
    }
}

fn search_gf5_index2(
    ctx: &CrtQcContext5,
    tables: &GenericTables,
    records: &Mutex<HashMap<(usize, usize), VerifiedCode5>>,
    max_tail_budget: usize,
    time_cap_ms: u64,
) -> bool {
    let n0 = 2 * ctx.m;
    let k = ctx.k;
    if n0 > 130 { return true; }
    let base_live = tables.live_lb[n0][k];
    if base_live == 0 { return true; }
    let min_sub_d_u32 = base_live + 1;
    if tables.max_winning_n(k, min_sub_d_u32) < n0 { return true; }
    let min_sub_d = min_sub_d_u32 as u8;
    let abort_any: u8 = if ctx.r_ext == 0 {
        min_sub_d
    } else {
        min_sub_d_u32.saturating_sub(max_tail_budget as u32) as u8
    };

    let n_fac = ctx.factors.len();
    let n_core = n_fac - ctx.ext_count;
    let n_outer = n_core - 1;
    let last_idx = n_fac - 1;

    let mut ext_tuples: Vec<Vec<u16>> = vec![vec![0u16; ctx.ext_count]];
    for i in 0..ctx.ext_count {
        let q = ctx.factors[i].q;
        let mut nxt = Vec::with_capacity(ext_tuples.len() * q);
        for t in &ext_tuples {
            for v in 0..q {
                let mut t2 = t.clone();
                t2[i] = v as u16;
                nxt.push(t2);
            }
        }
        ext_tuples = nxt;
    }

    let mut valid_per_core: Vec<Vec<u16>> = Vec::with_capacity(n_core);
    for local_i in 0..n_core {
        let fi_idx = ctx.ext_count + local_i;
        let fi = &ctx.factors[fi_idx];
        let stride = fi.stride;
        let mut vals = Vec::new();
        let cands: Vec<u16> = if fi_idx == ctx.piv_idx {
            fi.orbit_reps.clone()
        } else {
            (0..fi.q as u16).collect()
        };
        for fv in cands {
            if fi_idx != ctx.piv_idx && fv == 0 && fi.q > 1 {
                let mut ok0 = true;
                for &u in &fi.orbit_reps {
                    if ctx.weights[(u as usize) * stride] < min_sub_d { ok0 = false; break; }
                }
                if !ok0 { continue; }
            }
            let mut ok = true;
            for &u in &fi.orbit_reps {
                let pu = fi.mul_scalar(u, fv) as usize;
                let wt = ctx.weights[(u as usize) * stride] + ctx.weights[pu * stride];
                if wt < min_sub_d { ok = false; break; }
            }
            if ok { vals.push(fv); }
        }
        if vals.is_empty() { return true; }
        valid_per_core.push(vals);
    }

    let last_vals = &valid_per_core[n_core - 1];
    if n_core == 1 {
        let last_fi = &ctx.factors[last_idx];
        let mut f2_crt = vec![0u16; n_fac];
        for &fv in last_vals {
            f2_crt[last_idx] = fv;
            let perm = last_fi.build_mul_table(fv);
            let d_sub = ctx.eval_last_factor_only(&perm, min_sub_d);
            if d_sub >= min_sub_d {
                eval_surviving_core5(ctx, &mut f2_crt, &perm, d_sub, &ext_tuples, abort_any, max_tail_budget, tables, records);
            }
        }
        return true;
    }

    let t_start = Instant::now();
    let stop_flag = AtomicBool::new(false);
    let n_threads = std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or_else(|| std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4));

    fn dfs_recurse5(
        depth: usize,
        n_outer: usize,
        ctx: &CrtQcContext5,
        f2_crt: &mut [u16],
        valid_per_core: &[Vec<u16>],
        w_sub_perm: &[u8],
        perm_last: &[u16],
        d_acc: u8,
        min_sub_d: u8,
        ext_tuples: &[Vec<u16>],
        abort_any: u8,
        max_tail_budget: usize,
        tables: &GenericTables,
        records: &Mutex<HashMap<(usize, usize), VerifiedCode5>>,
        stop_flag: &AtomicBool,
        t_start: &Instant,
        time_cap_ms: u64,
        nodes: &mut u64,
    ) {
        if stop_flag.load(Ordering::Relaxed) { return; }
        let active_fi = ctx.factors.len() - 2 - depth;
        let local_i = active_fi - ctx.ext_count;
        for &fv in &valid_per_core[local_i] {
            *nodes += 1;
            if (*nodes & 4095) == 0 && time_cap_ms > 0 && t_start.elapsed().as_millis() as u64 >= time_cap_ms {
                stop_flag.store(true, Ordering::Relaxed);
                return;
            }
            f2_crt[active_fi] = fv;
            let d_st = ctx.eval_stratum_permuted(depth, f2_crt, w_sub_perm, min_sub_d);
            if d_st < min_sub_d { continue; }
            let d_next = d_acc.min(d_st);
            if depth + 1 == n_outer {
                eval_surviving_core5(ctx, f2_crt, perm_last, d_next, ext_tuples, abort_any, max_tail_budget, tables, records);
            } else {
                dfs_recurse5(
                    depth + 1, n_outer, ctx, f2_crt, valid_per_core, w_sub_perm, perm_last,
                    d_next, min_sub_d, ext_tuples, abort_any, max_tail_budget, tables, records,
                    stop_flag, t_start, time_cap_ms, nodes,
                );
            }
            if stop_flag.load(Ordering::Relaxed) { return; }
        }
    }

    if ctx.sub_len <= 1_000_000 {
        let next_idx = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..n_threads.min(last_vals.len().max(1)) {
                s.spawn(|| {
                    let mut w_sub_perm = vec![0u8; ctx.sub_len];
                    let mut f2_crt = vec![0u16; n_fac];
                    let mut nodes = 0u64;
                    let last_fi = &ctx.factors[last_idx];
                    loop {
                        if stop_flag.load(Ordering::Relaxed) { break; }
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if idx >= last_vals.len() { break; }
                        let fv_last = last_vals[idx];
                        f2_crt[last_idx] = fv_last;
                        let perm_last = last_fi.build_mul_table(fv_last);
                        let d_last = ctx.eval_last_factor_only(&perm_last, min_sub_d);
                        if d_last < min_sub_d { continue; }
                        ctx.permute_sub_weights(&perm_last, &mut w_sub_perm);
                        dfs_recurse5(
                            0, n_outer, ctx, &mut f2_crt, &valid_per_core, &w_sub_perm, &perm_last,
                            d_last, min_sub_d, &ext_tuples, abort_any, max_tail_budget, tables, records,
                            &stop_flag, &t_start, time_cap_ms, &mut nodes,
                        );
                    }
                });
            }
        });
    } else {
        let mut w_sub_perm = vec![0u8; ctx.sub_len];
        let last_fi = &ctx.factors[last_idx];
        let first_outer_fi = n_fac - 2;
        let first_outer_vals = &valid_per_core[first_outer_fi - ctx.ext_count];
        for &fv_last in last_vals {
            if stop_flag.load(Ordering::Relaxed) { break; }
            let perm_last = last_fi.build_mul_table(fv_last);
            let d_last = ctx.eval_last_factor_only(&perm_last, min_sub_d);
            if d_last < min_sub_d { continue; }
            ctx.permute_sub_weights(&perm_last, &mut w_sub_perm);
            let next_fo = std::sync::atomic::AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..n_threads.min(first_outer_vals.len().max(1)) {
                    let wsp = &w_sub_perm;
                    let pl = &perm_last;
                    s.spawn(|| {
                        let mut f2_crt = vec![0u16; n_fac];
                        f2_crt[last_idx] = fv_last;
                        let mut nodes = 0u64;
                        loop {
                            if stop_flag.load(Ordering::Relaxed) { break; }
                            let idx = next_fo.fetch_add(1, Ordering::Relaxed);
                            if idx >= first_outer_vals.len() { break; }
                            let fv0 = first_outer_vals[idx];
                            f2_crt[first_outer_fi] = fv0;
                            let d_st = ctx.eval_stratum_permuted(0, &f2_crt, wsp, min_sub_d);
                            if d_st < min_sub_d { continue; }
                            let d_next = d_last.min(d_st);
                            if n_outer == 1 {
                                eval_surviving_core5(ctx, &mut f2_crt, pl, d_next, &ext_tuples, abort_any, max_tail_budget, tables, records);
                            } else {
                                dfs_recurse5(
                                    1, n_outer, ctx, &mut f2_crt, &valid_per_core, wsp, pl,
                                    d_next, min_sub_d, &ext_tuples, abort_any, max_tail_budget, tables, records,
                                    &stop_flag, &t_start, time_cap_ms, &mut nodes,
                                );
                            }
                        }
                    });
                }
            });
        }
    }
    !stop_flag.load(Ordering::Relaxed)
}

fn puncture5(rows: &[Word136x5], n: usize, col: usize) -> (Vec<Word136x5>, usize) {
    let mut out = vec![Word136x5::default(); rows.len()];
    for (r, row) in rows.iter().enumerate() {
        let mut dst = 0usize;
        for c in 0..n {
            if c != col {
                out[r].v[dst] = row.v[c];
                dst += 1;
            }
        }
    }
    (out, n - 1)
}

fn shorten5(rows: &[Word136x5], n: usize, col: usize) -> (Vec<Word136x5>, usize) {
    let mut piv = None;
    for (i, r) in rows.iter().enumerate() {
        if r.v[col] != 0 { piv = Some(i); break; }
    }
    let Some(p) = piv else { return puncture5(rows, n, col); };
    let inv = INV5[rows[p].v[col] as usize];
    let prow = rows[p].scale(inv);
    let mut reduced = Vec::with_capacity(rows.len() - 1);
    for (i, r) in rows.iter().enumerate() {
        if i == p { continue; }
        let ci = r.v[col];
        let nr = if ci != 0 { r.add(&prow.scale((5 - ci) % 5)) } else { *r };
        reduced.push(nr);
    }
    puncture5(&reduced, n, col)
}

fn propagate_records5(tables: &GenericTables, records: &Mutex<HashMap<(usize, usize), VerifiedCode5>>) {
    println!("\n=== Running GF(5) Propagation Engine ===");
    let mut processed: HashSet<(usize, usize, u32, u64)> = HashSet::new();
    for round in 1..=8 {
        let snap: Vec<VerifiedCode5> = records.lock().unwrap().values().cloned().collect();
        let mut added = 0usize;
        for code in snap {
            if !processed.insert((code.n, code.k, code.d, code.ad)) { continue; }
            let (n, k, d) = (code.n, code.k, code.d);
            if n < 130 && tables.beats(n + 1, k, d) {
                if register_verified5(code.rows.clone(), n + 1, format!("Pad5([{}, {}, {}]_5)", n, k, d), tables, records).is_some() {
                    added += 1;
                }
            }
            if n > k && tables.beats(n - 1, k, d - 1) {
                let (prows, pn) = puncture5(&code.rows, n, n - 1);
                if register_verified5(prows, pn, format!("Puncture5([{}, {}, {}]_5, col={})", n, k, d, n - 1), tables, records).is_some() {
                    added += 1;
                }
            }
            if k > 1 && n > k && tables.beats(n - 1, k - 1, d) {
                let (srows, sn) = shorten5(&code.rows, n, 0);
                if srows.len() == k - 1 {
                    if register_verified5(srows, sn, format!("Shorten5([{}, {}, {}]_5, col=0)", n, k, d), tables, records).is_some() {
                        added += 1;
                    }
                }
            }
        }
        println!("  GF(5) propagation round {}: +{} cells", round, added);
        if added == 0 { break; }
    }
}

pub fn export_records5(json_path: &str, records: &HashMap<(usize, usize), VerifiedCode5>) {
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
                syms.push((b'0' + row.v[c]) as char);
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

pub fn run_gf5_phase2_qt_cpu(tables: &GenericTables, out_json: &str) {
    let t0 = Instant::now();
    let records: Mutex<HashMap<(usize, usize), VerifiedCode5>> = Mutex::new(HashMap::new());
    let mut prev_cnt = 0usize;
    let m_list: Vec<usize> = vec![
        62, 64, 52, 48, 42, 36, 32, 31, 28, 26, 24, 21, 18, 16,
        63, 61, 58, 56, 54, 49, 46, 44, 39, 38, 34, 33, 29, 27, 22, 19, 17,
    ];
    let lams: [u8; 3] = [4, 2, 3];
    for &lam in &lams {
        let tag = match lam { 4 => "GF5-QT(-1)", 2 => "GF5-QT(2)", _ => "GF5-QT(3)" };
        println!("\n=== Phase 2 CPU: {} Exhaustive Index-2 (k = 9..=11) ===", tag);
        for &m in &m_list {
            let n0 = 2 * m;
            if n0 > 130 || m % 5 == 0 { continue; }
            let factors = factor5_xmlam(m, lam);
            for k in 9..=11 {
                if k >= m { continue; }
                let mut has_gap = false;
                for nn in n0..=(n0 + 10).min(130) {
                    if tables.live_ub[nn][k] > tables.live_lb[nn][k] && tables.live_lb[nn][k] > 0 {
                        has_gap = true;
                        break;
                    }
                }
                if !has_gap { continue; }
                let subsets = unique_factor5_subsets(m, lam, &factors, k);
                let mut valid: Vec<Vec<Poly5>> = subsets
                    .into_iter()
                    .map(|sub| sub.into_iter().map(|i| factors[i]).collect::<Vec<Poly5>>())
                    .filter(|sp| sp.iter().all(|p| p.deg <= 6))
                    .collect();
                if valid.is_empty() { continue; }
                valid.sort_by_key(|sp| (sp.len(), std::cmp::Reverse(sp.iter().map(|p| p.deg).max().unwrap_or(0))));
                let tk = Instant::now();
                let mut ctx_done = 0usize;
                let mut ctx_exh = 0usize;
                let sub_cap = if k <= 10 { 200 } else { 70 };
                for sub_polys in valid.iter().take(sub_cap) {
                    let mut polys = sub_polys.clone();
                    polys.sort_by_key(|p| (p.deg, p.c));
                    let small_cnt = polys.iter().take_while(|p| p.deg <= 2).count().min(8);
                    let mut splits = vec![(Vec::new(), polys.clone())];
                    for mask in 1usize..(1usize << small_cnt) {
                        let mut ex = Vec::new();
                        let mut co = Vec::new();
                        let mut sd = 0usize;
                        for i in 0..polys.len() {
                            if i < small_cnt && ((mask >> i) & 1) != 0 { ex.push(polys[i]); sd += polys[i].deg as usize; }
                            else { co.push(polys[i]); }
                        }
                        if !co.is_empty() && sd >= 1 && sd <= 2 { splits.push((ex, co)); }
                    }
                    splits.sort_by_key(|(ex, _)| ex.iter().map(|p| p.deg as usize).sum::<usize>());
                    splits.truncate(6);
                    for (ex, co) in splits {
                        let mut est_core: u128 = 1;
                        let mut max_ord = 1usize;
                        for &p in &co {
                            let fi = FactorInfo5::new(p, 0);
                            est_core = est_core.saturating_mul(fi.q as u128);
                            if fi.orb_order > max_ord { max_ord = fi.orb_order; }
                        }
                        est_core /= max_ord as u128;
                        if est_core > 30_000_000 { continue; }
                        let ctx = CrtQcContext5::new(m, lam, &ex, &co);
                        let exh = search_gf5_index2(&ctx, tables, &records, 10, 1500);
                        ctx_done += 1;
                        if exh { ctx_exh += 1; }
                    }
                }
                let cur_cnt = records.lock().unwrap().len();
                if cur_cnt > prev_cnt {
                    let map = records.lock().unwrap();
                    export_records5(out_json, &map);
                    prev_cnt = cur_cnt;
                }
                if ctx_done > 0 {
                    println!(
                        "  [{}] m={:2} (n0={:3}) k={:2} | subs={:3} ctx={:3} (exh={:3}) | {:.2}s | records={}",
                        tag, m, n0, k, valid.len(), ctx_done, ctx_exh, tk.elapsed().as_secs_f64(), cur_cnt
                    );
                    let _ = std::io::stdout().flush();
                }
            }
        }
    }
    propagate_records5(tables, &records);
    let map = records.lock().unwrap();
    export_records5(out_json, &map);
    println!("=== Phase 2 GF(5) QT CPU DONE in {:.1}s: {} records ===", t0.elapsed().as_secs_f64(), map.len());
}

pub fn run_gf5_campaign(tables: &GenericTables, out_json: &str) {
    let t0 = Instant::now();
    let records: Mutex<HashMap<(usize, usize), VerifiedCode5>> = Mutex::new(HashMap::new());
    let mut prev_cnt = 0usize;

    // Sweep QC (lam=1), Negacyclic (lam=4), and Constacyclic (lam=2) across all rich m <= 65 coprime to 5!
    let m_list: Vec<usize> = vec![
        62, 64, 52, 48, 42, 36, 32, 31, 28, 26, 24, 21, 18, 16, 12,
        63, 61, 58, 56, 54, 49, 46, 44, 39, 38, 34, 33, 29, 27, 22, 19, 17, 14, 13,
    ];
    let lams: [u8; 3] = [1, 4, 2];

    for &lam in &lams {
        let tag = match lam { 1 => "GF5-QC", 4 => "GF5-QT(-1)", _ => "GF5-QT(2)" };
        println!("\n=== Starting {} Sweep (m <= 65, k = 6..=11) ===", tag);
        for &m in &m_list {
            let n0 = 2 * m;
            if n0 > 130 || m % 5 == 0 { continue; }
            let factors = factor5_xmlam(m, lam);
            for k in 6..=11 {
                if k >= m { continue; }
                let mut has_gap = false;
                for nn in n0..=(n0 + 10).min(130) {
                    if tables.live_ub[nn][k] > tables.live_lb[nn][k] && tables.live_lb[nn][k] > 0 {
                        has_gap = true;
                        break;
                    }
                }
                if !has_gap { continue; }
                let subsets = unique_factor5_subsets(m, lam, &factors, k);
                let mut valid: Vec<Vec<Poly5>> = subsets
                    .into_iter()
                    .map(|sub| sub.into_iter().map(|i| factors[i]).collect::<Vec<Poly5>>())
                    .filter(|sp| sp.iter().all(|p| p.deg <= 6))
                    .collect();
                if valid.is_empty() { continue; }
                valid.sort_by_key(|sp| (sp.len(), std::cmp::Reverse(sp.iter().map(|p| p.deg).max().unwrap_or(0))));

                let tk = Instant::now();
                let mut ctx_done = 0usize;
                let mut ctx_exh = 0usize;
                let sub_cap = if k <= 9 { 300 } else if k == 10 { 160 } else { 45 };

                for sub_polys in valid.iter().take(sub_cap) {
                    let mut polys = sub_polys.clone();
                    polys.sort_by_key(|p| (p.deg, p.c));
                    let small_cnt = polys.iter().take_while(|p| p.deg <= 2).count().min(8);
                    let mut splits = vec![(Vec::new(), polys.clone())];
                    for mask in 1usize..(1usize << small_cnt) {
                        let mut ex = Vec::new();
                        let mut co = Vec::new();
                        let mut sd = 0usize;
                        for i in 0..polys.len() {
                            if i < small_cnt && ((mask >> i) & 1) != 0 {
                                ex.push(polys[i]);
                                sd += polys[i].deg as usize;
                            } else {
                                co.push(polys[i]);
                            }
                        }
                        if !co.is_empty() && sd >= 1 && sd <= 2 {
                            splits.push((ex, co));
                        }
                    }
                    splits.sort_by_key(|(ex, _)| ex.iter().map(|p| p.deg as usize).sum::<usize>());
                    splits.truncate(5);

                    for (ex, co) in splits {
                        let mut est_core: u128 = 1;
                        let mut max_ord = 1usize;
                        for &p in &co {
                            let fi = FactorInfo5::new(p, 0);
                            est_core = est_core.saturating_mul(fi.q as u128);
                            if fi.orb_order > max_ord { max_ord = fi.orb_order; }
                        }
                        est_core /= max_ord as u128;
                        if est_core > 20_000_000 { continue; }
                        let ctx = CrtQcContext5::new(m, lam, &ex, &co);
                        let exh = search_gf5_index2(&ctx, tables, &records, 10, 700);
                        ctx_done += 1;
                        if exh { ctx_exh += 1; }
                    }
                }
                let cur_cnt = records.lock().unwrap().len();
                if cur_cnt > prev_cnt {
                    let map = records.lock().unwrap();
                    export_records5(out_json, &map);
                    prev_cnt = cur_cnt;
                }
                if ctx_done > 0 {
                    println!(
                        "  [{}] m={:2} (n0={:3}) k={:2} | subs={:3} ctx={:3} (exh={:3}) | {:.2}s | records={}",
                        tag, m, n0, k, valid.len(), ctx_done, ctx_exh, tk.elapsed().as_secs_f64(), cur_cnt
                    );
                    let _ = std::io::stdout().flush();
                }
            }
        }
    }
    propagate_records5(tables, &records);
    let map = records.lock().unwrap();
    export_records5(out_json, &map);
    println!(
        "\n=== GF(5) CAMPAIGN FINISHED in {:.1}s: {} cells above the table snapshot over GF(5) ===",
        t0.elapsed().as_secs_f64(),
        map.len()
    );
}
