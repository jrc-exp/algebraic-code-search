/// Standalone 12-Thread AVX-512 + CRT Orbit-Strata GF(7) Index-2 QC & Quasi-Twisted (x^m - lam)
/// + Exact PG(1, 7) Closed-Form Construction X Engine + Parallel 7^k Verifier + Smart Propagation!
/// Fits k <= 9 (7^9 = 40.35 MB) 100% resident in Ryzen 7 9800X3D's 96 MB 3D V-Cache!

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

const INV7: [u8; 7] = [0, 1, 4, 5, 2, 3, 6];
const MAX_N: usize = 100;

struct Tables7 {
    live_lb: Vec<Vec<u32>>,
    live_ub: Vec<Vec<u32>>,
}

impl Tables7 {
    fn load(path: &str) -> Self {
        let mut live_lb = vec![vec![0u32; 20]; MAX_N + 1];
        let mut live_ub = vec![vec![0u32; 20]; MAX_N + 1];
        let text = fs::read_to_string(path).expect("failed to read codetables_gf7.json");
        let bytes = text.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] == b'"' {
                i += 1;
                let s = i;
                while bytes[i] != b'"' { i += 1; }
                let key = &text[s..i];
                i += 1;
                while i < bytes.len() && bytes[i] != b'[' { i += 1; }
                i += 1;
                let vs = i;
                while bytes[i] != b']' { i += 1; }
                let val = &text[vs..i];
                let mut kp = key.split(',');
                let n: usize = kp.next().unwrap().trim().parse().unwrap();
                let k: usize = kp.next().unwrap().trim().parse().unwrap();
                let mut vp = val.split(',');
                let lo: u32 = vp.next().unwrap().trim().parse().unwrap();
                let hi: u32 = vp.next().unwrap().trim().parse().unwrap();
                if n <= MAX_N && k < 20 {
                    live_lb[n][k] = lo;
                    live_ub[n][k] = hi;
                }
            }
            i += 1;
        }
        // Raise floor from external_floors_2026.txt (includes Cochinescu arXiv:2611.14433!)
        for fp in &["external_floors_2026.txt", "../external_floors_2026.txt"] {
            if let Ok(ftxt) = fs::read_to_string(fp) {
                let mut raised = 0usize;
                for line in ftxt.lines() {
                    let p: Vec<&str> = line.split_whitespace().collect();
                    if p.len() == 4 && p[0] == "GF7" {
                        if let (Ok(n), Ok(k), Ok(d)) = (p[1].parse::<usize>(), p[2].parse::<usize>(), p[3].parse::<u32>()) {
                            if n <= MAX_N && k < 20 && d > live_lb[n][k] {
                                live_lb[n][k] = d;
                                raised += 1;
                            }
                        }
                    }
                }
                if raised > 0 {
                    println!("[Tables7] Raised {} GF(7) floor cells from {}", raised, fp);
                }
                break;
            }
        }
        for rf in &["records_phase2_gf7_cpu.json", "records_phase2_gf7_v3.json", "records_phase2_gf7_r3.json", "records_phase2_gf7_k11.json", "records_phase2_gf7_k10.json", "records_derived_gf7.json", "records_uplift_gf7.json"] {
            if let Ok(rtxt) = fs::read_to_string(rf) {
                let mut pos = 0usize;
                let mut raised = 0usize;
                while let Some(ni) = rtxt[pos..].find("\"n\":") {
                    let chunk = &rtxt[pos + ni..];
                    let end = chunk.find('}').unwrap_or(chunk.len());
                    let obj = &chunk[..end];
                    let parse_u = |key: &str| -> Option<usize> {
                        let p = obj.find(key)? + key.len();
                        let s = obj[p..].trim_start();
                        let e = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
                        s[..e].parse().ok()
                    };
                    if let (Some(n), Some(k), Some(d)) = (parse_u("\"n\":"), parse_u("\"k\":"), parse_u("\"d\":")) {
                        if n <= MAX_N && k < 20 && (d as u32) > live_lb[n][k] {
                            live_lb[n][k] = d as u32;
                            raised += 1;
                        }
                    }
                    pos += ni + 4;
                }
                if raised > 0 { println!("[Tables7] Loaded {} existing Phase-2 GF(7) floors from {}", raised, rf); }
            }
        }
        Self { live_lb, live_ub }
    }

    #[inline]
    fn beats(&self, n: usize, k: usize, d: u32) -> bool {
        n <= MAX_N && k < 20 && self.live_lb[n][k] > 0 && d > self.live_lb[n][k]
    }

    fn max_winning_n(&self, k: usize, d: u32) -> usize {
        let mut best = 0usize;
        for n in k..=MAX_N {
            if self.live_lb[n][k] > 0 && self.live_lb[n][k] < d {
                best = n;
            }
        }
        best
    }
}

fn env_threads() -> usize {
    std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or_else(|| std::thread::available_parallelism().map(|v| v.get()).unwrap_or(8))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Poly7 {
    c: [u8; 56],
    deg: i32,
}

impl Poly7 {
    const ZERO: Self = Self { c: [0; 56], deg: -1 };
    fn one() -> Self { let mut p = Self::ZERO; p.c[0] = 1; p.deg = 0; p }
    fn x() -> Self { let mut p = Self::ZERO; p.c[1] = 1; p.deg = 1; p }
    fn fix_deg(&mut self) {
        let mut d = 55i32;
        while d >= 0 && self.c[d as usize] == 0 { d -= 1; }
        self.deg = d;
    }
    fn is_zero(&self) -> bool { self.deg < 0 }
    fn add(&self, o: &Self) -> Self {
        let mut r = Self::ZERO;
        let lim = (self.deg.max(o.deg) + 1).max(0) as usize;
        for i in 0..lim {
            let s = self.c[i] + o.c[i];
            r.c[i] = if s >= 7 { s - 7 } else { s };
        }
        r.fix_deg();
        r
    }
    fn sub(&self, o: &Self) -> Self {
        let mut r = Self::ZERO;
        let lim = (self.deg.max(o.deg) + 1).max(0) as usize;
        for i in 0..lim {
            r.c[i] = (self.c[i] + 7 - o.c[i]) % 7;
        }
        r.fix_deg();
        r
    }
    fn scale(&self, a: u8) -> Self {
        let a = a % 7;
        if a == 0 || self.is_zero() { return Self::ZERO; }
        if a == 1 { return *self; }
        let mut r = Self::ZERO;
        for i in 0..=(self.deg as usize) { r.c[i] = (self.c[i] * a) % 7; }
        r.deg = self.deg;
        r
    }
    fn make_monic(&self) -> Self {
        if self.is_zero() { return *self; }
        self.scale(INV7[self.c[self.deg as usize] as usize])
    }
    fn shl(&self, k: usize) -> Self {
        if self.is_zero() { return Self::ZERO; }
        let mut r = Self::ZERO;
        for i in 0..=(self.deg as usize) {
            if i + k < 56 { r.c[i + k] = self.c[i]; }
        }
        r.fix_deg();
        r
    }
    fn pack(&self, d: usize) -> usize {
        let mut v = 0usize;
        let mut mul = 1usize;
        for i in 0..d {
            v += (self.c[i] as usize) * mul;
            mul *= 7;
        }
        v
    }
    fn unpack(mut v: usize, d: usize) -> Self {
        let mut p = Self::ZERO;
        for i in 0..d {
            p.c[i] = (v % 7) as u8;
            v /= 7;
        }
        p.fix_deg();
        p
    }
}

fn poly7_to_string(p: &Poly7) -> String {
    if p.is_zero() { return "0".to_string(); }
    let mut terms = Vec::new();
    for i in (0..=(p.deg as usize)).rev() {
        let ci = p.c[i];
        if ci == 0 { continue; }
        let s = match (i, ci) {
            (0, c) => format!("{}", c),
            (1, 1) => "x".to_string(),
            (1, c) => format!("{}*x", c),
            (d, 1) => format!("x^{}", d),
            (d, c) => format!("{}*x^{}", c, d),
        };
        terms.push(s);
    }
    terms.join(" + ")
}

fn poly7_mul(a: &Poly7, b: &Poly7) -> Poly7 {
    if a.is_zero() || b.is_zero() { return Poly7::ZERO; }
    let mut r = Poly7::ZERO;
    for i in 0..=(a.deg as usize) {
        let ai = a.c[i];
        if ai == 0 { continue; }
        for j in 0..=(b.deg as usize) {
            if i + j < 56 {
                r.c[i + j] = (r.c[i + j] + ai * b.c[j]) % 7;
            }
        }
    }
    r.fix_deg();
    r
}

fn poly7_divmod(a: &Poly7, b: &Poly7) -> (Poly7, Poly7) {
    assert!(!b.is_zero());
    let mut rem = *a;
    let mut q = Poly7::ZERO;
    let db = b.deg as usize;
    let inv_lc = INV7[b.c[db] as usize];
    while rem.deg >= b.deg {
        let shift = (rem.deg - b.deg) as usize;
        let coeff = (rem.c[rem.deg as usize] * inv_lc) % 7;
        q.c[shift] = coeff;
        for j in 0..=db {
            let sub = (coeff * b.c[j]) % 7;
            rem.c[shift + j] = (rem.c[shift + j] + 7 - sub) % 7;
        }
        rem.fix_deg();
    }
    q.fix_deg();
    (q, rem)
}

fn poly7_mod(a: &Poly7, b: &Poly7) -> Poly7 { poly7_divmod(a, b).1 }

fn poly7_mulmod(a: &Poly7, b: &Poly7, m: &Poly7) -> Poly7 {
    let mut acc = Poly7::ZERO;
    if a.is_zero() || b.is_zero() { return acc; }
    let mut cur = poly7_mod(a, m);
    for j in 0..=(b.deg as usize) {
        if b.c[j] != 0 {
            acc = acc.add(&cur.scale(b.c[j]));
        }
        cur = poly7_mod(&cur.shl(1), m);
    }
    acc
}

fn poly7_mulmod_xmlam(a: &Poly7, b: &Poly7, m: usize, lam: u8) -> Poly7 {
    let mut r = Poly7::ZERO;
    if a.is_zero() || b.is_zero() { return r; }
    for i in 0..=(a.deg as usize) {
        let ai = a.c[i];
        if ai == 0 { continue; }
        for j in 0..=(b.deg as usize) {
            let bj = b.c[j];
            if bj == 0 { continue; }
            let idx = i + j;
            if idx < m {
                r.c[idx] = (r.c[idx] + ai * bj) % 7;
            } else {
                r.c[idx - m] = (r.c[idx - m] + ai * bj * lam) % 7;
            }
        }
    }
    r.fix_deg();
    r
}

fn poly7_gcd(mut a: Poly7, mut b: Poly7) -> Poly7 {
    while !b.is_zero() {
        let r = poly7_mod(&a, &b);
        a = b;
        b = r;
    }
    a.make_monic()
}

fn poly7_invmod(a: &Poly7, m: &Poly7) -> Poly7 {
    let (mut r0, mut r1) = (*m, poly7_mod(a, m));
    let (mut t0, mut t1) = (Poly7::ZERO, Poly7::one());
    while !r1.is_zero() {
        let (q, r2) = poly7_divmod(&r0, &r1);
        let t2 = t0.sub(&poly7_mulmod(&q, &t1, m));
        r0 = r1; r1 = r2;
        t0 = t1; t1 = t2;
    }
    assert_eq!(r0.deg, 0, "poly7_invmod failed");
    t0.scale(INV7[r0.c[0] as usize])
}

fn poly7_powmod(mut base: Poly7, mut exp: u128, m: &Poly7) -> Poly7 {
    let mut res = Poly7::one();
    base = poly7_mod(&base, m);
    while exp > 0 {
        if (exp & 1) != 0 { res = poly7_mulmod(&res, &base, m); }
        base = poly7_mulmod(&base, &base, m);
        exp >>= 1;
    }
    res
}

fn poly7_frob(a: &Poly7, m: &Poly7) -> Poly7 { poly7_powmod(*a, 7, m) }

fn xorshift64(s: &mut u64) -> u64 {
    let mut x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    x
}

fn poly7_edf(f: Poly7, d: usize, rng: &mut u64) -> Vec<Poly7> {
    let deg = f.deg as usize;
    if deg == d { return vec![f.make_monic()]; }
    let mut stack = vec![f.make_monic()];
    let mut out = Vec::new();
    let exp = (7u128.pow(d as u32) - 1) / 2;
    while let Some(cur) = stack.pop() {
        if cur.deg as usize == d { out.push(cur); continue; }
        loop {
            let mut a = Poly7::ZERO;
            let adeg = (cur.deg as usize).saturating_sub(1).max(1);
            for i in 0..=adeg { a.c[i] = (xorshift64(rng) % 7) as u8; }
            a.fix_deg();
            if a.deg <= 0 { continue; }
            let g1 = poly7_gcd(a, cur);
            if g1.deg > 0 && g1.deg < cur.deg {
                let (q, _) = poly7_divmod(&cur, &g1);
                stack.push(g1.make_monic());
                stack.push(q.make_monic());
                break;
            }
            let p = poly7_powmod(a, exp, &cur).sub(&Poly7::one());
            let g2 = poly7_gcd(p, cur);
            if g2.deg > 0 && g2.deg < cur.deg {
                let (q, _) = poly7_divmod(&cur, &g2);
                stack.push(g2.make_monic());
                stack.push(q.make_monic());
                break;
            }
        }
    }
    out
}

fn factor7_xmlam(m: usize, lam: u8) -> Vec<Poly7> {
    assert!(m >= 2 && m <= 50 && m % 7 != 0);
    let lam = lam % 7;
    assert!(lam != 0);
    let mut f = Poly7::ZERO;
    f.c[m] = 1;
    f.c[0] = (7 - lam) % 7;
    f.deg = m as i32;
    let mut out = Vec::new();
    let mut cur = f;
    let mut x_pow = Poly7::x();
    let mut d = 1usize;
    let mut rng = 0x7777123456789ABCu64 ^ ((m as u64) << 16) ^ (lam as u64);
    while cur.deg > 0 && 2 * d <= cur.deg as usize {
        x_pow = poly7_frob(&x_pow, &cur);
        let diff = x_pow.sub(&Poly7::x());
        let g = poly7_gcd(diff, cur);
        if g.deg > 0 {
            for p in poly7_edf(g, d, &mut rng) { out.push(p); }
            let (q, _) = poly7_divmod(&cur, &g);
            cur = q.make_monic();
            x_pow = poly7_mod(&x_pow, &cur);
        }
        d += 1;
    }
    if cur.deg > 0 { out.push(cur.make_monic()); }
    out.sort_by_key(|p| (p.deg, p.c));
    out
}

fn poly7_compose_xa(p: &Poly7, a: usize, m: usize, lam: u8) -> Poly7 {
    let mut r = Poly7::ZERO;
    for i in 0..=(p.deg as usize) {
        let ci = p.c[i];
        if ci == 0 { continue; }
        let e = i * a;
        let q = e / m;
        let rem = e % m;
        let mut mul = 1u8;
        for _ in 0..(q % 6) { mul = (mul * lam) % 7; }
        r.c[rem] = (r.c[rem] + ci * mul) % 7;
    }
    r.fix_deg();
    r
}

fn try_factor7_automorphism_perm(m: usize, lam: u8, factors: &[Poly7], a: usize) -> Option<Vec<usize>> {
    let mut lam_a = 1u8;
    for _ in 0..(a % 6) { lam_a = (lam_a * lam) % 7; }
    if lam_a != lam { return None; }
    let mut perm = vec![0usize; factors.len()];
    let mut used = vec![false; factors.len()];
    for (i, p) in factors.iter().enumerate() {
        let comp = poly7_compose_xa(p, a, m, lam);
        let mut found = None;
        for (j, q) in factors.iter().enumerate() {
            if !used[j] && q.deg == p.deg && poly7_mod(&comp, q).is_zero() {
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
    while b != 0 { let t = a % b; a = b; b = t; }
    a
}

fn unique_factor7_subsets(m: usize, lam: u8, factors: &[Poly7], target_k: usize) -> Vec<Vec<usize>> {
    let mut perms = Vec::new();
    for a in 1..m {
        if gcd(a, m) == 1 {
            if let Some(p) = try_factor7_automorphism_perm(m, lam, factors, a) {
                perms.push(p);
            }
        }
    }
    let degs: Vec<usize> = factors.iter().map(|p| p.deg as usize).collect();
    let mut seen: HashSet<u64> = HashSet::new();
    let mut out = Vec::new();
    fn dfs(idx: usize, cur_k: usize, target_k: usize, mask: u64, degs: &[usize], perms: &[Vec<usize>], seen: &mut HashSet<u64>, out: &mut Vec<Vec<usize>>) {
        if cur_k == target_k {
            let mut canon = mask;
            for perm in perms {
                let mut m2 = 0u64;
                for i in 0..degs.len() { if (mask >> i) & 1 != 0 { m2 |= 1u64 << perm[i]; } }
                if m2 < canon { canon = m2; }
            }
            if seen.insert(canon) {
                out.push((0..degs.len()).filter(|&i| (canon >> i) & 1 != 0).collect());
            }
            return;
        }
        if idx == degs.len() || cur_k > target_k { return; }
        let rem: usize = degs[idx..].iter().sum();
        if cur_k + rem < target_k { return; }
        dfs(idx + 1, cur_k + degs[idx], target_k, mask | (1u64 << idx), degs, perms, seen, out);
        dfs(idx + 1, cur_k, target_k, mask, degs, perms, seen, out);
    }
    if factors.len() <= 63 { dfs(0, 0, target_k, 0, &degs, &perms, &mut seen, &mut out); }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Word104x7 {
    v: [u8; 104],
}

impl Default for Word104x7 {
    fn default() -> Self { Self { v: [0u8; 104] } }
}

impl Word104x7 {
    #[inline(always)]
    fn add(&self, o: &Self) -> Self {
        let mut r = [0u8; 104];
        for i in 0..104 {
            let s = self.v[i] + o.v[i];
            r[i] = if s >= 7 { s - 7 } else { s };
        }
        Self { v: r }
    }
    #[inline(always)]
    fn scale(&self, a: u8) -> Self {
        let mut r = [0u8; 104];
        for i in 0..104 { r[i] = (self.v[i] * a) % 7; }
        Self { v: r }
    }
    #[inline(always)]
    fn weight(&self) -> u32 {
        let mut w = 0u32;
        for i in 0..104 { w += (self.v[i] != 0) as u32; }
        w
    }
}

fn gf7_rank(rows: &[Word104x7], n: usize) -> usize {
    let mut mat = rows.to_vec();
    let k = mat.len();
    let mut r = 0usize;
    for col in 0..n {
        let mut piv = None;
        for i in r..k { if mat[i].v[col] != 0 { piv = Some(i); break; } }
        if let Some(p) = piv {
            mat.swap(r, p);
            let inv = INV7[mat[r].v[col] as usize];
            if inv != 1 { mat[r] = mat[r].scale(inv); }
            let prow = mat[r];
            for i in (r + 1)..k {
                let ci = mat[i].v[col];
                if ci != 0 {
                    let sub = prow.scale((7 - ci) % 7);
                    mat[i] = mat[i].add(&sub);
                }
            }
            r += 1;
            if r == k { break; }
        }
    }
    r
}

fn exact_min_distance_gf7(rows: &[Word104x7], n: usize) -> (u32, u64) {
    let k = rows.len();
    assert!(k >= 1 && k <= 11 && n <= 104);
    assert_eq!(gf7_rank(rows, n), k, "GF(7) matrix not full rank");

    let mut r_mul: Vec<[Word104x7; 7]> = Vec::with_capacity(k);
    for r in rows {
        let r2 = r.add(r);
        let r3 = r2.add(r);
        let r4 = r3.add(r);
        let r5 = r4.add(r);
        let r6 = r5.add(r);
        r_mul.push([Word104x7::default(), *r, r2, r3, r4, r5, r6]);
    }

    let mut tasks: Vec<(usize, Word104x7)> = Vec::new();
    for first in 0..k {
        let rem = k - 1 - first;
        if rem >= 3 {
            if rem >= 6 {
                for c1 in 0..7 {
                    let w1 = r_mul[first][1].add(&r_mul[first + 1][c1]);
                    for c2 in 0..7 {
                        tasks.push((first + 3, w1.add(&r_mul[first + 2][c2])));
                    }
                }
            } else {
                for c1 in 0..7 {
                    tasks.push((first + 2, r_mul[first][1].add(&r_mul[first + 1][c1])));
                }
            }
        } else {
            tasks.push((first + 1, r_mul[first][1]));
        }
    }

    fn dfs(idx: usize, cur: Word104x7, r_mul: &[[Word104x7; 7]], hist: &mut [u64]) {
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
        dfs(idx + 1, cur.add(&rm[5]), r_mul, hist);
        dfs(idx + 1, cur.add(&rm[6]), r_mul, hist);
    }

    let n_threads = env_threads().min(tasks.len().max(1));
    let mut total_hist = vec![0u64; n + 1];
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        let chunk = (tasks.len() + n_threads - 1) / n_threads;
        for ch in tasks.chunks(chunk.max(1)) {
            let rm_ref = &r_mul;
            handles.push(s.spawn(move || {
                let mut h = vec![0u64; n + 1];
                for &(start_idx, base) in ch { dfs(start_idx, base, rm_ref, &mut h); }
                h
            }));
        }
        for h in handles {
            let sub = h.join().unwrap();
            for i in 0..=n { total_hist[i] += sub[i]; }
        }
    });

    for w in 1..=n {
        if total_hist[w] > 0 { return (w as u32, total_hist[w] * 6); }
    }
    (0, 0)
}

fn build_qt_generator_matrix_gf7(
    m: usize, lam: u8, h: &Poly7, fs: &[Poly7], h_ext: Option<&Poly7>, tail_vecs: &[u32],
) -> (Vec<Word104x7>, usize) {
    let k = h.deg as usize;
    let l = fs.len();
    let n0 = m * l;
    let n = n0 + tail_vecs.len();
    assert!(n <= 104);
    let mut xm_lam = Poly7::ZERO;
    xm_lam.c[m] = 1;
    xm_lam.c[0] = (7 - lam) % 7;
    xm_lam.deg = m as i32;
    let (g, rem) = poly7_divmod(&xm_lam, h);
    assert!(rem.is_zero());

    let mut rows = vec![Word104x7::default(); k];
    for i in 0..k {
        let mut xi = Poly7::ZERO;
        xi.c[i] = 1;
        xi.deg = i as i32;
        for (bi, f) in fs.iter().enumerate() {
            let uf = poly7_mulmod(&xi, f, h);
            let blk = poly7_mulmod_xmlam(&uf, &g, m, lam);
            for j in 0..m { rows[i].v[bi * m + j] = blk.c[j]; }
        }
        if let Some(he) = h_ext {
            let r_ext = he.deg as usize;
            let rem_e = poly7_mod(&xi, he);
            for (ti, &tv) in tail_vecs.iter().enumerate() {
                let mut dot = 0u8;
                let mut tmp = tv;
                for j in 0..r_ext {
                    let vj = (tmp % 7) as u8;
                    tmp /= 7;
                    dot = (dot + rem_e.c[j] * vj) % 7;
                }
                rows[i].v[n0 + ti] = dot;
            }
        }
    }
    (rows, n)
}

#[derive(Clone)]
struct FactorInfo7 {
    poly: Poly7,
    deg: usize,
    q: usize,
    stride: usize,
    orbit_reps: Vec<u32>,
    orb_order: usize,
    mul_full: Vec<u32>,
    log_tbl: Vec<u32>,
    exp_tbl: Vec<u32>,
}

impl FactorInfo7 {
    fn new(p: Poly7, stride: usize) -> Self {
        let p_monic = p.make_monic();
        let deg = p_monic.deg as usize;
        assert!(deg >= 1 && deg <= 6, "GF(7) factor deg {} > 6", deg);
        let q = 7usize.pow(deg as u32);
        let mut x_mul = vec![0u32; q];
        let mut s3_mul = vec![0u32; q];
        for u in 1..q {
            let pu = Poly7::unpack(u, deg);
            let px = poly7_mod(&pu.shl(1), &p_monic);
            x_mul[u] = px.pack(deg) as u32;
            s3_mul[u] = pu.scale(3).pack(deg) as u32; // 3 is primitive root mod 7!
        }
        let mut seen = vec![false; q];
        seen[0] = true;
        let mut orbit_reps = Vec::new();
        let mut orb_order = 1usize;
        for u in 1..q {
            if !seen[u] {
                orbit_reps.push(u as u32);
                let mut stack = vec![u];
                seen[u] = true;
                let mut len = 0usize;
                while let Some(cur) = stack.pop() {
                    len += 1;
                    let nx = x_mul[cur] as usize;
                    if !seen[nx] { seen[nx] = true; stack.push(nx); }
                    let ns = s3_mul[cur] as usize;
                    if !seen[ns] { seen[ns] = true; stack.push(ns); }
                }
                if u == 1 { orb_order = len; }
            }
        }
        let mut fi = Self {
            poly: p_monic, deg, q, stride, orbit_reps, orb_order,
            mul_full: Vec::new(), log_tbl: Vec::new(), exp_tbl: Vec::new(),
        };
        if q <= 343 {
            let mut mf = vec![0u32; q * q];
            for f in 0..q {
                let row = fi.build_mul_table(f as u32);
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
            let mut prim = Poly7::ZERO;
            for cand in 2..q {
                let c = Poly7::unpack(cand, deg);
                let mut ok = true;
                for &pf in &pfacs {
                    if poly7_powmod(c, (ord / pf) as u128, &p_monic) == Poly7::one() { ok = false; break; }
                }
                if ok { prim = c; break; }
            }
            assert!(!prim.is_zero());
            let mut log_tbl = vec![0u32; q];
            let mut exp_tbl = vec![0u32; 2 * ord];
            let mut cur = Poly7::one();
            for e in 0..ord {
                let v = cur.pack(deg) as u32;
                log_tbl[v as usize] = e as u32;
                exp_tbl[e] = v;
                exp_tbl[e + ord] = v;
                cur = poly7_mulmod(&cur, &prim, &p_monic);
            }
            fi.log_tbl = log_tbl;
            fi.exp_tbl = exp_tbl;
        }
        fi
    }

    fn build_mul_table(&self, f: u32) -> Vec<u32> {
        let mut tbl = vec![0u32; self.q];
        if f == 0 { return tbl; }
        let pf = Poly7::unpack(f as usize, self.deg);
        let mut basis = [Poly7::ZERO; 6];
        let mut cur = pf;
        for b in 0..self.deg {
            basis[b] = cur;
            cur = poly7_mod(&cur.shl(1), &self.poly);
        }
        let mut polys = vec![Poly7::ZERO; self.q];
        let mut step = 1usize;
        for b in 0..self.deg {
            let pb = basis[b];
            let pb2 = pb.scale(2);
            let pb3 = pb.scale(3);
            let pb4 = pb.scale(4);
            let pb5 = pb.scale(5);
            let pb6 = pb.scale(6);
            for prev in 0..step {
                let p0 = polys[prev];
                polys[prev + step] = p0.add(&pb);
                polys[prev + 2 * step] = p0.add(&pb2);
                polys[prev + 3 * step] = p0.add(&pb3);
                polys[prev + 4 * step] = p0.add(&pb4);
                polys[prev + 5 * step] = p0.add(&pb5);
                polys[prev + 6 * step] = p0.add(&pb6);
            }
            step *= 7;
        }
        for u in 1..self.q { tbl[u] = polys[u].pack(self.deg) as u32; }
        tbl
    }

    #[inline(always)]
    fn mul_scalar(&self, a: u32, b: u32) -> u32 {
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
unsafe fn min_sum2_avx512_7(r1: *const u8, r2p: *const u8, len: usize, min_sub_d: u8) -> u8 {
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
fn min_sum2_row7(r1: &[u8], r2p: &[u8], min_sub_d: u8, use_avx512: bool) -> u8 {
    let len = r1.len();
    #[cfg(target_arch = "x86_64")]
    { if use_avx512 && len >= 64 { return unsafe { min_sum2_avx512_7(r1.as_ptr(), r2p.as_ptr(), len, min_sub_d) }; } }
    let mut best = 255u8;
    for u in 0..len {
        let wt = unsafe { (*r1.get_unchecked(u)).saturating_add(*r2p.get_unchecked(u)) };
        if wt < min_sub_d { return 0; }
        if wt < best { best = wt; }
    }
    best
}

struct CrtQcContext7 {
    m: usize,
    lam: u8,
    h: Poly7,
    k: usize,
    factors: Vec<FactorInfo7>,
    ext_count: usize,
    r_ext: usize,
    h_ext: Poly7,
    sub_len: usize,
    idempotents: Vec<Poly7>,
    weights: Vec<u8>,
    sidx_to_rpoly: Vec<usize>,
    ext_orbits: Vec<Vec<usize>>,
    piv_idx: usize,
    core_outer_list: Vec<(usize, Vec<u32>)>,
    strata: Vec<Vec<(usize, Vec<u32>)>>,
    has_avx512: bool,
}

impl CrtQcContext7 {
    fn new(m: usize, lam: u8, ext_polys: &[Poly7], core_polys_in: &[Poly7]) -> Self {
        let mut core_polys = core_polys_in.to_vec();
        if core_polys.len() >= 2 {
            let infos: Vec<(usize, usize, usize)> = core_polys.iter().enumerate().map(|(i, p)| {
                let fi = FactorInfo7::new(*p, 0);
                (i, fi.deg, fi.orb_order)
            }).collect();
            let last_pick = infos.iter().min_by_key(|&&(_, d, ord)| {
                let in_sweet = if d >= 2 && d <= 4 { 0usize } else { 1usize };
                (in_sweet, ord, std::cmp::Reverse(d))
            }).unwrap().0;
            let last_p = core_polys.remove(last_pick);
            core_polys.sort_by_key(|p| { let fi = FactorInfo7::new(*p, 0); std::cmp::Reverse((fi.orb_order, fi.deg)) });
            core_polys.push(last_p);
        }

        let ext_count = ext_polys.len();
        let all_polys: Vec<Poly7> = ext_polys.iter().chain(core_polys.iter()).copied().collect();
        let n_fac = all_polys.len();

        let mut h = Poly7::one();
        for p in &all_polys { h = poly7_mul(&h, p); }
        let k = h.deg as usize;
        assert!(k <= 11, "GF(7) CRT k={} > 11", k);

        let mut h_ext = Poly7::one();
        for p in ext_polys { h_ext = poly7_mul(&h_ext, p); }
        let r_ext = h_ext.deg as usize;
        let k_core = k - r_ext;
        let sub_len = 7usize.pow(k_core as u32);
        let total_len = 7usize.pow(k as u32);

        let mut strides = vec![0usize; n_fac];
        let mut cur_stride = 1usize;
        for i in (ext_count..n_fac).rev() {
            strides[i] = cur_stride;
            cur_stride *= 7usize.pow(all_polys[i].deg as u32);
        }
        assert_eq!(cur_stride, sub_len);
        for i in (0..ext_count).rev() {
            strides[i] = cur_stride;
            cur_stride *= 7usize.pow(all_polys[i].deg as u32);
        }
        assert_eq!(cur_stride, total_len);

        let factors: Vec<FactorInfo7> = all_polys.iter().enumerate().map(|(i, &p)| FactorInfo7::new(p, strides[i])).collect();

        let mut idempotents = Vec::with_capacity(n_fac);
        for i in 0..n_fac {
            let (q, rem) = poly7_divmod(&h, &factors[i].poly);
            assert!(rem.is_zero());
            let inv = poly7_invmod(&q, &factors[i].poly);
            idempotents.push(poly7_mod(&poly7_mul(&q, &inv), &h));
        }

        let mut xm_lam = Poly7::ZERO;
        xm_lam.c[m] = 1;
        xm_lam.c[0] = (7 - lam) % 7;
        xm_lam.deg = m as i32;
        let (g, rem) = poly7_divmod(&xm_lam, &h);
        assert!(rem.is_zero());

        // Basis codewords ordered LSD (pos 0) to MSD (pos k-1)
        let mut basis_cws: Vec<Word104x7> = Vec::with_capacity(k);
        for i in (0..n_fac).rev() {
            let d = factors[i].deg;
            let idem = idempotents[i];
            for b in 0..d {
                let mut xb = Poly7::ZERO;
                xb.c[b] = 1;
                xb.deg = b as i32;
                let u_poly = poly7_mulmod(&xb, &idem, &h);
                let cw_poly = poly7_mulmod_xmlam(&u_poly, &g, m, lam);
                let mut w = Word104x7::default();
                for j in 0..m { w.v[j] = cw_poly.c[j]; }
                basis_cws.push(w);
            }
        }
        let mut bmul: Vec<[Word104x7; 7]> = Vec::with_capacity(k);
        for r in &basis_cws {
            let r2 = r.add(r);
            let r3 = r2.add(r);
            let r4 = r3.add(r);
            let r5 = r4.add(r);
            let r6 = r5.add(r);
            bmul.push([Word104x7::default(), *r, r2, r3, r4, r5, r6]);
        }

        // Zero-allocation parallel 7-way DFS directly into weights[0..7^k] (<= 40.35 MB!)
        let mut weights = vec![0u8; total_len];
        fn fill_dfs(pos: usize, idx: usize, cur: Word104x7, bmul: &[[Word104x7; 7]], out: &mut [u8]) {
            if pos == 0 {
                let rm = &bmul[0];
                unsafe {
                    *out.get_unchecked_mut(idx) = cur.weight() as u8;
                    *out.get_unchecked_mut(idx + 1) = cur.add(&rm[1]).weight() as u8;
                    *out.get_unchecked_mut(idx + 2) = cur.add(&rm[2]).weight() as u8;
                    *out.get_unchecked_mut(idx + 3) = cur.add(&rm[3]).weight() as u8;
                    *out.get_unchecked_mut(idx + 4) = cur.add(&rm[4]).weight() as u8;
                    *out.get_unchecked_mut(idx + 5) = cur.add(&rm[5]).weight() as u8;
                    *out.get_unchecked_mut(idx + 6) = cur.add(&rm[6]).weight() as u8;
                }
                return;
            }
            let step = 7usize.pow(pos as u32);
            let rm = &bmul[pos];
            fill_dfs(pos - 1, idx, cur, bmul, out);
            fill_dfs(pos - 1, idx + step, cur.add(&rm[1]), bmul, out);
            fill_dfs(pos - 1, idx + 2 * step, cur.add(&rm[2]), bmul, out);
            fill_dfs(pos - 1, idx + 3 * step, cur.add(&rm[3]), bmul, out);
            fill_dfs(pos - 1, idx + 4 * step, cur.add(&rm[4]), bmul, out);
            fill_dfs(pos - 1, idx + 5 * step, cur.add(&rm[5]), bmul, out);
            fill_dfs(pos - 1, idx + 6 * step, cur.add(&rm[6]), bmul, out);
        }

        if k >= 6 {
            let chunk_len = 7usize.pow((k - 2) as u32);
            let lo_k = k - 2;
            let n_threads = env_threads().min(49);
            let next_c = AtomicUsize::new(0);
            let slices: Vec<&mut [u8]> = weights.chunks_mut(chunk_len).collect();
            let slices_mu: Vec<Mutex<Option<&mut [u8]>>> = slices.into_iter().map(|s| Mutex::new(Some(s))).collect();
            std::thread::scope(|s| {
                for _ in 0..n_threads {
                    let bm = &bmul;
                    let sm = &slices_mu;
                    let nc = &next_c;
                    s.spawn(move || loop {
                        let cid = nc.fetch_add(1, Ordering::Relaxed);
                        if cid >= 49 { break; }
                        let sl = sm[cid].lock().unwrap().take().unwrap();
                        let d0 = cid % 7;
                        let d1 = cid / 7;
                        let base = bm[lo_k][d0].add(&bm[lo_k + 1][d1]);
                        fill_dfs(lo_k - 1, 0, base, bm, sl);
                    });
                }
            });
        } else {
            fill_dfs(k - 1, 0, Word104x7::default(), &bmul, &mut weights);
        }

        let ext_size = 7usize.pow(r_ext as u32);
        let mut sidx_to_rpoly = vec![0usize; ext_size];
        if r_ext > 0 {
            for sidx in 0..ext_size {
                let mut u_poly = Poly7::ZERO;
                let mut rem = sidx;
                for i in (0..ext_count).rev() {
                    let ui = rem % factors[i].q;
                    rem /= factors[i].q;
                    if ui != 0 {
                        let up = Poly7::unpack(ui, factors[i].deg);
                        u_poly = u_poly.add(&poly7_mulmod(&up, &idempotents[i], &h));
                    }
                }
                let r_poly = poly7_mod(&u_poly, &h_ext);
                sidx_to_rpoly[sidx] = r_poly.pack(r_ext);
            }
        }

        let mut ext_orbits: Vec<Vec<usize>> = Vec::new();
        if r_ext > 0 {
            let mut seen = vec![false; ext_size];
            seen[0] = true;
            for s0 in 1..ext_size {
                if !seen[s0] {
                    let mut orb = Vec::new();
                    let mut stack = vec![s0];
                    seen[s0] = true;
                    while let Some(cur) = stack.pop() {
                        orb.push(cur);
                        let mut u_poly = Poly7::ZERO;
                        let mut rem = cur;
                        for i in (0..ext_count).rev() {
                            let ui = rem % factors[i].q;
                            rem /= factors[i].q;
                            if ui != 0 {
                                let up = Poly7::unpack(ui, factors[i].deg);
                                u_poly = u_poly.add(&poly7_mulmod(&up, &idempotents[i], &h));
                            }
                        }
                        let ux = poly7_mod(&u_poly.shl(1), &h_ext);
                        let us = poly7_mod(&u_poly.scale(3), &h_ext);
                        for next_p in [&ux, &us] {
                            let mut nxt = 0usize;
                            for i in 0..ext_count {
                                let rem_i = poly7_mod(next_p, &factors[i].poly).pack(factors[i].deg);
                                nxt = nxt * factors[i].q + rem_i;
                            }
                            if !seen[nxt] { seen[nxt] = true; stack.push(nxt); }
                        }
                    }
                    ext_orbits.push(orb);
                }
            }
        }

        let piv_idx = (ext_count..n_fac).max_by_key(|&i| (factors[i].orb_order, factors[i].deg)).unwrap();

        let outer_start = ext_count;
        let outer_end = n_fac - 1;
        let n_outer = outer_end - outer_start;
        let mut strata: Vec<Vec<(usize, Vec<u32>)>> = Vec::with_capacity(n_outer);
        for depth in 0..n_outer {
            let active_fi = n_fac - 2 - depth;
            let mut list = Vec::new();
            let mut cur_u = vec![0u32; depth + 1];
            fn gen_s(
                pos: usize, active_fi: usize, n_fac: usize, factors: &[FactorInfo7],
                cur_u: &mut Vec<u32>, cur_pc: usize, out: &mut Vec<(usize, Vec<u32>)>,
            ) {
                let fi_idx = active_fi + pos;
                let fi = &factors[fi_idx];
                if pos == 0 {
                    for &rep in &fi.orbit_reps {
                        cur_u[0] = rep;
                        let pc = cur_pc + (rep as usize) * fi.stride;
                        if fi_idx + 1 == n_fac - 1 { out.push((pc, cur_u.clone())); }
                        else { gen_s(pos + 1, active_fi, n_fac, factors, cur_u, pc, out); }
                    }
                } else {
                    for u in 0..fi.q {
                        cur_u[pos] = u as u32;
                        let pc = cur_pc + u * fi.stride;
                        if fi_idx + 1 == n_fac - 1 { out.push((pc, cur_u.clone())); }
                        else { gen_s(pos + 1, active_fi, n_fac, factors, cur_u, pc, out); }
                    }
                }
            }
            gen_s(0, active_fi, n_fac, &factors, &mut cur_u, 0, &mut list);
            strata.push(list);
        }

        let mut core_outer_list: Vec<(usize, Vec<u32>)> = Vec::new();
        {
            let mut cur_u = vec![0u32; n_outer];
            fn gen_all(pos: usize, outer_start: usize, n_outer: usize, factors: &[FactorInfo7], cur_u: &mut Vec<u32>, cur_pc: usize, out: &mut Vec<(usize, Vec<u32>)>) {
                if pos == n_outer { out.push((cur_pc, cur_u.clone())); return; }
                let fi = &factors[outer_start + pos];
                for u in 0..fi.q {
                    cur_u[pos] = u as u32;
                    gen_all(pos + 1, outer_start, n_outer, factors, cur_u, cur_pc + u * fi.stride, out);
                }
            }
            gen_all(0, outer_start, n_outer, &factors, &mut cur_u, 0, &mut core_outer_list);
        }

        #[cfg(target_arch = "x86_64")]
        let has_avx512 = std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw");
        #[cfg(not(target_arch = "x86_64"))]
        let has_avx512 = false;

        Self {
            m, lam, h, k, factors, ext_count, r_ext, h_ext, sub_len, idempotents, weights,
            sidx_to_rpoly, ext_orbits, piv_idx, core_outer_list, strata, has_avx512,
        }
    }

    fn permute_sub_weights(&self, perm_last: &[u32], dst: &mut [u8]) {
        let q_last = self.factors[self.factors.len() - 1].q;
        let w = &self.weights[..self.sub_len];
        let mut base = 0usize;
        while base < self.sub_len {
            let src = &w[base..base + q_last];
            let out = &mut dst[base..base + q_last];
            for u in 0..q_last {
                unsafe { *out.get_unchecked_mut(u) = *src.get_unchecked(*perm_last.get_unchecked(u) as usize); }
            }
            base += q_last;
        }
    }

    #[inline(always)]
    fn eval_last_factor_only(&self, perm_last: &[u32], min_sub_d: u8) -> u8 {
        let last_fi = &self.factors[self.factors.len() - 1];
        let w = &self.weights;
        let mut d_min = 255u8;
        for &u in &last_fi.orbit_reps {
            let uu = u as usize;
            let wt = unsafe { *w.get_unchecked(uu) + *w.get_unchecked(*perm_last.get_unchecked(uu) as usize) };
            if wt < min_sub_d { return 0; }
            if wt < d_min { d_min = wt; }
        }
        d_min
    }

    #[inline(always)]
    fn eval_stratum_permuted(&self, depth: usize, f2_crt: &[u32], w_sub_perm: &[u8], min_sub_d: u8) -> u8 {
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
            let wt = min_sum2_row7(&w[pc1..pc1 + q_last], &w_sub_perm[pc2..pc2 + q_last], min_sub_d, avx);
            if wt < min_sub_d { return 0; }
            if wt < d_min { d_min = wt; }
        }
        d_min
    }

    #[inline]
    fn eval_index2_ext_only(&self, f2_crt: &[u32], perm_last: &[u32], d_sub: u8, abort_any: u8) -> Option<Vec<u8>> {
        let ext_size = 7usize.pow(self.r_ext as u32);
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

        let mut w_rpoly = vec![255u8; ext_size];
        w_rpoly[0] = d_sub;
        for orb in &self.ext_orbits {
            let sidx = orb[0];
            if sidx == 0 { continue; }
            let s_base1 = sidx * self.sub_len;
            let mut s_base2 = 0usize;
            let mut rem = sidx;
            for i in (0..self.ext_count).rev() {
                let ui = (rem % self.factors[i].q) as u32;
                rem /= self.factors[i].q;
                let prod = self.factors[i].mul_scalar(ui, f2_crt[i]);
                s_base2 += (prod as usize) * self.factors[i].stride;
            }
            let mut min_w = 255u8;
            for &(pc1, pc2) in &core_pairs {
                let r1 = &w[s_base1 + pc1..s_base1 + pc1 + q_last];
                let r2 = &w[s_base2 + pc2..s_base2 + pc2 + q_last];
                for u in 0..q_last {
                    let wt = unsafe { *r1.get_unchecked(u) + *r2.get_unchecked(*perm_last.get_unchecked(u) as usize) };
                    if wt < min_w { min_w = wt; }
                }
                if min_w < abort_any { return None; }
            }
            for &s in orb {
                w_rpoly[self.sidx_to_rpoly[s]] = min_w;
            }
        }
        Some(w_rpoly)
    }

    fn crt_to_poly(&self, f_crt: &[u32]) -> Poly7 {
        let mut poly = Poly7::ZERO;
        for (i, &fi) in f_crt.iter().enumerate() {
            let fp = Poly7::unpack(fi as usize, self.factors[i].deg);
            poly = poly.add(&poly7_mulmod(&fp, &self.idempotents[i], &self.h));
        }
        poly7_mod(&poly, &self.h)
    }
}

/// Exact O(1) closed-form PG(1, 7) Construction X tail solver for r_ext = 1 or 2!
fn solve_tail7(r_ext: usize, def: &[u32], max_t: usize) -> Option<Vec<u32>> {
    if r_ext == 0 { return Some(Vec::new()); }
    if r_ext == 1 {
        let mut dmax = 0u32;
        for s in 1..7 { dmax = dmax.max(def[s]); }
        if (dmax as usize) <= max_t { return Some(vec![1u32; dmax as usize]); }
        return None;
    }
    if r_ext == 2 {
        // 8 projective points in PG(1, 7): (1,0), (0,1), (1,1)..(1,6)
        let pts: [(u8, u8, u32); 8] = [
            (1, 0, 1), (0, 1, 7), (1, 1, 8), (1, 2, 15), (1, 3, 22), (1, 4, 29), (1, 5, 36), (1, 6, 43),
        ];
        let mut p_def = [0u32; 8];
        for (pi, &(a, b, _)) in pts.iter().enumerate() {
            let mut mx = 0u32;
            for c in 1..7u8 {
                let s = ((a * c) % 7) as usize + 7 * (((b * c) % 7) as usize);
                mx = mx.max(def[s]);
            }
            p_def[pi] = mx;
        }
        let max_d = *p_def.iter().max().unwrap_or(&0) as usize;
        if max_d == 0 { return Some(Vec::new()); }
        let sum_def: usize = p_def.iter().map(|&x| x as usize).sum();
        let t_min = max_d.max((sum_def + 6) / 7);
        if t_min > max_t { return None; }
        let mut opp = [0usize; 8];
        for j in 0..8 {
            let (u0, u1, _) = pts[j];
            for i in 0..8 {
                let (a, b, _) = pts[i];
                if (a * u0 + b * u1) % 7 == 0 { opp[j] = i; break; }
            }
        }
        let mut tail = Vec::with_capacity(t_min);
        let mut rem = t_min;
        for j in 0..8 {
            let cap = t_min - (p_def[opp[j]] as usize);
            let take = cap.min(rem);
            for _ in 0..take { tail.push(pts[j].2); }
            rem -= take;
        }
        assert_eq!(rem, 0);
        return Some(tail);
    }
    if r_ext == 3 {
        // 57 projective points in PG(2, 7): (1,b,c), (0,1,c), (0,0,1)
        static PG2_7: std::sync::OnceLock<(Vec<(u8, u8, u8, u32)>, Vec<u64>)> = std::sync::OnceLock::new();
        let (pts, masks) = PG2_7.get_or_init(|| {
            let mut p = Vec::with_capacity(57);
            for c in 0..7u8 { for b in 0..7u8 { p.push((1, b, c, 1 + 7 * (b as u32) + 49 * (c as u32))); } }
            for c in 0..7u8 { p.push((0, 1, c, 7 + 49 * (c as u32))); }
            p.push((0, 0, 1, 49));
            let mut m = vec![0u64; 57];
            for j in 0..57 {
                let (u0, u1, u2, _) = p[j];
                let mut mask = 0u64;
                for i in 0..57 {
                    let (a0, a1, a2, _) = p[i];
                    if (a0 * u0 + a1 * u1 + a2 * u2) % 7 != 0 { mask |= 1u64 << i; }
                }
                m[j] = mask;
            }
            (p, m)
        });
        let mut p_def = [0u32; 57];
        let mut max_d = 0usize;
        let mut sum_d = 0usize;
        for i in 0..57 {
            let (a0, a1, a2, _) = pts[i];
            let mut mx = 0u32;
            for c in 1..7u8 {
                let s = ((a0 * c) % 7) as usize + 7 * (((a1 * c) % 7) as usize) + 49 * (((a2 * c) % 7) as usize);
                mx = mx.max(def[s]);
            }
            p_def[i] = mx;
            if (mx as usize) > max_d { max_d = mx as usize; }
            sum_d += mx as usize;
        }
        if max_d == 0 { return Some(Vec::new()); }
        let lb = max_d.max((sum_d + 48) / 49);
        if lb > max_t { return None; }

        // Deterministic + 4 tie-broken greedy passes over 57 projective columns
        for trial in 0..5u64 {
            let mut rem_def = p_def;
            let mut active: u64 = 0;
            for i in 0..57 { if rem_def[i] > 0 { active |= 1u64 << i; } }
            let mut chosen = Vec::with_capacity(max_t);
            let mut rng = 0x9E3779B97F4A7C15u64 ^ (trial.wrapping_mul(0xBF58476D1CE4E5B9)) ^ (sum_d as u64);
            while active != 0 && chosen.len() < max_t {
                let mut best_j = 0usize;
                let mut best_score = 0u64;
                let mut max_rem = 0u32;
                let mut tmp = active;
                while tmp != 0 {
                    let i = tmp.trailing_zeros() as usize;
                    tmp &= tmp - 1;
                    if rem_def[i] > max_rem { max_rem = rem_def[i]; }
                }
                for j in 0..57 {
                    let hit = active & masks[j];
                    if hit == 0 { continue; }
                    let mut sc = 0u64;
                    let mut h = hit;
                    while h != 0 {
                        let i = h.trailing_zeros() as usize;
                        h &= h - 1;
                        let d = rem_def[i] as u64;
                        sc += if rem_def[i] == max_rem { d * d * 8 + 16 } else { d * d + 1 };
                    }
                    if trial > 0 {
                        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                        sc = sc.wrapping_mul(16) + (rng & 15);
                    }
                    if sc > best_score { best_score = sc; best_j = j; }
                }
                chosen.push(pts[best_j].3);
                let mut h = active & masks[best_j];
                while h != 0 {
                    let i = h.trailing_zeros() as usize;
                    h &= h - 1;
                    rem_def[i] -= 1;
                    if rem_def[i] == 0 { active &= !(1u64 << i); }
                }
            }
            if active == 0 {
                return Some(chosen);
            }
        }
        return None;
    }
    None
}

#[derive(Clone)]
struct VerifiedCode7 {
    n: usize,
    k: usize,
    d: u32,
    ad: u64,
    prev_live: u32,
    rows: Vec<Word104x7>,
    provenance: String,
}

static RECORD7_OUT_PATH: std::sync::OnceLock<String> = std::sync::OnceLock::new();

fn register_verified7(
    rows: Vec<Word104x7>, n: usize, provenance: String, tables: &Tables7,
    records: &Mutex<HashMap<(usize, usize), VerifiedCode7>>,
) -> Option<(u32, u64)> {
    let k = rows.len();
    if n > MAX_N || k == 0 || k > 11 { return None; }
    if gf7_rank(&rows, n) != k { return None; }
    let (d, ad) = exact_min_distance_gf7(&rows, n);
    if !tables.beats(n, k, d) { return None; }
    let mut map = records.lock().unwrap();
    let better = map.get(&(n, k)).map_or(true, |p| d > p.d || (d == p.d && ad < p.ad));
    if better {
        let prev_live = tables.live_lb[n][k];
        let tag = if map.contains_key(&(n, k)) { "GF7 IMPROVED" } else { "GF7 RECORD  " };
        println!("*** {} *** [{:3}, {:2}, {:3}]_7 (A_d={:7}) | floor {:3} (+{}) | {}", tag, n, k, d, ad, prev_live, d - prev_live, provenance);
        let _ = std::io::stdout().flush();
        map.insert((n, k), VerifiedCode7 { n, k, d, ad, prev_live, rows, provenance });
        if let Some(p) = RECORD7_OUT_PATH.get() {
            export_records7(p, &map);
        }
        return Some((d, ad));
    }
    None
}

fn export_records7(out_json: &str, map: &HashMap<(usize, usize), VerifiedCode7>) {
    let mut keys: Vec<(usize, usize)> = map.keys().copied().collect();
    keys.sort_by_key(|&(n, k)| (k, n));
    let mut jf = File::create(out_json).expect("create gf7 json");
    let txt_path = out_json.replace(".json", ".txt");
    let mut tf = File::create(&txt_path).expect("create gf7 txt");
    writeln!(jf, "[").unwrap();
    for (idx, key) in keys.iter().enumerate() {
        let r = &map[key];
        writeln!(tf, "{} {} {} {}", r.n, r.k, r.d, r.ad).unwrap();
        let mut row_strs = Vec::with_capacity(r.k);
        for row in &r.rows {
            let s: String = (0..r.n).map(|j| (b'0' + row.v[j]) as char).collect();
            writeln!(tf, "{}", s).unwrap();
            row_strs.push(format!("\"{}\"", s));
        }
        let comma = if idx + 1 == keys.len() { "" } else { "," };
        let prov_esc = r.provenance.replace('\\', "\\\\").replace('"', "\\\"");
        writeln!(
            jf,
            "  {{\"n\": {}, \"k\": {}, \"d\": {}, \"A_d\": {}, \"prev_live\": {}, \"provenance\": \"{}\", \"rows\": [{}]}}{}",
            r.n, r.k, r.d, r.ad, r.prev_live, prov_esc, row_strs.join(", "), comma
        ).unwrap();
    }
    writeln!(jf, "]").unwrap();
}

fn propagate_records7(tables: &Tables7, records: &Mutex<HashMap<(usize, usize), VerifiedCode7>>) {
    for round in 1..=8 {
        let snap: Vec<VerifiedCode7> = records.lock().unwrap().values().cloned().collect();
        let before = snap.len();
        for rec in &snap {
            // 1. Puncture
            if rec.n > rec.k + 1 && rec.d > 2 && tables.beats(rec.n - 1, rec.k, rec.d - 1) {
                for col in [rec.n - 1, 0, rec.n / 2] {
                    let mut nr = vec![Word104x7::default(); rec.k];
                    for i in 0..rec.k {
                        let mut p = 0;
                        for j in 0..rec.n { if j != col { nr[i].v[p] = rec.rows[i].v[j]; p += 1; } }
                    }
                    if register_verified7(nr, rec.n - 1, format!("Puncture([{}, {}, {}]_7, col={})", rec.n, rec.k, rec.d, col), tables, records).is_some() {
                        break;
                    }
                }
            }
            // 2. Pad
            if rec.n < MAX_N && tables.beats(rec.n + 1, rec.k, rec.d) {
                register_verified7(rec.rows.clone(), rec.n + 1, format!("Pad([{}, {}, {}]_7)", rec.n, rec.k, rec.d), tables, records);
            }
            // 3. Shorten
            if rec.k > 2 && rec.n > rec.k && tables.beats(rec.n - 1, rec.k - 1, rec.d) {
                let col = rec.n - 1;
                let mut piv = None;
                for i in 0..rec.k { if rec.rows[i].v[col] != 0 { piv = Some(i); break; } }
                if let Some(p) = piv {
                    let inv = INV7[rec.rows[p].v[col] as usize];
                    let prow = rec.rows[p].scale(inv);
                    let mut nr = Vec::with_capacity(rec.k - 1);
                    for i in 0..rec.k {
                        if i == p { continue; }
                        let mut w = rec.rows[i];
                        let ci = w.v[col];
                        if ci != 0 { w = w.add(&prow.scale((7 - ci) % 7)); }
                        let mut w2 = Word104x7::default();
                        for j in 0..col { w2.v[j] = w.v[j]; }
                        nr.push(w2);
                    }
                    register_verified7(nr, rec.n - 1, format!("Shorten([{}, {}, {}]_7)", rec.n, rec.k, rec.d), tables, records);
                }
            }
        }
        let after = records.lock().unwrap().len();
        if after == before { break; }
        println!("  GF(7) propagation round {}: +{} cells", round, after - before);
    }
}

fn eval_surviving_core7(
    ctx: &CrtQcContext7, f2_crt: &mut [u32], perm_last: &[u32], d_sub: u8,
    ext_tuples: &[Vec<u32>], abort_any: u8, max_tail_budget: usize,
    tables: &Tables7, records: &Mutex<HashMap<(usize, usize), VerifiedCode7>>,
    stop_flag: &AtomicBool, t_start: &Instant, time_cap_ms: u64,
) {
    let m = ctx.m;
    let lam = ctx.lam;
    let k = ctx.k;
    let n0 = 2 * m;
    let base_live = tables.live_lb[n0][k];
    let tag = if lam == 1 { "GF7-QC" } else { "GF7-QT" };

    if ctx.ext_count == 0 {
        if tables.beats(n0, k, d_sub as u32) {
            let f2p = ctx.crt_to_poly(f2_crt);
            let (rows, n) = build_qt_generator_matrix_gf7(m, lam, &ctx.h, &[Poly7::one(), f2p], None, &[]);
            register_verified7(rows, n, format!("{} m={} lam={} k={} h=({}) f2=({})", tag, m, lam, k, poly7_to_string(&ctx.h), poly7_to_string(&f2p)), tables, records);
        }
        return;
    }

    let ext_size = 7usize.pow(ctx.r_ext as u32);
    let mut def = vec![0u32; ext_size];
    for et in ext_tuples {
        if stop_flag.load(Ordering::Relaxed) { return; }
        if time_cap_ms > 0 && t_start.elapsed().as_millis() as u64 >= time_cap_ms {
            stop_flag.store(true, Ordering::Relaxed);
            return;
        }
        for i in 0..ctx.ext_count { f2_crt[i] = et[i]; }
        let w_rpoly = match ctx.eval_index2_ext_only(f2_crt, perm_last, d_sub, abort_any) {
            Some(w) => w,
            None => continue,
        };
        let d_sub_ex = w_rpoly[0] as u32;
        let d_pure = *w_rpoly.iter().min().unwrap() as u32;
        if tables.beats(n0, k, d_pure) {
            let f2p = ctx.crt_to_poly(f2_crt);
            let (rows, n) = build_qt_generator_matrix_gf7(m, lam, &ctx.h, &[Poly7::one(), f2p], None, &[]);
            register_verified7(rows, n, format!("{} m={} lam={} k={} h=({}) f2=({})", tag, m, lam, k, poly7_to_string(&ctx.h), poly7_to_string(&f2p)), tables, records);
        }
        if d_sub_ex > base_live {
            for d_target in (base_live + 1)..=d_sub_ex {
                let max_n = tables.max_winning_n(k, d_target).min(MAX_N).min(n0 + max_tail_budget);
                if max_n <= n0 { continue; }
                let max_t = max_n - n0;
                for si in 1..ext_size { def[si] = d_target.saturating_sub(w_rpoly[si] as u32); }
                if let Some(tail) = solve_tail7(ctx.r_ext, &def, max_t) {
                    if tables.beats(n0 + tail.len(), k, d_target) {
                        let f2p = ctx.crt_to_poly(f2_crt);
                        let (rows, n) = build_qt_generator_matrix_gf7(m, lam, &ctx.h, &[Poly7::one(), f2p], Some(&ctx.h_ext), &tail);
                        register_verified7(rows, n, format!("{}+X m={} lam={} k={} r_ext={} tail={} h=({}) h_ext=({}) f2=({}) tail={:?}", tag, m, lam, k, ctx.r_ext, tail.len(), poly7_to_string(&ctx.h), poly7_to_string(&ctx.h_ext), poly7_to_string(&f2p), tail), tables, records);
                    }
                }
            }
        }
    }
}

fn search_gf7_index2(
    ctx: &CrtQcContext7, tables: &Tables7, records: &Mutex<HashMap<(usize, usize), VerifiedCode7>>,
    max_tail_budget: usize, time_cap_ms: u64,
) -> bool {
    let n0 = 2 * ctx.m;
    let k = ctx.k;
    if n0 > MAX_N { return true; }
    let base_live = tables.live_lb[n0][k];
    if base_live == 0 { return true; }
    let min_sub_d_u32 = base_live + 1;
    if tables.max_winning_n(k, min_sub_d_u32) < n0 { return true; }
    let min_sub_d = min_sub_d_u32 as u8;
    let abort_any: u8 = if ctx.r_ext == 0 { min_sub_d } else { min_sub_d_u32.saturating_sub(max_tail_budget as u32) as u8 };

    let n_fac = ctx.factors.len();
    let n_core = n_fac - ctx.ext_count;
    let n_outer = n_core - 1;
    let last_idx = n_fac - 1;

    let mut ext_tuples: Vec<Vec<u32>> = vec![vec![0u32; ctx.ext_count]];
    for i in 0..ctx.ext_count {
        let q = ctx.factors[i].q;
        let mut nxt = Vec::with_capacity(ext_tuples.len() * q);
        for t in &ext_tuples {
            for v in 0..q { let mut t2 = t.clone(); t2[i] = v as u32; nxt.push(t2); }
        }
        ext_tuples = nxt;
    }

    let mut valid_per_core: Vec<Vec<u32>> = Vec::with_capacity(n_core);
    for local_i in 0..n_core {
        let fi_idx = ctx.ext_count + local_i;
        let fi = &ctx.factors[fi_idx];
        let stride = fi.stride;
        let mut vals = Vec::new();
        let cands: Vec<u32> = if fi_idx == ctx.piv_idx { fi.orbit_reps.clone() } else { (0..fi.q as u32).collect() };
        for fv in cands {
            if fi_idx != ctx.piv_idx && fv == 0 && fi.q > 1 {
                let mut ok0 = true;
                for &u in &fi.orbit_reps { if ctx.weights[(u as usize) * stride] < min_sub_d { ok0 = false; break; } }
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

    let t_start = Instant::now();
    let stop_flag = AtomicBool::new(false);
    let last_vals = &valid_per_core[n_core - 1];
    if n_core == 1 {
        let last_fi = &ctx.factors[last_idx];
        let mut f2_crt = vec![0u32; n_fac];
        for &fv in last_vals {
            if stop_flag.load(Ordering::Relaxed) { break; }
            f2_crt[last_idx] = fv;
            let perm = last_fi.build_mul_table(fv);
            let d_sub = ctx.eval_last_factor_only(&perm, min_sub_d);
            if d_sub >= min_sub_d {
                eval_surviving_core7(ctx, &mut f2_crt, &perm, d_sub, &ext_tuples, abort_any, max_tail_budget, tables, records, &stop_flag, &t_start, time_cap_ms);
            }
        }
        return !stop_flag.load(Ordering::Relaxed);
    }

    let n_threads = env_threads();

    fn dfs_recurse7(
        depth: usize, n_outer: usize, ctx: &CrtQcContext7, f2_crt: &mut [u32],
        valid_per_core: &[Vec<u32>], w_sub_perm: &[u8], perm_last: &[u32], d_acc: u8,
        min_sub_d: u8, ext_tuples: &[Vec<u32>], abort_any: u8, max_tail_budget: usize,
        tables: &Tables7, records: &Mutex<HashMap<(usize, usize), VerifiedCode7>>,
        stop_flag: &AtomicBool, t_start: &Instant, time_cap_ms: u64, nodes: &mut u64,
    ) {
        if stop_flag.load(Ordering::Relaxed) { return; }
        let active_fi = ctx.factors.len() - 2 - depth;
        let local_i = active_fi - ctx.ext_count;
        for &fv in &valid_per_core[local_i] {
            *nodes += 1;
            if (*nodes & 255) == 0 && time_cap_ms > 0 && t_start.elapsed().as_millis() as u64 >= time_cap_ms {
                stop_flag.store(true, Ordering::Relaxed);
                return;
            }
            f2_crt[active_fi] = fv;
            let d_st = ctx.eval_stratum_permuted(depth, f2_crt, w_sub_perm, min_sub_d);
            if d_st < min_sub_d { continue; }
            let d_next = d_acc.min(d_st);
            if depth + 1 == n_outer {
                eval_surviving_core7(ctx, f2_crt, perm_last, d_next, ext_tuples, abort_any, max_tail_budget, tables, records, stop_flag, t_start, time_cap_ms);
            } else {
                dfs_recurse7(depth + 1, n_outer, ctx, f2_crt, valid_per_core, w_sub_perm, perm_last, d_next, min_sub_d, ext_tuples, abort_any, max_tail_budget, tables, records, stop_flag, t_start, time_cap_ms, nodes);
            }
            if stop_flag.load(Ordering::Relaxed) { return; }
        }
    }

    if ctx.sub_len <= 1_000_000 {
        let next_idx = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..n_threads.min(last_vals.len().max(1)) {
                s.spawn(|| {
                    let mut w_sub_perm = vec![0u8; ctx.sub_len];
                    let mut f2_crt = vec![0u32; n_fac];
                    let mut nodes = 0u64;
                    let last_fi = &ctx.factors[last_idx];
                    loop {
                        if stop_flag.load(Ordering::Relaxed) { break; }
                        if time_cap_ms > 0 && t_start.elapsed().as_millis() as u64 >= time_cap_ms {
                            stop_flag.store(true, Ordering::Relaxed);
                            break;
                        }
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if idx >= last_vals.len() { break; }
                        let fv_last = last_vals[idx];
                        f2_crt[last_idx] = fv_last;
                        let perm_last = last_fi.build_mul_table(fv_last);
                        let d_last = ctx.eval_last_factor_only(&perm_last, min_sub_d);
                        if d_last < min_sub_d { continue; }
                        ctx.permute_sub_weights(&perm_last, &mut w_sub_perm);
                        dfs_recurse7(0, n_outer, ctx, &mut f2_crt, &valid_per_core, &w_sub_perm, &perm_last, d_last, min_sub_d, &ext_tuples, abort_any, max_tail_budget, tables, records, &stop_flag, &t_start, time_cap_ms, &mut nodes);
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
            if time_cap_ms > 0 && t_start.elapsed().as_millis() as u64 >= time_cap_ms {
                stop_flag.store(true, Ordering::Relaxed);
                break;
            }
            let perm_last = last_fi.build_mul_table(fv_last);
            let d_last = ctx.eval_last_factor_only(&perm_last, min_sub_d);
            if d_last < min_sub_d { continue; }
            ctx.permute_sub_weights(&perm_last, &mut w_sub_perm);
            let next_fo = AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..n_threads.min(first_outer_vals.len().max(1)) {
                    let wsp = &w_sub_perm;
                    let pl = &perm_last;
                    s.spawn(|| {
                        let mut f2_crt = vec![0u32; n_fac];
                        f2_crt[last_idx] = fv_last;
                        let mut nodes = 0u64;
                        loop {
                            if stop_flag.load(Ordering::Relaxed) { break; }
                            if time_cap_ms > 0 && t_start.elapsed().as_millis() as u64 >= time_cap_ms {
                                stop_flag.store(true, Ordering::Relaxed);
                                break;
                            }
                            let idx = next_fo.fetch_add(1, Ordering::Relaxed);
                            if idx >= first_outer_vals.len() { break; }
                            let fv0 = first_outer_vals[idx];
                            f2_crt[first_outer_fi] = fv0;
                            let d_st = ctx.eval_stratum_permuted(0, &f2_crt, wsp, min_sub_d);
                            if d_st < min_sub_d { continue; }
                            let d_next = d_last.min(d_st);
                            if n_outer == 1 {
                                eval_surviving_core7(ctx, &mut f2_crt, pl, d_next, &ext_tuples, abort_any, max_tail_budget, tables, records, &stop_flag, &t_start, time_cap_ms);
                            } else {
                                dfs_recurse7(1, n_outer, ctx, &mut f2_crt, &valid_per_core, wsp, pl, d_next, min_sub_d, &ext_tuples, abort_any, max_tail_budget, tables, records, &stop_flag, &t_start, time_cap_ms, &mut nodes);
                            }
                        }
                    });
                }
            });
        }
    }
    !stop_flag.load(Ordering::Relaxed)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out_json = args.get(1).map(|s| s.as_str()).unwrap_or("records_phase2_gf7_k10.json");
    let _ = RECORD7_OUT_PATH.set(out_json.to_string());
    let tbl_path = if std::path::Path::new("codetables_gf7.json").exists() { "codetables_gf7.json" } else { "../codetables_gf7.json" };
    let tables = Tables7::load(tbl_path);
    let records: Mutex<HashMap<(usize, usize), VerifiedCode7>> = Mutex::new(HashMap::new());
    let mut prev_cnt = 0usize;
    let t0 = Instant::now();

    println!("=== Phase 2 CPU GF(7) K10: k=10 r_ext=2 (m=48,40,36,32,30,24) + Deep m=38 k=10..11 (r<=3) + Negacyclic m=48 (threads={}) ===", env_threads());
    let _ = std::io::stdout().flush();

    // (lam, m, ks, max_rext, cap_ms, sub_cap)
    let jobs: &[(u8, usize, &[usize], usize, u64, usize)] = &[
        // 1. Wide-open n>90 GF(7) k=10 (0 outside claims above n=90 for k>=9!): m=48 k=10 (core k=8!)
        (1, 48, &[10],       2,  4_000, 2000),
        // 2. Factor-rich k=10 (r_ext=2, core k=8) + k=8..9 across m=40, 36, 32, 30, and uncapped m=24
        (1, 40, &[10, 9, 8], 2,  4_000, 1000),
        (1, 36, &[10],       2,  4_000, 1000),
        (1, 32, &[10, 9],    2,  4_000, 1000),
        (1, 30, &[10, 9],    2,  4_000, 1000),
        (1, 24, &[10],       2,  6_000, 1000),
        // 3. Deep m=38 k=11 (fast cubic r_ext=3 core k=8 + deep 45s/ctx r_ext=2) & unfinished m=38 k=10
        (1, 38, &[11],       3, 45_000,   64),
        (1, 38, &[10],       3, 25_000,  200),
        // 4. Negacyclic x^48 + 1 (n0=96, k=8..10, 0 outside claims above n=90 for k>=9!)
        (6, 48, &[8, 9, 10], 2,  4_000, 1000),
    ];

    for &(lam, m, ks, max_rext, cap_ms, sub_cap) in jobs {
        let n0 = 2 * m;
        if n0 > MAX_N || m % 7 == 0 { continue; }
        let tag = match lam { 1 => "GF7-K10-QC", 6 => "GF7-K10-QT(-1)", _ => "GF7-K10-QT" };
        let factors = factor7_xmlam(m, lam);
        for &k in ks {
            if k >= m || k > 11 { continue; }
            let mut has_gap = false;
            for nn in n0..=(n0 + 10).min(MAX_N) {
                if tables.live_ub[nn][k] > tables.live_lb[nn][k] && tables.live_lb[nn][k] > 0 {
                    has_gap = true;
                    break;
                }
            }
            if !has_gap { continue; }
            let subsets = unique_factor7_subsets(m, lam, &factors, k);
            let mut valid: Vec<Vec<Poly7>> = subsets
                .into_iter()
                .map(|sub| sub.into_iter().map(|i| factors[i]).collect::<Vec<Poly7>>())
                .filter(|sp| sp.iter().all(|p| (p.deg as usize) <= 6))
                .collect();
            if valid.is_empty() { continue; }
            // Sort so subsets with linear/quadratic extension factors (r_ext=2!) come FIRST!
            valid.sort_by_key(|sp| {
                let small_deg: usize = sp.iter().filter(|p| p.deg <= 2).map(|p| p.deg as usize).sum();
                let has_rext2 = if small_deg >= 2 { 0usize } else { 1usize };
                (has_rext2, sp.len(), std::cmp::Reverse(sp.iter().map(|p| p.deg).max().unwrap_or(0)))
            });

            let tk = Instant::now();
            let mut ctx_done = 0usize;
            let mut ctx_exh = 0usize;

            for sub_polys in valid.iter().take(sub_cap) {
                let mut polys = sub_polys.clone();
                polys.sort_by_key(|p| (p.deg, p.c));
                let small_cnt = polys.iter().take_while(|p| (p.deg as usize) <= max_rext).count().min(8);
                let mut splits = Vec::new();
                if k <= 9 { splits.push((Vec::new(), polys.clone())); }
                for mask in 1usize..(1usize << small_cnt) {
                    let mut ex = Vec::new();
                    let mut co = Vec::new();
                    let mut sd = 0usize;
                    for i in 0..polys.len() {
                        if i < small_cnt && ((mask >> i) & 1) != 0 { ex.push(polys[i]); sd += polys[i].deg as usize; }
                        else { co.push(polys[i]); }
                    }
                    let max_core = if k == 11 { 9 } else { 8 };
                    if !co.is_empty() && sd >= 1 && sd <= max_rext && (k - sd) <= max_core {
                        if k == 11 && sd < 2 { continue; }
                        splits.push((ex, co));
                    }
                }
                splits.sort_by_key(|(ex, _)| std::cmp::Reverse(ex.iter().map(|p| p.deg as usize).sum::<usize>()));
                splits.truncate(6);

                for (ex, co) in splits {
                    let mut est_core: u128 = 1;
                    let mut max_ord = 1usize;
                    for &p in &co {
                        let fi = FactorInfo7::new(p, 0);
                        est_core = est_core.saturating_mul(fi.q as u128);
                        if fi.orb_order > max_ord { max_ord = fi.orb_order; }
                    }
                    est_core /= max_ord as u128;
                    if est_core > 20_000_000 { continue; }
                    let ctx = CrtQcContext7::new(m, lam, &ex, &co);
                    let exh = search_gf7_index2(&ctx, &tables, &records, 10, cap_ms);
                    ctx_done += 1;
                    if exh { ctx_exh += 1; }
                }
            }
            let cur_cnt = records.lock().unwrap().len();
            if cur_cnt > prev_cnt {
                let map = records.lock().unwrap();
                export_records7(out_json, &map);
                prev_cnt = cur_cnt;
            }
            if ctx_done > 0 {
                println!(
                    "  [{}] m={:2} (n0={:3}) k={:2} | subs={:4} ctx={:4} (exh={:4}) | {:.2}s | records={}",
                    tag, m, n0, k, valid.len(), ctx_done, ctx_exh, tk.elapsed().as_secs_f64(), cur_cnt
                );
                let _ = std::io::stdout().flush();
            }
        }
    }

    propagate_records7(&tables, &records);
    let map = records.lock().unwrap();
    export_records7(out_json, &map);
    println!("\n=== Phase 2 GF(7) K10 CPU DONE in {:.1}s: {} NEW VERIFIED GF(7) RECORDS!! ===", t0.elapsed().as_secs_f64(), map.len());
}
