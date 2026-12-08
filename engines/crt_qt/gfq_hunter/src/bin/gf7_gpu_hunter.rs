/// Native RTX 5070 Ti (Blackwell CC 12.0) CUDA GPU Engine for GF(7) Index l >= 3 QC & QT(lam) + Construction X!
///
/// Exploits our field-agnostic Blackwell V3 Mixed-Radix CRT + Discrete-Log Coalesced Inner-Factor Duplication
/// + CRT-Sparse Witness Sorting + Per-Warp Kill-Row Cache CUDA kernel to sweep GF(7) l = 3..6 (n0 = 54..100, k = 8..10)
/// with exact PG(r-1, 7) Construction X lifting, polite CPU thread cap (default 2 threads so CPU peers stay uncontended),
/// clean separate logging (core_best, pure_best, ext_best, verified ties/records), tie banking, and built-in --self-test.

use std::collections::{HashMap, HashSet};
use std::ffi::{c_char, c_int, c_void, CString};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const INV7: [u8; 7] = [0, 1, 4, 5, 2, 3, 6];
const MAX_N: usize = 100;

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

fn cpu_threads() -> usize {
    std::env::var("GF7_GPU_CPU_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(2)
        .clamp(1, 8)
}

// ============================================================================
// Tables7 (codetables_gf7.json + 185-cell external floors + all held GF(7) files)
// ============================================================================
struct Tables7 {
    live_lb: Vec<Vec<u32>>,
    _live_ub: Vec<Vec<u32>>,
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
        for rf in &[
            "records_phase2_gf7_cpu.json",
            "records_phase2_gf7_v3.json",
            "records_phase2_gf7_r3.json",
            "records_phase2_gf7_k11.json",
            "records_phase2_gf7_k10.json",
            "records_phase2_gf7_gpu.json",
            "records_derived_gf7.json",
            "records_uplift_gf7.json",
        ] {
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
                if raised > 0 {
                    println!("[Tables7] Loaded {} held GF(7) floors from {}", raised, rf);
                }
            }
        }
        Self { live_lb, _live_ub: live_ub }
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

// ============================================================================
// Exact GF(7)[x] Polynomial Arithmetic & Factorization
// ============================================================================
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
        for i in 0..lim { r.c[i] = (self.c[i] + 7 - o.c[i]) % 7; }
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
    fn hash64(&self) -> u64 {
        let mut h = 0x517cc1b727220a95u64;
        for i in 0..=self.deg.max(0) as usize {
            h = h.wrapping_mul(0x100000001b3) ^ (self.c[i] as u64);
        }
        h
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
            if i + j < 56 { r.c[i + j] = (r.c[i + j] + ai * b.c[j]) % 7; }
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
        if b.c[j] != 0 { acc = acc.add(&cur.scale(b.c[j])); }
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
            if idx < m { r.c[idx] = (r.c[idx] + ai * bj) % 7; }
            else { r.c[idx - m] = (r.c[idx - m] + ai * bj * lam) % 7; }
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

// ============================================================================
// Exact Word104x7 & Verifier
// ============================================================================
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

    let n_threads = cpu_threads().min(tasks.len().max(1));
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

// ============================================================================
// FactorInfo7 (ALWAYS builds u16 log_tbl & exp_tbl for ALL deg = 1..=5!)
// ============================================================================
#[derive(Clone)]
struct FactorInfo7 {
    poly: Poly7,
    deg: usize,
    q: usize,
    stride: usize,
    orbit_reps: Vec<u16>,
    orb_order: usize,
    mul_full: Vec<u16>,
    log_tbl: Vec<u16>,
    exp_tbl: Vec<u16>,
}

impl FactorInfo7 {
    fn new(p: Poly7, stride: usize) -> Self {
        let p_monic = p.make_monic();
        let deg = p_monic.deg as usize;
        assert!(deg >= 1 && deg <= 5, "GF(7) GPU factor deg {} > 5 (exceeds u16)", deg);
        let q = 7usize.pow(deg as u32);
        let mut x_mul = vec![0u16; q];
        let mut s3_mul = vec![0u16; q];
        for u in 1..q {
            let pu = Poly7::unpack(u, deg);
            let px = poly7_mod(&pu.shl(1), &p_monic);
            x_mul[u] = px.pack(deg) as u16;
            s3_mul[u] = pu.scale(3).pack(deg) as u16;
        }
        let mut seen = vec![false; q];
        seen[0] = true;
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
                    let ns = s3_mul[cur] as usize;
                    if !seen[ns] { seen[ns] = true; stack.push(ns); }
                }
                if u == 1 { orb_order = len; }
            }
        }
        // ALWAYS compute discrete log/exp tables for ALL deg 1..=5 (needed by GPU w_log!)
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
        assert!(!prim.is_zero(), "Failed to find primitive element for deg={} q={}", deg, q);
        let mut log_tbl = vec![0u16; q];
        let mut exp_tbl = vec![0u16; 2 * ord];
        let mut cur = Poly7::one();
        for e in 0..ord {
            let v = cur.pack(deg) as u16;
            log_tbl[v as usize] = e as u16;
            exp_tbl[e] = v;
            exp_tbl[e + ord] = v;
            cur = poly7_mulmod(&cur, &prim, &p_monic);
        }

        let mut fi = Self {
            poly: p_monic, deg, q, stride, orbit_reps, orb_order,
            mul_full: Vec::new(), log_tbl, exp_tbl,
        };
        if q <= 343 {
            let mut mf = vec![0u16; q * q];
            for f in 0..q {
                let row = fi.build_mul_table(f as u16);
                mf[f * q..(f + 1) * q].copy_from_slice(&row);
            }
            fi.mul_full = mf;
        }
        fi
    }

    fn build_mul_table(&self, f: u16) -> Vec<u16> {
        let mut tbl = vec![0u16; self.q];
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
        for u in 1..self.q { tbl[u] = polys[u].pack(self.deg) as u16; }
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

// ============================================================================
// CrtQcContext7 (arbitrary l >= 2, k <= 10)
// ============================================================================
struct CrtQcContext7 {
    m: usize,
    lam: u8,
    h: Poly7,
    k: usize,
    factors: Vec<FactorInfo7>,
    ext_count: usize,
    r_ext: usize,
    h_ext: Poly7,
    core_total: usize,
    idempotents: Vec<Poly7>,
    weights: Vec<u8>,
    sidx_to_rpoly: Vec<usize>,
    ext_orbits: Vec<Vec<usize>>,
    piv_idx: usize,
    core_outer_list: Vec<(usize, Vec<u16>)>,
}

impl CrtQcContext7 {
    fn new(m: usize, lam: u8, ext_polys: &[Poly7], core_polys_in: &[Poly7]) -> Self {
        let mut core_polys = core_polys_in.to_vec();
        if core_polys.len() >= 2 {
            // Put largest sweet-spot factor (deg 2..=4, q = 49..2401) LAST for optimal warp coalescing!
            let infos: Vec<(usize, usize, usize)> = core_polys.iter().enumerate().map(|(i, p)| {
                let fi = FactorInfo7::new(*p, 0);
                (i, fi.deg, fi.orb_order)
            }).collect();
            let last_pick = infos.iter().min_by_key(|&&(_, d, ord)| {
                let sweet = if d >= 2 && d <= 4 { 0usize } else { 1usize };
                (sweet, std::cmp::Reverse(d), ord)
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
        assert!(k <= 10, "GF(7) GPU CRT k={} > 10", k);

        let mut h_ext = Poly7::one();
        for p in ext_polys { h_ext = poly7_mul(&h_ext, p); }
        let r_ext = h_ext.deg as usize;
        let k_core = k - r_ext;
        let core_total = 7usize.pow(k_core as u32);
        let total_len = 7usize.pow(k as u32);

        let mut strides = vec![0usize; n_fac];
        let mut cur_stride = 1usize;
        for i in (ext_count..n_fac).rev() {
            strides[i] = cur_stride;
            cur_stride *= 7usize.pow(all_polys[i].deg as u32);
        }
        assert_eq!(cur_stride, core_total);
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
            let n_threads = cpu_threads().min(49);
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

        let mut core_outer_list: Vec<(usize, Vec<u16>)> = Vec::new();
        {
            let mut cur_u = vec![0u16; n_outer];
            fn gen_all(pos: usize, outer_start: usize, n_outer: usize, factors: &[FactorInfo7], cur_u: &mut Vec<u16>, cur_pc: usize, out: &mut Vec<(usize, Vec<u16>)>) {
                if pos == n_outer { out.push((cur_pc, cur_u.clone())); return; }
                let fi = &factors[outer_start + pos];
                for u in 0..fi.q {
                    cur_u[pos] = u as u16;
                    gen_all(pos + 1, outer_start, n_outer, factors, cur_u, cur_pc + u * fi.stride, out);
                }
            }
            gen_all(0, outer_start, n_outer, &factors, &mut cur_u, 0, &mut core_outer_list);
        }

        Self {
            m, lam, h, k, factors, ext_count, r_ext, h_ext, core_total,
            idempotents, weights, sidx_to_rpoly, ext_orbits, piv_idx, core_outer_list,
        }
    }

    fn eval_ext_only_l(&self, fs_crt: &[Vec<u16>], perms_vec: &[Vec<u16>], d_sub: u8, abort_any: u8) -> Option<Vec<u8>> {
        let ext_size = 7usize.pow(self.r_ext as u32);
        if ext_size == 1 { return Some(vec![d_sub]); }
        let l_extra = fs_crt.len();
        let n_fac = self.factors.len();
        let q_last = self.factors[n_fac - 1].q;
        let w = &self.weights;
        let outer_start = self.ext_count;
        let outer_end = n_fac - 1;

        let mut core_rows: Vec<(usize, [usize; 6])> = Vec::with_capacity(self.core_outer_list.len());
        for &(pc0, ref u_tup) in &self.core_outer_list {
            let mut pcs = [0usize; 6];
            for b in 0..l_extra {
                let mut pc = 0usize;
                for (j, fi_idx) in (outer_start..outer_end).enumerate() {
                    let prod = self.factors[fi_idx].mul_scalar(u_tup[j], fs_crt[b][fi_idx]);
                    pc += (prod as usize) * self.factors[fi_idx].stride;
                }
                pcs[b] = pc;
            }
            core_rows.push((pc0, pcs));
        }

        let mut w_rpoly = vec![255u8; ext_size];
        w_rpoly[0] = d_sub;
        for orb in &self.ext_orbits {
            let sidx = orb[0];
            if sidx == 0 { continue; }
            let s_base0 = sidx * self.core_total;
            let mut s_bases = [0usize; 6];
            for b in 0..l_extra {
                let mut sb = 0usize;
                let mut rem = sidx;
                for i in (0..self.ext_count).rev() {
                    let ui = (rem % self.factors[i].q) as u16;
                    rem /= self.factors[i].q;
                    let prod = self.factors[i].mul_scalar(ui, fs_crt[b][i]);
                    sb += (prod as usize) * self.factors[i].stride;
                }
                s_bases[b] = sb;
            }
            let mut min_w = 255u8;
            for &(pc0, ref pcs) in &core_rows {
                let r0 = &w[s_base0 + pc0..s_base0 + pc0 + q_last];
                match l_extra {
                    1 => {
                        let r1 = &w[s_bases[0] + pcs[0]..s_bases[0] + pcs[0] + q_last];
                        let p1 = &perms_vec[0];
                        for u in 0..q_last {
                            let wt = unsafe { *r0.get_unchecked(u) + *r1.get_unchecked(*p1.get_unchecked(u) as usize) };
                            if wt < min_w { min_w = wt; }
                        }
                    }
                    2 => {
                        let r1 = &w[s_bases[0] + pcs[0]..s_bases[0] + pcs[0] + q_last];
                        let r2 = &w[s_bases[1] + pcs[1]..s_bases[1] + pcs[1] + q_last];
                        let p1 = &perms_vec[0];
                        let p2 = &perms_vec[1];
                        for u in 0..q_last {
                            let wt = unsafe {
                                *r0.get_unchecked(u)
                                    + *r1.get_unchecked(*p1.get_unchecked(u) as usize)
                                    + *r2.get_unchecked(*p2.get_unchecked(u) as usize)
                            };
                            if wt < min_w { min_w = wt; }
                        }
                    }
                    3 => {
                        let r1 = &w[s_bases[0] + pcs[0]..s_bases[0] + pcs[0] + q_last];
                        let r2 = &w[s_bases[1] + pcs[1]..s_bases[1] + pcs[1] + q_last];
                        let r3 = &w[s_bases[2] + pcs[2]..s_bases[2] + pcs[2] + q_last];
                        let p1 = &perms_vec[0];
                        let p2 = &perms_vec[1];
                        let p3 = &perms_vec[2];
                        for u in 0..q_last {
                            let wt = unsafe {
                                *r0.get_unchecked(u)
                                    + *r1.get_unchecked(*p1.get_unchecked(u) as usize)
                                    + *r2.get_unchecked(*p2.get_unchecked(u) as usize)
                                    + *r3.get_unchecked(*p3.get_unchecked(u) as usize)
                            };
                            if wt < min_w { min_w = wt; }
                        }
                    }
                    _ => {
                        for u in 0..q_last {
                            let mut wt = unsafe { *r0.get_unchecked(u) };
                            for b in 0..l_extra {
                                let rb = &w[s_bases[b] + pcs[b]..s_bases[b] + pcs[b] + q_last];
                                wt = wt.saturating_add(unsafe { *rb.get_unchecked(*perms_vec[b].get_unchecked(u) as usize) });
                            }
                            if wt < min_w { min_w = wt; }
                        }
                    }
                }
                if min_w < abort_any { return None; }
            }
            for &s in orb {
                w_rpoly[self.sidx_to_rpoly[s]] = min_w;
            }
        }
        Some(w_rpoly)
    }

    fn crt_to_poly(&self, f_crt: &[u16]) -> Poly7 {
        let mut poly = Poly7::ZERO;
        for (i, &fi) in f_crt.iter().enumerate() {
            let fp = Poly7::unpack(fi as usize, self.factors[i].deg);
            poly = poly.add(&poly7_mulmod(&fp, &self.idempotents[i], &self.h));
        }
        poly7_mod(&poly, &self.h)
    }
}

// ============================================================================
// Exact PG(r-1, 7) Construction X Tail Solver (r_ext = 0, 1, 2, 3)
// ============================================================================
fn solve_tail7(r_ext: usize, def: &[u32], max_t: usize) -> Option<Vec<u32>> {
    if r_ext == 0 { return Some(Vec::new()); }
    if r_ext == 1 {
        let mut dmax = 0u32;
        for s in 1..7 { dmax = dmax.max(def[s]); }
        if (dmax as usize) <= max_t { return Some(vec![1u32; dmax as usize]); }
        return None;
    }
    if r_ext == 2 {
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
            if active == 0 { return Some(chosen); }
        }
        return None;
    }
    None
}

// ============================================================================
// Record Storage, Tie Banking, & Propagation
// ============================================================================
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
static TIE7_STATE: std::sync::OnceLock<Mutex<(HashMap<(usize, usize), usize>, HashSet<String>)>> = std::sync::OnceLock::new();

fn maybe_bank_tie7(rows: &[Word104x7], n: usize, expected_d: u32, prov: &str, tables: &Tables7) -> bool {
    let k = rows.len();
    if n > MAX_N || k == 0 || k > 10 { return false; }
    let lb = tables.live_lb[n][k];
    if lb == 0 || expected_d != lb { return false; }
    // Bank ties where n+1..=n+6 could improve via chain_lift!
    let mut liftable = false;
    for step in 1..=6 {
        if n + step <= MAX_N && tables.live_lb[n + step][k] > 0 && expected_d + step as u32 > tables.live_lb[n + step][k] {
            liftable = true;
            break;
        }
    }
    if !liftable { return false; }
    if gf7_rank(rows, n) != k { return false; }
    let (d, ad) = exact_min_distance_gf7(rows, n);
    if d != lb { return false; }

    let mut row_strs = Vec::with_capacity(k);
    for r in rows {
        let s: String = (0..n).map(|j| (b'0' + r.v[j]) as char).collect();
        row_strs.push(s);
    }
    let rjson: Vec<String> = row_strs.iter().map(|s| format!("\"{}\"", s)).collect();
    let prov_esc = prov.replace('\\', "\\\\").replace('"', "\\\"");
    let line = format!(
        "{{\"q\": 7, \"n\": {}, \"k\": {}, \"d\": {}, \"A_d\": {}, \"provenance\": \"{}\", \"rows\": [{}]}}\n",
        n, k, d, ad, prov_esc, rjson.join(", ")
    );
    let sig = format!("{}:{}:{}", n, k, row_strs.join("|"));
    let st = TIE7_STATE.get_or_init(|| Mutex::new((HashMap::new(), HashSet::new())));
    let mut g = st.lock().unwrap();
    let cnt = g.0.get(&(n, k)).copied().unwrap_or(0);
    if cnt >= 40 || g.1.contains(&sig) { return false; }
    let wrote_ok = OpenOptions::new()
        .create(true)
        .append(true)
        .open("ties_gf7_gpu.jsonl")
        .and_then(|mut f| f.write_all(line.as_bytes()).and_then(|_| f.flush()))
        .is_ok();
    if !wrote_ok { return false; }
    g.1.insert(sig);
    g.0.insert((n, k), cnt + 1);
    true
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

fn register_verified7(
    rows: Vec<Word104x7>, n: usize, provenance: String, tables: &Tables7,
    records: &Mutex<HashMap<(usize, usize), VerifiedCode7>>,
) -> Option<(u32, u64)> {
    let k = rows.len();
    if n > MAX_N || k == 0 || k > 10 { return None; }
    if gf7_rank(&rows, n) != k { return None; }
    let (d, ad) = exact_min_distance_gf7(&rows, n);
    if !tables.beats(n, k, d) { return None; }
    let mut map = records.lock().unwrap();
    let better = map.get(&(n, k)).map_or(true, |p| d > p.d || (d == p.d && ad < p.ad));
    if better {
        let prev_live = tables.live_lb[n][k];
        let tag = if map.contains_key(&(n, k)) { "GF7-GPU IMPROVED" } else { "GF7-GPU RECORD  " };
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

fn propagate_records7(tables: &Tables7, records: &Mutex<HashMap<(usize, usize), VerifiedCode7>>) {
    for round in 1..=8 {
        let snap: Vec<VerifiedCode7> = records.lock().unwrap().values().cloned().collect();
        let before = snap.len();
        for rec in &snap {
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
            if rec.n < MAX_N && tables.beats(rec.n + 1, rec.k, rec.d) {
                register_verified7(rec.rows.clone(), rec.n + 1, format!("Pad([{}, {}, {}]_7)", rec.n, rec.k, rec.d), tables, records);
            }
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
        println!("  GF(7) GPU propagation round {}: +{} cells", round, after - before);
    }
}

// ============================================================================
// Blackwell CUDA Field-Agnostic V3 CRT Engine
// ============================================================================
const CUDA_KERNEL_GF7_V3_SRC: &str = r#"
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

__device__ uint32_t eval_subcode_warp7(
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
            if (l_extra == 2u) {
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
            } else if (l_extra == 4u) {
                const uint32_t b1 = off[0] * log_stride + (uint32_t)last_shift[0];
                const uint32_t b2 = off[1] * log_stride + (uint32_t)last_shift[1];
                const uint32_t b3 = off[2] * log_stride + (uint32_t)last_shift[2];
                const uint32_t b4 = off[3] * log_stride + (uint32_t)last_shift[3];
                for (uint32_t e_base = 0u; e_base < L_last; e_base += 32u) {
                    uint32_t e = e_base + lane;
                    if (e < L_last) {
                        uint32_t wt = (uint32_t)__ldg(w_log + base0 + e) + (uint32_t)__ldg(w_log + b1 + e) + (uint32_t)__ldg(w_log + b2 + e) + (uint32_t)__ldg(w_log + b3 + e) + (uint32_t)__ldg(w_log + b4 + e);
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

extern "C" __global__ void gpu_sa_gf7_v3(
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
        cur_score = eval_subcode_warp7(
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

        uint32_t try_score = eval_subcode_warp7(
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
struct FactorMetaGpu7 {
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
struct WarpStateGpu7 {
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

struct Gf7GpuEngine {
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

#[derive(Default, Clone, Copy)]
struct CtxStats {
    core_best_d: u32,
    pure_best_d: u32,
    ext_best_d: u32,
    ext_best_n: usize,
    ties_banked: usize,
    recs_added: usize,
}

impl Gf7GpuEngine {
    fn init() -> Option<Self> {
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

            let c_src = CString::new(CUDA_KERNEL_GF7_V3_SRC).unwrap();
            let c_fname = CString::new("gf7_sa_v3.cu").unwrap();
            let mut prog: *mut c_void = std::ptr::null_mut();
            assert_eq!(nvrtc_create(&mut prog, c_src.as_ptr(), c_fname.as_ptr(), 0, std::ptr::null(), std::ptr::null()), 0);
            let arch_opt = CString::new(format!("--gpu-architecture=compute_{}{}", cc_maj, cc_min)).unwrap();
            let opts = [arch_opt.as_ptr()];
            if nvrtc_compile(prog, 1, opts.as_ptr()) != 0 {
                let mut lsz = 0usize;
                nvrtc_log_sz(prog, &mut lsz);
                let mut lbuf = vec![0u8; lsz + 1];
                nvrtc_log(prog, lbuf.as_mut_ptr() as *mut c_char);
                eprintln!("GF7 NVRTC COMPILE ERROR:\n{}", String::from_utf8_lossy(&lbuf));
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
            assert_eq!(cu_mod_fn(&mut fn_sa, module, CString::new("gpu_sa_gf7_v3").unwrap().as_ptr()), 0);

            println!(
                "GF(7) Blackwell V3 GPU Engine READY: {} | CC {}.{} | {} SMs | {} MB L2 | PTX {} bytes | CPU_THREADS={}",
                gpu_name, cc_maj, cc_min, sm_count, l2_bytes / (1024 * 1024), ptx_sz, cpu_threads()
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

    fn run_gpu_core_sa(
        &self,
        ctx: &CrtQcContext7,
        l: usize,
        num_warps: u32,
        total_steps: u32,
        hit_min_d: u32,
        target_1fac: u32,
    ) -> (u32, Vec<(u16, u16, Vec<u16>)>) {
        let l_extra = l - 1;
        let n_core = ctx.factors.len() - ctx.ext_count;
        let piv_local = ctx.piv_idx.saturating_sub(ctx.ext_count);
        let sub_len = ctx.core_total;
        let w_sub = &ctx.weights[..sub_len];

        let last_fi = &ctx.factors[ctx.factors.len() - 1];
        let q_last = last_fi.q;
        let l_last = q_last - 1;
        let m_slots = sub_len / q_last;
        let log_stride = (2 * l_last + 3) & !3usize;
        if m_slots.saturating_mul(log_stride) > 1_600_000_000 {
            return (0, Vec::new());
        }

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

        let m_out = ctx.core_outer_list.len();
        if m_out > 80_000 {
            return (0, Vec::new());
        }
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
        let mut fmetas: Vec<FactorMetaGpu7> = Vec::with_capacity(n_core);

        let mut pool_rng = 0x7777555533331111u64 ^ ctx.h.hash64() ^ ((l as u64) << 40) ^ ((ctx.lam as u64) << 56);

        for local_i in 0..n_core {
            let fi = &ctx.factors[ctx.ext_count + local_i];
            let slot_stride = if local_i == n_core - 1 { 0u32 } else { (fi.stride / q_last) as u32 };
            let mut fm = FactorMetaGpu7 {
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
            assert_eq!((self.cu_mem_alloc)(&mut d_states, (num_warps as usize) * std::mem::size_of::<WarpStateGpu7>()), 0);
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
        let lo_steps = (total_steps as usize).min(400);
        let eff_total_steps = ((45_000_000usize / work_per_eval).clamp(lo_steps, total_steps as usize)) as u32;
        let max_per_chunk = ((2_500_000usize / work_per_eval).clamp(4, 400)) as u32;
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
        let mut a_seed: u64 = 0x9E3779B97F4A7C15u64 ^ ctx.h.hash64() ^ ((ctx.m as u64) << 16) ^ ((l as u64) << 40) ^ salt;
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
        (h_best_d, unique_hits)
    }

    fn search_gf7_index_l_gpu(
        &self,
        ctx: &CrtQcContext7,
        l: usize,
        num_warps: u32,
        total_steps: u32,
        max_tail_budget: usize,
        tables: &Tables7,
        records: &Mutex<HashMap<(usize, usize), VerifiedCode7>>,
    ) -> CtxStats {
    // NOTE: Core subcode check at (n0, k - r_ext) sees GPU hits passing hit_min_d (set from floor at dimension k).
    // Since table floors decrease monotonically with k, any beating core at k - r_ext strictly exceeds floor(n0, k) and is always seen.
    let mut stats = CtxStats::default();
        let m = ctx.m;
        let lam = ctx.lam;
        let k = ctx.k;
        let n0 = m * l;
        let l_extra = l - 1;
        let n_core = ctx.factors.len() - ctx.ext_count;
        if n0 > MAX_N || l_extra < 1 || l_extra > 6 || n_core == 0 || n_core > 6 {
            return stats;
        }
        let base_live = tables.live_lb[n0][k];
        if base_live == 0 { return stats; }
        let min_sub_d = base_live + 1;
        if tables.max_winning_n(k, min_sub_d) < n0 { return stats; }
        // Accept ties for r_ext=0 too so we can bank ties for chain_lift!
        let hit_min_d = if ctx.r_ext == 0 { base_live } else if ctx.r_ext <= 2 { min_sub_d } else { min_sub_d + 1 };
        let abort_any: u8 = if ctx.r_ext == 0 {
            base_live as u8
        } else {
            min_sub_d.saturating_sub(max_tail_budget as u32) as u8
        };

        let target_1fac = hit_min_d.saturating_sub(3);
        let (h_best_d, unique_hits) = self.run_gpu_core_sa(ctx, l, num_warps, total_steps, hit_min_d, target_1fac);
        stats.core_best_d = h_best_d;
        if ctx.r_ext == 0 {
            stats.pure_best_d = h_best_d;
        }
        if unique_hits.is_empty() {
            return stats;
        }

        let tag = if lam == 1 { "GF7-GPU-QC" } else { "GF7-GPU-QT" };
        let n_eval_cap = if k <= 9 { 64 } else { 32 };
        let n_eval = unique_hits.len().min(n_eval_cap);
        let n_threads = cpu_threads().min(n_eval.max(1));
        let next_hit = AtomicUsize::new(0);
        let pure_best = AtomicU32::new(stats.pure_best_d);
        let ext_best_pair = Mutex::new((0u32, 0usize));
        let ties_cnt = AtomicUsize::new(0);
        let recs_cnt = AtomicUsize::new(0);
        let hits_slice = &unique_hits[..n_eval];
        let last_fi = &ctx.factors[ctx.factors.len() - 1];

        std::thread::scope(|s| {
            for tid in 0..n_threads {
                let next_hit_ref = &next_hit;
                let pure_best_ref = &pure_best;
                let ext_best_ref = &ext_best_pair;
                let ties_ref = &ties_cnt;
                let recs_ref = &recs_cnt;
                s.spawn(move || {
                    let mut host_rng = 0x7711223344556688u64 ^ ctx.h.hash64() ^ ((tid as u64 + 1) * 0x9E3779B97F4A7C15u64);
                    let ext_size = 7usize.pow(ctx.r_ext as u32);
                    let mut def = vec![0u32; ext_size];
                    loop {
                        let hi = next_hit_ref.fetch_add(1, Ordering::Relaxed);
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
                            pure_best_ref.fetch_max(d_val as u32, Ordering::Relaxed);
                            if tables.beats(n0, k, d_val as u32) || d_val as u32 == base_live {
                                let mut fs_polys = vec![Poly7::one()];
                                for b in 0..l_extra { fs_polys.push(ctx.crt_to_poly(&fs_crt[b])); }
                                let (rows, n) = build_qt_generator_matrix_gf7(m, lam, &ctx.h, &fs_polys, None, &[]);
                                let fs_str: Vec<String> = fs_polys[1..].iter().map(poly7_to_string).collect();
                                let prov = format!("{} m={} lam={} l={} k={} h=({}) fs=[{}]", tag, m, lam, l, k, poly7_to_string(&ctx.h), fs_str.join("; "));
                                if tables.beats(n0, k, d_val as u32) {
                                    if register_verified7(rows, n, prov, tables, records).is_some() {
                                        recs_ref.fetch_add(1, Ordering::Relaxed);
                                    }
                                } else if maybe_bank_tie7(&rows, n, d_val as u32, &prov, tables) {
                                    ties_ref.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                            continue;
                        }

                        // Free core subcode check at (n0, k - r_ext)
                        {
                            let k_core = k - ctx.r_ext;
                            let core_lb = tables.live_lb[n0][k_core];
                            if tables.beats(n0, k_core, d_val as u32) || (core_lb > 0 && d_val as u32 == core_lb) {
                                let (h_core, _) = poly7_divmod(&ctx.h, &ctx.h_ext);
                                let mut fs_core = vec![Poly7::one()];
                                for b in 0..l_extra { fs_core.push(poly7_mod(&ctx.crt_to_poly(&fs_crt[b]), &h_core)); }
                                let (rows, n) = build_qt_generator_matrix_gf7(m, lam, &h_core, &fs_core, None, &[]);
                                let prov = format!("{}-Core m={} lam={} l={} k={} h=({})", tag, m, lam, l, k_core, poly7_to_string(&h_core));
                                if tables.beats(n0, k_core, d_val as u32) {
                                    if register_verified7(rows, n, prov, tables, records).is_some() {
                                        recs_ref.fetch_add(1, Ordering::Relaxed);
                                    }
                                } else if maybe_bank_tie7(&rows, n, d_val as u32, &prov, tables) {
                                    ties_ref.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        }

                        // Construction X extension trials
                        let total_combos = 7usize.saturating_pow((ctx.r_ext * l_extra) as u32);
                        let (exh_cap, rand_cap) = if k <= 9 { (343usize, 256usize) } else { (49usize, 96usize) };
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
                            pure_best_ref.fetch_max(d_pure, Ordering::Relaxed);

                            if tables.beats(n0, k, d_pure) || d_pure == base_live {
                                let mut fs_polys = vec![Poly7::one()];
                                for b in 0..l_extra { fs_polys.push(ctx.crt_to_poly(&fs_crt[b])); }
                                let (rows, n) = build_qt_generator_matrix_gf7(m, lam, &ctx.h, &fs_polys, None, &[]);
                                let fs_str: Vec<String> = fs_polys[1..].iter().map(poly7_to_string).collect();
                                let prov = format!("{} m={} lam={} l={} k={} h=({}) fs=[{}]", tag, m, lam, l, k, poly7_to_string(&ctx.h), fs_str.join("; "));
                                if tables.beats(n0, k, d_pure) {
                                    if register_verified7(rows, n, prov, tables, records).is_some() {
                                        recs_ref.fetch_add(1, Ordering::Relaxed);
                                    }
                                } else if maybe_bank_tie7(&rows, n, d_pure, &prov, tables) {
                                    ties_ref.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                            if d_sub_ex > base_live {
                                for d_target in (base_live + 1)..=d_sub_ex {
                                    let max_n = tables.max_winning_n(k, d_target).min(MAX_N).min(n0 + max_tail_budget);
                                    if max_n <= n0 { continue; }
                                    let max_t = max_n - n0;
                                    for si in 1..ext_size { def[si] = d_target.saturating_sub(w_rpoly[si] as u32); }
                                    if let Some(tail) = solve_tail7(ctx.r_ext, &def, max_t) {
                                        let n_ext = n0 + tail.len();
                                        {
                                            let mut eb = ext_best_ref.lock().unwrap();
                                            if d_target > eb.0 || (d_target == eb.0 && n_ext < eb.1) {
                                                *eb = (d_target, n_ext);
                                            }
                                        }
                                        if tables.beats(n_ext, k, d_target) {
                                            let mut fs_polys = vec![Poly7::one()];
                                            for b in 0..l_extra { fs_polys.push(ctx.crt_to_poly(&fs_crt[b])); }
                                            let (rows, n) = build_qt_generator_matrix_gf7(m, lam, &ctx.h, &fs_polys, Some(&ctx.h_ext), &tail);
                                            let fs_str: Vec<String> = fs_polys[1..].iter().map(poly7_to_string).collect();
                                            let prov = format!(
                                                "{}+X m={} lam={} l={} k={} r_ext={} tail={} h=({}) h_ext=({}) fs=[{}] tail={:?}",
                                                tag, m, lam, l, k, ctx.r_ext, tail.len(),
                                                poly7_to_string(&ctx.h), poly7_to_string(&ctx.h_ext), fs_str.join("; "), tail
                                            );
                                            if register_verified7(rows, n, prov, tables, records).is_some() {
                                                recs_ref.fetch_add(1, Ordering::Relaxed);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                });
            }
        });

        stats.pure_best_d = pure_best.load(Ordering::Relaxed);
        let eb = *ext_best_pair.lock().unwrap();
        stats.ext_best_d = eb.0;
        stats.ext_best_n = eb.1;
        stats.ties_banked = ties_cnt.load(Ordering::Relaxed);
        stats.recs_added = recs_cnt.load(Ordering::Relaxed);
        stats
    }
}

// ============================================================================
// Unit Self-Test: Verify GPU kernel & eval_ext_only_l match exact CPU GF(7) enum!
// ============================================================================
fn run_self_test(gpu: &Gf7GpuEngine) {
    println!("\n=== [SELF-TEST] Verifying Blackwell GF(7) GPU Kernel & Construction X vs Exact CPU ===");
    // Test 1: m=16, lam=1, l=3 (n0=48), k=7, r_ext=1 (linear ext + 3 quadratic core factors!)
    let factors = factor7_xmlam(16, 1);
    let lin = factors.iter().find(|p| p.deg == 1).copied().unwrap();
    let quads: Vec<Poly7> = factors.iter().filter(|p| p.deg == 2).take(3).copied().collect();
    assert_eq!(quads.len(), 3);
    let ctx = CrtQcContext7::new(16, 1, &[lin], &quads);
    let (h_core, _) = poly7_divmod(&ctx.h, &ctx.h_ext);
    let (best_d, hits) = gpu.run_gpu_core_sa(&ctx, 3, 256, 400, 1, 1);
    assert!(!hits.is_empty(), "self-test produced 0 hits");
    let l_extra = 2usize;
    let n_core = ctx.factors.len() - ctx.ext_count;
    let last_fi = &ctx.factors[ctx.factors.len() - 1];

    let mut checked = 0usize;
    for &(d_gpu, _, ref core_key) in hits.iter().take(5) {
        let mut fs_crt = vec![vec![0u16; ctx.factors.len()]; l_extra];
        let mut perms_vec = Vec::with_capacity(l_extra);
        let mut idx = 0usize;
        for b in 0..l_extra {
            for fi in 0..n_core {
                fs_crt[b][ctx.ext_count + fi] = core_key[idx];
                idx += 1;
            }
            perms_vec.push(last_fi.build_mul_table(fs_crt[b][ctx.factors.len() - 1]));
        }
        // Check core distance matches exact CPU enumeration!
        let mut fs_core = vec![Poly7::one()];
        for b in 0..l_extra { fs_core.push(poly7_mod(&ctx.crt_to_poly(&fs_crt[b]), &h_core)); }
        let (rows_core, n_core_len) = build_qt_generator_matrix_gf7(16, 1, &h_core, &fs_core, None, &[]);
        let (d_cpu, _) = exact_min_distance_gf7(&rows_core, n_core_len);
        assert_eq!(d_gpu as u32, d_cpu, "GPU core_d={} != exact CPU core_d={}!", d_gpu, d_cpu);

        // Check eval_ext_only_l + Construction X tail matches exact CPU enumeration!
        fs_crt[0][0] = 2;
        fs_crt[1][0] = 5;
        let w_rpoly = ctx.eval_ext_only_l(&fs_crt, &perms_vec, d_gpu as u8, 1).unwrap();
        let d_pure_crt = *w_rpoly.iter().min().unwrap() as u32;
        let mut fs_full = vec![Poly7::one()];
        for b in 0..l_extra { fs_full.push(ctx.crt_to_poly(&fs_crt[b])); }
        let (rows_full, n_full) = build_qt_generator_matrix_gf7(16, 1, &ctx.h, &fs_full, None, &[]);
        let (d_full_cpu, _) = exact_min_distance_gf7(&rows_full, n_full);
        assert_eq!(d_pure_crt, d_full_cpu, "eval_ext_only_l d_pure={} != CPU d={}!", d_pure_crt, d_full_cpu);

        let d_target = d_cpu;
        let mut def = vec![0u32; 7];
        for si in 1..7 { def[si] = d_target.saturating_sub(w_rpoly[si] as u32); }
        let tail = solve_tail7(1, &def, 20).unwrap();
        let (rows_x, n_x) = build_qt_generator_matrix_gf7(16, 1, &ctx.h, &fs_full, Some(&ctx.h_ext), &tail);
        let (d_x_cpu, _) = exact_min_distance_gf7(&rows_x, n_x);
        assert!(d_x_cpu >= d_target, "Construction X tail failed: d_x={} < target={}!", d_x_cpu, d_target);
        checked += 1;
    }
    println!("  [PASS] Test 1 (m=16 l=3 k=7 r_ext=1, deg=2 inner): {}/{} GPU hits exact-matched CPU (best_d={}) & Construction X verified!", checked, checked, best_d);

    // Test 2: m=19, lam=1, l=4 (n0=76), k=6 (2 cubics -> deg=3 q=343 inner, l_extra=3!)
    let f19 = factor7_xmlam(19, 1);
    let cubics: Vec<Poly7> = f19.iter().filter(|p| p.deg == 3).take(2).copied().collect();
    let ctx2 = CrtQcContext7::new(19, 1, &[], &cubics);
    let (best_d2, hits2) = gpu.run_gpu_core_sa(&ctx2, 4, 256, 400, 1, 1);
    assert!(!hits2.is_empty());
    let (d_gpu2, _, ref key2) = hits2[0];
    let mut fs_crt2 = vec![vec![0u16; 2]; 3];
    let mut idx = 0usize;
    for b in 0..3 { for fi in 0..2 { fs_crt2[b][fi] = key2[idx]; idx += 1; } }
    let mut fs2 = vec![Poly7::one()];
    for b in 0..3 { fs2.push(ctx2.crt_to_poly(&fs_crt2[b])); }
    let (rows2, n2) = build_qt_generator_matrix_gf7(19, 1, &ctx2.h, &fs2, None, &[]);
    let (d_cpu2, _) = exact_min_distance_gf7(&rows2, n2);
    assert_eq!(d_gpu2 as u32, d_cpu2, "Test 2 GPU d={} != CPU d={}!", d_gpu2, d_cpu2);
    println!("  [PASS] Test 2 (m=19 l=4 k=6 pure, deg=3 q=343 inner): GPU d={} == CPU d={} (best_d={})!", d_gpu2, d_cpu2, best_d2);

    // Test 3: m=25, lam=1, l=3 (n0=75), k=8 (2 quartics -> deg=4 q=2401 log/exp path!)
    let f25 = factor7_xmlam(25, 1);
    let quarts: Vec<Poly7> = f25.iter().filter(|p| p.deg == 4).take(2).copied().collect();
    let ctx3 = CrtQcContext7::new(25, 1, &[], &quarts);
    let (best_d3, hits3) = gpu.run_gpu_core_sa(&ctx3, 3, 128, 250, 1, 1);
    assert!(!hits3.is_empty());
    let (d_gpu3, _, ref key3) = hits3[0];
    let mut fs_crt3 = vec![vec![0u16; 2]; 2];
    let mut idx = 0usize;
    for b in 0..2 { for fi in 0..2 { fs_crt3[b][fi] = key3[idx]; idx += 1; } }
    let mut fs3 = vec![Poly7::one()];
    for b in 0..2 { fs3.push(ctx3.crt_to_poly(&fs_crt3[b])); }
    let (rows3, n3) = build_qt_generator_matrix_gf7(25, 1, &ctx3.h, &fs3, None, &[]);
    let (d_cpu3, _) = exact_min_distance_gf7(&rows3, n3);
    assert_eq!(d_gpu3 as u32, d_cpu3, "Test 3 (deg=4 log/exp) GPU d={} != CPU d={}!", d_gpu3, d_cpu3);
    println!("  [PASS] Test 3 (m=25 l=3 k=8 pure, deg=4 q=2401 log/exp path): GPU d={} == CPU d={} (best_d={})!", d_gpu3, d_cpu3, best_d3);
    println!("=== [SELF-TEST] ALL 3 EXACTNESS TESTS PASSED 100% ===\n");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let self_test_only = args.iter().any(|a| a == "--self-test");
    let out_json = args.iter().skip(1).find(|a| !a.starts_with("--")).cloned().unwrap_or_else(|| "records_phase2_gf7_gpu.json".to_string());

    let gpu = Gf7GpuEngine::init().expect("GF(7) GPU init failed");
    run_self_test(&gpu);
    if self_test_only {
        return;
    }

    let _ = RECORD7_OUT_PATH.set(out_json.clone());
    let table_path = if Path::new("codetables_gf7.json").exists() { "codetables_gf7.json" } else { "../codetables_gf7.json" };
    let tables = Tables7::load(table_path);
    let records: Mutex<HashMap<(usize, usize), VerifiedCode7>> = Mutex::new(HashMap::new());

    println!("\n=== [GF7-GPU-L3+] Blackwell GF(7) l>=3 Breadth-First Pass 1 (k=8..9) -> Pass 2 (k=10) (n0=54..100, 185-cell floors) STARTED ===");
    let _ = std::io::stdout().flush();

    // (m, l, lam, ks, max_r_ext, max_tail, warps, steps, max_sub)
    // Breadth-first schedule so ALL 31 moduli finish Pass 1 (k=8..9, ~4-6m/row) in ~4.5h before Pass 2 (k=10)!
    // Note: m=32 l=3 k=8..9, m=24 l=4 k=8..9/lam=6, and m=19 l=5 k=9 already completed above.
    let campaigns: &[(usize, usize, u8, &[usize], usize, usize, u32, u32, usize)] = &[
        // --- PASS 1A: TIER 1 EMPTY MAP (n0 = 90..100, ZERO outside claims at k >= 9, n > 90!) k=8..9 ---
        (16, 6, 1, &[8, 9], 3, 4, 2048, 2500, 16), // n0=96: {1:2, 2:7}
        (16, 6, 6, &[8],    0, 0, 2048, 2500, 12), // n0=96: {4:4} pure quartics
        (30, 3, 1, &[8, 9], 3, 10, 2048, 2500, 16), // n0=90..100: {1:6, 4:6}
        (30, 3, 6, &[8],    2, 10, 2048, 2500, 16), // n0=90..100: {2:3, 4:6}
        (18, 5, 1, &[8, 9], 3, 10, 2048, 2500, 16), // n0=90..100: {1:6, 3:4}
        (15, 6, 1, &[8, 9], 3, 10, 2048, 2500, 16), // n0=90..100: {1:3, 4:3}
        (25, 4, 1, &[8, 9], 1, 0,  2048, 2500, 16), // n0=100: {1:1, 4:6}
        (20, 5, 1, &[8, 9], 2, 0,  2048, 2500, 16), // n0=100: {1:2, 2:1, 4:4}
        (20, 5, 6, &[8],    2, 0,  2048, 2500, 16), // n0=100: {2:2, 4:4}

        // --- PASS 1B: HIGH-GAP MID-LENGTH (n0 = 54..80, tails -> n <= 92, 11-18% gaps!) k=8..9 ---
        (19, 4, 1, &[9],    3, 12, 2048, 2500, 16), // n0=76..88 (6 cubics!)
        (19, 3, 1, &[9],    3, 12, 2048, 2500, 16), // n0=57..69
        (24, 3, 1, &[8, 9], 3, 12, 2048, 2500, 16), // n0=72..84
        (24, 3, 6, &[8],    2, 12, 2048, 2500, 16), // n0=72..84
        (25, 3, 1, &[8, 9], 1, 12, 2048, 2500, 16), // n0=75..87
        (20, 4, 1, &[8, 9], 3, 12, 2048, 2500, 16), // n0=80..92
        (20, 4, 6, &[8],    2, 12, 2048, 2500, 16), // n0=80..92
        (18, 4, 1, &[8, 9], 3, 12, 2048, 2500, 16), // n0=72..84
        (16, 5, 1, &[8, 9], 3, 12, 2048, 2500, 16), // n0=80..92
        (16, 5, 6, &[8],    0, 0,  2048, 2500, 12), // n0=80
        (15, 5, 1, &[8, 9], 3, 12, 2048, 2500, 16), // n0=75..87
        (12, 6, 1, &[8, 9], 3, 12, 2048, 2500, 16), // n0=72..84
        (12, 6, 6, &[8],    2, 12, 2048, 2500, 16), // n0=72..84
        (20, 3, 1, &[8, 9], 3, 12, 2048, 2500, 16), // n0=60..72
        (16, 4, 1, &[8, 9], 3, 12, 2048, 2500, 16), // n0=64..76
        (18, 3, 1, &[8, 9], 3, 12, 2048, 2500, 16), // n0=54..66
        (15, 4, 1, &[8, 9], 3, 12, 2048, 2500, 16), // n0=60..72
        (12, 5, 1, &[8, 9], 3, 12, 2048, 2500, 16), // n0=60..72

        // --- PASS 2: k=10 EMPTY MAP & HIGH-GAP MODULI (7^10 table, capped 12 subsets x <=3 splits) ---
        (19, 5, 1, &[10], 3, 5,  2048, 2000, 12), // n0=95: 6 cubics + linear
        (24, 4, 1, &[10], 3, 4,  2048, 2000, 12), // n0=96
        (24, 4, 6, &[10], 2, 4,  2048, 2000, 12), // n0=96 negacyclic
        (16, 6, 1, &[10], 3, 4,  2048, 2000, 12), // n0=96
        (30, 3, 1, &[10], 3, 10, 2048, 2000, 12), // n0=90..100
        (30, 3, 6, &[10], 2, 10, 2048, 2000, 12), // n0=90..100
        (18, 5, 1, &[10], 3, 10, 2048, 2000, 12), // n0=90..100
        (15, 6, 1, &[10], 3, 10, 2048, 2000, 12), // n0=90..100
        (32, 3, 1, &[10], 3, 4,  2048, 2000, 12), // n0=96
        (20, 5, 1, &[10], 2, 0,  2048, 2000, 12), // n0=100
        (19, 4, 1, &[10], 3, 12, 2048, 2000, 12), // n0=76..88
        (19, 3, 1, &[10], 3, 12, 2048, 2000, 12), // n0=57..69
        (24, 3, 1, &[10], 3, 12, 2048, 2000, 12), // n0=72..84
        (24, 3, 6, &[10], 2, 12, 2048, 2000, 12), // n0=72..84
        (20, 4, 1, &[10], 3, 12, 2048, 2000, 12), // n0=80..92
        (18, 4, 1, &[10], 3, 12, 2048, 2000, 12), // n0=72..84
        (16, 5, 1, &[10], 3, 12, 2048, 2000, 12), // n0=80..92
        (15, 5, 1, &[10], 3, 12, 2048, 2000, 12), // n0=75..87
        (12, 6, 1, &[10], 3, 12, 2048, 2000, 12), // n0=72..84
    ];

    let t0 = Instant::now();
    let mut prev_cnt = 0usize;

    for &(m, l, lam, ks, max_r_ext, max_tail, warps, steps, max_sub) in campaigns {
        let n0 = m * l;
        if n0 > MAX_N || m % 7 == 0 { continue; }
        let factors = factor7_xmlam(m, lam);
        let mut consec_dead = 0usize;

        for &k in ks {
            if k >= m || k > 10 { continue; }
            let base_live = tables.live_lb[n0][k];
            if base_live == 0 { continue; }
            let mut subsets = unique_factor7_subsets(m, lam, &factors, k);
            subsets.retain(|sub| sub.iter().all(|&i| factors[i].deg <= 5));
            subsets.sort_by_key(|sub| {
                let small_cnt = sub.iter().filter(|&&i| factors[i].deg <= 2).count();
                let max_d = sub.iter().map(|&i| factors[i].deg).max().unwrap_or(0);
                std::cmp::Reverse((small_cnt.min(3), max_d))
            });
            subsets.truncate(max_sub);
            if subsets.is_empty() { continue; }

            let tk = Instant::now();
            let row_cap_secs: f64 = if k <= 9 { 600.0 } else { 900.0 };
            let ties_before: HashMap<(usize, usize), usize> = TIE7_STATE
                .get()
                .map(|m| m.lock().unwrap().0.clone())
                .unwrap_or_default();
            let mut row_core_best = 0u32;
            let mut row_core_best_k = 0usize;
            let mut row_pure_best = 0u32;
            let mut row_ext_best = (0u32, 0usize);
            let mut row_ties = 0usize;
            let mut row_recs = 0usize;
            let mut ctx_ran = 0usize;
            let mut row_capped = false;

            'row_loop: for sub in &subsets {
                let mut polys: Vec<Poly7> = sub.iter().map(|&i| factors[i]).collect();
                polys.sort_by_key(|p| (p.deg, p.c));
                let small_cnt = polys.iter().take_while(|p| (p.deg as usize) <= max_r_ext).count().min(8);
                let mut splits = vec![(Vec::new(), polys.clone())];
                for mask in 1usize..(1usize << small_cnt) {
                    let mut ex = Vec::new();
                    let mut co = Vec::new();
                    let mut sd = 0usize;
                    for i in 0..polys.len() {
                        if i < small_cnt && ((mask >> i) & 1) != 0 { ex.push(polys[i]); sd += polys[i].deg as usize; }
                        else { co.push(polys[i]); }
                    }
                    if !co.is_empty() && co.len() <= 6 && sd >= 1 && sd <= max_r_ext {
                        splits.push((ex, co));
                    }
                }
                splits.retain(|(_, co)| !co.is_empty() && co.len() <= 6);
                let mut chosen: Vec<(Vec<Poly7>, Vec<Poly7>)> = Vec::new();
                for target_r in [2usize, 1, 3, 0] {
                    if target_r > max_r_ext && target_r > 0 { continue; }
                    if let Some(sp) = splits.iter().find(|(ex, _)| {
                        ex.iter().map(|p| p.deg as usize).sum::<usize>() == target_r
                    }) {
                        chosen.push(sp.clone());
                        if chosen.len() >= 3 { break; }
                    }
                }
                if chosen.is_empty() && !splits.is_empty() {
                    chosen.push(splits[0].clone());
                }

                for (ex, co) in chosen {
                    if tk.elapsed().as_secs_f64() >= row_cap_secs {
                        row_capped = true;
                        break 'row_loop;
                    }
                    let eff_tail = max_tail.min(MAX_N - n0);
                    let r_ext: usize = ex.iter().map(|p| p.deg as usize).sum();
                    if r_ext > 0 && eff_tail == 0 { continue; }
                    let ctx = CrtQcContext7::new(m, lam, &ex, &co);
                    let st = gpu.search_gf7_index_l_gpu(&ctx, l, warps, steps, eff_tail, &tables, &records);
                    let k_core = k - r_ext;
                    if st.core_best_d > row_core_best || (st.core_best_d == row_core_best && k_core > row_core_best_k) {
                        row_core_best = st.core_best_d;
                        row_core_best_k = k_core;
                    }
                    row_pure_best = row_pure_best.max(st.pure_best_d);
                    if st.ext_best_d > row_ext_best.0 || (st.ext_best_d == row_ext_best.0 && st.ext_best_n > 0 && (row_ext_best.1 == 0 || st.ext_best_n < row_ext_best.1)) {
                        row_ext_best = (st.ext_best_d, st.ext_best_n);
                    }
                    row_ties += st.ties_banked;
                    row_recs += st.recs_added;
                    ctx_ran += 1;
                    if ctx_ran % 12 == 0 {
                        println!(
                            "    ... [GF7-GPU L={} lam={}] m={:2} k={:2} progress: ctx={} ({:.0}s) pure_best={} ties={} new={}",
                            l, lam, m, k, ctx_ran, tk.elapsed().as_secs_f64(), row_pure_best, row_ties, row_recs
                        );
                        let _ = std::io::stdout().flush();
                    }
                }
            }

            let cur_cnt = records.lock().unwrap().len();
            if cur_cnt > prev_cnt {
                propagate_records7(&tables, &records);
                let map = records.lock().unwrap();
                export_records7(&out_json, &map);
                prev_cnt = map.len();
            }
            if ctx_ran > 0 {
                let held_d = records.lock().unwrap().get(&(n0, k)).map(|r| r.d).unwrap_or(0);
                let disp_target = base_live.max(held_d);
                let ext_str = if row_ext_best.0 > 0 {
                    format!("{}@n={}", row_ext_best.0, row_ext_best.1)
                } else {
                    "-".to_string()
                };
                let ties_after: HashMap<(usize, usize), usize> = TIE7_STATE
                    .get()
                    .map(|m| m.lock().unwrap().0.clone())
                    .unwrap_or_default();
                let mut tie_parts: Vec<String> = Vec::new();
                let mut tkeys: Vec<(usize, usize)> = ties_after.keys().copied().collect();
                tkeys.sort();
                for tk_nk in tkeys {
                    let delta = ties_after[&tk_nk].saturating_sub(ties_before.get(&tk_nk).copied().unwrap_or(0));
                    if delta > 0 {
                        tie_parts.push(format!("[{},{}]:{}", tk_nk.0, tk_nk.1, delta));
                    }
                }
                let ties_str = if tie_parts.is_empty() { "0".to_string() } else { tie_parts.join(",") };
                let cap_tag = if row_capped { " (CAP)" } else { "" };
                println!(
                    "  [GF7-GPU L={} lam={}] m={:2} (n0={:3}) k={:2} | floor={:2} sub_d={:2}(k={:2}) pure_best={:2} ext_best={:>7} | ties={} new={:2} ctx={:3}{} | {:.1}s | total={}",
                    l, lam, m, n0, k, disp_target, row_core_best, row_core_best_k, row_pure_best, ext_str, ties_str, row_recs, ctx_ran, cap_tag, tk.elapsed().as_secs_f64(), prev_cnt
                );
                let _ = std::io::stdout().flush();

                if row_recs == 0 && row_ties == 0 && row_pure_best + 2 < disp_target && row_ext_best.0 == 0 {
                    consec_dead += 1;
                    if consec_dead >= 2 {
                        println!("    -> [Verified Dead Skip x2] skipping higher k for m={} l={} lam={}", m, l, lam);
                        let _ = std::io::stdout().flush();
                        break;
                    }
                } else {
                    consec_dead = 0;
                }
            }
        }
    }

    propagate_records7(&tables, &records);
    let map = records.lock().unwrap();
    export_records7(&out_json, &map);
    println!(
        "\n=== [GF7-GPU-L3+] FINISHED in {:.1}s: {} TOTAL VERIFIED GF(7) GPU RECORDS!! ===",
        t0.elapsed().as_secs_f64(),
        map.len()
    );
}
