// Credit: the staircase bound used in this file (some rotation of a word of weight <= F has at most
// floor(F*L/n) nonzeros in every prefix of length L) is due to Scott Duplichan: "An Exact
// Minimum-Distance Algorithm for Binary Cyclic Codes" (2026) and "cyclicSearch: Theory of Operation",
// Theorem 2.2 (Zenodo 10.5281/zenodo.24792742).  This file applies it over a larger field and, where
// stated, to skew-cyclic codes.  See docs/PRIOR_ART_AND_CREDITS.md.
// skew_verify9q.rs -- skew_verify9.rs with an INDEX l (last argument): the code only has to be closed
// under  rho(c)_i = phi(c_{i+l mod n})  (ONE application of phi, rotation by l places), as the
// one-generator skew quasi-cyclic codes are when their l blocks are interleaved: the skew shift of all
// blocks at once is c_j -> frob(c_{j-l}), and rho is its inverse.  phi fixes only 0, so supports are
// closed under rotation by l, and the cycle lemma is applied to the n/l groups of l consecutive
// positions: a word of weight <= F has such a rotation in which every suffix made of j whole groups
// holds at most floor(F*l*j/n) nonzeros.  A suffix of any length m lies inside ceil(m/l) whole groups,
// so the bound used below is  nonzeros in the last m places <= floor(F * l*ceil(m/l) / n).
// With l = 1 this is skew_verify9 exactly.
// Original header:
// skew_verify9.rs -- GF(9) version of skew_verify2.rs: checker for the statement
//     "this GF(9) code has no nonzero word of weight <= F".
// Same search as skew_verify2.rs; only the arithmetic differs (characteristic 3: a vector is two byte
// planes c0, c1 with entries 0..2, addition is a byte add followed by a conditional subtraction of 3).
// It is independent of the first session's fable_rows_check_gf9 (C++, positions walked left to right)
// and fable_rows_check_gf9_b (message enumeration on an information set):
//   * Rust, field built from antilog/log tables to the base t;
//   * positions are consumed from the RIGHT end.  Cycle lemma, suffix form: a cyclic 0/1 sequence
//     with at most F ones has a rotation in which every suffix of length m holds at most
//     floor(F*m/n) ones (apply the usual prefix statement to the reversed sequence);
//   * closure of the code is tested with the INVERSE twisted shift, by reduction against a reduced
//     echelon form (stair8: forward shift, rank test);
//   * work is split by decision paths that every worker replays from the root.
//
// Hypothesis (checked first, the proof is void without it): the row space has dimension k and is
// closed under  tau(c)_i = phi(c_{i+1 mod n}),  phi = inverse Frobenius x -> x^3  (twist=1) or
// phi = identity (twist=0, plain cyclic).  phi fixes only 0, so tau rotates supports by one place;
// hence every rotation of the support of a codeword is the support of a codeword of the same weight.
//
// Search: positions n-1, n-2, ... are decided one at a time.  "zero" passes to the subcode vanishing
// there; "nonzero" is allowed only while the suffix bound holds and keeps the subcode unchanged
// (a superset of what is needed, which is safe for a lower bound).  A subcode of dimension <= T is
// listed in full, up to scalars.
//
// input : k lines of n digits 0..8, digit = c0 + 3*c1 for c0 + c1*t, t^2 = t + 1
// (With twist = 0 any nonzero lam 1..8 is accepted, for quasi-twisted codes with blocks modulo x^m - lam; the
// places that take their symbol from the other end are then multiplied by 1/lam, the inverse map's constant.)
// With lam (1, the default, or 2 = -1) the map tested is the inverse CONSTA-shift: the l places i >= n - l,
// which take their symbol from the other end, are multiplied by lam (skew quasi-negacyclic codes, blocks
// modulo x^m + 1: lam = 2 = -1).  lam is not zero, so supports are rotated exactly as before.
// usage : skew_verify9q rows.txt F threads [T=3] [split=22] [twist=1] [sample=0] [index=1] [lam=1]
//         (sample > 0 runs only that many random jobs to estimate cost; it proves nothing)
// build : rustc -O -C target-cpu=native -o skew_verify9q.exe skew_verify9q.rs

use std::arch::x86_64::*;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const NB: usize = 128;

#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct V {
    a: [u8; NB], // c0 plane, entries 0..2
    b: [u8; NB], // c1 plane
}

const ZERO: V = V { a: [0u8; NB], b: [0u8; NB] };

impl V {
    #[inline(always)]
    fn digit(&self, j: usize) -> u8 {
        self.a[j] + 3 * self.b[j]
    }
    fn from_digits(d: &[u8]) -> V {
        let mut v = ZERO;
        for (i, &x) in d.iter().enumerate() {
            v.a[i] = x % 3;
            v.b[i] = x / 3;
        }
        v
    }
}

#[repr(C, align(32))]
struct T32([u8; 32]);

struct Field {
    mul: [[u8; 9]; 9],
    add: [[u8; 9]; 9],
    neg: [u8; 9],
    inv: [u8; 9],
    coef: [[usize; 4]; 9], // a*(x0 + x1 t) = (coef0*x0 + coef1*x1) + (coef2*x0 + coef3*x1) t
    t3: [T32; 3],          // byte-shuffle tables x -> c*x mod 3
}

fn make_field() -> Field {
    // antilog/log tables to the base t: (c0 + c1 t) * t = c1 + (c0 + c1) t
    let mut exp = [0u8; 8];
    let mut log = [0usize; 9];
    let mut x = 1u8;
    for i in 0..8 {
        exp[i] = x;
        log[x as usize] = i;
        let (c0, c1) = (x % 3, x / 3);
        x = c1 + 3 * ((c0 + c1) % 3);
    }
    assert_eq!(x, 1);
    let mut seen = [false; 9];
    for &e in exp.iter() {
        assert!(e >= 1 && e <= 8 && !seen[e as usize]);
        seen[e as usize] = true;
    }
    let mut mul = [[0u8; 9]; 9];
    let mut inv = [0u8; 9];
    for a in 1..9usize {
        for b in 1..9usize {
            mul[a][b] = exp[(log[a] + log[b]) % 8];
        }
        inv[a] = exp[(8 - log[a]) % 8];
    }
    let mut add = [[0u8; 9]; 9];
    let mut neg = [0u8; 9];
    for a in 0..9usize {
        for b in 0..9usize {
            add[a][b] = ((a % 3 + b % 3) % 3 + 3 * ((a / 3 + b / 3) % 3)) as u8;
            if add[a][b] == 0 {
                neg[a] = b as u8;
            }
        }
    }
    // distributivity ties the two tables together
    for a in 0..9usize {
        for b in 0..9usize {
            for c in 0..9usize {
                assert_eq!(mul[a][add[b][c] as usize], add[mul[a][b] as usize][mul[a][c] as usize]);
            }
        }
    }
    let mut coef = [[0usize; 4]; 9];
    for a in 0..9usize {
        // a*1 = coef0 + coef2 t,  a*t = coef1 + coef3 t
        let p1 = mul[a][1] as usize;
        let pt = mul[a][3] as usize;
        coef[a] = [p1 % 3, pt % 3, p1 / 3, pt / 3];
    }
    let mut t3 = [T32([0u8; 32]), T32([0u8; 32]), T32([0u8; 32])];
    for c in 0..3usize {
        for i in 0..32 {
            let low = i & 15;
            t3[c].0[i] = if low < 3 { ((c * low) % 3) as u8 } else { 0 };
        }
    }
    Field { mul, add, neg, inv, coef, t3 }
}

#[inline(always)]
unsafe fn add3(x: __m256i, y: __m256i) -> __m256i {
    let s = _mm256_add_epi8(x, y);
    _mm256_min_epu8(s, _mm256_sub_epi8(s, _mm256_set1_epi8(3)))
}

#[inline(always)]
unsafe fn axpy(dst: &mut V, src: &V, a: u8, fld: &Field, chunks: usize) {
    // dst += a * src   (characteristic 3)
    let c = fld.coef[a as usize];
    let t0 = _mm256_load_si256(fld.t3[c[0]].0.as_ptr() as *const __m256i);
    let t1 = _mm256_load_si256(fld.t3[c[1]].0.as_ptr() as *const __m256i);
    let t2 = _mm256_load_si256(fld.t3[c[2]].0.as_ptr() as *const __m256i);
    let t3 = _mm256_load_si256(fld.t3[c[3]].0.as_ptr() as *const __m256i);
    for ch in 0..chunks {
        let sa = _mm256_load_si256(src.a.as_ptr().add(32 * ch) as *const __m256i);
        let sb = _mm256_load_si256(src.b.as_ptr().add(32 * ch) as *const __m256i);
        let da = _mm256_load_si256(dst.a.as_ptr().add(32 * ch) as *const __m256i);
        let db = _mm256_load_si256(dst.b.as_ptr().add(32 * ch) as *const __m256i);
        let pa = add3(_mm256_shuffle_epi8(t0, sa), _mm256_shuffle_epi8(t1, sb));
        let pb = add3(_mm256_shuffle_epi8(t2, sa), _mm256_shuffle_epi8(t3, sb));
        _mm256_store_si256(dst.a.as_mut_ptr().add(32 * ch) as *mut __m256i, add3(da, pa));
        _mm256_store_si256(dst.b.as_mut_ptr().add(32 * ch) as *mut __m256i, add3(db, pb));
    }
}

#[inline(always)]
unsafe fn weight(v: &V, chunks: usize) -> u32 {
    let z = _mm256_setzero_si256();
    let mut zeros = 0u32;
    for c in 0..chunks {
        let sa = _mm256_load_si256(v.a.as_ptr().add(32 * c) as *const __m256i);
        let sb = _mm256_load_si256(v.b.as_ptr().add(32 * c) as *const __m256i);
        zeros += (_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_or_si256(sa, sb), z)) as u32).count_ones();
    }
    (32 * chunks) as u32 - zeros // padding bytes are always zero, so they count as zeros
}

struct Shared<'a> {
    fld: &'a Field,
    n: usize,
    idx: usize,
    k: usize,
    f: usize,
    t: usize,
    split: usize,
    chunks: usize,
    root: Vec<V>,
    stop: AtomicBool,
    witness: Mutex<Option<(u32, Vec<u8>)>>,
    nodes: AtomicU64,
    leaves: AtomicU64,
    words: AtomicU64,
    done: AtomicUsize,
}

struct Worker<'a> {
    sh: &'a Shared<'a>,
    arena: Vec<V>, // arena[d*k .. d*k+d] holds the basis used at dimension d
    nodes: u64,
    leaves: u64,
    words: u64,
    jobs: Vec<(u64, u32)>, // only filled by the generator
}

impl<'a> Worker<'a> {
    fn new(sh: &'a Shared<'a>) -> Self {
        let k = sh.k;
        Worker { sh, arena: vec![ZERO; (k + 1) * k], nodes: 0, leaves: 0, words: 0, jobs: Vec::new() }
    }

    fn load_root(&mut self) {
        let k = self.sh.k;
        for i in 0..k {
            self.arena[k * k + i] = self.sh.root[i];
        }
    }

    fn found(&self, w: &V, wt: u32) {
        let mut g = self.sh.witness.lock().unwrap();
        if g.is_none() {
            *g = Some((wt, (0..self.sh.n).map(|j| w.digit(j)).collect()));
        }
        self.sh.stop.store(true, Ordering::SeqCst);
    }

    // list every nonzero word of the d-dimensional subcode up to scalar multiples
    fn leaf(&mut self, d: usize) {
        let sh = self.sh;
        let k = sh.k;
        self.leaves += 1;
        for lead in 0..d {
            let rest = d - lead - 1;
            let total = 9u64.pow(rest as u32);
            for code in 0..total {
                let mut w = self.arena[d * k + lead];
                let mut x = code;
                for i in 0..rest {
                    let a = (x % 9) as u8;
                    x /= 9;
                    if a != 0 {
                        let b = self.arena[d * k + lead + 1 + i];
                        unsafe { axpy(&mut w, &b, a, sh.fld, sh.chunks) };
                    }
                }
                self.words += 1;
                let wt = unsafe { weight(&w, sh.chunks) };
                if wt > 0 && wt as usize <= sh.f {
                    self.found(&w, wt);
                }
            }
        }
    }

    // subcode of the dimension-d basis vanishing at position j; pivot = basis vector piv
    fn restrict(&mut self, d: usize, piv: usize, j: usize) {
        let sh = self.sh;
        let k = sh.k;
        let p = self.arena[d * k + piv];
        let pinv = sh.fld.inv[p.digit(j) as usize];
        let mut out = 0usize;
        for i in 0..d {
            if i == piv {
                continue;
            }
            let mut v = self.arena[d * k + i];
            let c = v.digit(j);
            if c != 0 {
                // v - (c / p_j) * p
                let a = sh.fld.mul[sh.fld.neg[c as usize] as usize][pinv as usize];
                unsafe { axpy(&mut v, &p, a, sh.fld, sh.chunks) };
            }
            assert_eq!(v.digit(j), 0);
            self.arena[(d - 1) * k + out] = v;
            out += 1;
        }
    }

    #[inline(always)]
    fn pivot(&self, d: usize, j: usize) -> Option<usize> {
        let k = self.sh.k;
        (0..d).find(|&i| self.arena[d * k + i].digit(j) != 0)
    }

    // d = dimension, done = number of positions already decided (n-1, ..., n-done), s = nonzeros so far.
    // mode 0: full search.  mode 1: generator, stops at `split` decided positions and records the path.
    fn rec(&mut self, d: usize, mut done: usize, mut s: usize, mode: u8, mut path: u64, mut plen: u32) {
        let sh = self.sh;
        let n = sh.n;
        loop {
            if sh.stop.load(Ordering::Relaxed) {
                return;
            }
            if d <= sh.t || done == n {
                self.leaf(d);
                return;
            }
            if mode == 1 && done >= sh.split {
                self.jobs.push((path, plen));
                return;
            }
            let j = n - 1 - done;
            let piv = match self.pivot(d, j) {
                None => {
                    done += 1; // every word of the subcode is zero here
                    continue;
                }
                Some(p) => p,
            };
            self.nodes += 1;
            // branch "zero at j"
            self.restrict(d, piv, j);
            self.rec(d - 1, done + 1, s, mode, path, plen + 1);
            // branch "nonzero at j": allowed while the suffix of length done+1 may hold s+1 nonzeros
            if (s + 1) * n > sh.f * (sh.idx * ((done + sh.idx) / sh.idx)) {
                return;
            }
            path |= 1u64 << plen;
            plen += 1;
            assert!(plen < 64);
            s += 1;
            done += 1;
        }
    }

    // follow a recorded path from the root, then search below it
    fn run_job(&mut self, path: u64, plen: u32) {
        let sh = self.sh;
        let n = sh.n;
        self.load_root();
        let (mut d, mut done, mut s, mut used) = (sh.k, 0usize, 0usize, 0u32);
        loop {
            assert!(d > sh.t && done < n);
            if done >= sh.split {
                break;
            }
            let j = n - 1 - done;
            let piv = match self.pivot(d, j) {
                None => {
                    done += 1;
                    continue;
                }
                Some(p) => p,
            };
            assert!(used < plen);
            if (path >> used) & 1 == 0 {
                self.restrict(d, piv, j);
                d -= 1;
            } else {
                s += 1;
                assert!(s * n <= sh.f * (sh.idx * ((done + sh.idx) / sh.idx)));
            }
            used += 1;
            done += 1;
        }
        assert_eq!(used, plen);
        self.rec(d, done, s, 0, 0, 0);
    }

    fn flush(&mut self) {
        self.sh.nodes.fetch_add(self.nodes, Ordering::Relaxed);
        self.sh.leaves.fetch_add(self.leaves, Ordering::Relaxed);
        self.sh.words.fetch_add(self.words, Ordering::Relaxed);
        self.nodes = 0;
        self.leaves = 0;
        self.words = 0;
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: skew_verify9 rows.txt F threads [T=3] [split=22] [twist=1] [sample=0]");
        std::process::exit(2);
    }
    assert!(is_x86_feature_detected!("avx2"), "needs AVX2");
    let f: usize = args[2].parse().unwrap();
    let threads: usize = args[3].parse().unwrap();
    let t: usize = if args.len() > 4 { args[4].parse().unwrap() } else { 3 };
    let split: usize = if args.len() > 5 { args[5].parse().unwrap() } else { 22 };
    let twist: bool = if args.len() > 6 { args[6] != "0" } else { true };
    // cost estimation only: process a random sample of this many jobs and report (never prints PROVED)
    let sample: usize = if args.len() > 7 { args[7].parse().unwrap() } else { 0 };
    let idx: usize = if args.len() > 8 { args[8].parse().unwrap() } else { 1 };
    let lam: usize = if args.len() > 9 { args[9].parse().unwrap() } else { 1 };
    assert!((1..=8).contains(&lam) && (!twist || lam <= 2), "lam must be 1..8, and 1 or 2 (= -1) with the Frobenius twist");
    let fld = make_field();
    // the map tested is the INVERSE consta-shift, whose constant is 1/lam (the same as lam for 1 and 2 = -1)
    let lam_inv = fld.inv[lam] as usize;

    let text = std::fs::read_to_string(&args[1]).expect("cannot read rows file");
    let mut rows: Vec<Vec<u8>> = Vec::new();
    for line in text.lines() {
        let digits: Vec<u8> = line.bytes().filter(|b| b.is_ascii_digit()).map(|b| b - b'0').collect();
        if digits.is_empty() {
            continue;
        }
        assert!(digits.iter().all(|&x| x < 9), "digit out of range");
        rows.push(digits);
    }
    let k = rows.len();
    let n = rows[0].len();
    assert!(rows.iter().all(|r| r.len() == n), "ragged rows");
    assert!(n <= NB && k >= 1 && k <= n);
    if idx == 0 || n % idx != 0 {
        println!("HYPOTHESIS FAILS: the index {} does not divide the length {}", idx, n);
        std::process::exit(1);
    }
    let chunks = (n + 31) / 32;

    // reduced echelon form, plain scalar arithmetic
    let mut ech: Vec<Vec<u8>> = rows.clone();
    let mut pivcol: Vec<usize> = Vec::new();
    let mut r = 0usize;
    for c in 0..n {
        if r == k {
            break;
        }
        let Some(p) = (r..k).find(|&i| ech[i][c] != 0) else { continue };
        ech.swap(r, p);
        let iv = fld.inv[ech[r][c] as usize];
        for x in ech[r].iter_mut() {
            *x = fld.mul[*x as usize][iv as usize];
        }
        let prow = ech[r].clone();
        for i in 0..k {
            if i != r && ech[i][c] != 0 {
                let a = ech[i][c];
                let na = fld.neg[a as usize];
                for (x, &y) in ech[i].iter_mut().zip(prow.iter()) {
                    *x = fld.add[*x as usize][fld.mul[na as usize][y as usize] as usize];
                }
            }
        }
        pivcol.push(c);
        r += 1;
    }
    if r != k {
        println!("HYPOTHESIS FAILS: rank {} < {}", r, k);
        std::process::exit(1);
    }
    // closure under the inverse twisted shift
    let phi = |x: u8| -> u8 {
        if twist {
            let x2 = fld.mul[x as usize][x as usize];
            fld.mul[x2 as usize][x as usize] // x^3 (the Frobenius map of GF(9) is its own inverse)
        } else {
            x
        }
    };
    for (ri, row) in rows.iter().enumerate() {
        let mut img: Vec<u8> = (0..n)
            .map(|i| {
                let v = phi(row[(i + idx) % n]);
                if i + idx >= n { fld.mul[lam_inv][v as usize] } else { v }
            })
            .collect();
        for (e, &c) in ech.iter().zip(pivcol.iter()) {
            let a = img[c];
            if a != 0 {
                let na = fld.neg[a as usize];
                for (x, &y) in img.iter_mut().zip(e.iter()) {
                    *x = fld.add[*x as usize][fld.mul[na as usize][y as usize] as usize];
                }
            }
        }
        if img.iter().any(|&x| x != 0) {
            println!("HYPOTHESIS FAILS: image of row {} under the {} shift is not in the code", ri, if twist { "inverse twisted" } else { "cyclic" });
            std::process::exit(1);
        }
    }
    println!(
        "hypothesis ok: [{},{}] code over GF(9), closed under the {} shift by {}{}",
        n,
        k,
        if twist { "inverse Frobenius-twisted" } else { "cyclic" },
        idx,
        if lam == 1 {
            String::new()
        } else if lam == lam_inv {
            format!(" with constant {} on the wrapped places", lam)
        } else {
            format!(" with constant {} on the wrapped places (tested with the inverse shift, whose constant is {})", lam, lam_inv)
        }
    );

    let mut root = vec![ZERO; k];
    for i in 0..k {
        root[i] = V::from_digits(&rows[i]);
    }
    let sh = Shared {
        fld: &fld,
        n,
        idx,
        k,
        f,
        t,
        split,
        chunks,
        root,
        stop: AtomicBool::new(false),
        witness: Mutex::new(None),
        nodes: AtomicU64::new(0),
        leaves: AtomicU64::new(0),
        words: AtomicU64::new(0),
        done: AtomicUsize::new(0),
    };
    let start = Instant::now();
    let mut gen = Worker::new(&sh);
    gen.load_root();
    gen.rec(k, 0, 0, 1, 0, 0);
    gen.flush();
    let mut jobs = std::mem::take(&mut gen.jobs);
    let all_jobs = jobs.len();
    if sample > 0 && sample < all_jobs {
        let mut x: u64 = 0x9E3779B97F4A7C15;
        for i in 0..sample {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let j = i + (x % (all_jobs - i) as u64) as usize;
            jobs.swap(i, j);
        }
        jobs.truncate(sample);
    }
    let total = jobs.len();
    println!("jobs={} (suffix depth {})", total, split);
    let next = AtomicUsize::new(0);
    let live = AtomicUsize::new(threads);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                let mut w = Worker::new(&sh);
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= total || sh.stop.load(Ordering::Relaxed) {
                        break;
                    }
                    w.run_job(jobs[i].0, jobs[i].1);
                    w.flush();
                    sh.done.fetch_add(1, Ordering::Relaxed);
                }
                live.fetch_sub(1, Ordering::SeqCst);
            });
        }
        let mut last = Instant::now();
        while live.load(Ordering::SeqCst) > 0 {
            std::thread::sleep(Duration::from_millis(200));
            if last.elapsed() >= Duration::from_secs(30) {
                last = Instant::now();
                eprintln!("[{}s] jobs {}/{}", start.elapsed().as_secs(), sh.done.load(Ordering::Relaxed), total);
            }
        }
    });
    let secs = start.elapsed().as_secs_f64();
    let stats = format!(
        "nodes={} leaves={} words={} seconds={:.1} threads={} T={} split={}",
        sh.nodes.load(Ordering::Relaxed),
        sh.leaves.load(Ordering::Relaxed),
        sh.words.load(Ordering::Relaxed),
        secs,
        threads,
        t,
        split
    );
    let wit = sh.witness.lock().unwrap().clone();
    match wit {
        Some((wt, digits)) => {
            let s: String = digits.iter().map(|&x| (b'0' + x) as char).collect();
            println!("WITNESS weight={} {}", wt, s);
            println!("{}", stats);
        }
        None if sample > 0 && sample < all_jobs => {
            let w = sh.words.load(Ordering::Relaxed) as f64;
            println!("SAMPLE: {} of {} jobs, no witness in the sample; projected total word tests {:.3e}, projected thread-seconds {:.0}", total, all_jobs, w * all_jobs as f64 / total as f64, secs * threads as f64 * all_jobs as f64 / total as f64);
            println!("{}", stats);
        }
        None => {
            assert_eq!(sh.done.load(Ordering::Relaxed), total);
            println!("PROVED: no nonzero word of weight <= {} in this [{},{}] code, so d >= {}", f, n, k, f + 1);
            println!("{}", stats);
        }
    }
}
