// Credit: the staircase bound used in this file (some rotation of a word of weight <= F has at most
// floor(F*L/n) nonzeros in every prefix of length L) is due to Scott Duplichan: "An Exact
// Minimum-Distance Algorithm for Binary Cyclic Codes" (2026) and "cyclicSearch: Theory of Operation",
// Theorem 2.2 (Zenodo 10.5281/zenodo.24792742).  This file applies it over a larger field and, where
// stated, to skew-cyclic codes.  See docs/PRIOR_ART_AND_CREDITS.md.
// skew_verify2q.rs -- skew_verify2.rs with an INDEX l (8th argument, default 1): for codes closed only under
// the l-th step  tau_l(c)_i = phi(c_{i+l mod n})  (skew quasi-cyclic codes of index l with their blocks
// interleaved).  Supports are then closed under rotation by l.  Cycle lemma on the n/l groups of l consecutive
// positions, suffix form: some rotation by a multiple of l has at most floor(F*l*j/n) nonzeros in its last j
// groups, for every j; a suffix of length L lies inside the last ceil(L/l) groups, so the search allows a
// suffix of length L at most floor(F * l*ceil(L/l) / n) nonzeros.  With l = 1 this is skew_verify2 exactly.
// usage : skew_verify2q rows.txt F threads [T=3] [split=22] [twist=1] [sample=0] [index=1]
// build : rustc -O -C target-cpu=native skew_verify2q.rs
// Original header follows.
// skew_verify2.rs -- second, independently written checker for the statement
//     "this GF(8) code has no nonzero word of weight <= F".
//
// It shares no code with stair8.cpp and differs from it on purpose:
//   * Rust, one byte per symbol, field built from antilog/log tables (stair8: C++, bit-sliced);
//   * positions are consumed from the RIGHT end.  Cycle lemma, suffix form: a cyclic 0/1 sequence
//     with at most F ones has a rotation in which every suffix of length m holds at most
//     floor(F*m/n) ones (apply the usual prefix statement to the reversed sequence);
//   * closure of the code is tested with the INVERSE twisted shift, by reduction against a reduced
//     echelon form (stair8: forward shift, rank test);
//   * work is split by decision paths that every worker replays from the root.
//
// Hypothesis (checked first, the proof is void without it): the row space has dimension k and is
// closed under  tau(c)_i = phi(c_{i+1 mod n}),  phi = inverse Frobenius x -> x^4  (twist=1) or
// phi = identity (twist=0, plain cyclic).  phi fixes only 0, so tau rotates supports by one place;
// hence every rotation of the support of a codeword is the support of a codeword of the same weight.
//
// Search: positions n-1, n-2, ... are decided one at a time.  "zero" passes to the subcode vanishing
// there; "nonzero" is allowed only while the suffix bound holds and keeps the subcode unchanged
// (a superset of what is needed, which is safe for a lower bound).  A subcode of dimension <= T is
// listed in full, up to scalars.
//
// input : k lines of n digits 0..7, digit = c0 + 2*c1 + 4*c2 for c0 + c1*z + c2*z^2, z^3 = z + 1
// usage : skew_verify2 rows.txt F threads [T=3] [split=22] [twist=1] [sample=0]
//         (sample > 0 runs only that many random jobs to estimate cost; it proves nothing)
// build : rustc -O -C target-cpu=native skew_verify2.rs

use std::arch::x86_64::*;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const NB: usize = 128;

#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct V([u8; NB]);

struct Field {
    mul: [[u8; 8]; 8],
    inv: [u8; 8],
    shuf: [V; 8], // shuf[a] as a byte-shuffle table: x -> a*x
}

fn make_field() -> Field {
    let mut exp = [0u8; 7];
    let mut log = [0usize; 8];
    let mut x = 1u8;
    for i in 0..7 {
        exp[i] = x;
        log[x as usize] = i;
        x <<= 1;
        if x & 8 != 0 {
            x ^= 0b1011;
        }
    }
    assert_eq!(x, 1);
    let mut mul = [[0u8; 8]; 8];
    let mut inv = [0u8; 8];
    for a in 1..8usize {
        for b in 1..8usize {
            mul[a][b] = exp[(log[a] + log[b]) % 7];
        }
        inv[a] = exp[(7 - log[a]) % 7];
    }
    let mut shuf = [V([0u8; NB]); 8];
    for a in 0..8usize {
        for i in 0..NB {
            let low = i & 15;
            shuf[a].0[i] = if low < 8 { mul[a][low] } else { 0 };
        }
    }
    Field { mul, inv, shuf }
}

#[inline(always)]
unsafe fn axpy(dst: &mut V, src: &V, a: u8, fld: &Field, chunks: usize) {
    // dst += a * src   (characteristic 2)
    let t = _mm256_load_si256(fld.shuf[a as usize].0.as_ptr() as *const __m256i);
    for c in 0..chunks {
        let s = _mm256_load_si256(src.0.as_ptr().add(32 * c) as *const __m256i);
        let d = _mm256_load_si256(dst.0.as_ptr().add(32 * c) as *const __m256i);
        let p = _mm256_shuffle_epi8(t, s);
        _mm256_store_si256(dst.0.as_mut_ptr().add(32 * c) as *mut __m256i, _mm256_xor_si256(d, p));
    }
}

#[inline(always)]
unsafe fn weight(v: &V, chunks: usize) -> u32 {
    let z = _mm256_setzero_si256();
    let mut zeros = 0u32;
    for c in 0..chunks {
        let s = _mm256_load_si256(v.0.as_ptr().add(32 * c) as *const __m256i);
        zeros += (_mm256_movemask_epi8(_mm256_cmpeq_epi8(s, z)) as u32).count_ones();
    }
    (32 * chunks) as u32 - zeros // padding bytes are always zero, so they count as zeros
}

struct Shared<'a> {
    fld: &'a Field,
    n: usize,
    k: usize,
    f: usize,
    t: usize,
    split: usize,
    idx: usize,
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
        Worker { sh, arena: vec![V([0u8; NB]); (k + 1) * k], nodes: 0, leaves: 0, words: 0, jobs: Vec::new() }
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
            *g = Some((wt, w.0[..self.sh.n].to_vec()));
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
            let total = 8u64.pow(rest as u32);
            for code in 0..total {
                let mut w = self.arena[d * k + lead];
                let mut x = code;
                for i in 0..rest {
                    let a = (x & 7) as u8;
                    x >>= 3;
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
        let pinv = sh.fld.inv[p.0[j] as usize];
        let mut out = 0usize;
        for i in 0..d {
            if i == piv {
                continue;
            }
            let mut v = self.arena[d * k + i];
            let c = v.0[j];
            if c != 0 {
                let a = sh.fld.mul[c as usize][pinv as usize];
                unsafe { axpy(&mut v, &p, a, sh.fld, sh.chunks) };
            }
            debug_assert_eq!(v.0[j], 0);
            self.arena[(d - 1) * k + out] = v;
            out += 1;
        }
    }

    #[inline(always)]
    fn pivot(&self, d: usize, j: usize) -> Option<usize> {
        let k = self.sh.k;
        (0..d).find(|&i| self.arena[d * k + i].0[j] != 0)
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
        eprintln!("usage: skew_verify2 rows.txt F threads [T=3] [split=22] [twist=1]");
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
    let fld = make_field();

    let text = std::fs::read_to_string(&args[1]).expect("cannot read rows file");
    let mut rows: Vec<Vec<u8>> = Vec::new();
    for line in text.lines() {
        let digits: Vec<u8> = line.bytes().filter(|b| b.is_ascii_digit()).map(|b| b - b'0').collect();
        if digits.is_empty() {
            continue;
        }
        assert!(digits.iter().all(|&x| x < 8), "digit out of range");
        rows.push(digits);
    }
    let k = rows.len();
    let n = rows[0].len();
    if idx == 0 || n % idx != 0 {
        println!("HYPOTHESIS FAILS: the index {} does not divide the length {}", idx, n);
        std::process::exit(1);
    }
    assert!(rows.iter().all(|r| r.len() == n), "ragged rows");
    assert!(n <= NB && k >= 1 && k <= n);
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
                for (x, &y) in ech[i].iter_mut().zip(prow.iter()) {
                    *x ^= fld.mul[a as usize][y as usize];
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
            fld.mul[x2 as usize][x2 as usize] // x^4
        } else {
            x
        }
    };
    for (ri, row) in rows.iter().enumerate() {
        let mut img: Vec<u8> = (0..n).map(|i| phi(row[(i + idx) % n])).collect();
        for (e, &c) in ech.iter().zip(pivcol.iter()) {
            let a = img[c];
            if a != 0 {
                for (x, &y) in img.iter_mut().zip(e.iter()) {
                    *x ^= fld.mul[a as usize][y as usize];
                }
            }
        }
        if img.iter().any(|&x| x != 0) {
            println!("HYPOTHESIS FAILS: image of row {} under the {} shift is not in the code", ri, if twist { "inverse twisted" } else { "cyclic" });
            std::process::exit(1);
        }
    }
    println!(
        "hypothesis ok: [{},{}] code over GF(8), closed under the {} shift by {}",
        n,
        k,
        if twist { "inverse Frobenius-twisted" } else { "cyclic" },
        idx
    );

    let mut root = vec![V([0u8; NB]); k];
    for i in 0..k {
        root[i].0[..n].copy_from_slice(&rows[i]);
    }
    let sh = Shared {
        fld: &fld,
        n,
        k,
        f,
        t,
        split,
        idx,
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
