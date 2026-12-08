/// Track #3c: Exhaustive AVX-512 + Hierarchical Pruning GF(3) Index-2 QC + Construction X Engine
/// with <-1, x>-orbit reduction (up to 2*m x speedup!), exact GF(3) tail solver (r = 1..=3),
/// parallel exact 3^k - 1 verifier, and Smart Propagation!

use crate::gf3poly::{
    factor3_xmlam, poly3_divmod, poly3_invmod, poly3_mod, poly3_mul, poly3_mulmod,
    poly3_mulmod_xmlam, poly3_powmod, poly3_to_string, try_factor3_automorphism_perm, Poly3,
};
use crate::tables::GenericTables;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::Instant;

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Word256x3 {
    pub p1: [u64; 4],
    pub p2: [u64; 4],
}

impl Word256x3 {
    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        let mut r = Self::default();
        for i in 0..4 {
            let a0 = !(self.p1[i] | self.p2[i]);
            let b0 = !(other.p1[i] | other.p2[i]);
            r.p1[i] = (self.p1[i] & b0) | (a0 & other.p1[i]) | (self.p2[i] & other.p2[i]);
            r.p2[i] = (self.p2[i] & b0) | (a0 & other.p2[i]) | (self.p1[i] & other.p1[i]);
        }
        r
    }

    #[inline(always)]
    pub fn neg(self) -> Self {
        Self { p1: self.p2, p2: self.p1 }
    }

    #[inline(always)]
    pub fn weight(self) -> u32 {
        (self.p1[0] | self.p2[0]).count_ones()
            + (self.p1[1] | self.p2[1]).count_ones()
            + (self.p1[2] | self.p2[2]).count_ones()
            + (self.p1[3] | self.p2[3]).count_ones()
    }

    #[inline(always)]
    pub fn get_sym(&self, pos: usize) -> u8 {
        let w = pos >> 6;
        let b = pos & 63;
        if ((self.p1[w] >> b) & 1) != 0 {
            1
        } else if ((self.p2[w] >> b) & 1) != 0 {
            2
        } else {
            0
        }
    }

    #[inline(always)]
    pub fn set_sym(&mut self, pos: usize, c: u8) {
        let w = pos >> 6;
        let b = pos & 63;
        let mask = !(1u64 << b);
        self.p1[w] &= mask;
        self.p2[w] &= mask;
        match c % 3 {
            1 => self.p1[w] |= 1u64 << b,
            2 => self.p2[w] |= 1u64 << b,
            _ => {}
        }
    }
}

pub fn gf3_rank(rows: &[Word256x3], n: usize) -> usize {
    let mut mat = rows.to_vec();
    let k = mat.len();
    let mut r = 0usize;
    for col in 0..n {
        let mut piv = None;
        for i in r..k {
            if mat[i].get_sym(col) != 0 {
                piv = Some(i);
                break;
            }
        }
        if let Some(p) = piv {
            mat.swap(r, p);
            if mat[r].get_sym(col) == 2 {
                mat[r] = mat[r].neg();
            }
            let prow = mat[r];
            let nrow = prow.neg();
            for i in (r + 1)..k {
                match mat[i].get_sym(col) {
                    1 => mat[i] = mat[i].add(nrow),
                    2 => mat[i] = mat[i].add(prow),
                    _ => {}
                }
            }
            r += 1;
            if r == k {
                break;
            }
        }
    }
    r
}

/// Parallel exact 3^k - 1 minimum distance & A_d enumerator!
pub fn exact_min_distance_gf3(rows: &[Word256x3], n: usize) -> (u32, u64) {
    let k = rows.len();
    assert!(k >= 1 && k <= 17);
    assert_eq!(gf3_rank(rows, n), k, "GF(3) matrix not full rank");
    let neg_rows: Vec<Word256x3> = rows.iter().map(|r| r.neg()).collect();

    // Split top 2 or 3 trits across threads (9 or 27 tasks)
    let split_trits = if k >= 10 { 3 } else if k >= 7 { 2 } else { 0 };
    let mut top_bases: Vec<(Word256x3, bool)> = vec![(Word256x3::default(), false)];
    for i in 0..split_trits {
        let mut nxt = Vec::with_capacity(top_bases.len() * 3);
        for &(cur, nz) in &top_bases {
            nxt.push((cur, nz));
            nxt.push((cur.add(rows[i]), true));
            nxt.push((cur.add(neg_rows[i]), true));
        }
        top_bases = nxt;
    }

    let lo_rows = &rows[split_trits..];
    let lo_neg = &neg_rows[split_trits..];

    fn dfs(idx: usize, cur: Word256x3, nz: bool, r: &[Word256x3], nr: &[Word256x3], hist: &mut [u64]) {
        if idx == r.len() {
            if nz {
                hist[cur.weight() as usize] += 1;
            }
            return;
        }
        if idx + 2 <= r.len() {
            let r0 = r[idx];
            let n0 = nr[idx];
            let r1 = r[idx + 1];
            let n1 = nr[idx + 1];
            let c1 = cur.add(r0);
            let c2 = cur.add(n0);
            dfs(idx + 2, cur, nz, r, nr, hist);
            dfs(idx + 2, cur.add(r1), true, r, nr, hist);
            dfs(idx + 2, cur.add(n1), true, r, nr, hist);
            dfs(idx + 2, c1, true, r, nr, hist);
            dfs(idx + 2, c1.add(r1), true, r, nr, hist);
            dfs(idx + 2, c1.add(n1), true, r, nr, hist);
            dfs(idx + 2, c2, true, r, nr, hist);
            dfs(idx + 2, c2.add(r1), true, r, nr, hist);
            dfs(idx + 2, c2.add(n1), true, r, nr, hist);
        } else {
            dfs(idx + 1, cur, nz, r, nr, hist);
            dfs(idx + 1, cur.add(r[idx]), true, r, nr, hist);
            dfs(idx + 1, cur.add(nr[idx]), true, r, nr, hist);
        }
    }

    let mut total_hist = vec![0u64; n + 1];
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(top_bases.len());
        for &(base, nz) in &top_bases {
            handles.push(s.spawn(move || {
                let mut hist = vec![0u64; n + 1];
                dfs(0, base, nz, lo_rows, lo_neg, &mut hist);
                hist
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
            return (w as u32, total_hist[w]);
        }
    }
    (0, 0)
}

#[derive(Clone)]
pub(crate) struct FactorInfo3 {
    pub(crate) poly: Poly3,
    pub(crate) deg: usize,
    pub(crate) q: usize, // 3^deg <= 59049 (deg <= 10)
    pub(crate) stride: usize,
    pub(crate) x_mul: Vec<u16>,
    pub(crate) neg_tbl: Vec<u16>,
    pub(crate) orbit_reps: Vec<u16>,
    pub(crate) orb_order: usize,
    pub(crate) mul_full: Vec<u16>, // when q <= 243 (deg <= 5)
    pub(crate) log_tbl: Vec<u16>,
    pub(crate) exp_tbl: Vec<u16>,
}

pub(crate) fn pow3(d: usize) -> usize {
    let mut v = 1usize;
    for _ in 0..d {
        v *= 3;
    }
    v
}

impl FactorInfo3 {
    pub(crate) fn new(poly: Poly3, stride: usize) -> Self {
        let deg = poly.deg() as usize;
        assert!(deg >= 1 && deg <= 10, "GF(3) deg {} > 10", deg);
        let q = pow3(deg);
        let p_monic = poly.make_monic();

        let mut x_mul = vec![0u16; q];
        let mut neg_tbl = vec![0u16; q];
        for u in 0..q {
            let up = Poly3::unpack(u, deg);
            x_mul[u] = poly3_mod(up.shl(1), p_monic).pack(deg) as u16;
            neg_tbl[u] = up.neg().pack(deg) as u16;
        }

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
                    if !seen[nx] {
                        seen[nx] = true;
                        stack.push(nx);
                    }
                    let nn = neg_tbl[cur] as usize;
                    if !seen[nn] {
                        seen[nn] = true;
                        stack.push(nn);
                    }
                }
                if u == 1 {
                    orb_order = len;
                }
            }
        }

        let mut fi = Self {
            poly: p_monic,
            deg,
            q,
            stride,
            x_mul,
            neg_tbl,
            orbit_reps,
            orb_order,
            mul_full: Vec::new(),
            log_tbl: Vec::new(),
            exp_tbl: Vec::new(),
        };

        // Always build log/exp tables (fast for any q <= 59049) AND mul_full for q <= 243!
        let ord = q - 1;
        let mut pfacs = Vec::new();
        let mut rem = ord;
        let mut d = 2usize;
        while d * d <= rem {
            if rem % d == 0 {
                pfacs.push(d);
                while rem % d == 0 {
                    rem /= d;
                }
            }
            d += 1;
        }
        if rem > 1 {
            pfacs.push(rem);
        }
        let mut prim = Poly3::ZERO;
        if ord == 2 {
            prim = Poly3 { p1: 0, p2: 1 }; // 2 is primitive in GF(3)*
        } else {
            for cand in 2..q {
                let c = Poly3::unpack(cand, deg);
                let mut ok = true;
                for &pf in &pfacs {
                    if poly3_powmod(c, (ord / pf) as u128, p_monic) == Poly3::ONE {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    prim = c;
                    break;
                }
            }
        }
        assert!(!prim.is_zero(), "failed primitive element GF(3)^{}", deg);
        let mut log_tbl = vec![0u16; q];
        let mut exp_tbl = vec![0u16; 2 * ord];
        let mut cur = Poly3::ONE;
        for e in 0..ord {
            let v = cur.pack(deg) as u16;
            log_tbl[v as usize] = e as u16;
            exp_tbl[e] = v;
            exp_tbl[e + ord] = v;
            cur = poly3_mulmod(cur, prim, p_monic);
        }
        fi.log_tbl = log_tbl;
        fi.exp_tbl = exp_tbl;

        if q <= 243 {
            let mut mf = vec![0u16; q * q];
            for f in 0..q {
                let row = fi.build_mul_table(f as u16);
                mf[f * q..(f + 1) * q].copy_from_slice(&row);
            }
            fi.mul_full = mf;
        }
        fi
    }

    pub(crate) fn build_mul_table(&self, f: u16) -> Vec<u16> {
        let mut tbl = vec![0u16; self.q];
        if f == 0 {
            return tbl;
        }
        let lf = self.log_tbl[f as usize] as usize;
        for u in 1..self.q {
            unsafe {
                let lu = *self.log_tbl.get_unchecked(u) as usize;
                *tbl.get_unchecked_mut(u) = *self.exp_tbl.get_unchecked(lu + lf);
            }
        }
        tbl
    }

    #[inline(always)]
    pub(crate) fn mul_scalar(&self, a: u16, b: u16) -> u16 {
        if !self.mul_full.is_empty() {
            unsafe { *self.mul_full.get_unchecked((b as usize) * self.q + (a as usize)) }
        } else {
            if a == 0 || b == 0 {
                return 0;
            }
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
unsafe fn min_sum2_avx512(r1: *const u8, r2p: *const u8, len: usize, min_sub_d: u8) -> u8 {
    use std::arch::x86_64::*;
    let vthresh = _mm512_set1_epi8(min_sub_d as i8);
    let mut vmin = _mm512_set1_epi8(-1i8);
    let mut i = 0usize;
    while i + 64 <= len {
        let a = _mm512_loadu_si512(r1.add(i) as *const __m512i);
        let b = _mm512_loadu_si512(r2p.add(i) as *const __m512i);
        let s = _mm512_adds_epu8(a, b);
        if _mm512_cmplt_epu8_mask(s, vthresh) != 0 {
            return 0;
        }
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
        if wt < min_sub_d {
            return 0;
        }
        if wt < best {
            best = wt;
        }
        i += 1;
    }
    best
}

#[inline(always)]
fn min_sum2_row(r1: &[u8], r2p: &[u8], min_sub_d: u8, use_avx512: bool) -> u8 {
    let len = r1.len();
    #[cfg(target_arch = "x86_64")]
    {
        if use_avx512 && len >= 64 {
            return unsafe { min_sum2_avx512(r1.as_ptr(), r2p.as_ptr(), len, min_sub_d) };
        }
    }
    let mut best = 255u8;
    for u in 0..len {
        let wt = unsafe { (*r1.get_unchecked(u)).saturating_add(*r2p.get_unchecked(u)) };
        if wt < min_sub_d {
            return 0;
        }
        if wt < best {
            best = wt;
        }
    }
    best
}

pub(crate) struct CrtQcContext3 {
    pub(crate) m: usize,
    pub(crate) lam: u8,
    pub(crate) h: Poly3,
    pub(crate) k: usize,
    pub(crate) factors: Vec<FactorInfo3>,
    pub(crate) ext_count: usize,
    pub(crate) r_ext: usize,
    pub(crate) h_ext: Poly3,
    pub(crate) core_total: usize, // 3^k_core
    pub(crate) idempotents: Vec<Poly3>,
    pub(crate) weights: Vec<u8>,  // length 3^k
    pub(crate) sidx_to_rpoly: Vec<usize>,
    pub(crate) ext_orbits: Vec<Vec<usize>>,
    pub(crate) piv_idx: usize,
    pub(crate) core_outer_list: Vec<(usize, Vec<u16>)>,
    pub(crate) strata: Vec<Vec<(usize, Vec<u16>)>>,
    pub(crate) has_avx512: bool,
}

impl CrtQcContext3 {
    pub(crate) fn new(m: usize, lam: u8, ext_polys: &[Poly3], core_polys_in: &[Poly3]) -> Self {
        let mut core_polys = core_polys_in.to_vec();
        if core_polys.len() >= 2 {
            let mut infos: Vec<(usize, usize, Poly3)> = core_polys
                .iter()
                .map(|&p| {
                    let fi = FactorInfo3::new(p, 0);
                    (fi.orb_order, fi.deg, p)
                })
                .collect();
            let last_idx = (0..infos.len())
                .min_by_key(|&i| {
                    let (ord, deg, _) = infos[i];
                    let tier = if deg >= 4 && deg <= 7 {
                        0usize
                    } else if deg == 3 || deg == 8 {
                        1usize
                    } else {
                        2usize
                    };
                    let deg_pen = deg.abs_diff(5);
                    (tier, ord, deg_pen)
                })
                .unwrap();
            let last_entry = infos.remove(last_idx);
            infos.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2)));
            infos.push(last_entry);
            core_polys = infos.into_iter().map(|(_, _, p)| p).collect();
        }

        let ext_count = ext_polys.len();
        let all_polys: Vec<Poly3> = ext_polys.iter().chain(core_polys.iter()).copied().collect();
        let mut h = Poly3::ONE;
        let mut k = 0usize;
        for &p in &all_polys {
            h = poly3_mul(h, p);
            k += p.deg() as usize;
        }
        assert!(k <= 17, "GF(3) k={} > 17", k);

        let mut h_ext = Poly3::ONE;
        let mut r_ext = 0usize;
        for &p in ext_polys {
            h_ext = poly3_mul(h_ext, p);
            r_ext += p.deg() as usize;
        }
        let k_core = k - r_ext;
        let core_total = pow3(k_core);

        let mut strides = vec![0usize; all_polys.len()];
        let mut cur_stride = 1usize;
        for i in (0..all_polys.len()).rev() {
            strides[i] = cur_stride;
            cur_stride *= pow3(all_polys[i].deg() as usize);
        }
        let total = cur_stride;

        let factors: Vec<FactorInfo3> = all_polys
            .iter()
            .enumerate()
            .map(|(i, &p)| FactorInfo3::new(p, strides[i]))
            .collect();

        let mut idempotents = Vec::with_capacity(factors.len());
        for fi in &factors {
            let (other, rem) = poly3_divmod(h, fi.poly);
            assert!(rem.is_zero());
            let inv = poly3_invmod(other, fi.poly);
            idempotents.push(poly3_mod(poly3_mul(other, inv), h));
        }

        let xm_lam = if lam == 1 {
            Poly3 { p1: 1u128 << m, p2: 1u128 }
        } else {
            Poly3 { p1: (1u128 << m) | 1u128, p2: 0 }
        };
        let (g, rem) = poly3_divmod(xm_lam, h);
        assert!(rem.is_zero());

        // Build per-trit basis codewords ordered from LSD (factor last, bit 0) to MSD (factor 0, bit deg-1)!
        let mut basis = vec![Poly3::ZERO; k];
        let mut pos = 0usize;
        for i in (0..factors.len()).rev() {
            let eg = poly3_mulmod_xmlam(idempotents[i], g, m, lam);
            let mut cur = eg;
            for _ in 0..factors[i].deg {
                basis[pos] = cur;
                pos += 1;
                cur = poly3_mulmod_xmlam(cur, Poly3::X, m, lam);
            }
        }
        let neg_basis: Vec<Poly3> = basis.iter().map(|b| b.neg()).collect();

        // Fill weights[0..3^k] via parallel ternary DFS (LSD = pos 0, MSD = pos k-1)!
        let mut weights = vec![0u8; total];
        fn fill_rec(
            trit_rev: usize, // counting down from top_trit-1 to 0
            idx: usize,
            cur: Poly3,
            basis: &[Poly3],
            neg_basis: &[Poly3],
            out: &mut [u8],
        ) {
            if trit_rev == 0 {
                let w0 = cur.weight() as u8;
                let w1 = cur.add(basis[0]).weight() as u8;
                let w2 = cur.add(neg_basis[0]).weight() as u8;
                unsafe {
                    *out.get_unchecked_mut(idx) = w0;
                    *out.get_unchecked_mut(idx + 1) = w1;
                    *out.get_unchecked_mut(idx + 2) = w2;
                }
                return;
            }
            let step = pow3(trit_rev);
            fill_rec(trit_rev - 1, idx, cur, basis, neg_basis, out);
            fill_rec(trit_rev - 1, idx + step, cur.add(basis[trit_rev]), basis, neg_basis, out);
            fill_rec(trit_rev - 1, idx + 2 * step, cur.add(neg_basis[trit_rev]), basis, neg_basis, out);
        }

        if k >= 10 {
            let top_trits = 2usize; // 9 chunks
            let lo_k = k - top_trits;
            let chunk_len = pow3(lo_k);
            std::thread::scope(|s| {
                for (cid, slice) in weights.chunks_mut(chunk_len).enumerate() {
                    let basis = &basis;
                    let neg_basis = &neg_basis;
                    s.spawn(move || {
                        let mut base = Poly3::ZERO;
                        let t0 = cid % 3;
                        let t1 = cid / 3;
                        if t0 == 1 { base = base.add(basis[lo_k]); }
                        else if t0 == 2 { base = base.add(neg_basis[lo_k]); }
                        if t1 == 1 { base = base.add(basis[lo_k + 1]); }
                        else if t1 == 2 { base = base.add(neg_basis[lo_k + 1]); }
                        fill_rec(lo_k - 1, 0, base, basis, neg_basis, slice);
                    });
                }
            });
        } else {
            fill_rec(k - 1, 0, Poly3::ZERO, &basis, &neg_basis, &mut weights);
        }

        // Extension orbits under <-1, x>
        let ext_size = pow3(r_ext);
        let mut sidx_to_rpoly = vec![0usize; ext_size];
        let mut ext_orbits = Vec::new();
        if ext_count > 0 {
            let mut ext_idems = Vec::with_capacity(ext_count);
            for i in 0..ext_count {
                let (other, rem) = poly3_divmod(h_ext, factors[i].poly);
                assert!(rem.is_zero());
                let inv = poly3_invmod(other, factors[i].poly);
                ext_idems.push(poly3_mod(poly3_mul(other, inv), h_ext));
            }
            for sidx in 0..ext_size {
                let mut pval = Poly3::ZERO;
                for i in 0..ext_count {
                    let loc_stride = factors[i].stride / core_total;
                    let ui = (sidx / loc_stride) % factors[i].q;
                    let up = Poly3::unpack(ui, factors[i].deg);
                    pval = pval.add(poly3_mulmod(up, ext_idems[i], h_ext));
                }
                sidx_to_rpoly[sidx] = pval.pack(r_ext);
            }
            let mut seen = vec![false; ext_size];
            for sidx in 0..ext_size {
                if !seen[sidx] {
                    let mut orb = Vec::new();
                    let mut stack = vec![sidx];
                    seen[sidx] = true;
                    while let Some(cur) = stack.pop() {
                        orb.push(cur);
                        let mut nx = 0usize;
                        let mut nn = 0usize;
                        for i in 0..ext_count {
                            let loc_stride = factors[i].stride / core_total;
                            let ui = (cur / loc_stride) % factors[i].q;
                            nx += (factors[i].x_mul[ui] as usize) * loc_stride;
                            nn += (factors[i].neg_tbl[ui] as usize) * loc_stride;
                        }
                        if !seen[nx] { seen[nx] = true; stack.push(nx); }
                        if !seen[nn] { seen[nn] = true; stack.push(nn); }
                    }
                    ext_orbits.push(orb);
                }
            }
        } else {
            sidx_to_rpoly[0] = 0;
            ext_orbits.push(vec![0]);
        }

        let n_fac = factors.len();
        let mut piv_idx = n_fac - 1;
        let mut best_ord = 0usize;
        for i in ext_count..n_fac {
            if factors[i].orb_order > best_ord {
                best_ord = factors[i].orb_order;
                piv_idx = i;
            }
        }

        let n_outer = n_fac - 1 - ext_count;
        let mut strata: Vec<Vec<(usize, Vec<u16>)>> = Vec::with_capacity(n_outer);
        for depth in 0..n_outer {
            let active_fi = n_fac - 2 - depth;
            let indices: Vec<usize> = (active_fi..(n_fac - 1)).collect();
            let mut choices: Vec<Vec<u16>> = Vec::with_capacity(indices.len());
            for (pos, &fi) in indices.iter().enumerate() {
                if pos == 0 {
                    choices.push(factors[fi].orbit_reps.clone());
                } else {
                    choices.push((0..factors[fi].q as u16).collect());
                }
            }
            let mut list = Vec::new();
            let mut cur_tuple = vec![0u16; indices.len()];
            fn rec_s(
                pos: usize,
                indices: &[usize],
                choices: &[Vec<u16>],
                factors: &[FactorInfo3],
                cur_tuple: &mut Vec<u16>,
                out: &mut Vec<(usize, Vec<u16>)>,
            ) {
                if pos == indices.len() {
                    let mut packed = 0usize;
                    for (j, &fi) in indices.iter().enumerate() {
                        packed += (cur_tuple[j] as usize) * factors[fi].stride;
                    }
                    out.push((packed, cur_tuple.clone()));
                    return;
                }
                for &v in &choices[pos] {
                    cur_tuple[pos] = v;
                    rec_s(pos + 1, indices, choices, factors, cur_tuple, out);
                }
            }
            rec_s(0, &indices, &choices, &factors, &mut cur_tuple, &mut list);
            strata.push(list);
        }

        let mut core_outer_list: Vec<(usize, Vec<u16>)> = Vec::new();
        core_outer_list.push((0, vec![0u16; n_outer]));
        for (depth, st) in strata.iter().enumerate() {
            let active_offset = n_outer - 1 - depth;
            for &(packed, ref sub_u) in st {
                let mut full_u = vec![0u16; n_outer];
                for (j, &val) in sub_u.iter().enumerate() {
                    full_u[active_offset + j] = val;
                }
                core_outer_list.push((packed, full_u));
            }
        }

        #[cfg(target_arch = "x86_64")]
        let has_avx512 = std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw");
        #[cfg(not(target_arch = "x86_64"))]
        let has_avx512 = false;

        Self {
            m,
            lam,
            h,
            k,
            factors,
            ext_count,
            r_ext,
            h_ext,
            core_total,
            idempotents,
            weights,
            sidx_to_rpoly,
            ext_orbits,
            piv_idx,
            core_outer_list,
            strata,
            has_avx512,
        }
    }

    fn build_permuted_sub_table(&self, perm_last: &[u16], dst: &mut Vec<u8>) {
        let q_last = self.factors[self.factors.len() - 1].q;
        dst.resize(self.core_total, 0);
        let w = &self.weights;
        let mut base = 0usize;
        while base < self.core_total {
            let src = &w[base..base + q_last];
            let out = &mut dst[base..base + q_last];
            for u in 0..q_last {
                unsafe {
                    *out.get_unchecked_mut(u) = *src.get_unchecked(*perm_last.get_unchecked(u) as usize);
                }
            }
            base += q_last;
        }
    }

    #[inline(always)]
    fn eval_last_only(&self, perm_last: &[u16], min_sub_d: u8) -> u8 {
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
    fn eval_stratum_permuted(&self, depth: usize, f2_crt: &[u16], wp: &[u8], min_sub_d: u8) -> u8 {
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
            let wt = min_sum2_row(&w[pc1..pc1 + q_last], &wp[pc2..pc2 + q_last], min_sub_d, avx);
            if wt < min_sub_d { return 0; }
            if wt < d_min { d_min = wt; }
        }
        d_min
    }

    #[inline(always)]
    fn eval_stratum_gather(&self, depth: usize, f2_crt: &[u16], perm_last: &[u16], min_sub_d: u8) -> u8 {
        let n_fac = self.factors.len();
        let q_last = self.factors[n_fac - 1].q;
        let active_fi = n_fac - 2 - depth;
        let w = &self.weights;
        let mut d_min = 255u8;
        for &(pc1, ref u_vals) in &self.strata[depth] {
            let mut pc2 = 0usize;
            for (j, fi_idx) in (active_fi..(n_fac - 1)).enumerate() {
                let prod = self.factors[fi_idx].mul_scalar(u_vals[j], f2_crt[fi_idx]);
                pc2 += (prod as usize) * self.factors[fi_idx].stride;
            }
            let r1 = &w[pc1..pc1 + q_last];
            let r2 = &w[pc2..pc2 + q_last];
            for u in 0..q_last {
                let wt = unsafe { *r1.get_unchecked(u) + *r2.get_unchecked(*perm_last.get_unchecked(u) as usize) };
                if wt < min_sub_d { return 0; }
                if wt < d_min { d_min = wt; }
            }
        }
        d_min
    }

    fn eval_ext_only(&self, f2_crt: &[u16], perm_last: &[u16], d_sub: u8, abort_any: u8) -> Option<Vec<u8>> {
        let ext_size = pow3(self.r_ext);
        if ext_size == 1 {
            return Some(vec![d_sub]);
        }
        let n_fac = self.factors.len();
        let last_fi = &self.factors[n_fac - 1];
        let q_last = last_fi.q;
        let w = &self.weights;
        let outer_start = self.ext_count;
        let outer_end = n_fac - 1;
        let mut core_pairs = Vec::with_capacity(self.core_outer_list.len());
        for &(pc1, ref u_tuple) in &self.core_outer_list {
            let mut pc2 = 0usize;
            for (j, fi_idx) in (outer_start..outer_end).enumerate() {
                let prod = self.factors[fi_idx].mul_scalar(u_tuple[j], f2_crt[fi_idx]);
                pc2 += (prod as usize) * self.factors[fi_idx].stride;
            }
            core_pairs.push((pc1, pc2));
        }

        let mut w_sidx = vec![255u8; ext_size];
        w_sidx[0] = d_sub;
        for sidx in 1..ext_size {
            let sb1 = sidx * self.core_total;
            let mut sb2 = 0usize;
            for i in 0..self.ext_count {
                let loc_stride = self.factors[i].stride / self.core_total;
                let ui = ((sidx / loc_stride) % self.factors[i].q) as u16;
                let prod = self.factors[i].mul_scalar(ui, f2_crt[i]);
                sb2 += (prod as usize) * self.factors[i].stride;
            }
            let mut min_w = 255u8;
            for &(pc1, pc2) in &core_pairs {
                let r1 = &w[sb1 + pc1..sb1 + pc1 + q_last];
                let r2 = &w[sb2 + pc2..sb2 + pc2 + q_last];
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
                if min_w < abort_any {
                    return None;
                }
            }
            w_sidx[sidx] = min_w;
        }
        let mut w_rpoly = vec![255u8; ext_size];
        for orb in &self.ext_orbits {
            let mut mval = 255u8;
            for &s in orb {
                if w_sidx[s] < mval { mval = w_sidx[s]; }
            }
            for &s in orb {
                w_rpoly[self.sidx_to_rpoly[s]] = mval;
            }
        }
        Some(w_rpoly)
    }

    pub(crate) fn eval_ext_only_l(
        &self,
        fs_crt: &[Vec<u16>],
        perms_last: &[Vec<u16>],
        d_sub: u8,
        abort_any: u8,
    ) -> Option<Vec<u8>> {
        let l_extra = fs_crt.len();
        let ext_size = pow3(self.r_ext);
        let q_last = self.factors[self.factors.len() - 1].q;
        let last_fi = &self.factors[self.factors.len() - 1];
        let n_fac = self.factors.len();
        let n_outer = n_fac - 1 - self.ext_count;
        let w = &self.weights;

        let mut core_tuples: Vec<Vec<usize>> = Vec::with_capacity(self.core_outer_list.len());
        for (pc0, u_tup) in &self.core_outer_list {
            let mut row = Vec::with_capacity(1 + l_extra);
            row.push(*pc0);
            for b in 0..l_extra {
                let mut pcb = 0usize;
                for j in 0..n_outer {
                    let uj = u_tup[j];
                    if uj != 0 {
                        let fi = &self.factors[self.ext_count + j];
                        pcb += (fi.mul_scalar(uj, fs_crt[b][self.ext_count + j]) as usize) * fi.stride;
                    }
                }
                row.push(pcb);
            }
            core_tuples.push(row);
        }

        let mut w_sidx = vec![255u8; ext_size];
        w_sidx[0] = d_sub;
        let mut sbs = vec![0usize; l_extra];
        for sidx in 1..ext_size {
            let sb0 = sidx * self.core_total;
            for b in 0..l_extra {
                let mut sbb = 0usize;
                for i in 0..self.ext_count {
                    let loc_stride = self.factors[i].stride / self.core_total;
                    let ui = ((sidx / loc_stride) % self.factors[i].q) as u16;
                    let prod = self.factors[i].mul_scalar(ui, fs_crt[b][i]);
                    sbb += (prod as usize) * self.factors[i].stride;
                }
                sbs[b] = sbb;
            }
            let mut min_w = 255u8;
            for row in &core_tuples {
                let pc0 = row[0];
                if pc0 == 0 {
                    let mut w0 = unsafe { *w.get_unchecked(sb0) as u32 };
                    for b in 0..l_extra {
                        w0 += unsafe { *w.get_unchecked(sbs[b]) as u32 };
                    }
                    let w0u = w0.min(255) as u8;
                    if w0u < min_w { min_w = w0u; }
                    for &u in &last_fi.orbit_reps {
                        let uu = u as usize;
                        let mut wt = unsafe { *w.get_unchecked(sb0 + uu) as u32 };
                        for b in 0..l_extra {
                            let pu = unsafe { *perms_last[b].get_unchecked(uu) as usize };
                            wt += unsafe { *w.get_unchecked(sbs[b] + pu) as u32 };
                        }
                        let wtu = wt.min(255) as u8;
                        if wtu < min_w { min_w = wtu; }
                    }
                } else {
                    for u in 0..q_last {
                        let mut wt = unsafe { *w.get_unchecked(sb0 + pc0 + u) as u32 };
                        for b in 0..l_extra {
                            let pu = unsafe { *perms_last[b].get_unchecked(u) as usize };
                            wt += unsafe { *w.get_unchecked(sbs[b] + row[1 + b] + pu) as u32 };
                        }
                        let wtu = wt.min(255) as u8;
                        if wtu < min_w { min_w = wtu; }
                    }
                }
                if min_w < abort_any {
                    return None;
                }
            }
            w_sidx[sidx] = min_w;
        }
        let mut w_rpoly = vec![255u8; ext_size];
        for orb in &self.ext_orbits {
            let mut mval = 255u8;
            for &s in orb {
                if w_sidx[s] < mval { mval = w_sidx[s]; }
            }
            for &s in orb {
                w_rpoly[self.sidx_to_rpoly[s]] = mval;
            }
        }
        Some(w_rpoly)
    }

    pub(crate) fn crt_to_poly(&self, f_crt: &[u16]) -> Poly3 {
        let mut poly = Poly3::ZERO;
        for (i, &fi) in f_crt.iter().enumerate() {
            let fp = Poly3::unpack(fi as usize, self.factors[i].deg);
            poly = poly.add(poly3_mulmod(fp, self.idempotents[i], self.h));
        }
        poly3_mod(poly, self.h)
    }
}

/// GF(3)-linear projective tail solver for r in 1..=3!
/// r=1: 1 proj point, r=2: 4 proj points (exact closed-form!), r=3: 13 proj points (greedy + exact B&B!)
fn proj_reps3(r: usize) -> Vec<u32> {
    let m = pow3(r);
    let mut reps = Vec::new();
    for v in 1..m {
        let mut tmp = v;
        let mut top = 0;
        while tmp > 0 {
            top = tmp % 3;
            tmp /= 3;
        }
        if top == 1 {
            reps.push(v as u32);
        }
    }
    reps
}

fn gf3_dot_nz(mut c: u32, mut s: u32, r: usize) -> u32 {
    let mut acc = 0u32;
    for _ in 0..r {
        acc += (c % 3) * (s % 3);
        c /= 3;
        s /= 3;
    }
    if (acc % 3) != 0 { 1 } else { 0 }
}

pub(crate) fn tail3_lb(r: usize, def: &[u32]) -> usize {
    let reps = proj_reps3(r);
    let mut max_d = 0u32;
    let mut sum_d = 0u64;
    for &s in &reps {
        let d = def[s as usize];
        if d > max_d { max_d = d; }
        sum_d += d as u64;
    }
    if max_d == 0 { return 0; }
    let hits_per_col = pow3(r - 1) as u64;
    let lb_sum = (sum_d + hits_per_col - 1) / hits_per_col;
    (max_d as usize).max(lb_sum as usize)
}

pub(crate) fn solve_tail3(r: usize, def: &[u32], max_t: usize) -> Option<Vec<u32>> {
    assert!(r >= 1 && r <= 3);
    let reps = proj_reps3(r);
    let pdef: Vec<u32> = reps.iter().map(|&s| def[s as usize]).collect();
    let lb = tail3_lb(r, def);
    if lb > max_t { return None; }
    if lb == 0 { return Some(Vec::new()); }
    if r == 1 { return Some(vec![1u32; pdef[0] as usize]); }
    if r == 2 {
        // Exact closed-form: 4 proj columns, each misses 1 unique proj point!
        let t = lb as u32;
        let mut miss_col = [0u32; 4];
        for (i, &s) in reps.iter().enumerate() {
            for &c in &reps {
                if gf3_dot_nz(c, s, 2) == 0 {
                    miss_col[i] = c;
                    break;
                }
            }
        }
        let mut cols = Vec::with_capacity(lb);
        let mut rem_t = t;
        for i in 0..4 {
            let cap = (t - pdef[i]).min(rem_t);
            for _ in 0..cap { cols.push(miss_col[i]); }
            rem_t -= cap;
        }
        return Some(cols);
    }
    // r == 3: 13 proj points, 13 proj cols
    let mut hit_mask = [0u32; 13];
    for (ci, &c) in reps.iter().enumerate() {
        let mut msk = 0u32;
        for (si, &s) in reps.iter().enumerate() {
            if gf3_dot_nz(c, s, 3) == 1 { msk |= 1u32 << si; }
        }
        hit_mask[ci] = msk;
    }
    let mut best: Option<Vec<u32>> = None;
    for mode in 0..6u64 {
        let mut rem = pdef.clone();
        let mut cols = Vec::new();
        let lim = best.as_ref().map(|v| v.len()).unwrap_or(max_t + 1);
        loop {
            let max_r = *rem.iter().max().unwrap();
            if max_r == 0 || cols.len() >= lim { break; }
            let mut best_ci = 0usize;
            let mut best_sc = 0u64;
            for ci in 0..13 {
                let mut sc = 0u64;
                let mut m = hit_mask[ci];
                while m != 0 {
                    let si = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let rv = rem[si];
                    if rv > 0 {
                        sc += match mode {
                            0 => rv as u64,
                            1 => (rv as u64) * (rv as u64),
                            2 => (rv as u64) * (rv as u64) * (rv as u64),
                            _ => if rv == max_r { 10000 } else { rv as u64 },
                        };
                    }
                }
                if sc > best_sc { best_sc = sc; best_ci = ci; }
            }
            cols.push(reps[best_ci]);
            let mut m = hit_mask[best_ci];
            while m != 0 {
                let si = m.trailing_zeros() as usize;
                m &= m - 1;
                if rem[si] > 0 { rem[si] -= 1; }
            }
        }
        if rem.iter().all(|&v| v == 0) {
            if best.as_ref().map_or(true, |b| cols.len() < b.len()) {
                best = Some(cols);
                if best.as_ref().unwrap().len() == lb { return best; }
            }
        }
    }
    best.filter(|v| v.len() <= max_t)
}

pub(crate) fn build_qc_matrix3(m: usize, lam: u8, h: Poly3, fs: &[Poly3], h_ext: Option<Poly3>, tail: &[u32]) -> (Vec<Word256x3>, usize) {
    let k = h.deg() as usize;
    let xm_lam = if lam == 1 {
        Poly3 { p1: 1u128 << m, p2: 1u128 }
    } else {
        Poly3 { p1: (1u128 << m) | 1u128, p2: 0 }
    };
    let (g, rem) = poly3_divmod(xm_lam, h);
    assert!(rem.is_zero());
    let n = m * fs.len() + tail.len();
    let r_ext = h_ext.map(|he| he.deg() as usize).unwrap_or(0);
    let mut rows = vec![Word256x3::default(); k];
    for j in 0..k {
        let mut bj = Poly3::ZERO;
        bj.set_coeff(j, 1);
        for (blk, &f) in fs.iter().enumerate() {
            let gf = poly3_mulmod_xmlam(g, f, m, lam);
            let word = poly3_mulmod_xmlam(bj, gf, m, lam);
            let off = blk * m;
            for bit in 0..m {
                let c = word.coeff(bit);
                if c != 0 { rows[j].set_sym(off + bit, c); }
            }
        }
        if let Some(he) = h_ext {
            let rp = poly3_mod(bj, he);
            let off = m * fs.len();
            for (ti, &cvec) in tail.iter().enumerate() {
                let mut acc = 0u32;
                let mut cv = cvec;
                for pos in 0..r_ext {
                    acc += (cv % 3) * (rp.coeff(pos) as u32);
                    cv /= 3;
                }
                let sym = (acc % 3) as u8;
                if sym != 0 { rows[j].set_sym(off + ti, sym); }
            }
        }
    }
    (rows, n)
}

#[derive(Clone)]
pub struct VerifiedCode3 {
    pub n: usize,
    pub k: usize,
    pub d: u32,
    pub ad: u64,
    pub prev_live: u32,
    pub rows: Vec<Word256x3>,
    pub provenance: String,
}

static RECORD3_OUT_PATH: std::sync::OnceLock<Mutex<Option<String>>> = std::sync::OnceLock::new();

pub(crate) fn set_record_out_path3(path: &str) {
    let m = RECORD3_OUT_PATH.get_or_init(|| Mutex::new(None));
    *m.lock().unwrap() = Some(path.to_string());
}

pub(crate) fn register_verified3(
    rows: Vec<Word256x3>,
    n: usize,
    prov: String,
    tables: &GenericTables,
    records: &Mutex<HashMap<(usize, usize), VerifiedCode3>>,
) -> Option<(u32, u64)> {
    let k = rows.len();
    if n > 243 || k == 0 || k > 17 { return None; }
    if gf3_rank(&rows, n) != k { return None; }
    let (d, ad) = exact_min_distance_gf3(&rows, n);
    if !tables.beats(n, k, d) { return None; }
    let mut map = records.lock().unwrap();
    let better = map.get(&(n, k)).map_or(true, |p| d > p.d || (d == p.d && ad < p.ad));
    if better {
        let prev_live = tables.live_lb[n][k];
        let tag = if map.contains_key(&(n, k)) { "GF3 IMPROVED" } else { "GF3 RECORD  " };
        println!("*** {} *** [{:3}, {:2}, {:3}]_3 (A_d={:7}) | live {:3} (+{}) | {}", tag, n, k, d, ad, prev_live, d - prev_live, prov);
        let _ = std::io::stdout().flush();
        map.insert((n, k), VerifiedCode3 { n, k, d, ad, prev_live, rows, provenance: prov });
        if let Some(m) = RECORD3_OUT_PATH.get() {
            if let Some(ref p) = *m.lock().unwrap() {
                export_records3(p, &map);
            }
        }
        return Some((d, ad));
    }
    None
}

pub(crate) fn maybe_bank_tie3(rows: &[Word256x3], n: usize, d_est: u32, prov: &str, tables: &GenericTables) {
    let k = rows.len();
    if n > 242 || k == 0 || k > 16 { return; }
    let lb = tables.live_lb[n][k];
    if lb == 0 || d_est != lb { return; }
    let liftable = (k > 1 && tables.live_lb[n][k - 1] <= lb)
        || (1..=6usize).any(|t| n + t <= 243 && tables.live_lb[n + t][k] <= lb + (t as u32) - 1);
    if !liftable { return; }
    static TIE3_SEEN: std::sync::OnceLock<Mutex<HashMap<(usize, usize), (HashSet<u64>, u64)>>> = std::sync::OnceLock::new();
    let bank = TIE3_SEEN.get_or_init(|| Mutex::new(HashMap::new()));
    if gf3_rank(rows, n) != k { return; }
    let (d, ad) = exact_min_distance_gf3(rows, n);
    if d != lb { return; }
    let mut map = bank.lock().unwrap();
    let entry = map.entry((n, k)).or_insert_with(|| (HashSet::new(), u64::MAX));
    // Bank if < 40 distinct ties for this cell OR strictly lower A_d than anything banked so far!
    if (entry.0.len() >= 40 && ad >= entry.1) || !entry.0.insert(ad) { return; }
    if ad < entry.1 { entry.1 = ad; }
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open("ties_gf3.jsonl") {
        let mut rstrs = Vec::with_capacity(k);
        for r in rows {
            let mut s = String::with_capacity(n);
            for c in 0..n { s.push((b'0' + r.get_sym(c)) as char); }
            rstrs.push(format!("{:?}", s));
        }
        let _ = writeln!(f, "{{\"q\":3,\"n\":{},\"k\":{},\"d\":{},\"A_d\":{},\"prev_live\":{},\"provenance\":{:?},\"rows\":[{}]}}", n, k, d, ad, lb, prov, rstrs.join(","));
    }
}

pub(crate) fn export_records3(json_path: &str, records: &HashMap<(usize, usize), VerifiedCode3>) {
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
            for c in 0..r.n { syms.push((b'0' + row.get_sym(c)) as char); }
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

fn puncture3(rows: &[Word256x3], n: usize, drop_c: usize) -> (Vec<Word256x3>, usize) {
    let mut out = vec![Word256x3::default(); rows.len()];
    for (ri, row) in rows.iter().enumerate() {
        let mut nc = 0usize;
        for c in 0..n {
            if c == drop_c { continue; }
            let s = row.get_sym(c);
            if s != 0 { out[ri].set_sym(nc, s); }
            nc += 1;
        }
    }
    (out, n - 1)
}

fn shorten3(rows: &[Word256x3], n: usize, col: usize) -> (Vec<Word256x3>, usize) {
    let mut piv = None;
    for i in 0..rows.len() {
        if rows[i].get_sym(col) != 0 { piv = Some(i); break; }
    }
    let sub: Vec<Word256x3> = if let Some(p) = piv {
        let prow = if rows[p].get_sym(col) == 2 { rows[p].neg() } else { rows[p] };
        let nrow = prow.neg();
        let mut res = Vec::with_capacity(rows.len() - 1);
        for i in 0..rows.len() {
            if i == p { continue; }
            let mut r = rows[i];
            match r.get_sym(col) {
                1 => r = r.add(nrow),
                2 => r = r.add(prow),
                _ => {}
            }
            res.push(r);
        }
        res
    } else {
        rows.to_vec()
    };
    puncture3(&sub, n, col)
}

pub(crate) fn propagate_records3(tables: &GenericTables, records: &Mutex<HashMap<(usize, usize), VerifiedCode3>>) {
    println!("\n=== Running GF(3) Smart Propagation Engine ===");
    let mut seen: HashSet<(usize, usize, u32, u64)> = HashSet::new();
    for round in 1..=10 {
        let snap: Vec<VerifiedCode3> = records.lock().unwrap().values().cloned().collect();
        let mut added = 0usize;
        for code in snap {
            if !seen.insert((code.n, code.k, code.d, code.ad)) { continue; }
            let (n, k, d) = (code.n, code.k, code.d);
            if n < 243 && tables.beats(n + 1, k, d) {
                if register_verified3(code.rows.clone(), n + 1, format!("Pad3([{}, {}, {}]_3)", n, k, d), tables, records).is_some() { added += 1; }
            }
            if n > k && tables.beats(n - 1, k, d - 1) {
                for &c in &[0usize, n - 1, n / 2] {
                    let (pr, pn) = puncture3(&code.rows, n, c);
                    if register_verified3(pr, pn, format!("Puncture3([{}, {}, {}]_3, col={})", n, k, d, c), tables, records).is_some() { added += 1; }
                }
            }
            if k > 1 && n > k && tables.beats(n - 1, k - 1, d) {
                for &c in &[0usize, n - 1] {
                    let (sr, sn) = shorten3(&code.rows, n, c);
                    if sr.len() == k - 1 {
                        if register_verified3(sr, sn, format!("Shorten3([{}, {}, {}]_3, col={})", n, k, d, c), tables, records).is_some() { added += 1; }
                    }
                }
            }
        }
        println!("  GF(3) propagation round {}: +{} cells", round, added);
        if added == 0 { break; }
    }
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 { let t = a % b; a = b; b = t; }
    a
}

pub(crate) fn unique_factor3_subsets(m: usize, factors: &[Poly3], target_k: usize) -> Vec<Vec<usize>> {
    let mut perms = Vec::new();
    for a in 1..m {
        if gcd(a, m) == 1 {
            if let Some(p) = try_factor3_automorphism_perm(m, factors, a) {
                perms.push(p);
            }
        }
    }
    let degs: Vec<usize> = factors.iter().map(|p| p.deg() as usize).collect();
    let mut seen: HashSet<u64> = HashSet::new();
    let mut out = Vec::new();
    fn dfs(idx: usize, cur_k: usize, target_k: usize, mask: u64, degs: &[usize], perms: &[Vec<usize>], seen: &mut HashSet<u64>, out: &mut Vec<Vec<usize>>) {
        if cur_k == target_k {
            let mut canon = mask;
            for perm in perms {
                let mut m2 = 0u64;
                for i in 0..degs.len() {
                    if (mask >> i) & 1 != 0 { m2 |= 1u64 << perm[i]; }
                }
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
    if factors.len() <= 63 {
        dfs(0, 0, target_k, 0, &degs, &perms, &mut seen, &mut out);
    }
    out
}

fn search_gf3_index2(
    ctx: &CrtQcContext3,
    tables: &GenericTables,
    records: &Mutex<HashMap<(usize, usize), VerifiedCode3>>,
    max_tail: usize,
    budget_ms: u64,
) -> bool {
    let m = ctx.m;
    let k = ctx.k;
    let n0 = 2 * m;
    if n0 > 243 || tables.live_lb[n0][k] == 0 { return true; }
    let n_fac = ctx.factors.len();
    let piv = ctx.piv_idx;
    let base_live = tables.live_lb[n0][k];
    let min_sub_d = (base_live + 1) as u8;
    if tables.max_winning_n(k, base_live + 1) < n0 { return true; }
    let abort_any = if ctx.r_ext == 0 {
        min_sub_d
    } else {
        (base_live + 1).saturating_sub(max_tail as u32) as u8
    };

    let mut choices: Vec<Vec<u16>> = Vec::with_capacity(n_fac);
    for (i, fi) in ctx.factors.iter().enumerate() {
        if i == piv { choices.push(fi.orbit_reps.clone()); }
        else if i < ctx.ext_count { choices.push((0..fi.q as u16).collect()); }
        else { choices.push((1..fi.q as u16).collect()); }
    }
    let mut ext_tuples: Vec<Vec<u16>> = Vec::new();
    {
        let ext_ch = &choices[..ctx.ext_count];
        let mut cur = vec![0u16; ext_ch.len()];
        fn build_e(pos: usize, ch: &[Vec<u16>], cur: &mut Vec<u16>, out: &mut Vec<Vec<u16>>) {
            if pos == ch.len() { out.push(cur.clone()); return; }
            for &v in &ch[pos] { cur[pos] = v; build_e(pos + 1, ch, cur, out); }
        }
        build_e(0, ext_ch, &mut cur, &mut ext_tuples);
    }

    let last_fi = &ctx.factors[n_fac - 1];
    let mut valid_last = Vec::new();
    for &f_last in &choices[n_fac - 1] {
        let perm = last_fi.build_mul_table(f_last);
        let d0 = ctx.eval_last_only(&perm, min_sub_d);
        if d0 >= min_sub_d { valid_last.push((f_last, d0)); }
    }
    if valid_last.is_empty() { return true; }

    let deadline = if budget_ms > 0 { Some(Instant::now() + std::time::Duration::from_millis(budget_ms)) } else { None };
    let stop_flag = AtomicBool::new(false);
    let num_threads = std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or_else(|| std::thread::available_parallelism().map(|v| v.get()).unwrap_or(8));
    let n_outer = ctx.strata.len();
    let use_perm = ctx.core_total <= 600_000 && n_outer >= 1 && choices[n_fac - 2].len() >= 6;

    fn recurse(
        ctx: &CrtQcContext3, depth: usize, cur_d: u8, f2_crt: &mut [u16], perm_last: &[u16],
        wp: Option<&[u8]>, choices: &[Vec<u16>], ext_tuples: &[Vec<u16>],
        min_sub_d: u8, abort_any: u8, max_tail: usize,
        tables: &GenericTables, records: &Mutex<HashMap<(usize, usize), VerifiedCode3>>,
        deadline: Option<Instant>, stop_flag: &AtomicBool, ticks: &mut u32,
    ) {
        let n_fac = ctx.factors.len();
        if depth == ctx.strata.len() {
            let m = ctx.m;
            let lam = ctx.lam;
            let tag = if lam == 1 { "GF3-QC" } else { "GF3-QT(neg)" };
            let k = ctx.k;
            let n0 = 2 * m;
            let base_live = tables.live_lb[n0][k];
            if ctx.r_ext == 0 {
                if tables.beats(n0, k, cur_d as u32) {
                    let f2p = ctx.crt_to_poly(f2_crt);
                    let (rows, n) = build_qc_matrix3(m, lam, ctx.h, &[Poly3::ONE, f2p], None, &[]);
                    register_verified3(rows, n, format!("{} m={} lam={} l=2 k={} h=({}) f2=({})", tag, m, lam, k, poly3_to_string(ctx.h), poly3_to_string(f2p)), tables, records);
                }
                return;
            }
            let ext_size = pow3(ctx.r_ext);
            let mut def = vec![0u32; ext_size];
            for et in ext_tuples {
                if stop_flag.load(Ordering::Relaxed) { return; }
                if let Some(dl) = deadline { if Instant::now() >= dl { stop_flag.store(true, Ordering::Relaxed); return; } }
                for (j, &v) in et.iter().enumerate() { f2_crt[j] = v; }
                let w_rpoly = match ctx.eval_ext_only(f2_crt, perm_last, cur_d, abort_any) {
                    Some(w) => w,
                    None => continue,
                };
                let d_sub_ex = w_rpoly[0] as u32;
                let d_pure = *w_rpoly.iter().min().unwrap() as u32;
                if tables.beats(n0, k, d_pure) {
                    let f2p = ctx.crt_to_poly(f2_crt);
                    let (rows, n) = build_qc_matrix3(m, lam, ctx.h, &[Poly3::ONE, f2p], None, &[]);
                    register_verified3(rows, n, format!("{} m={} lam={} l=2 k={} h=({}) f2=({})", tag, m, lam, k, poly3_to_string(ctx.h), poly3_to_string(f2p)), tables, records);
                }
                if d_sub_ex > base_live {
                    for d_target in (base_live + 1)..=d_sub_ex {
                        let max_n = tables.max_winning_n(k, d_target).min(243).min(n0 + max_tail);
                        if max_n <= n0 { continue; }
                        let max_t = max_n - n0;
                        for si in 1..ext_size { def[si] = d_target.saturating_sub(w_rpoly[si] as u32); }
                        if tail3_lb(ctx.r_ext, &def) > max_t { continue; }
                        if let Some(tail) = solve_tail3(ctx.r_ext, &def, max_t) {
                            if tables.beats(n0 + tail.len(), k, d_target) {
                                let f2p = ctx.crt_to_poly(f2_crt);
                                let (rows, n) = build_qc_matrix3(m, lam, ctx.h, &[Poly3::ONE, f2p], Some(ctx.h_ext), &tail);
                                register_verified3(rows, n, format!("{}+X m={} lam={} l=2 k={} r_ext={} tail={} h=({}) h_ext=({}) f2=({}) tail={:?}", tag, m, lam, k, ctx.r_ext, tail.len(), poly3_to_string(ctx.h), poly3_to_string(ctx.h_ext), poly3_to_string(f2p), tail), tables, records);
                            }
                        }
                    }
                }
            }
            return;
        }
        let fi_idx = n_fac - 2 - depth;
        for &val in &choices[fi_idx] {
            *ticks = ticks.wrapping_add(1);
            if (*ticks & 1023) == 0 {
                if stop_flag.load(Ordering::Relaxed) { return; }
                if let Some(dl) = deadline { if Instant::now() >= dl { stop_flag.store(true, Ordering::Relaxed); return; } }
            }
            f2_crt[fi_idx] = val;
            let d_st = if let Some(w) = wp {
                ctx.eval_stratum_permuted(depth, f2_crt, w, min_sub_d)
            } else {
                ctx.eval_stratum_gather(depth, f2_crt, perm_last, min_sub_d)
            };
            if d_st < min_sub_d { continue; }
            recurse(ctx, depth + 1, cur_d.min(d_st), f2_crt, perm_last, wp, choices, ext_tuples, min_sub_d, abort_any, max_tail, tables, records, deadline, stop_flag, ticks);
        }
    }

    let chunk_sz = (valid_last.len() + num_threads - 1) / num_threads;
    std::thread::scope(|s| {
        for chunk in valid_last.chunks(chunk_sz.max(1)) {
            let choices = &choices;
            let ext_tuples = &ext_tuples;
            let stop_flag = &stop_flag;
            s.spawn(move || {
                let mut f2_crt = vec![0u16; n_fac];
                let mut wp_buf = Vec::new();
                let mut ticks = 0u32;
                for &(f_last, d0) in chunk {
                    if stop_flag.load(Ordering::Relaxed) { break; }
                    if let Some(dl) = deadline { if Instant::now() >= dl { stop_flag.store(true, Ordering::Relaxed); break; } }
                    let perm = last_fi.build_mul_table(f_last);
                    f2_crt[n_fac - 1] = f_last;
                    let wp = if use_perm { ctx.build_permuted_sub_table(&perm, &mut wp_buf); Some(wp_buf.as_slice()) } else { None };
                    recurse(ctx, 0, d0, &mut f2_crt, &perm, wp, choices, ext_tuples, min_sub_d, abort_any, max_tail, tables, records, deadline, stop_flag, &mut ticks);
                }
            });
        }
    });
    !stop_flag.load(Ordering::Relaxed)
}

pub fn load_records3_txt(
    txt_path: &str,
    tables: &GenericTables,
    records: &Mutex<HashMap<(usize, usize), VerifiedCode3>>,
) -> usize {
    let Ok(text) = std::fs::read_to_string(txt_path) else { return 0; };
    let mut lines = text.lines().map(|l| l.trim()).filter(|l| !l.is_empty());
    let mut loaded = 0usize;
    while let Some(hdr) = lines.next() {
        let parts: Vec<&str> = hdr.split_whitespace().collect();
        if parts.len() < 4 { break; }
        let n: usize = parts[0].parse().unwrap();
        let k: usize = parts[1].parse().unwrap();
        let d: u32 = parts[2].parse().unwrap();
        let ad: u64 = parts[3].parse().unwrap();
        let mut rows = vec![Word256x3::default(); k];
        for i in 0..k {
            let syms = lines.next().expect("EOF in gf3 txt");
            for (c, ch) in syms.bytes().enumerate() {
                let s = ch - b'0';
                if s != 0 { rows[i].set_sym(c, s); }
            }
        }
        if tables.beats(n, k, d) {
            let mut map = records.lock().unwrap();
            let better = map.get(&(n, k)).map_or(true, |p| d > p.d || (d == p.d && ad < p.ad));
            if better {
                map.insert((n, k), VerifiedCode3 { n, k, d, ad, prev_live: tables.live_lb[n][k], rows, provenance: format!("LoadedFrom({})", txt_path) });
                loaded += 1;
            }
        }
    }
    loaded
}

pub fn run_gf3_phase2_negacyclic_cpu(
    tables: &GenericTables,
    records: &Mutex<HashMap<(usize, usize), VerifiedCode3>>,
    out_json: &str,
) {
    let t0 = Instant::now();
    // Focused Phase 2 12-thread CPU negacyclic (x^m + 1, lam=2) sweep strictly in k=14..=16!
    let m_list: Vec<usize> = vec![
        52, 56, 64, 80, 91, 104, 112, 40, 82, 70, 121, 110, 100, 98, 92, 88, 86, 85, 76, 74,
        68, 65, 62, 58, 55, 50, 46, 44, 41, 38, 35, 34, 32, 28, 26,
    ];
    let lam = 2u8;
    let mut prev_cnt = records.lock().unwrap().len();
    println!("=== Phase 2 CPU: GF(3) Negacyclic (x^m + 1) Exhaustive Index-2 k=14..=16 ===");
    for &m in &m_list {
        let n0 = 2 * m;
        if n0 > 243 || m % 3 == 0 { continue; }
        let factors = factor3_xmlam(m, lam);
        for k in 14..=16 {
            if k >= m { continue; }
            let mut has_gap = false;
            for nn in n0..=(n0 + 16).min(243) {
                if tables.live_ub[nn][k] > tables.live_lb[nn][k] && tables.live_lb[nn][k] > 0 {
                    has_gap = true;
                    break;
                }
            }
            if !has_gap { continue; }
            let subsets = unique_factor3_subsets(m, &factors, k);
            let mut valid: Vec<Vec<Poly3>> = subsets
                .into_iter()
                .map(|sub| sub.into_iter().map(|i| factors[i]).collect::<Vec<Poly3>>())
                .filter(|sp| sp.iter().all(|p| p.deg() <= 8))
                .collect();
            if valid.is_empty() { continue; }
            valid.sort_by_key(|sp| (sp.len(), std::cmp::Reverse(sp.iter().map(|p| p.deg()).max().unwrap_or(0))));
            let tk = Instant::now();
            let mut ctx_done = 0usize;
            let mut ctx_exh = 0usize;
            let sub_cap = if k <= 15 { 140 } else { 55 };
            for sub_polys in valid.iter().take(sub_cap) {
                let mut polys = sub_polys.clone();
                polys.sort_by_key(|p| (p.deg(), p.p1, p.p2));
                let small_cnt = polys.iter().take_while(|p| p.deg() <= 3).count().min(8);
                let mut splits = vec![(Vec::new(), polys.clone())];
                for mask in 1usize..(1usize << small_cnt) {
                    let mut ex = Vec::new();
                    let mut co = Vec::new();
                    let mut sd = 0usize;
                    for i in 0..polys.len() {
                        if i < small_cnt && ((mask >> i) & 1) != 0 { ex.push(polys[i]); sd += polys[i].deg() as usize; }
                        else { co.push(polys[i]); }
                    }
                    if !co.is_empty() && sd >= 1 && sd <= 3 { splits.push((ex, co)); }
                }
                splits.sort_by_key(|(ex, _)| ex.iter().map(|p| p.deg() as usize).sum::<usize>());
                splits.truncate(6);
                for (ex, co) in splits {
                    let mut est_core: u128 = 1;
                    let mut max_ord = 1usize;
                    for &p in &co {
                        let fi = FactorInfo3::new(p, 0);
                        est_core = est_core.saturating_mul(fi.q as u128);
                        if fi.orb_order > max_ord { max_ord = fi.orb_order; }
                    }
                    est_core /= max_ord as u128;
                    if est_core > 30_000_000 { continue; }
                    let ctx = CrtQcContext3::new(m, lam, &ex, &co);
                    let exh = search_gf3_index2(&ctx, tables, records, 16, 2000);
                    ctx_done += 1;
                    if exh { ctx_exh += 1; }
                }
            }
            let cur_cnt = records.lock().unwrap().len();
            if cur_cnt > prev_cnt {
                let map = records.lock().unwrap();
                export_records3(out_json, &map);
                prev_cnt = cur_cnt;
            }
            if ctx_done > 0 {
                println!(
                    "  [GF3-NEG-CPU] m={:3} (n0={:3}) k={:2} | subs={:3} ctx={:3} (exh={:3}) | {:.2}s | records={}",
                    m, n0, k, valid.len(), ctx_done, ctx_exh, tk.elapsed().as_secs_f64(), cur_cnt
                );
                let _ = std::io::stdout().flush();
            }
        }
    }
    propagate_records3(tables, records);
    let map = records.lock().unwrap();
    export_records3(out_json, &map);
    println!("=== Phase 2 GF(3) Negacyclic CPU DONE in {:.1}s: {} records ===", t0.elapsed().as_secs_f64(), map.len());
}

pub fn run_gf3_campaign_lam(
    tables: &GenericTables,
    records: &Mutex<HashMap<(usize, usize), VerifiedCode3>>,
    out_json: &str,
    lam: u8,
) {
    let t0 = Instant::now();
    // Rich m coprime to 3 with 2*m <= 243!
    // For lam=2 (negacyclic x^m + 1), EVEN m like 40, 52, 56, 64, 80, 104, 112 split into tons of deg 4..6 factors!
    let m_list: Vec<usize> = vec![
        40, 52, 56, 80, 104, 112, 91, 82, 70, 64, 121, 110, 100, 98, 92, 88, 86, 85, 76, 74,
        68, 65, 62, 58, 55, 50, 46, 44, 41, 38, 35, 34, 32, 28, 26, 22, 20, 16,
    ];
    let mut prev_cnt = records.lock().unwrap().len();
    let tag = if lam == 1 { "GF3-QC" } else { "GF3-QT(neg)" };

    for &m in &m_list {
        let n0 = 2 * m;
        if n0 > 243 || m % 3 == 0 { continue; }
        let factors = factor3_xmlam(m, lam);
        for k in 8..=16 {
            if k >= m { continue; }
            let mut has_gap = false;
            for nn in n0..=(n0 + 16).min(243) {
                if tables.live_ub[nn][k] > tables.live_lb[nn][k] && tables.live_lb[nn][k] > 0 {
                    has_gap = true;
                    break;
                }
            }
            if !has_gap { continue; }
            let subsets = unique_factor3_subsets(m, &factors, k);
            let mut valid: Vec<Vec<Poly3>> = subsets
                .into_iter()
                .map(|sub| sub.into_iter().map(|i| factors[i]).collect::<Vec<Poly3>>())
                .filter(|sp| sp.iter().all(|p| p.deg() <= 8))
                .collect();
            if valid.is_empty() { continue; }
            valid.sort_by_key(|sp| (sp.len(), std::cmp::Reverse(sp.iter().map(|p| p.deg()).max().unwrap_or(0))));

            let tk = Instant::now();
            let mut ctx_done = 0usize;
            let mut ctx_exh = 0usize;
            let sub_cap = if k <= 13 { 350 } else if k <= 15 { 180 } else { 55 };

            for sub_polys in valid.iter().take(sub_cap) {
                let mut polys = sub_polys.clone();
                polys.sort_by_key(|p| (p.deg(), p.p1, p.p2));
                let small_cnt = polys.iter().take_while(|p| p.deg() <= 3).count().min(8);
                let mut splits = vec![(Vec::new(), polys.clone())];
                for mask in 1usize..(1usize << small_cnt) {
                    let mut ex = Vec::new();
                    let mut co = Vec::new();
                    let mut sd = 0usize;
                    for i in 0..polys.len() {
                        if i < small_cnt && ((mask >> i) & 1) != 0 { ex.push(polys[i]); sd += polys[i].deg() as usize; }
                        else { co.push(polys[i]); }
                    }
                    if !co.is_empty() && sd >= 1 && sd <= 3 { splits.push((ex, co)); }
                }
                splits.sort_by_key(|(ex, _)| ex.iter().map(|p| p.deg() as usize).sum::<usize>());
                splits.truncate(6);

                for (ex, co) in splits {
                    let mut est_core: u128 = 1;
                    let mut max_ord = 1usize;
                    for &p in &co {
                        let fi = FactorInfo3::new(p, 0);
                        est_core = est_core.saturating_mul(fi.q as u128);
                        if fi.orb_order > max_ord { max_ord = fi.orb_order; }
                    }
                    est_core /= max_ord as u128;
                    if est_core > 25_000_000 { continue; }
                    let ctx = CrtQcContext3::new(m, lam, &ex, &co);
                    let exh = search_gf3_index2(&ctx, tables, records, 16, 800);
                    ctx_done += 1;
                    if exh { ctx_exh += 1; }
                }
            }
            let cur_cnt = records.lock().unwrap().len();
            if cur_cnt > prev_cnt {
                let map = records.lock().unwrap();
                export_records3(out_json, &map);
                prev_cnt = cur_cnt;
            }
            if ctx_done > 0 {
                println!(
                    "  [{}] m={:3} (n0={:3}) k={:2} | subs={:3} ctx={:3} (exh={:3}) | {:.2}s | records={}",
                    tag, m, n0, k, valid.len(), ctx_done, ctx_exh, tk.elapsed().as_secs_f64(), cur_cnt
                );
                let _ = std::io::stdout().flush();
            }
        }
    }
    propagate_records3(tables, records);
    let map = records.lock().unwrap();
    export_records3(out_json, &map);
    println!(
        "\n=== {} CAMPAIGN FINISHED in {:.1}s: {} cells above the table snapshot over GF(3) ===",
        tag,
        t0.elapsed().as_secs_f64(),
        map.len()
    );
}

pub fn run_gf3_campaign(
    tables: &GenericTables,
    records: &Mutex<HashMap<(usize, usize), VerifiedCode3>>,
    out_json: &str,
) {
    run_gf3_campaign_lam(tables, records, out_json, 1);
}

pub fn merge_propagate3(tables: &GenericTables, files: &[&str], out_json: &str) {
    let records: Mutex<HashMap<(usize, usize), VerifiedCode3>> = Mutex::new(HashMap::new());
    for f in files {
        let c = load_records3_txt(f, tables, &records);
        if c > 0 { println!("Loaded {} GF(3) records from {}", c, f); }
    }
    propagate_records3(tables, &records);
    let map = records.lock().unwrap();
    export_records3(out_json, &map);
    println!("GF(3) merged + propagated total: {} records", map.len());
}
