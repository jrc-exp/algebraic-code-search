/// Ultra-fast AVX-512 CRT weight-table engine for GF(4)-linear Quasi-Cyclic codes
/// with <w, x> projective-cyclic orbit reduction (up to 3*m x speedup!) and
/// exact Generalized Construction X over GF(4)!

use crate::gf4poly::{
    poly4_divmod, poly4_invmod, poly4_mod, poly4_mul, poly4_mulmod, poly4_mulmod_xmlam,
    poly4_powmod, Poly4,
};

#[derive(Clone)]
pub struct FactorInfo4 {
    pub poly: Poly4,
    pub deg: usize,           // degree over GF(4) (1..=8)
    pub bits: usize,          // 2 * deg
    pub q: usize,             // 4^deg = 1 << (2*deg) <= 65536
    pub shift: usize,         // bit offset in packed CRT index
    pub x_mul: Vec<u16>,      // x * u mod poly
    pub w_mul: Vec<u16>,      // w * u mod poly
    pub orbit_reps: Vec<u16>, // representatives of nonzero <w, x>-orbits in F_q \ {0}
    pub orb_order: usize,     // |<w, x>| = lcm(3, x_order)
    pub mul_full: Vec<u16>,   // flat q*q table when q <= 256 (deg <= 4)
    pub log_tbl: Vec<u16>,    // discrete log when q > 256 (deg 5..=8)
    pub exp_tbl: Vec<u16>,    // exp table of len 2*(q-1)
}

impl FactorInfo4 {
    pub fn new(poly: Poly4, shift: usize) -> Self {
        let deg = poly.deg() as usize;
        assert!(deg >= 1 && deg <= 8, "GF(4) factor deg {} > 8", deg);
        let bits = 2 * deg;
        let q = 1usize << bits;

        // Precompute x * u mod poly and w * u mod poly
        let mut x_mul = vec![0u16; q];
        let mut w_mul = vec![0u16; q];
        let p_monic = poly.make_monic();

        // Build x * basis[j] and w * basis[j] for the 2*deg F_2 basis elements
        let mut x_basis = [0u16; 16];
        let mut w_basis = [0u16; 16];
        for b in 0..deg {
            let mut p1 = Poly4::ZERO;
            p1.set_coeff(b, 1);
            let mut pw = Poly4::ZERO;
            pw.set_coeff(b, 2);
            x_basis[2 * b] = poly4_mod(p1.shl(1), p_monic).pack(deg) as u16;
            x_basis[2 * b + 1] = poly4_mod(pw.shl(1), p_monic).pack(deg) as u16;
            w_basis[2 * b] = p1.scale(2).pack(deg) as u16;
            w_basis[2 * b + 1] = pw.scale(2).pack(deg) as u16;
        }
        for u in 1..q {
            let lsb = u.trailing_zeros() as usize;
            let prev = u ^ (1 << lsb);
            x_mul[u] = x_mul[prev] ^ x_basis[lsb];
            w_mul[u] = w_mul[prev] ^ w_basis[lsb];
        }

        // Compute <w, x>-orbits on 1..q!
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
                    let nw = w_mul[cur] as usize;
                    if !seen[nw] {
                        seen[nw] = true;
                        stack.push(nw);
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
            bits,
            q,
            shift,
            x_mul,
            w_mul,
            orbit_reps,
            orb_order,
            mul_full: Vec::new(),
            log_tbl: Vec::new(),
            exp_tbl: Vec::new(),
        };

        if q <= 256 {
            let mut mf = vec![0u16; q * q];
            for f in 0..q {
                let row = fi.build_mul_table(f as u16);
                mf[f * q..(f + 1) * q].copy_from_slice(&row);
            }
            fi.mul_full = mf;
        }
        {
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
            let mut prim = Poly4::ZERO;
            for cand in 2..q {
                let c = Poly4::unpack(cand, deg);
                let mut ok = true;
                for &pf in &pfacs {
                    if poly4_powmod(c, (ord / pf) as u128, p_monic) == Poly4::ONE {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    prim = c;
                    break;
                }
            }
            assert!(!prim.is_zero(), "failed to find primitive element for GF(4)^{}", deg);
            let mut log_tbl = vec![0u16; q];
            let mut exp_tbl = vec![0u16; 2 * ord];
            let mut cur = Poly4::ONE;
            for e in 0..ord {
                let v = cur.pack(deg) as u16;
                log_tbl[v as usize] = e as u16;
                exp_tbl[e] = v;
                exp_tbl[e + ord] = v;
                cur = poly4_mulmod(cur, prim, p_monic);
            }
            fi.log_tbl = log_tbl;
            fi.exp_tbl = exp_tbl;
        }
        fi
    }

    /// Build multiplication table: tbl[u] = (u * f) mod poly for u in 0..q.
    pub fn build_mul_table(&self, f: u16) -> Vec<u16> {
        let mut tbl = vec![0u16; self.q];
        if f == 0 {
            return tbl;
        }
        let mut basis = [0u16; 16];
        let mut cur = f;
        for b in 0..self.deg {
            basis[2 * b] = cur;
            basis[2 * b + 1] = self.w_mul[cur as usize];
            cur = self.x_mul[cur as usize];
        }
        for u in 1..self.q {
            let lsb = u.trailing_zeros() as usize;
            tbl[u] = tbl[u ^ (1 << lsb)] ^ basis[lsb];
        }
        tbl
    }

    #[inline(always)]
    pub fn mul_scalar(&self, a: u16, b: u16) -> u16 {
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

pub struct CrtQcContext4 {
    pub m: usize,
    pub lam: u8,
    pub h: Poly4,
    pub k: usize,         // deg(h) over GF(4), up to 13
    pub k_bits: usize,    // 2 * k <= 26
    pub factors: Vec<FactorInfo4>,
    pub ext_count: usize,
    pub r_ext: usize,     // deg(h_ext) over GF(4), 0..=3
    pub h_ext: Poly4,
    pub k_core: usize,
    pub k_core_bits: usize,
    pub idempotents: Vec<Poly4>,
    pub weights: Vec<u8>, // length 1 << (2*k)
    pub sidx_to_rpoly: Vec<usize>,
    pub ext_orbits: Vec<Vec<usize>>, // <w, x>-orbits on sidx!
    pub piv_idx: usize,
    pub core_outer_list: Vec<(usize, Vec<u16>)>,
    pub strata: Vec<Vec<(usize, Vec<u16>)>>,
    pub has_avx512: bool,
}

impl CrtQcContext4 {
    pub fn new(m: usize, ext_polys: &[Poly4], core_polys_in: &[Poly4]) -> Self {
        Self::new_qt(m, 1, ext_polys, core_polys_in)
    }

    pub fn new_qt(m: usize, lam: u8, ext_polys: &[Poly4], core_polys_in: &[Poly4]) -> Self {
        assert!(!core_polys_in.is_empty());
        let mut core_polys = core_polys_in.to_vec();
        if core_polys.len() >= 2 {
            // Same optimal strata ordering: pick `last` with deg in 3..=6 (q in 64..=4096) & smallest orb_order,
            // sort remaining outer core factors by orb_order DESCENDING!
            let mut infos: Vec<(usize, usize, Poly4)> = core_polys
                .iter()
                .map(|&p| {
                    let fi = FactorInfo4::new(p, 0);
                    (fi.orb_order, fi.deg, p)
                })
                .collect();
            let last_idx = (0..infos.len())
                .min_by_key(|&i| {
                    let (ord, deg, _) = infos[i];
                    let tier = if deg >= 3 && deg <= 6 {
                        0usize
                    } else if deg == 2 || deg == 7 {
                        1usize
                    } else {
                        2usize
                    };
                    let deg_pen = if deg >= 3 && deg <= 5 { 0 } else { deg.abs_diff(4) };
                    (tier, ord, deg_pen)
                })
                .unwrap();
            let last_entry = infos.remove(last_idx);
            infos.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2)));
            infos.push(last_entry);
            core_polys = infos.into_iter().map(|(_, _, p)| p).collect();
        }

        let ext_count = ext_polys.len();
        let all_polys: Vec<Poly4> = ext_polys.iter().chain(core_polys.iter()).copied().collect();
        let mut h = Poly4::ONE;
        let mut k = 0usize;
        for &p in &all_polys {
            h = poly4_mul(h, p);
            k += p.deg() as usize;
        }
        assert!(k <= 15, "GF(4) k={} too large for dense 4^k table", k);
        let k_bits = 2 * k;

        let mut h_ext = Poly4::ONE;
        let mut r_ext = 0usize;
        for &p in ext_polys {
            h_ext = poly4_mul(h_ext, p);
            r_ext += p.deg() as usize;
        }
        let k_core = k - r_ext;
        let k_core_bits = 2 * k_core;

        let mut shifts = vec![0usize; all_polys.len()];
        let mut cur_shift = 0usize;
        for i in (0..all_polys.len()).rev() {
            shifts[i] = cur_shift;
            cur_shift += 2 * (all_polys[i].deg() as usize);
        }
        assert_eq!(cur_shift, k_bits);

        let factors: Vec<FactorInfo4> = all_polys
            .iter()
            .enumerate()
            .map(|(i, &p)| FactorInfo4::new(p, shifts[i]))
            .collect();

        // CRT idempotents e_i mod h
        let mut idempotents = Vec::with_capacity(factors.len());
        for fi in &factors {
            let (other, rem) = poly4_divmod(h, fi.poly);
            assert!(rem.is_zero());
            let inv = poly4_invmod(other, fi.poly);
            let ei = poly4_mod(poly4_mul(other, inv), h);
            idempotents.push(ei);
        }

        let mut xm_lam = Poly4::ZERO;
        xm_lam.set_coeff(m, 1);
        xm_lam.set_coeff(0, lam);
        let (g, rem) = poly4_divmod(xm_lam, h);
        assert!(rem.is_zero());

        // 2*k F_2-basis codewords
        let mut basis = vec![Poly4::ZERO; k_bits];
        for (i, fi) in factors.iter().enumerate() {
            let eg = poly4_mulmod_xmlam(idempotents[i], g, m, lam);
            let mut cur = eg;
            for b in 0..fi.deg {
                basis[fi.shift + 2 * b] = cur;
                basis[fi.shift + 2 * b + 1] = cur.scale(2);
                cur = poly4_mulmod_xmlam(cur, Poly4::X, m, lam);
            }
        }

        // Parallel Gray code for weights[0 .. 1 << k_bits]
        let total = 1usize << k_bits;
        let mut weights = vec![0u8; total];
        if k_bits >= 18 {
            let chunks = 16usize.min(1usize << (k_bits - 14));
            let chunk_len = total / chunks;
            let hi_bits = chunks.trailing_zeros() as usize;
            let lo_bits = k_bits - hi_bits;
            std::thread::scope(|s| {
                for (cid, slice) in weights.chunks_mut(chunk_len).enumerate() {
                    let basis = &basis;
                    s.spawn(move || {
                        let mut base_w = Poly4::ZERO;
                        for b in 0..hi_bits {
                            if ((cid >> b) & 1) != 0 {
                                base_w = base_w.add(basis[lo_bits + b]);
                            }
                        }
                        let mut cur = base_w;
                        let mut gray = 0usize;
                        slice[0] = cur.weight() as u8;
                        for step in 1..chunk_len {
                            let bit = step.trailing_zeros() as usize;
                            cur = cur.add(basis[bit]);
                            gray ^= 1usize << bit;
                            unsafe {
                                *slice.get_unchecked_mut(gray) = cur.weight() as u8;
                            }
                        }
                    });
                }
            });
        } else {
            let mut cur = Poly4::ZERO;
            let mut gray = 0usize;
            for step in 1..total {
                let bit = step.trailing_zeros() as usize;
                cur = cur.add(basis[bit]);
                gray ^= 1usize << bit;
                weights[gray] = cur.weight() as u8;
            }
        }

        // Extension orbits under <w, x> and mapping to packed r_poly mod h_ext
        let ext_size = 1usize << (2 * r_ext);
        let mut sidx_to_rpoly = vec![0usize; ext_size];
        let mut ext_orbits = Vec::new();
        if ext_count > 0 {
            let mut ext_idems = Vec::with_capacity(ext_count);
            for i in 0..ext_count {
                let (other, rem) = poly4_divmod(h_ext, factors[i].poly);
                assert!(rem.is_zero());
                let inv = poly4_invmod(other, factors[i].poly);
                ext_idems.push(poly4_mod(poly4_mul(other, inv), h_ext));
            }
            for sidx in 0..ext_size {
                let mut pval = Poly4::ZERO;
                for i in 0..ext_count {
                    let ui = (sidx >> (factors[i].shift - k_core_bits)) & (factors[i].q - 1);
                    let up = Poly4::unpack(ui, factors[i].deg);
                    pval = pval.add(poly4_mulmod(up, ext_idems[i], h_ext));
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
                        // x * cur
                        let mut nx = 0usize;
                        let mut nw = 0usize;
                        for i in 0..ext_count {
                            let sh = factors[i].shift - k_core_bits;
                            let ui = (cur >> sh) & (factors[i].q - 1);
                            nx |= (factors[i].x_mul[ui] as usize) << sh;
                            nw |= (factors[i].w_mul[ui] as usize) << sh;
                        }
                        if !seen[nx] {
                            seen[nx] = true;
                            stack.push(nx);
                        }
                        if !seen[nw] {
                            seen[nw] = true;
                            stack.push(nw);
                        }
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

        // Exact hierarchical strata over <w, x>-orbit reps!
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
                factors: &[FactorInfo4],
                cur_tuple: &mut Vec<u16>,
                out: &mut Vec<(usize, Vec<u16>)>,
            ) {
                if pos == indices.len() {
                    let mut packed = 0usize;
                    for (j, &fi) in indices.iter().enumerate() {
                        packed |= (cur_tuple[j] as usize) << factors[fi].shift;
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
            k_bits,
            factors,
            ext_count,
            r_ext,
            h_ext,
            k_core,
            k_core_bits,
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

    pub fn build_permuted_sub_table(&self, perm_last: &[u16], dst: &mut Vec<u8>) {
        let sub_len = 1usize << self.k_core_bits;
        let q_last = self.factors[self.factors.len() - 1].q;
        dst.resize(sub_len, 0);
        let w = &self.weights;
        let mut base = 0usize;
        while base < sub_len {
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
    pub fn eval_last_factor_only_index2(&self, perm_last: &[u16], min_sub_d: u8) -> u8 {
        let last_fi = &self.factors[self.factors.len() - 1];
        let w = &self.weights;
        let mut d = 255u8;
        for &u in &last_fi.orbit_reps {
            let uu = u as usize;
            let wt = unsafe {
                *w.get_unchecked(uu) + *w.get_unchecked(*perm_last.get_unchecked(uu) as usize)
            };
            if wt < min_sub_d {
                return 0;
            }
            if wt < d {
                d = wt;
            }
        }
        d
    }

    #[inline(always)]
    pub fn eval_stratum_index2_permuted(
        &self,
        depth: usize,
        f2_crt: &[u16],
        w_sub_perm: &[u8],
        min_sub_d: u8,
    ) -> u8 {
        let n_fac = self.factors.len();
        let q_last = self.factors[n_fac - 1].q;
        let active_fi = n_fac - 2 - depth;
        let w = &self.weights;
        let avx = self.has_avx512;
        let mut d_min = 255u8;

        for &(packed_c1, ref u_vals) in &self.strata[depth] {
            let mut packed_c2 = 0usize;
            for (j, fi_idx) in (active_fi..(n_fac - 1)).enumerate() {
                let prod = self.factors[fi_idx].mul_scalar(u_vals[j], f2_crt[fi_idx]);
                packed_c2 |= (prod as usize) << self.factors[fi_idx].shift;
            }
            let r1 = &w[packed_c1..packed_c1 + q_last];
            let r2p = &w_sub_perm[packed_c2..packed_c2 + q_last];
            let wt = min_sum2_row(r1, r2p, min_sub_d, avx);
            if wt < min_sub_d {
                return 0;
            }
            if wt < d_min {
                d_min = wt;
            }
        }
        d_min
    }

    #[inline(always)]
    pub fn eval_stratum_index2_gather(
        &self,
        depth: usize,
        f2_crt: &[u16],
        perm_last: &[u16],
        min_sub_d: u8,
    ) -> u8 {
        let n_fac = self.factors.len();
        let q_last = self.factors[n_fac - 1].q;
        let active_fi = n_fac - 2 - depth;
        let w = &self.weights;
        let mut d_min = 255u8;

        for &(packed_c1, ref u_vals) in &self.strata[depth] {
            let mut packed_c2 = 0usize;
            for (j, fi_idx) in (active_fi..(n_fac - 1)).enumerate() {
                let prod = self.factors[fi_idx].mul_scalar(u_vals[j], f2_crt[fi_idx]);
                packed_c2 |= (prod as usize) << self.factors[fi_idx].shift;
            }
            let r1 = &w[packed_c1..packed_c1 + q_last];
            let r2 = &w[packed_c2..packed_c2 + q_last];
            for u in 0..q_last {
                let wt = unsafe {
                    *r1.get_unchecked(u) + *r2.get_unchecked(*perm_last.get_unchecked(u) as usize)
                };
                if wt < min_sub_d {
                    return 0;
                }
                if wt < d_min {
                    d_min = wt;
                }
            }
        }
        d_min
    }

    #[inline]
    pub fn eval_index2_ext_only(
        &self,
        f2_crt: &[u16],
        perm_last: &[u16],
        d_sub: u8,
        abort_any_below: u8,
    ) -> Option<Vec<u8>> {
        let ext_size = 1usize << (2 * self.r_ext);
        if ext_size == 1 {
            return Some(vec![d_sub]);
        }
        let n_fac = self.factors.len();
        let last_fi = &self.factors[n_fac - 1];
        let q_last = last_fi.q;
        let w = &self.weights;
        let outer_fac_start = self.ext_count;
        let outer_fac_end = n_fac - 1;

        let mut core_pairs = Vec::with_capacity(self.core_outer_list.len());
        for &(packed_c1, ref u_tuple) in &self.core_outer_list {
            let mut packed_c2 = 0usize;
            for (j, fi_idx) in (outer_fac_start..outer_fac_end).enumerate() {
                let prod = self.factors[fi_idx].mul_scalar(u_tuple[j], f2_crt[fi_idx]);
                packed_c2 |= (prod as usize) << self.factors[fi_idx].shift;
            }
            core_pairs.push((packed_c1, packed_c2));
        }

        let mut w_sidx = vec![255u8; ext_size];
        w_sidx[0] = d_sub;

        for sidx in 1..ext_size {
            let s_base1 = sidx << self.k_core_bits;
            let mut s_base2 = 0usize;
            for i in 0..self.ext_count {
                let sh = self.factors[i].shift - self.k_core_bits;
                let ui = ((sidx >> sh) & (self.factors[i].q - 1)) as u16;
                let prod = self.factors[i].mul_scalar(ui, f2_crt[i]);
                s_base2 |= (prod as usize) << self.factors[i].shift;
            }
            let mut min_w = 255u8;
            for &(pc1, pc2) in &core_pairs {
                let r1 = &w[s_base1 + pc1..s_base1 + pc1 + q_last];
                let r2 = &w[s_base2 + pc2..s_base2 + pc2 + q_last];
                if pc1 == 0 {
                    let w0 = unsafe { *r1.get_unchecked(0) + *r2.get_unchecked(0) };
                    if w0 < min_w {
                        min_w = w0;
                    }
                    for &u in &last_fi.orbit_reps {
                        let uu = u as usize;
                        let wt = unsafe {
                            *r1.get_unchecked(uu) + *r2.get_unchecked(*perm_last.get_unchecked(uu) as usize)
                        };
                        if wt < min_w {
                            min_w = wt;
                        }
                    }
                } else {
                    for u in 0..q_last {
                        let wt = unsafe {
                            *r1.get_unchecked(u) + *r2.get_unchecked(*perm_last.get_unchecked(u) as usize)
                        };
                        if wt < min_w {
                            min_w = wt;
                        }
                    }
                }
                if min_w < abort_any_below {
                    return None;
                }
            }
            w_sidx[sidx] = min_w;
        }

        let mut w_rpoly = vec![255u8; ext_size];
        for orb in &self.ext_orbits {
            let mut mval = 255u8;
            for &s in orb {
                if w_sidx[s] < mval {
                    mval = w_sidx[s];
                }
            }
            for &s in orb {
                w_rpoly[self.sidx_to_rpoly[s]] = mval;
            }
        }
        Some(w_rpoly)
    }

    pub fn precompute_core_packed_index_l(&self, fs_crt: &[&[u16]]) -> Vec<Vec<usize>> {
        let l_extra = fs_crt.len();
        let outer_fac_start = self.ext_count;
        let outer_fac_end = self.factors.len() - 1;
        let mut out = Vec::with_capacity(self.core_outer_list.len());
        for &(packed_c0, ref u_tuple) in &self.core_outer_list {
            let mut row = Vec::with_capacity(1 + l_extra);
            row.push(packed_c0);
            for b in 0..l_extra {
                let mut pcb = 0usize;
                for (j, fi_idx) in (outer_fac_start..outer_fac_end).enumerate() {
                    let prod = self.factors[fi_idx].mul_scalar(u_tuple[j], fs_crt[b][fi_idx]);
                    pcb |= (prod as usize) << self.factors[fi_idx].shift;
                }
                row.push(pcb);
            }
            out.push(row);
        }
        out
    }

    #[inline]
    pub fn eval_index_l_ext_only(
        &self,
        fs_crt: &[&[u16]],
        perms_last: &[&[u16]],
        core_packed: &[Vec<usize>],
        d_sub: u8,
        abort_any_below: u8,
    ) -> Option<Vec<u8>> {
        let ext_size = 1usize << (2 * self.r_ext);
        if ext_size == 1 {
            return Some(vec![d_sub]);
        }
        let l_extra = fs_crt.len();
        let n_fac = self.factors.len();
        let last_fi = &self.factors[n_fac - 1];
        let q_last = last_fi.q;
        let w = &self.weights;

        let mut w_sidx = vec![255u8; ext_size];
        w_sidx[0] = d_sub;

        for sidx in 1..ext_size {
            let s_base0 = sidx << self.k_core_bits;
            let mut s_bases = [0usize; 6];
            for b in 0..l_extra {
                let mut sb = 0usize;
                for i in 0..self.ext_count {
                    let sh = self.factors[i].shift - self.k_core_bits;
                    let ui = ((sidx >> sh) & (self.factors[i].q - 1)) as u16;
                    let prod = self.factors[i].mul_scalar(ui, fs_crt[b][i]);
                    sb |= (prod as usize) << self.factors[i].shift;
                }
                s_bases[b] = sb;
            }
            let mut min_w = 255u16;
            for pcs in core_packed {
                let pc0 = pcs[0];
                let r0 = &w[s_base0 + pc0..s_base0 + pc0 + q_last];
                if pc0 == 0 {
                    let mut w0 = unsafe { *r0.get_unchecked(0) } as u16;
                    for b in 0..l_extra {
                        w0 += unsafe { *w.get_unchecked(s_bases[b] + pcs[1 + b]) } as u16;
                    }
                    if w0 < min_w {
                        min_w = w0;
                    }
                    for &u in &last_fi.orbit_reps {
                        let uu = u as usize;
                        let mut wt = unsafe { *r0.get_unchecked(uu) } as u16;
                        for b in 0..l_extra {
                            let pu = unsafe { *perms_last[b].get_unchecked(uu) as usize };
                            wt += unsafe { *w.get_unchecked(s_bases[b] + pcs[1 + b] + pu) } as u16;
                        }
                        if wt < min_w {
                            min_w = wt;
                        }
                    }
                } else {
                    for u in 0..q_last {
                        let mut wt = unsafe { *r0.get_unchecked(u) } as u16;
                        for b in 0..l_extra {
                            let pu = unsafe { *perms_last[b].get_unchecked(u) as usize };
                            wt += unsafe { *w.get_unchecked(s_bases[b] + pcs[1 + b] + pu) } as u16;
                        }
                        if wt < min_w {
                            min_w = wt;
                        }
                    }
                }
                if min_w < abort_any_below as u16 {
                    return None;
                }
            }
            w_sidx[sidx] = min_w.min(255) as u8;
        }

        let mut w_rpoly = vec![255u8; ext_size];
        for orb in &self.ext_orbits {
            let mut mval = 255u8;
            for &s in orb {
                if w_sidx[s] < mval {
                    mval = w_sidx[s];
                }
            }
            for &s in orb {
                w_rpoly[self.sidx_to_rpoly[s]] = mval;
            }
        }
        Some(w_rpoly)
    }

    /// Exact lossless orbit-ordered extension evaluator with incremental Plotkin/projective lower-bound pruning!
    /// Checks `<w, x>`-orbits one by one and aborts immediately once NO target in `targets`
    /// `(d_target, max_t)` can survive AND `pure_min <= base_live`.
    pub fn eval_index_l_ext_pruned(
        &self,
        fs_crt: &[&[u16]],
        perms_last: &[&[u16]],
        core_packed: &[Vec<usize>],
        d_sub: u8,
        base_live: u32,
        targets: &[(u32, u32)], // (d_target, max_t)
    ) -> Option<Vec<u8>> {
        let ext_size = 1usize << (2 * self.r_ext);
        if ext_size == 1 {
            return Some(vec![d_sub]);
        }
        let l_extra = fs_crt.len();
        let n_fac = self.factors.len();
        let last_fi = &self.factors[n_fac - 1];
        let q_last = last_fi.q;
        let w = &self.weights;

        let hits_per_col = 1u32 << (2 * (self.r_ext - 1));
        let mut active: Vec<(u32, u32, u32, u32)> = targets
            .iter()
            .map(|&(dt, mt)| (dt, mt, mt * hits_per_col, 0u32))
            .collect();
        let mut pure_possible = (d_sub as u32) > base_live;
        if active.is_empty() && !pure_possible {
            return None;
        }

        let mut w_rpoly = vec![255u8; ext_size];
        w_rpoly[0] = d_sub;

        for orb in &self.ext_orbits {
            if orb.is_empty() || orb[0] == 0 {
                continue; // sidx == 0 is the core subcode itself (already evaluated as d_sub!)
            }
            // Compute minimum abort threshold across all still-active targets (and pure_possible)
            let mut min_abort: u32 = if pure_possible { base_live + 1 } else { 255 };
            for &(dt, mt, _, _) in &active {
                let need = dt.saturating_sub(mt);
                if need < min_abort {
                    min_abort = need;
                }
            }

            let mut mval = 255u16;
            for &sidx in orb {
                let s_base0 = sidx << self.k_core_bits;
                let mut s_bases = [0usize; 6];
                for b in 0..l_extra {
                    let mut sb = 0usize;
                    for i in 0..self.ext_count {
                        let sh = self.factors[i].shift - self.k_core_bits;
                        let ui = ((sidx >> sh) & (self.factors[i].q - 1)) as u16;
                        let prod = self.factors[i].mul_scalar(ui, fs_crt[b][i]);
                        sb |= (prod as usize) << self.factors[i].shift;
                    }
                    s_bases[b] = sb;
                }
                let mut min_w = mval;
                for pcs in core_packed {
                    let pc0 = pcs[0];
                    let r0 = &w[s_base0 + pc0..s_base0 + pc0 + q_last];
                    if pc0 == 0 {
                        let mut w0 = unsafe { *r0.get_unchecked(0) } as u16;
                        for b in 0..l_extra {
                            w0 += unsafe { *w.get_unchecked(s_bases[b] + pcs[1 + b]) } as u16;
                        }
                        if w0 < min_w { min_w = w0; }
                        for &u in &last_fi.orbit_reps {
                            let uu = u as usize;
                            let mut wt = unsafe { *r0.get_unchecked(uu) } as u16;
                            for b in 0..l_extra {
                                let pu = unsafe { *perms_last[b].get_unchecked(uu) as usize };
                                wt += unsafe { *w.get_unchecked(s_bases[b] + pcs[1 + b] + pu) } as u16;
                            }
                            if wt < min_w { min_w = wt; }
                        }
                    } else {
                        for u in 0..q_last {
                            let mut wt = unsafe { *r0.get_unchecked(u) } as u16;
                            for b in 0..l_extra {
                                let pu = unsafe { *perms_last[b].get_unchecked(u) as usize };
                                wt += unsafe { *w.get_unchecked(s_bases[b] + pcs[1 + b] + pu) } as u16;
                            }
                            if wt < min_w { min_w = wt; }
                        }
                    }
                    if (min_w as u32) < min_abort {
                        return None;
                    }
                }
                if min_w < mval {
                    mval = min_w;
                }
            }

            let mv_u8 = mval.min(255) as u8;
            let mv_u32 = mv_u8 as u32;
            if mv_u32 <= base_live {
                pure_possible = false;
            }
            let orb_proj = ((orb.len() + 2) / 3) as u32;
            active.retain_mut(|&mut (dt, mt, max_sum, ref mut cur_sum)| {
                let d_orb = dt.saturating_sub(mv_u32);
                if d_orb > mt {
                    return false;
                }
                *cur_sum += orb_proj * d_orb;
                *cur_sum <= max_sum
            });
            if active.is_empty() && !pure_possible {
                return None;
            }
            for &s in orb {
                w_rpoly[self.sidx_to_rpoly[s]] = mv_u8;
            }
        }
        Some(w_rpoly)
    }

    pub fn crt_to_poly(&self, f_crt: &[u16]) -> Poly4 {
        let mut poly = Poly4::ZERO;
        for (i, &fi) in f_crt.iter().enumerate() {
            let fp = Poly4::unpack(fi as usize, self.factors[i].deg);
            poly = poly.add(poly4_mulmod(fp, self.idempotents[i], self.h));
        }
        poly4_mod(poly, self.h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gf4poly::factor4_xmlam;

    #[test]
    fn test_eval_index_l_ext_pruned_matches_exact() {
        // Regression test: ensure zero orbit (sidx == 0) is skipped and pruned matches exact!
        let m = 15usize;
        let factors = factor4_xmlam(m, 1);
        // Pick 2 deg-1 ext factors (r_ext = 2) and 2 deg-2 core factors (k_core = 4, k = 6)
        let deg1: Vec<Poly4> = factors.iter().copied().filter(|p| p.deg() == 1).take(2).collect();
        let deg2: Vec<Poly4> = factors.iter().copied().filter(|p| p.deg() == 2).take(2).collect();
        let ctx = CrtQcContext4::new_qt(m, 1, &deg1, &deg2);
        let n_fac = ctx.factors.len();
        let last_fi = &ctx.factors[n_fac - 1];
        let fs_crt = vec![vec![1u16; n_fac], vec![2u16; n_fac]];
        let perms: Vec<Vec<u16>> = fs_crt.iter().map(|v| last_fi.build_mul_table(v[n_fac - 1])).collect();
        let fs_refs: Vec<&[u16]> = fs_crt.iter().map(|v| v.as_slice()).collect();
        let perm_refs: Vec<&[u16]> = perms.iter().map(|v| v.as_slice()).collect();
        let core_packed = ctx.precompute_core_packed_index_l(&fs_refs);

        let exact = ctx.eval_index_l_ext_only(&fs_refs, &perm_refs, &core_packed, 20, 0).expect("exact must return Some");
        let pruned = ctx
            .eval_index_l_ext_pruned(&fs_refs, &perm_refs, &core_packed, 20, 1, &[(20, 20)])
            .expect("pruned MUST NOT reject on zero orbit!");
        assert_eq!(exact, pruned, "eval_index_l_ext_pruned must match eval_index_l_ext_only identically!");
    }
}
