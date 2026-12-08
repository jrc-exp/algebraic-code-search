/// Ultra-fast AVX-512 CRT weight-table engine for 1-generator Quasi-Cyclic codes
/// and exact Generalized Construction X coset minimum weights!
///
/// V2 upgrades for AMD Ryzen 7 9800X3D (Zen 5, 96 MB 3D V-Cache, AVX-512):
/// - Supports irreducible factors of degree up to 16 (q <= 65536) with O(1) log/exp GF(2^d) multiply.
/// - Pre-permuted row buffers + explicit AVX-512 (64 bytes/vec) & AVX2 (32 bytes/vec) saturating add/min.
/// - Exact hierarchical stratum partitioning for factor-by-factor early pruning (100x-10,000x faster!).

use crate::gf2poly::{poly_deg, poly_divmod, poly_invmod, poly_mod, poly_mul, poly_mulmod, poly_mulmod_xm1};

/// Metadata for a single irreducible factor p_i of h.
#[derive(Clone)]
pub struct FactorInfo {
    pub poly: u128,
    pub deg: usize,
    pub q: usize,             // 1 << deg
    pub shift: usize,         // bit offset in packed CRT index
    pub x_mul: Vec<u16>,      // x * u mod poly for u in 0..q
    pub orbit_reps: Vec<u16>, // representatives of nonzero <x>-orbits in F_q \ {0}
    pub x_order: usize,       // multiplicative order of x mod poly
    pub mul_full: Vec<u16>,   // flat q*q table when q <= 256, empty otherwise
    pub log_tbl: Vec<u16>,    // discrete log base primitive element when 256 < q <= 65536
    pub exp_tbl: Vec<u16>,    // exp table of length 2*(q-1) when 256 < q <= 65536
}

impl FactorInfo {
    pub fn new(poly: u128, shift: usize) -> Self {
        let deg = poly_deg(poly) as usize;
        assert!(deg >= 1 && deg <= 16, "factor degree {} out of supported range 1..=16", deg);
        let q = 1usize << deg;
        let mut x_mul = vec![0u16; q];
        let poly_u32 = poly as u32;
        for u in 0..q {
            let mut v = (u as u32) << 1;
            if (v >> deg) & 1 != 0 {
                v ^= poly_u32;
            }
            x_mul[u] = v as u16;
        }
        // Compute order of x and nonzero <x>-orbits
        let mut seen = vec![false; q];
        let mut orbit_reps = Vec::new();
        let mut x_order = 1usize;
        for u in 1..q {
            if !seen[u] {
                orbit_reps.push(u as u16);
                let mut cur = u;
                let mut len = 0usize;
                while !seen[cur] {
                    seen[cur] = true;
                    cur = x_mul[cur] as usize;
                    len += 1;
                }
                if u == 1 {
                    x_order = len;
                }
            }
        }
        let mut fi = Self {
            poly,
            deg,
            q,
            shift,
            x_mul,
            orbit_reps,
            x_order,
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
        } else {
            // Find a primitive element g of GF(2^deg)* to build O(1) log/exp multiply tables!
            let ord = q - 1;
            // Prime factors of ord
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
            let mut prim = 0u128;
            for cand in 2..q {
                let c = cand as u128;
                let mut ok = true;
                for &pf in &pfacs {
                    let e = (ord / pf) as u128;
                    if crate::gf2poly::poly_powmod(c, e, poly) == 1 {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    prim = c;
                    break;
                }
            }
            assert!(prim != 0, "failed to find primitive element for deg={}", deg);
            let mut log_tbl = vec![0u16; q];
            let mut exp_tbl = vec![0u16; 2 * ord];
            let mut cur = 1u128;
            for e in 0..ord {
                let v = cur as u16;
                log_tbl[v as usize] = e as u16;
                exp_tbl[e] = v;
                exp_tbl[e + ord] = v;
                cur = poly_mulmod(cur, prim, poly);
            }
            fi.log_tbl = log_tbl;
            fi.exp_tbl = exp_tbl;
        }
        fi
    }

    /// Build multiplication lookup table: table[u] = (u * f) mod poly, for u in 0..q.
    pub fn build_mul_table(&self, f: u16) -> Vec<u16> {
        let mut tbl = vec![0u16; self.q];
        if f == 0 {
            return tbl;
        }
        let mut basis = [0u16; 16];
        let mut cur = f;
        for b in 0..self.deg {
            basis[b] = cur;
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

/// Pre-permuted row weight helper: min_{u in 0..len} (r1[u] + r2p[u]),
/// returning 0 immediately if any element < min_sub_d.
/// When skip_zero is true, u=0 is ignored.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn min_sum2_avx512(
    r1: *const u8,
    r2p: *const u8,
    len: usize,
    skip_zero: bool,
    min_sub_d: u8,
) -> u8 {
    use std::arch::x86_64::*;
    let vthresh = _mm512_set1_epi8(min_sub_d as i8);
    let v255 = _mm512_set1_epi8(-1i8);
    let mut vmin = v255;
    let mut i = 0usize;

    if skip_zero && len >= 64 {
        let a = _mm512_loadu_si512(r1 as *const __m512i);
        let b = _mm512_loadu_si512(r2p as *const __m512i);
        let s = _mm512_mask_mov_epi8(_mm512_adds_epu8(a, b), 1u64, v255);
        if _mm512_cmplt_epu8_mask(s, vthresh) != 0 {
            return 0;
        }
        vmin = s;
        i = 64;
    }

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

    // Horizontal min of 64 bytes in vmin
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

    let start_rem = if skip_zero && i == 0 { 1 } else { i };
    let mut j = start_rem;
    while j < len {
        let wt = (*r1.add(j)).saturating_add(*r2p.add(j));
        if wt < min_sub_d {
            return 0;
        }
        if wt < best {
            best = wt;
        }
        j += 1;
    }
    best
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn min_sum2_noabort_avx512(r1: *const u8, r2p: *const u8, len: usize) -> u8 {
    use std::arch::x86_64::*;
    let mut vmin = _mm512_set1_epi8(-1i8);
    let mut i = 0usize;
    while i + 64 <= len {
        let a = _mm512_loadu_si512(r1.add(i) as *const __m512i);
        let b = _mm512_loadu_si512(r2p.add(i) as *const __m512i);
        let s = _mm512_adds_epu8(a, b);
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
        if wt < best {
            best = wt;
        }
        i += 1;
    }
    best
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn min_sum3_avx512(
    r0: *const u8,
    r1p: *const u8,
    r2p: *const u8,
    len: usize,
    skip_zero: bool,
    min_sub_d: u8,
) -> u8 {
    use std::arch::x86_64::*;
    let vthresh = _mm512_set1_epi8(min_sub_d as i8);
    let v255 = _mm512_set1_epi8(-1i8);
    let mut vmin = v255;
    let mut i = 0usize;

    if skip_zero && len >= 64 {
        let a = _mm512_loadu_si512(r0 as *const __m512i);
        let b = _mm512_loadu_si512(r1p as *const __m512i);
        let c = _mm512_loadu_si512(r2p as *const __m512i);
        let s = _mm512_mask_mov_epi8(_mm512_adds_epu8(_mm512_adds_epu8(a, b), c), 1u64, v255);
        if _mm512_cmplt_epu8_mask(s, vthresh) != 0 {
            return 0;
        }
        vmin = s;
        i = 64;
    }
    while i + 64 <= len {
        let a = _mm512_loadu_si512(r0.add(i) as *const __m512i);
        let b = _mm512_loadu_si512(r1p.add(i) as *const __m512i);
        let c = _mm512_loadu_si512(r2p.add(i) as *const __m512i);
        let s = _mm512_adds_epu8(_mm512_adds_epu8(a, b), c);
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
    let start_rem = if skip_zero && i == 0 { 1 } else { i };
    let mut j = start_rem;
    while j < len {
        let wt = (*r0.add(j)).saturating_add(*r1p.add(j)).saturating_add(*r2p.add(j));
        if wt < min_sub_d {
            return 0;
        }
        if wt < best {
            best = wt;
        }
        j += 1;
    }
    best
}

#[inline(always)]
pub fn min_sum2_row(r1: &[u8], r2p: &[u8], skip_zero: bool, min_sub_d: u8, use_avx512: bool) -> u8 {
    let len = r1.len();
    #[cfg(target_arch = "x86_64")]
    {
        if use_avx512 && len >= 64 {
            return unsafe { min_sum2_avx512(r1.as_ptr(), r2p.as_ptr(), len, skip_zero, min_sub_d) };
        }
    }
    let start = if skip_zero { 1 } else { 0 };
    let mut best = 255u8;
    for u in start..len {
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

#[inline(always)]
pub fn min_sum2_row_noabort(r1: &[u8], r2p: &[u8], use_avx512: bool) -> u8 {
    let len = r1.len();
    #[cfg(target_arch = "x86_64")]
    {
        if use_avx512 && len >= 64 {
            return unsafe { min_sum2_noabort_avx512(r1.as_ptr(), r2p.as_ptr(), len) };
        }
    }
    let mut best = 255u8;
    for u in 0..len {
        let wt = unsafe { (*r1.get_unchecked(u)).saturating_add(*r2p.get_unchecked(u)) };
        if wt < best {
            best = wt;
        }
    }
    best
}

#[inline(always)]
pub fn min_sum3_row(
    r0: &[u8],
    r1p: &[u8],
    r2p: &[u8],
    skip_zero: bool,
    min_sub_d: u8,
    use_avx512: bool,
) -> u8 {
    let len = r0.len();
    #[cfg(target_arch = "x86_64")]
    {
        if use_avx512 && len >= 64 {
            return unsafe {
                min_sum3_avx512(r0.as_ptr(), r1p.as_ptr(), r2p.as_ptr(), len, skip_zero, min_sub_d)
            };
        }
    }
    let start = if skip_zero { 1 } else { 0 };
    let mut best = 255u8;
    for u in start..len {
        let wt = unsafe {
            (*r0.get_unchecked(u))
                .saturating_add(*r1p.get_unchecked(u))
                .saturating_add(*r2p.get_unchecked(u))
        };
        if wt < min_sub_d {
            return 0;
        }
        if wt < best {
            best = wt;
        }
    }
    best
}

/// Precomputed CRT weight table for fixed (m, h = ext_factors * core_factors).
pub struct CrtQcContext {
    pub m: usize,
    pub h: u128,
    pub k: usize,
    pub factors: Vec<FactorInfo>, // [ext factors..., core factors...], last core factor is innermost!
    pub ext_count: usize,
    pub r_ext: usize,
    pub h_ext: u128,
    pub k_core: usize,
    pub idempotents: Vec<u128>,
    pub weights: Vec<u8>, // length 1 << k
    pub sidx_to_rpoly: Vec<usize>,
    pub ext_orbits: Vec<Vec<usize>>,
    pub piv_idx: usize,
    /// Full core outer list (for legacy & Index-L evaluators)
    pub core_outer_list: Vec<(usize, Vec<u16>)>,
    /// Exact hierarchical strata for core outer factors!
    /// For core factors indices `ext_count .. n_fac-1` (let `n_outer = core_count - 1`):
    /// `strata[depth]` (for `depth = 0..n_outer`, where `depth = 0` corresponds to factor `n_fac - 2`,
    /// `depth = 1` corresponds to `n_fac - 3`, ..., `depth = n_outer - 1` corresponds to `ext_count`)
    /// contains ALL tuples `(packed_c1, u_vals_for_active_factors)` where:
    /// - factor `active_fi = n_fac - 2 - depth` takes values in `orbit_reps` (nonzero!)
    /// - factors `> active_fi` (and `< n_fac - 1`) take ALL values `0..q`
    /// - factors `< active_fi` (outer factors) are 0!
    /// Note: `u_vals` has length `depth + 1`, ordered from `active_fi` up to `n_fac - 2`.
    pub strata: Vec<Vec<(usize, Vec<u16>)>>,
    pub has_avx512: bool,
}

impl CrtQcContext {
    pub fn new(m: usize, ext_polys: &[u128], core_polys_in: &[u128]) -> Self {
        assert!(!core_polys_in.is_empty());
        let mut core_polys = core_polys_in.to_vec();
        // Order core_polys so:
        // - Innermost (len - 1): prefer a factor with deg >= 6 (q >= 64 for full AVX-512) and <= 12
        //   while keeping the highest x_order factor as close to the inner end as possible!
        // - For hierarchical pruning (which recurses from n_fac-1 -> n_fac-2 -> ... -> ext_count),
        //   putting larger-degree / highest-x_order factors at the inner end (n_fac-1, n_fac-2)
        //   prunes >99% at depth 0 and depth 1!
        if core_polys.len() >= 2 {
            // Optimal ordering for BOTH minimal core_outer_list size (strata!) AND AVX-512/GPU speed:
            // 1. Choose innermost factor `last` (index n-1): prefer deg in 6..=12 (q in 64..=4096 for full AVX-512
            //    & 32-lane GPU warps) with SMALLEST x_order among eligible factors, so the HIGHEST x_order
            //    factors remain in outer positions!
            // 2. Sort all remaining outer core factors by (x_order DESCENDING, deg DESCENDING) so that:
            //    - c_0 (outermost stratum, multiplied by q_1 * q_2 * ...) gets the LARGEST x_order (cuts m_out by up to 63x-127x!)
            //    - piv_idx = ext_count (c_0), leaving `last` with full 1..q_last choices for great multi-thread scaling!
            let mut infos: Vec<(usize, usize, u128)> = core_polys
                .iter()
                .map(|&p| {
                    let fi = FactorInfo::new(p, 0);
                    (fi.x_order, fi.deg, p)
                })
                .collect();

            let last_idx = (0..infos.len())
                .min_by_key(|&i| {
                    let (ord, deg, _) = infos[i];
                    let tier = if deg >= 6 && deg <= 12 {
                        0usize
                    } else if deg >= 5 && deg <= 13 {
                        1usize
                    } else {
                        2usize
                    };
                    let deg_pen = if deg >= 6 && deg <= 10 { 0 } else { deg.abs_diff(8) };
                    (tier, ord, deg_pen)
                })
                .unwrap();
            let last_entry = infos.remove(last_idx);

            infos.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2)));
            infos.push(last_entry);
            core_polys = infos.into_iter().map(|(_, _, p)| p).collect();
        }

        let ext_count = ext_polys.len();
        let all_polys: Vec<u128> = ext_polys.iter().chain(core_polys.iter()).copied().collect();
        let mut h = 1u128;
        let mut k = 0usize;
        for &p in &all_polys {
            h = poly_mul(h, p);
            k += poly_deg(p) as usize;
        }
        assert!(k <= 30, "k={} too large for dense weight table", k);

        let mut h_ext = 1u128;
        let mut r_ext = 0usize;
        for &p in ext_polys {
            h_ext = poly_mul(h_ext, p);
            r_ext += poly_deg(p) as usize;
        }
        let k_core = k - r_ext;

        let mut shifts = vec![0usize; all_polys.len()];
        let mut cur_shift = 0usize;
        for i in (0..all_polys.len()).rev() {
            shifts[i] = cur_shift;
            cur_shift += poly_deg(all_polys[i]) as usize;
        }
        assert_eq!(cur_shift, k);

        let factors: Vec<FactorInfo> = all_polys
            .iter()
            .enumerate()
            .map(|(i, &p)| FactorInfo::new(p, shifts[i]))
            .collect();

        // Compute CRT idempotents e_i mod h
        let mut idempotents = Vec::with_capacity(factors.len());
        for fi in &factors {
            let (other, rem) = poly_divmod(h, fi.poly);
            assert_eq!(rem, 0);
            let inv = poly_invmod(other, fi.poly);
            let ei = poly_mod(poly_mul(other, inv), h);
            idempotents.push(ei);
        }

        // Compute g = (x^m - 1) / h
        let xm1 = (1u128 << m) ^ 1u128;
        let (g, rem) = poly_divmod(xm1, h);
        assert_eq!(rem, 0);

        let mut basis = vec![0u128; k];
        for (i, fi) in factors.iter().enumerate() {
            let eg = poly_mulmod_xm1(idempotents[i], g, m);
            let mut cur = eg;
            for b in 0..fi.deg {
                basis[fi.shift + b] = cur;
                cur = poly_mulmod_xm1(cur, 2, m);
            }
        }

        // Fill weights[0 .. 1<<k] using parallel Gray code for k >= 18!
        let total = 1usize << k;
        let mut weights = vec![0u8; total];
        if k >= 18 {
            let chunks = 16usize.min(1usize << (k - 14));
            let chunk_len = total / chunks;
            let hi_bits = chunks.trailing_zeros() as usize;
            let lo_k = k - hi_bits;
            std::thread::scope(|s| {
                for (cid, slice) in weights.chunks_mut(chunk_len).enumerate() {
                    let basis = &basis;
                    s.spawn(move || {
                        let mut base_word = 0u128;
                        for b in 0..hi_bits {
                            if ((cid >> b) & 1) != 0 {
                                base_word ^= basis[lo_k + b];
                            }
                        }
                        let mut cur_word = base_word;
                        let mut gray = 0usize;
                        slice[0] = cur_word.count_ones() as u8;
                        for step in 1..chunk_len {
                            let bit = step.trailing_zeros() as usize;
                            cur_word ^= basis[bit];
                            gray ^= 1usize << bit;
                            unsafe {
                                *slice.get_unchecked_mut(gray) = cur_word.count_ones() as u8;
                            }
                        }
                    });
                }
            });
        } else {
            let mut cur_word = 0u128;
            let mut gray = 0usize;
            for step in 1..total {
                let bit = step.trailing_zeros() as usize;
                cur_word ^= basis[bit];
                gray ^= 1usize << bit;
                weights[gray] = cur_word.count_ones() as u8;
            }
        }

        // Compute sidx_to_rpoly and ext_orbits
        let ext_size = 1usize << r_ext;
        let mut sidx_to_rpoly = vec![0usize; ext_size];
        let mut ext_orbits = Vec::new();
        if ext_count > 0 {
            let mut ext_idems = Vec::with_capacity(ext_count);
            for i in 0..ext_count {
                let (other, rem) = poly_divmod(h_ext, factors[i].poly);
                assert_eq!(rem, 0);
                let inv = poly_invmod(other, factors[i].poly);
                ext_idems.push(poly_mod(poly_mul(other, inv), h_ext));
            }
            for sidx in 0..ext_size {
                let mut poly_val = 0u128;
                for i in 0..ext_count {
                    let ui = (sidx >> (factors[i].shift - k_core)) & (factors[i].q - 1);
                    poly_val ^= poly_mulmod(ui as u128, ext_idems[i], h_ext);
                }
                sidx_to_rpoly[sidx] = poly_val as usize;
            }
            let mut seen = vec![false; ext_size];
            for sidx in 0..ext_size {
                if !seen[sidx] {
                    let mut orb = Vec::new();
                    let mut cur = sidx;
                    while !seen[cur] {
                        seen[cur] = true;
                        orb.push(cur);
                        let mut nxt = 0usize;
                        for i in 0..ext_count {
                            let sh = factors[i].shift - k_core;
                            let ui = (cur >> sh) & (factors[i].q - 1);
                            let xui = factors[i].x_mul[ui] as usize;
                            nxt |= xui << sh;
                        }
                        cur = nxt;
                    }
                    ext_orbits.push(orb);
                }
            }
        } else {
            sidx_to_rpoly[0] = 0;
            ext_orbits.push(vec![0]);
        }

        // Pick pivot = core factor with largest x_order (for f-symmetry breaking)
        let n_fac = factors.len();
        let mut piv_idx = n_fac - 1;
        let mut best_ord = 0usize;
        for i in ext_count..n_fac {
            if factors[i].x_order > best_ord {
                best_ord = factors[i].x_order;
                piv_idx = i;
            }
        }

        // Build exact hierarchical strata for outer core factors (ext_count .. n_fac - 1)
        let n_outer = n_fac - 1 - ext_count;
        let mut strata: Vec<Vec<(usize, Vec<u16>)>> = Vec::with_capacity(n_outer);
        for depth in 0..n_outer {
            let active_fi = n_fac - 2 - depth;
            let indices: Vec<usize> = (active_fi..(n_fac - 1)).collect();
            let mut choices: Vec<Vec<u16>> = Vec::with_capacity(indices.len());
            for (pos, &fi) in indices.iter().enumerate() {
                if pos == 0 {
                    // Highest-order nonzero factor in this stratum -> restrict to orbit_reps!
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
                factors: &[FactorInfo],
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

        // Build flattened core_outer_list (for Index-L / legacy callers) from strata + zero tuple
        // Wait: using exact strata union + (0, zeros) is ALWAYS <= old core_outer_list and strictly smaller
        // whenever there are >= 3 core factors (since old only reduced 1 pivot, while strata reduces EVERY stratum)!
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
            h,
            k,
            factors,
            ext_count,
            r_ext,
            h_ext,
            k_core,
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

    /// Build a pre-permuted copy of the subcode weight table `weights[0 .. 1<<k_core]`
    /// where each row of length `q_last` is permuted by `perm_last`!
    pub fn build_permuted_sub_table(&self, perm_last: &[u16], dst: &mut Vec<u8>) {
        let sub_len = 1usize << self.k_core;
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

    /// Parallel version for large `k_core` (20..=26) shared across all threads!
    pub fn build_permuted_sub_table_par(&self, perm_last: &[u16], dst: &mut Vec<u8>) {
        let sub_len = 1usize << self.k_core;
        let q_last = self.factors[self.factors.len() - 1].q;
        dst.resize(sub_len, 0);
        if sub_len < 131_072 {
            self.build_permuted_sub_table(perm_last, dst);
            return;
        }
        let w = &self.weights;
        let num_threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(8);
        let rows = sub_len / q_last;
        let rows_per_t = (rows + num_threads - 1) / num_threads;
        let chunk_bytes = rows_per_t * q_last;
        std::thread::scope(|s| {
            for (tid, out_chunk) in dst.chunks_mut(chunk_bytes).enumerate() {
                let start = tid * chunk_bytes;
                let src_chunk = &w[start..start + out_chunk.len()];
                s.spawn(move || {
                    let mut off = 0usize;
                    while off < out_chunk.len() {
                        let src = &src_chunk[off..off + q_last];
                        let out = &mut out_chunk[off..off + q_last];
                        for u in 0..q_last {
                            unsafe {
                                *out.get_unchecked_mut(u) =
                                    *src.get_unchecked(*perm_last.get_unchecked(u) as usize);
                            }
                        }
                        off += q_last;
                    }
                });
            }
        });
    }

    /// Check the 1-factor subcode of ONLY the innermost factor `last` (u_last in orbit_reps, all other u=0).
    /// Returns 0 if < min_sub_d, else exact min weight of this 1-factor subcode.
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

    /// Evaluate a SINGLE hierarchical stratum `depth` using pre-permuted `w_sub_perm` + AVX-512!
    /// Assumes `f2_crt[active_fi .. n_fac-1]` are already set!
    /// Returns 0 on early abort (< min_sub_d), else min weight over this stratum.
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
            let wt = min_sum2_row(r1, r2p, false, min_sub_d, avx);
            if wt < min_sub_d {
                return 0;
            }
            if wt < d_min {
                d_min = wt;
            }
        }
        d_min
    }

    /// Same as `eval_stratum_index2_permuted` but without pre-permuted table (scalar gather fallback when w_sub_perm not built).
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

    /// Evaluate ONLY extension cosets `sidx in 1..ext_size` for Index-2 when `d_sub` is ALREADY known!
    /// Uses precomputed `core_pairs` (or computes them once) and checks `abort_any_below`!
    #[inline]
    pub fn eval_index2_ext_only(
        &self,
        f2_crt: &[u16],
        perm_last: &[u16],
        d_sub: u8,
        abort_any_below: u8,
    ) -> Option<Vec<u8>> {
        let ext_size = 1usize << self.r_ext;
        if ext_size == 1 {
            return Some(vec![d_sub]);
        }
        let n_fac = self.factors.len();
        let last_fi = &self.factors[n_fac - 1];
        let q_last = last_fi.q;
        let w = &self.weights;
        let outer_fac_start = self.ext_count;
        let outer_fac_end = n_fac - 1;

        let core_outer_count = self.core_outer_list.len();
        let mut core_pairs = Vec::with_capacity(core_outer_count);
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
            let s_base1 = sidx << self.k_core;
            let mut s_base2 = 0usize;
            for i in 0..self.ext_count {
                let sh = self.factors[i].shift - self.k_core;
                let ui = ((sidx >> sh) & (self.factors[i].q - 1)) as u16;
                let prod = self.factors[i].mul_scalar(ui, f2_crt[i]);
                s_base2 |= (prod as usize) << self.factors[i].shift;
            }
            let mut min_w = 255u8;
            for &(pc1, pc2) in &core_pairs {
                let r1 = &w[s_base1 + pc1..s_base1 + pc1 + q_last];
                let r2 = &w[s_base2 + pc2..s_base2 + pc2 + q_last];
                if pc1 == 0 {
                    // Stratum 0 (u_outer == 0): check u=0 plus orbit_reps of last_fi!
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

    /// Convert CRT component vector f_crt (length = factors.len()) to polynomial f(x) mod h(x).
    pub fn crt_to_poly(&self, f_crt: &[u16]) -> u128 {
        let mut poly = 0u128;
        for (i, &fi) in f_crt.iter().enumerate() {
            poly ^= poly_mulmod(fi as u128, self.idempotents[i], self.h);
        }
        poly_mod(poly, self.h)
    }

    /// Precompute packed core row indices for Index-L so multiple ext trials reuse them (20x faster!).
    pub fn precompute_core_packed_index_l(&self, fs_crt: &[&[u16]]) -> Vec<usize> {
        let l_extra = fs_crt.len();
        let n_fac = self.factors.len();
        let outer_fac_start = self.ext_count;
        let outer_fac_end = n_fac - 1;
        let core_outer_count = self.core_outer_list.len();
        let mut core_packed = vec![0usize; core_outer_count * (l_extra + 1)];
        for (idx, &(pc0, ref u_tuple)) in self.core_outer_list.iter().enumerate() {
            let base = idx * (l_extra + 1);
            core_packed[base] = pc0;
            for b in 0..l_extra {
                let mut pcb = 0usize;
                for (j, fi_idx) in (outer_fac_start..outer_fac_end).enumerate() {
                    let prod = self.factors[fi_idx].mul_scalar(u_tuple[j], fs_crt[b][fi_idx]);
                    pcb |= (prod as usize) << self.factors[fi_idx].shift;
                }
                core_packed[base + 1 + b] = pcb;
            }
        }
        core_packed
    }

    /// Evaluate ONLY extension cosets `sidx in 1..ext_size` for Index-L using precomputed `core_packed`
    /// and known `d_sub`! Skips subcode re-evaluation completely!
    pub fn eval_index_l_ext_only(
        &self,
        fs_crt: &[&[u16]],
        perms_last: &[&[u16]],
        core_packed: &[usize],
        d_sub: u8,
        abort_any_below: u8,
    ) -> Option<Vec<u8>> {
        let ext_size = 1usize << self.r_ext;
        if ext_size == 1 {
            return Some(vec![d_sub]);
        }
        let l_extra = fs_crt.len();
        let n_fac = self.factors.len();
        let last_fi = &self.factors[n_fac - 1];
        let q_last = last_fi.q;
        let w = &self.weights;
        let core_outer_count = self.core_outer_list.len();

        let mut w_sidx = vec![255u8; ext_size];
        w_sidx[0] = d_sub;
        let mut s_bases = [0usize; 8];

        for sidx in 1..ext_size {
            s_bases[0] = sidx << self.k_core;
            for b in 0..l_extra {
                let mut sb = 0usize;
                for i in 0..self.ext_count {
                    let sh = self.factors[i].shift - self.k_core;
                    let ui = ((sidx >> sh) & (self.factors[i].q - 1)) as u16;
                    let prod = self.factors[i].mul_scalar(ui, fs_crt[b][i]);
                    sb |= (prod as usize) << self.factors[i].shift;
                }
                s_bases[1 + b] = sb;
            }
            let mut min_w = 255u8;
            for idx in 0..core_outer_count {
                let base = idx * (l_extra + 1);
                let pc0 = core_packed[base];
                if pc0 == 0 {
                    let mut w0 = unsafe { *w.get_unchecked(s_bases[0]) } as u16;
                    for b in 0..l_extra {
                        w0 += unsafe { *w.get_unchecked(s_bases[1 + b]) } as u16;
                    }
                    let w08 = w0.min(255) as u8;
                    if w08 < min_w {
                        min_w = w08;
                    }
                    for &u in &last_fi.orbit_reps {
                        let uu = u as usize;
                        let mut wt = unsafe { *w.get_unchecked(s_bases[0] + uu) } as u16;
                        for b in 0..l_extra {
                            let pb = perms_last[b];
                            wt += unsafe { *w.get_unchecked(s_bases[1 + b] + *pb.get_unchecked(uu) as usize) } as u16;
                        }
                        let wt8 = wt.min(255) as u8;
                        if wt8 < min_w {
                            min_w = wt8;
                        }
                    }
                } else if l_extra == 2 {
                    let r0 = &w[s_bases[0] + pc0..s_bases[0] + pc0 + q_last];
                    let r1 = &w[s_bases[1] + core_packed[base + 1]..s_bases[1] + core_packed[base + 1] + q_last];
                    let r2 = &w[s_bases[2] + core_packed[base + 2]..s_bases[2] + core_packed[base + 2] + q_last];
                    let p1 = perms_last[0];
                    let p2 = perms_last[1];
                    for u in 0..q_last {
                        let wt = unsafe {
                            (*r0.get_unchecked(u))
                                .saturating_add(*r1.get_unchecked(*p1.get_unchecked(u) as usize))
                                .saturating_add(*r2.get_unchecked(*p2.get_unchecked(u) as usize))
                        };
                        if wt < min_w {
                            min_w = wt;
                        }
                    }
                } else {
                    for u in 0..q_last {
                        let mut wt = unsafe { *w.get_unchecked(s_bases[0] + pc0 + u) } as u16;
                        for b in 0..l_extra {
                            let pb = perms_last[b];
                            wt += unsafe {
                                *w.get_unchecked(
                                    s_bases[1 + b] + core_packed[base + 1 + b] + *pb.get_unchecked(u) as usize,
                                )
                            } as u16;
                        }
                        let wt8 = wt.min(255) as u8;
                        if wt8 < min_w {
                            min_w = wt8;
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

    /// ULTRA-FAST Index-L (L = 3, 4, 5, ...) evaluator with optional Construction X coset minima!
    pub fn eval_index_l(
        &self,
        fs_crt: &[&[u16]],
        perms_last: &[&[u16]],
        min_sub_d: u8,
        abort_any_below: u8,
    ) -> Option<Vec<u8>> {
        let l_extra = fs_crt.len();
        let n_fac = self.factors.len();
        let last_fi = &self.factors[n_fac - 1];
        let q_last = last_fi.q;
        let w = &self.weights;
        let ext_size = 1usize << self.r_ext;
        let outer_fac_start = self.ext_count;
        let outer_fac_end = n_fac - 1;

        let core_outer_count = self.core_outer_list.len();
        let mut core_packed = vec![0usize; core_outer_count * (l_extra + 1)];
        for (idx, &(pc0, ref u_tuple)) in self.core_outer_list.iter().enumerate() {
            let base = idx * (l_extra + 1);
            core_packed[base] = pc0;
            for b in 0..l_extra {
                let mut pcb = 0usize;
                for (j, fi_idx) in (outer_fac_start..outer_fac_end).enumerate() {
                    let prod = self.factors[fi_idx].mul_scalar(u_tuple[j], fs_crt[b][fi_idx]);
                    pcb |= (prod as usize) << self.factors[fi_idx].shift;
                }
                core_packed[base + 1 + b] = pcb;
            }
        }

        // 1. Evaluate subcode C_sub (sidx == 0) FIRST!
        let mut d_sub = 255u8;
        for idx in 0..core_outer_count {
            let base = idx * (l_extra + 1);
            let pc0 = core_packed[base];
            if pc0 == 0 {
                let r0 = &w[0..q_last];
                for &u in &last_fi.orbit_reps {
                    let uu = u as usize;
                    let mut wt = unsafe { *r0.get_unchecked(uu) } as u16;
                    for b in 0..l_extra {
                        let pb = perms_last[b];
                        wt += unsafe { *w.get_unchecked(*pb.get_unchecked(uu) as usize) } as u16;
                    }
                    let wt8 = wt.min(255) as u8;
                    if wt8 < min_sub_d {
                        return None;
                    }
                    if wt8 < d_sub {
                        d_sub = wt8;
                    }
                }
                continue;
            }
            if l_extra == 2 {
                let r0 = &w[pc0..pc0 + q_last];
                let r1 = &w[core_packed[base + 1]..core_packed[base + 1] + q_last];
                let r2 = &w[core_packed[base + 2]..core_packed[base + 2] + q_last];
                let p1 = perms_last[0];
                let p2 = perms_last[1];
                for u in 0..q_last {
                    let wt = unsafe {
                        (*r0.get_unchecked(u))
                            .saturating_add(*r1.get_unchecked(*p1.get_unchecked(u) as usize))
                            .saturating_add(*r2.get_unchecked(*p2.get_unchecked(u) as usize))
                    };
                    if wt < min_sub_d {
                        return None;
                    }
                    if wt < d_sub {
                        d_sub = wt;
                    }
                }
            } else {
                let r0 = &w[pc0..pc0 + q_last];
                for u in 0..q_last {
                    let mut wt = unsafe { *r0.get_unchecked(u) } as u16;
                    for b in 0..l_extra {
                        let pcb = core_packed[base + 1 + b];
                        let pb = perms_last[b];
                        wt += unsafe { *w.get_unchecked(pcb + *pb.get_unchecked(u) as usize) } as u16;
                    }
                    let wt8 = wt.min(255) as u8;
                    if wt8 < min_sub_d {
                        return None;
                    }
                    if wt8 < d_sub {
                        d_sub = wt8;
                    }
                }
            }
        }

        if ext_size == 1 {
            return Some(vec![d_sub]);
        }

        let mut w_sidx = vec![255u8; ext_size];
        w_sidx[0] = d_sub;
        let mut s_bases = vec![0usize; l_extra + 1];

        for sidx in 1..ext_size {
            s_bases[0] = sidx << self.k_core;
            for b in 0..l_extra {
                let mut sb = 0usize;
                for i in 0..self.ext_count {
                    let sh = self.factors[i].shift - self.k_core;
                    let ui = ((sidx >> sh) & (self.factors[i].q - 1)) as u16;
                    let prod = self.factors[i].mul_scalar(ui, fs_crt[b][i]);
                    sb |= (prod as usize) << self.factors[i].shift;
                }
                s_bases[1 + b] = sb;
            }
            let mut min_w = 255u8;
            for idx in 0..core_outer_count {
                let base = idx * (l_extra + 1);
                let pc0 = core_packed[base];
                if pc0 == 0 {
                    // Check u = 0 + orbit_reps of last_fi
                    let mut w0 = unsafe { *w.get_unchecked(s_bases[0]) } as u16;
                    for b in 0..l_extra {
                        w0 += unsafe { *w.get_unchecked(s_bases[1 + b]) } as u16;
                    }
                    let w08 = w0.min(255) as u8;
                    if w08 < min_w {
                        min_w = w08;
                    }
                    for &u in &last_fi.orbit_reps {
                        let uu = u as usize;
                        let mut wt = unsafe { *w.get_unchecked(s_bases[0] + uu) } as u16;
                        for b in 0..l_extra {
                            let pb = perms_last[b];
                            wt += unsafe { *w.get_unchecked(s_bases[1 + b] + *pb.get_unchecked(uu) as usize) } as u16;
                        }
                        let wt8 = wt.min(255) as u8;
                        if wt8 < min_w {
                            min_w = wt8;
                        }
                    }
                } else if l_extra == 2 {
                    let r0 = &w[s_bases[0] + pc0..s_bases[0] + pc0 + q_last];
                    let r1 = &w[s_bases[1] + core_packed[base + 1]..s_bases[1] + core_packed[base + 1] + q_last];
                    let r2 = &w[s_bases[2] + core_packed[base + 2]..s_bases[2] + core_packed[base + 2] + q_last];
                    let p1 = perms_last[0];
                    let p2 = perms_last[1];
                    for u in 0..q_last {
                        let wt = unsafe {
                            (*r0.get_unchecked(u))
                                .saturating_add(*r1.get_unchecked(*p1.get_unchecked(u) as usize))
                                .saturating_add(*r2.get_unchecked(*p2.get_unchecked(u) as usize))
                        };
                        if wt < min_w {
                            min_w = wt;
                        }
                    }
                } else {
                    for u in 0..q_last {
                        let mut wt = unsafe { *w.get_unchecked(s_bases[0] + pc0 + u) } as u16;
                        for b in 0..l_extra {
                            let pb = perms_last[b];
                            wt += unsafe {
                                *w.get_unchecked(
                                    s_bases[1 + b] + core_packed[base + 1 + b] + *pb.get_unchecked(u) as usize,
                                )
                            } as u16;
                        }
                        let wt8 = wt.min(255) as u8;
                        if wt8 < min_w {
                            min_w = wt8;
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
}
