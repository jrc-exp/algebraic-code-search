/// Exact GF(4) generator matrix verifier (full-rank check + parallel 4^k - 1 Gray-code enumerator)
/// and GF(4) code propagation primitives (puncturing, shortening, zero-padding)!

use crate::gf4poly::{poly4_divmod, poly4_mod, poly4_mulmod_xmlam, Poly4, GF4_INV, GF4_MUL};

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Word256x4 {
    pub lo: [u64; 4],
    pub hi: [u64; 4],
}

impl Word256x4 {
    #[inline(always)]
    pub fn add_assign(&mut self, other: Self) {
        self.lo[0] ^= other.lo[0];
        self.lo[1] ^= other.lo[1];
        self.lo[2] ^= other.lo[2];
        self.lo[3] ^= other.lo[3];
        self.hi[0] ^= other.hi[0];
        self.hi[1] ^= other.hi[1];
        self.hi[2] ^= other.hi[2];
        self.hi[3] ^= other.hi[3];
    }

    #[inline(always)]
    pub fn scale(self, c: u8) -> Self {
        match c & 3 {
            0 => Self::default(),
            1 => self,
            2 => Self {
                lo: self.hi,
                hi: [
                    self.lo[0] ^ self.hi[0],
                    self.lo[1] ^ self.hi[1],
                    self.lo[2] ^ self.hi[2],
                    self.lo[3] ^ self.hi[3],
                ],
            },
            3 => Self {
                lo: [
                    self.lo[0] ^ self.hi[0],
                    self.lo[1] ^ self.hi[1],
                    self.lo[2] ^ self.hi[2],
                    self.lo[3] ^ self.hi[3],
                ],
                hi: self.lo,
            },
            _ => unreachable!(),
        }
    }

    #[inline(always)]
    pub fn weight(self) -> u32 {
        (self.lo[0] | self.hi[0]).count_ones()
            + (self.lo[1] | self.hi[1]).count_ones()
            + (self.lo[2] | self.hi[2]).count_ones()
            + (self.lo[3] | self.hi[3]).count_ones()
    }

    #[inline(always)]
    pub fn get_sym(&self, pos: usize) -> u8 {
        let w = pos >> 6;
        let b = pos & 63;
        (((self.lo[w] >> b) & 1) | (((self.hi[w] >> b) & 1) << 1)) as u8
    }

    #[inline(always)]
    pub fn set_sym(&mut self, pos: usize, c: u8) {
        let w = pos >> 6;
        let b = pos & 63;
        let mask = !(1u64 << b);
        self.lo[w] = (self.lo[w] & mask) | (((c & 1) as u64) << b);
        self.hi[w] = (self.hi[w] & mask) | ((((c >> 1) & 1) as u64) << b);
    }
}

/// Exact GF(4) rank of a k x n generator matrix.
pub fn gf4_rank(rows: &[Word256x4], n: usize) -> usize {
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
            let inv = GF4_INV[mat[r].get_sym(col) as usize];
            mat[r] = mat[r].scale(inv);
            let prow = mat[r];
            for i in (r + 1)..k {
                let c = mat[i].get_sym(col);
                if c != 0 {
                    mat[i].add_assign(prow.scale(c));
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

/// Exact minimum distance and multiplicity A_d (counting ALL nonzero codewords in GF(4)^k)
/// by parallel 4-bit-unrolled Gray-code enumeration over the 2*k F_2-basis rows!
pub fn exact_min_distance_gf4(rows: &[Word256x4], n: usize) -> (u32, u64) {
    let k = rows.len();
    assert!(k >= 1 && k <= 15);
    assert_eq!(gf4_rank(rows, n), k, "GF(4) generator matrix NOT full rank!");

    // Build 2*k F_2-basis vectors: r_i and w*r_i
    let k2 = 2 * k;
    let mut basis = Vec::with_capacity(k2);
    for &r in rows {
        basis.push(r);
        basis.push(r.scale(2));
    }

    let num_threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(8).min(16);
    let top_bits = if k2 >= 18 {
        (num_threads as u32).next_power_of_two().trailing_zeros() as usize
    } else {
        0
    };
    let top_bits = top_bits.min(k2.saturating_sub(10));
    let chunks = 1usize << top_bits;
    let low_k = k2 - top_bits;
    let low_rows = &basis[..low_k];
    let hi_rows = &basis[low_k..];

    let mut total_hist = vec![0u64; n + 1];
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(chunks);
        for c in 0..chunks {
            let mut base = Word256x4::default();
            for b in 0..top_bits {
                if ((c >> b) & 1) != 0 {
                    base.add_assign(hi_rows[b]);
                }
            }
            let skip_zero = c == 0;
            handles.push(s.spawn(move || enumerate_subspace4(low_rows, base, skip_zero, n)));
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

#[inline(never)]
fn enumerate_subspace4(rows: &[Word256x4], mut cur: Word256x4, skip_zero: bool, n: usize) -> Vec<u64> {
    let k = rows.len();
    let mut hist = vec![0u64; n + 1];
    if !skip_zero {
        hist[cur.weight() as usize] += 1;
    }
    if k <= 4 {
        let total = 1u32 << k;
        for step in 1..total {
            let bit = step.trailing_zeros() as usize;
            cur.add_assign(rows[bit]);
            hist[cur.weight() as usize] += 1;
        }
        return hist;
    }
    let (r0, r1, r2, r3) = (rows[0], rows[1], rows[2], rows[3]);
    let outer_count = 1u32 << (k - 4);
    for outer in 0..outer_count {
        if outer > 0 {
            let bit = 4 + outer.trailing_zeros() as usize;
            cur.add_assign(rows[bit]);
            hist[cur.weight() as usize] += 1;
        }
        cur.add_assign(r0); hist[cur.weight() as usize] += 1;
        cur.add_assign(r1); hist[cur.weight() as usize] += 1;
        cur.add_assign(r0); hist[cur.weight() as usize] += 1;
        cur.add_assign(r2); hist[cur.weight() as usize] += 1;
        cur.add_assign(r0); hist[cur.weight() as usize] += 1;
        cur.add_assign(r1); hist[cur.weight() as usize] += 1;
        cur.add_assign(r0); hist[cur.weight() as usize] += 1;
        cur.add_assign(r3); hist[cur.weight() as usize] += 1;
        cur.add_assign(r0); hist[cur.weight() as usize] += 1;
        cur.add_assign(r1); hist[cur.weight() as usize] += 1;
        cur.add_assign(r0); hist[cur.weight() as usize] += 1;
        cur.add_assign(r2); hist[cur.weight() as usize] += 1;
        cur.add_assign(r0); hist[cur.weight() as usize] += 1;
        cur.add_assign(r1); hist[cur.weight() as usize] += 1;
        cur.add_assign(r0); hist[cur.weight() as usize] += 1;
    }
    hist
}

/// Build the k x (m*l + tail.len()) GF(4) generator matrix for 1-generator QC/QT (mod x^m - lam) + optional linear tail.
pub fn build_qc_generator_matrix_gf4(
    m: usize,
    h: Poly4,
    fs: &[Poly4],
    h_ext: Option<Poly4>,
    tail_vecs: &[u32],
) -> (Vec<Word256x4>, usize) {
    build_qt_generator_matrix_gf4(m, 1, h, fs, h_ext, tail_vecs)
}

pub fn build_qt_generator_matrix_gf4(
    m: usize,
    lam: u8,
    h: Poly4,
    fs: &[Poly4],
    h_ext: Option<Poly4>,
    tail_vecs: &[u32],
) -> (Vec<Word256x4>, usize) {
    let k = h.deg() as usize;
    let mut xm_lam = Poly4::ZERO;
    xm_lam.set_coeff(m, 1);
    xm_lam.set_coeff(0, lam);
    let (g, rem) = poly4_divmod(xm_lam, h);
    assert!(rem.is_zero(), "h does not divide x^m - {} over GF(4)", lam);
    let n = m * fs.len() + tail_vecs.len();
    assert!(n <= 256, "n={} > 256", n);

    let r_ext = h_ext.map(|he| he.deg() as usize).unwrap_or(0);
    let mut rows = vec![Word256x4::default(); k];
    for j in 0..k {
        let mut bj = Poly4::ZERO;
        bj.set_coeff(j, 1);
        for (blk, &f) in fs.iter().enumerate() {
            let gf = poly4_mulmod_xmlam(g, f, m, lam);
            let word = poly4_mulmod_xmlam(bj, gf, m, lam);
            let offset = blk * m;
            for bit in 0..m {
                let c = word.coeff(bit);
                if c != 0 {
                    rows[j].set_sym(offset + bit, c);
                }
            }
        }
        if let Some(he) = h_ext {
            let r_poly = poly4_mod(bj, he);
            let offset = m * fs.len();
            for (ti, &cvec) in tail_vecs.iter().enumerate() {
                let mut acc = 0u8;
                for pos in 0..r_ext {
                    let ci = ((cvec >> (2 * pos)) & 3) as usize;
                    let ri = r_poly.coeff(pos) as usize;
                    acc ^= GF4_MUL[ci][ri];
                }
                if acc != 0 {
                    rows[j].set_sym(offset + ti, acc);
                }
            }
        }
    }
    (rows, n)
}

pub fn puncture_matrix4(rows: &[Word256x4], n: usize, drop_cols: &[usize]) -> (Vec<Word256x4>, usize) {
    let mut keep = vec![true; n];
    for &c in drop_cols {
        keep[c] = false;
    }
    let map: Vec<usize> = (0..n).filter(|&c| keep[c]).collect();
    let mut out = vec![Word256x4::default(); rows.len()];
    for (ri, row) in rows.iter().enumerate() {
        for (nc, &oc) in map.iter().enumerate() {
            let sym = row.get_sym(oc);
            if sym != 0 {
                out[ri].set_sym(nc, sym);
            }
        }
    }
    (out, map.len())
}

pub fn shorten_matrix4(rows: &[Word256x4], n: usize, col: usize) -> (Vec<Word256x4>, usize) {
    let mut piv = None;
    for i in 0..rows.len() {
        if rows[i].get_sym(col) != 0 {
            piv = Some(i);
            break;
        }
    }
    let sub: Vec<Word256x4> = if let Some(p) = piv {
        let inv = GF4_INV[rows[p].get_sym(col) as usize];
        let prow = rows[p].scale(inv);
        let mut res = Vec::with_capacity(rows.len() - 1);
        for i in 0..rows.len() {
            if i == p {
                continue;
            }
            let mut r = rows[i];
            let c = r.get_sym(col);
            if c != 0 {
                r.add_assign(prow.scale(c));
            }
            res.push(r);
        }
        res
    } else {
        rows.to_vec()
    };
    puncture_matrix4(&sub, n, &[col])
}

pub fn collect_low_weight_gf4(rows: &[Word256x4], max_w: u32, cap: usize) -> Vec<(u32, Word256x4)> {
    let k = rows.len();
    let k2 = 2 * k;
    let mut basis = Vec::with_capacity(k2);
    for &r in rows {
        basis.push(r);
        basis.push(r.scale(2));
    }
    if k2 <= 20 {
        let mut out = Vec::new();
        let mut cur = Word256x4::default();
        let total = 1usize << k2;
        for step in 1..total {
            let bit = step.trailing_zeros() as usize;
            cur.add_assign(basis[bit]);
            let w = cur.weight();
            if w <= max_w {
                out.push((w, cur));
                if out.len() >= cap {
                    break;
                }
            }
        }
        return out;
    }
    // Parallel collection for k = 11, 12, 13!
    let top_bits = 4usize.min(k2 - 14);
    let chunks = 1usize << top_bits;
    let low_k = k2 - top_bits;
    let lo_b = &basis[..low_k];
    let hi_b = &basis[low_k..];
    let per_cap = (cap / chunks).max(2048);
    let mut all = Vec::new();
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(chunks);
        for c in 0..chunks {
            let mut base = Word256x4::default();
            for b in 0..top_bits {
                if ((c >> b) & 1) != 0 {
                    base.add_assign(hi_b[b]);
                }
            }
            handles.push(s.spawn(move || {
                let mut local = Vec::new();
                let mut cur = base;
                if c != 0 {
                    let w = cur.weight();
                    if w <= max_w { local.push((w, cur)); }
                }
                let total = 1usize << low_k;
                for step in 1..total {
                    let bit = step.trailing_zeros() as usize;
                    cur.add_assign(lo_b[bit]);
                    let w = cur.weight();
                    if w <= max_w {
                        local.push((w, cur));
                        if local.len() >= per_cap { break; }
                    }
                }
                local
            }));
        }
        for h in handles {
            all.extend(h.join().unwrap());
            if all.len() >= cap { all.truncate(cap); break; }
        }
    });
    all
}
