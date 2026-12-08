/// Independent exact verifier for binary linear [n, k] codes (n <= 256, k <= 28).
/// Uses full Gray-code enumeration over all 2^k - 1 nonzero codewords.

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Word256(pub [u64; 4]);

impl Word256 {
    #[inline(always)]
    pub fn xor(self, other: Self) -> Self {
        Word256([
            self.0[0] ^ other.0[0],
            self.0[1] ^ other.0[1],
            self.0[2] ^ other.0[2],
            self.0[3] ^ other.0[3],
        ])
    }

    #[inline(always)]
    pub fn xor_assign(&mut self, other: Self) {
        self.0[0] ^= other.0[0];
        self.0[1] ^= other.0[1];
        self.0[2] ^= other.0[2];
        self.0[3] ^= other.0[3];
    }

    #[inline(always)]
    pub fn weight(self) -> u32 {
        self.0[0].count_ones()
            + self.0[1].count_ones()
            + self.0[2].count_ones()
            + self.0[3].count_ones()
    }

    #[inline(always)]
    pub fn set_bit(&mut self, bit: usize) {
        self.0[bit >> 6] |= 1u64 << (bit & 63);
    }

    #[inline(always)]
    pub fn get_bit(&self, bit: usize) -> bool {
        ((self.0[bit >> 6] >> (bit & 63)) & 1) != 0
    }
}

/// Exact GF(2) rank of a k x n generator matrix (rows are Word256).
pub fn gf2_rank(rows: &[Word256], n: usize) -> usize {
    let mut mat = rows.to_vec();
    let k = mat.len();
    let mut r = 0usize;
    for col in 0..n {
        let mut piv = None;
        for i in r..k {
            if mat[i].get_bit(col) {
                piv = Some(i);
                break;
            }
        }
        if let Some(p) = piv {
            mat.swap(r, p);
            let prow = mat[r];
            for i in (r + 1)..k {
                if mat[i].get_bit(col) {
                    mat[i].xor_assign(prow);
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

/// Exact weight distribution around minimum distance by full Gray-code enumeration.
/// Uses 4-bit unrolled Gray code (16 codewords per inner step) and multi-threading for k >= 18.
/// Returns (min_d, A_d, A_{d+1}, A_{d+2}).
pub fn exact_min_distance(rows: &[Word256], n: usize) -> (u32, u64, u64, u64) {
    let k = rows.len();
    assert!(k >= 1 && k <= 31);
    assert_eq!(gf2_rank(rows, n), k, "Generator matrix is NOT full rank!");

    if k <= 16 {
        let hist = enumerate_chunk(rows, 0, 1u32 << k, n);
        return summarize_hist(&hist);
    }

    // Parallelize over top bits using std::thread::scope
    let num_threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(8)
        .min(16);
    let top_bits = (num_threads as u32).next_power_of_two().trailing_zeros() as usize;
    let top_bits = top_bits.min(k - 12);
    let chunks = 1usize << top_bits;
    let low_k = k - top_bits;
    let low_rows = &rows[..low_k];
    let hi_rows = &rows[low_k..];

    let mut total_hist = vec![0u64; n + 1];
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(chunks);
        for c in 0..chunks {
            let mut base = Word256::default();
            for b in 0..top_bits {
                if ((c >> b) & 1) != 0 {
                    base.xor_assign(hi_rows[b]);
                }
            }
            let skip_zero = c == 0;
            handles.push(s.spawn(move || enumerate_subspace(low_rows, base, skip_zero, n)));
        }
        for h in handles {
            let sub = h.join().unwrap();
            for i in 0..=n {
                total_hist[i] += sub[i];
            }
        }
    });

    summarize_hist(&total_hist)
}

fn enumerate_chunk(rows: &[Word256], _start: u32, _end: u32, n: usize) -> Vec<u64> {
    enumerate_subspace(rows, Word256::default(), true, n)
}

#[inline(never)]
fn enumerate_subspace(rows: &[Word256], mut cur: Word256, skip_zero: bool, n: usize) -> Vec<u64> {
    let k = rows.len();
    let mut hist = vec![0u64; n + 1];
    if !skip_zero {
        hist[cur.weight() as usize] += 1;
    }
    if k == 0 {
        return hist;
    }
    if k <= 4 {
        let total = 1u32 << k;
        for step in 1..total {
            let bit = step.trailing_zeros() as usize;
            cur.xor_assign(rows[bit]);
            hist[cur.weight() as usize] += 1;
        }
        return hist;
    }

    // Unrolled 4-bit inner Gray code:
    // Bit flip sequence for 4-bit Gray code (15 transitions + 1 outer transition)
    let r0 = rows[0];
    let r1 = rows[1];
    let r2 = rows[2];
    let r3 = rows[3];
    let outer_count = 1u64 << (k - 4);
    for outer in 0..outer_count {
        if outer > 0 {
            let bit = 4 + outer.trailing_zeros() as usize;
            cur.xor_assign(rows[bit]);
            hist[cur.weight() as usize] += 1;
        }
        cur.xor_assign(r0); hist[cur.weight() as usize] += 1;
        cur.xor_assign(r1); hist[cur.weight() as usize] += 1;
        cur.xor_assign(r0); hist[cur.weight() as usize] += 1;
        cur.xor_assign(r2); hist[cur.weight() as usize] += 1;
        cur.xor_assign(r0); hist[cur.weight() as usize] += 1;
        cur.xor_assign(r1); hist[cur.weight() as usize] += 1;
        cur.xor_assign(r0); hist[cur.weight() as usize] += 1;
        cur.xor_assign(r3); hist[cur.weight() as usize] += 1;
        cur.xor_assign(r0); hist[cur.weight() as usize] += 1;
        cur.xor_assign(r1); hist[cur.weight() as usize] += 1;
        cur.xor_assign(r0); hist[cur.weight() as usize] += 1;
        cur.xor_assign(r2); hist[cur.weight() as usize] += 1;
        cur.xor_assign(r0); hist[cur.weight() as usize] += 1;
        cur.xor_assign(r1); hist[cur.weight() as usize] += 1;
        cur.xor_assign(r0); hist[cur.weight() as usize] += 1;
    }
    hist
}

fn summarize_hist(hist: &[u64]) -> (u32, u64, u64, u64) {
    let mut d = 0usize;
    for w in 1..hist.len() {
        if hist[w] > 0 {
            d = w;
            break;
        }
    }
    let a0 = hist[d];
    let a1 = if d + 1 < hist.len() { hist[d + 1] } else { 0 };
    let a2 = if d + 2 < hist.len() { hist[d + 2] } else { 0 };
    (d as u32, a0, a1, a2)
}

/// Build the k x (m*l + tail.len()) generator matrix for a 1-generator QC code + optional linear tail.
/// Row j (0 <= j < k) corresponds to b(x) = x^j:
///   block b_idx: x^j * g * f[b_idx] mod (x^m - 1)
///   tail bit t:  <tail_vecs[t], x^j mod h_ext>
pub fn build_qc_generator_matrix(
    m: usize,
    h: u128,
    fs: &[u128],
    h_ext: Option<u128>,
    tail_vecs: &[u32],
) -> (Vec<Word256>, usize) {
    use crate::gf2poly::{poly_deg, poly_divmod, poly_mod, poly_mulmod_xm1};
    let k = poly_deg(h) as usize;
    let xm1 = (1u128 << m) ^ 1u128;
    let (g, rem) = poly_divmod(xm1, h);
    assert_eq!(rem, 0, "h does not divide x^m - 1");

    let n = m * fs.len() + tail_vecs.len();
    assert!(n <= 256, "n={} > 256", n);

    let mut rows = vec![Word256::default(); k];
    for j in 0..k {
        let bj = 1u128 << j;
        for (blk, &f) in fs.iter().enumerate() {
            let gf = poly_mulmod_xm1(g, f, m);
            let word = poly_mulmod_xm1(bj, gf, m);
            let offset = blk * m;
            for bit in 0..m {
                if ((word >> bit) & 1) != 0 {
                    rows[j].set_bit(offset + bit);
                }
            }
        }
        if let Some(he) = h_ext {
            let r_poly = poly_mod(bj, he) as u32;
            let offset = m * fs.len();
            for (ti, &c) in tail_vecs.iter().enumerate() {
                if (c & r_poly).count_ones() % 2 == 1 {
                    rows[j].set_bit(offset + ti);
                }
            }
        }
    }
    (rows, n)
}

/// Collect all low-weight codewords (weight <= max_w) for smart puncturing/shortening/subcodes.
/// Parallelized across threads for k >= 19!
pub fn collect_low_weight_codewords(
    rows: &[Word256],
    max_w: u32,
    cap: usize,
) -> Vec<(u32, Word256, u32)> {
    let k = rows.len();
    assert!(k <= 31);
    if k <= 18 {
        let mut out = Vec::new();
        let mut cur = Word256::default();
        let mut gray = 0u32;
        let total = 1u32 << k;
        for step in 1..total {
            let bit = step.trailing_zeros() as usize;
            cur.xor_assign(rows[bit]);
            gray ^= 1u32 << bit;
            let w = cur.weight();
            if w <= max_w {
                out.push((w, cur, gray));
                if out.len() >= cap {
                    break;
                }
            }
        }
        return out;
    }

    let num_threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(8)
        .min(16);
    let top_bits = (num_threads as u32).next_power_of_two().trailing_zeros() as usize;
    let top_bits = top_bits.min(k - 14);
    let chunks = 1usize << top_bits;
    let low_k = k - top_bits;
    let low_rows = &rows[..low_k];
    let hi_rows = &rows[low_k..];
    let per_cap = (cap / chunks).max(2048);

    let mut all_out = Vec::new();
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(chunks);
        for c in 0..chunks {
            let mut base = Word256::default();
            for b in 0..top_bits {
                if ((c >> b) & 1) != 0 {
                    base.xor_assign(hi_rows[b]);
                }
            }
            let hi_mask = (c as u32) << low_k;
            handles.push(s.spawn(move || {
                let mut local = Vec::new();
                let mut cur = base;
                let mut gray = hi_mask;
                if c != 0 {
                    let w = cur.weight();
                    if w <= max_w {
                        local.push((w, cur, gray));
                    }
                }
                let total = 1u32 << low_k;
                for step in 1..total {
                    let bit = step.trailing_zeros() as usize;
                    cur.xor_assign(low_rows[bit]);
                    gray ^= 1u32 << bit;
                    let w = cur.weight();
                    if w <= max_w {
                        local.push((w, cur, gray));
                        if local.len() >= per_cap {
                            break;
                        }
                    }
                }
                local
            }));
        }
        for h in handles {
            let sub = h.join().unwrap();
            all_out.extend(sub);
            if all_out.len() >= cap {
                all_out.truncate(cap);
                break;
            }
        }
    });
    all_out
}

/// Puncture a code at a set of coordinates (returns new generator rows and new n).
pub fn puncture_matrix(rows: &[Word256], n: usize, drop_cols: &[usize]) -> (Vec<Word256>, usize) {
    let mut keep = vec![true; n];
    for &c in drop_cols {
        keep[c] = false;
    }
    let map: Vec<usize> = (0..n).filter(|&c| keep[c]).collect();
    let new_n = map.len();
    let mut out = vec![Word256::default(); rows.len()];
    for (r_idx, row) in rows.iter().enumerate() {
        for (new_c, &old_c) in map.iter().enumerate() {
            if row.get_bit(old_c) {
                out[r_idx].set_bit(new_c);
            }
        }
    }
    (out, new_n)
}

/// Shorten a code at a single coordinate col (restrict to codewords with bit col == 0, then delete col).
pub fn shorten_matrix(rows: &[Word256], n: usize, col: usize) -> (Vec<Word256>, usize) {
    let mat = rows.to_vec();
    let mut piv = None;
    for i in 0..mat.len() {
        if mat[i].get_bit(col) {
            piv = Some(i);
            break;
        }
    }
    let sub_rows: Vec<Word256> = if let Some(p) = piv {
        let prow = mat[p];
        let mut res = Vec::with_capacity(mat.len() - 1);
        for i in 0..mat.len() {
            if i == p {
                continue;
            }
            let mut r = mat[i];
            if r.get_bit(col) {
                r.xor_assign(prow);
            }
            res.push(r);
        }
        res
    } else {
        // Column is already all-zero; shortening doesn't reduce dimension (or drop one row)
        mat
    };
    puncture_matrix(&sub_rows, n, &[col])
}

/// Add overall parity-check bit (extends odd d -> d+1).
pub fn parity_extend(rows: &[Word256], n: usize) -> (Vec<Word256>, usize) {
    assert!(n < 256);
    let mut out = rows.to_vec();
    for r in &mut out {
        if r.weight() % 2 == 1 {
            r.set_bit(n);
        }
    }
    (out, n + 1)
}
