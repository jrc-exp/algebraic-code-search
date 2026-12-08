/// Exact GF(4)[x] polynomial arithmetic using bitplane pairs (lo: u128, hi: u128)
/// where GF(4) = {0, 1, 2=w, 3=w^2=w+1}, w^2 + w + 1 = 0.
/// Supports degrees up to 127 (all odd m <= 127!).

pub const GF4_MUL: [[u8; 4]; 4] = [
    [0, 0, 0, 0],
    [0, 1, 2, 3],
    [0, 2, 3, 1],
    [0, 3, 1, 2],
];

pub const GF4_INV: [u8; 4] = [0, 1, 3, 2];

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Poly4 {
    pub lo: u128,
    pub hi: u128,
}

impl Poly4 {
    pub const ZERO: Self = Self { lo: 0, hi: 0 };
    pub const ONE: Self = Self { lo: 1, hi: 0 };
    pub const X: Self = Self { lo: 2, hi: 0 };

    #[inline(always)]
    pub fn is_zero(self) -> bool {
        (self.lo | self.hi) == 0
    }

    #[inline(always)]
    pub fn deg(self) -> i32 {
        let m = self.lo | self.hi;
        if m == 0 {
            -1
        } else {
            127 - m.leading_zeros() as i32
        }
    }

    #[inline(always)]
    pub fn weight(self) -> u32 {
        (self.lo | self.hi).count_ones()
    }

    #[inline(always)]
    pub fn coeff(self, i: usize) -> u8 {
        ((((self.lo >> i) & 1) | (((self.hi >> i) & 1) << 1)) as u8)
    }

    #[inline(always)]
    pub fn set_coeff(&mut self, i: usize, c: u8) {
        let mask = !(1u128 << i);
        self.lo = (self.lo & mask) | (((c & 1) as u128) << i);
        self.hi = (self.hi & mask) | ((((c >> 1) & 1) as u128) << i);
    }

    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        Self {
            lo: self.lo ^ other.lo,
            hi: self.hi ^ other.hi,
        }
    }

    #[inline(always)]
    pub fn scale(self, c: u8) -> Self {
        match c & 3 {
            0 => Self::ZERO,
            1 => self,
            2 => Self { lo: self.hi, hi: self.lo ^ self.hi },
            3 => Self { lo: self.lo ^ self.hi, hi: self.lo },
            _ => unreachable!(),
        }
    }

    #[inline(always)]
    pub fn conj_coeffs(self) -> Self {
        // Frobenius c -> c^2: swaps 2 <-> 3, fixes 0, 1 => (lo ^ hi, hi)
        Self { lo: self.lo ^ self.hi, hi: self.hi }
    }

    #[inline(always)]
    pub fn shl(self, s: u32) -> Self {
        if s >= 128 {
            Self::ZERO
        } else {
            Self { lo: self.lo << s, hi: self.hi << s }
        }
    }

    #[inline(always)]
    pub fn make_monic(self) -> Self {
        let d = self.deg();
        if d < 0 {
            return Self::ZERO;
        }
        let lc = self.coeff(d as usize);
        self.scale(GF4_INV[lc as usize])
    }

    /// Pack a polynomial of degree < deg into a `2*deg`-bit integer (coeff b at bits 2*b..2*b+1).
    pub fn pack(self, deg: usize) -> usize {
        let mut out = 0usize;
        for b in 0..deg {
            out |= (self.coeff(b) as usize) << (2 * b);
        }
        out
    }

    /// Unpack a `2*deg`-bit integer into a Poly4.
    pub fn unpack(v: usize, deg: usize) -> Self {
        let mut p = Self::ZERO;
        for b in 0..deg {
            let c = ((v >> (2 * b)) & 3) as u8;
            if c != 0 {
                p.set_coeff(b, c);
            }
        }
        p
    }
}

pub fn poly4_mul(a: Poly4, b: Poly4) -> Poly4 {
    let db = b.deg();
    if db < 0 || a.is_zero() {
        return Poly4::ZERO;
    }
    let mut res = Poly4::ZERO;
    for i in 0..=(db as usize) {
        let c = b.coeff(i);
        if c != 0 {
            res = res.add(a.scale(c).shl(i as u32));
        }
    }
    res
}

pub fn poly4_divmod(mut a: Poly4, m: Poly4) -> (Poly4, Poly4) {
    let dm = m.deg();
    assert!(dm >= 0);
    let m_monic = m.make_monic();
    let inv_lc = GF4_INV[m.coeff(dm as usize) as usize];
    let mut q = Poly4::ZERO;
    while a.deg() >= dm {
        let da = a.deg() as usize;
        let shift = da - (dm as usize);
        let c = a.coeff(da);
        let qc = GF4_MUL[c as usize][inv_lc as usize];
        q.set_coeff(shift, q.coeff(shift) ^ qc);
        a = a.add(m_monic.scale(c).shl(shift as u32));
    }
    (q, a)
}

pub fn poly4_mod(a: Poly4, m: Poly4) -> Poly4 {
    poly4_divmod(a, m).1
}

/// Multiply a and b modulo m (deg(m) <= 126 so shifts never overflow u128).
pub fn poly4_mulmod(a: Poly4, b: Poly4, m: Poly4) -> Poly4 {
    let dm = m.deg() as usize;
    assert!(dm >= 1 && dm <= 126);
    let m_monic = m.make_monic();
    let mut cur = poly4_mod(a, m_monic);
    let mut res = Poly4::ZERO;
    let db = b.deg();
    if db < 0 {
        return Poly4::ZERO;
    }
    for i in 0..=(db as usize) {
        let c = b.coeff(i);
        if c != 0 {
            res = res.add(cur.scale(c));
        }
        cur = cur.shl(1);
        let top = cur.coeff(dm);
        if top != 0 {
            cur = cur.add(m_monic.scale(top));
        }
    }
    res
}

/// Multiply a and b modulo x^m - lam over GF(4) (odd m <= 127, lam in {1, 2, 3}).
/// Note: in char 2, x^m - lam = x^m + lam, so x^m == lam!
pub fn poly4_mulmod_xmlam(a: Poly4, b: Poly4, m: usize, lam: u8) -> Poly4 {
    assert!(m >= 1 && m <= 127 && (lam == 1 || lam == 2 || lam == 3));
    let mask = (1u128 << m) - 1;
    let mut cur = Poly4 { lo: a.lo & mask, hi: a.hi & mask };
    let mut res = Poly4::ZERO;
    let db = b.deg();
    if db < 0 {
        return Poly4::ZERO;
    }
    for i in 0..=(db as usize) {
        let c = b.coeff(i);
        if c != 0 {
            res = res.add(cur.scale(c));
        }
        let top_c = cur.coeff(m - 1);
        let wrap = GF4_MUL[top_c as usize][lam as usize];
        cur = Poly4 {
            lo: ((cur.lo << 1) & mask) | ((wrap & 1) as u128),
            hi: ((cur.hi << 1) & mask) | (((wrap >> 1) & 1) as u128),
        };
    }
    res
}

/// Multiply a and b modulo x^m - 1 (odd m <= 127).
pub fn poly4_mulmod_xm1(a: Poly4, b: Poly4, m: usize) -> Poly4 {
    poly4_mulmod_xmlam(a, b, m, 1)
}

pub fn poly4_gcd(mut a: Poly4, mut b: Poly4) -> Poly4 {
    while !b.is_zero() {
        let r = poly4_mod(a, b);
        a = b;
        b = r;
    }
    a.make_monic()
}

pub fn poly4_egcd(a: Poly4, b: Poly4) -> (Poly4, Poly4, Poly4) {
    let (mut old_r, mut r) = (a, b);
    let (mut old_s, mut s) = (Poly4::ONE, Poly4::ZERO);
    let (mut old_t, mut t) = (Poly4::ZERO, Poly4::ONE);
    while !r.is_zero() {
        let (q, rem) = poly4_divmod(old_r, r);
        old_r = r;
        r = rem;
        let new_s = old_s.add(poly4_mul(q, s));
        old_s = s;
        s = new_s;
        let new_t = old_t.add(poly4_mul(q, t));
        old_t = t;
        t = new_t;
    }
    let d = old_r.deg();
    if d >= 0 {
        let inv_lc = GF4_INV[old_r.coeff(d as usize) as usize];
        (old_r.scale(inv_lc), old_s.scale(inv_lc), old_t.scale(inv_lc))
    } else {
        (old_r, old_s, old_t)
    }
}

pub fn poly4_invmod(a: Poly4, m: Poly4) -> Poly4 {
    let (g, s, _) = poly4_egcd(poly4_mod(a, m), m);
    assert_eq!(g, Poly4::ONE, "not invertible mod m");
    poly4_mod(s, m)
}

pub fn poly4_powmod(mut base: Poly4, mut exp: u128, m: Poly4) -> Poly4 {
    let mut res = Poly4::ONE;
    base = poly4_mod(base, m);
    while exp != 0 {
        if (exp & 1) != 0 {
            res = poly4_mulmod(res, base, m);
        }
        base = poly4_mulmod(base, base, m);
        exp >>= 1;
    }
    res
}

fn poly4_x_pow_4d_mod(d: usize, m: Poly4) -> Poly4 {
    let mut cur = poly4_mod(Poly4::X, m);
    for _ in 0..(2 * d) {
        cur = poly4_mulmod(cur, cur, m);
    }
    cur
}

/// F_2-trace in F_{4^d}: Tr(a) = sum_{j=0}^{2d-1} a^(2^j) mod m.
fn poly4_trace_f2(a: Poly4, d: usize, m: Poly4) -> Poly4 {
    let mut cur = poly4_mod(a, m);
    let mut sum = cur;
    for _ in 1..(2 * d) {
        cur = poly4_mulmod(cur, cur, m);
        sum = sum.add(cur);
    }
    sum
}

/// Factor a squarefree monic polynomial f over GF(4)[x] into monic irreducibles.
pub fn factor4_squarefree(mut f: Poly4) -> Vec<Poly4> {
    f = f.make_monic();
    let mut out = Vec::new();
    let mut d = 1usize;
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || -> u64 {
        rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    while f != Poly4::ONE {
        let df = f.deg() as usize;
        if 2 * d > df {
            out.push(f.make_monic());
            break;
        }
        let xp = poly4_x_pow_4d_mod(d, f).add(poly4_mod(Poly4::X, f));
        let g = poly4_gcd(f, xp);
        if g != Poly4::ONE {
            let (q, rem) = poly4_divmod(f, g);
            assert!(rem.is_zero());
            f = q.make_monic();
            let mut stack = vec![g.make_monic()];
            while let Some(cur) = stack.pop() {
                let dc = cur.deg() as usize;
                if dc == d {
                    out.push(cur.make_monic());
                    continue;
                }
                loop {
                    let lo = ((next_u64() as u128) | ((next_u64() as u128) << 64)) & ((1u128 << dc) - 1);
                    let hi = ((next_u64() as u128) | ((next_u64() as u128) << 64)) & ((1u128 << dc) - 1);
                    let r = Poly4 { lo, hi };
                    if r.deg() <= 0 {
                        continue;
                    }
                    let tr = poly4_trace_f2(r, d, cur);
                    let split = poly4_gcd(cur, tr);
                    if split != Poly4::ONE && split != cur {
                        let (q2, rem2) = poly4_divmod(cur, split);
                        assert!(rem2.is_zero());
                        stack.push(split.make_monic());
                        stack.push(q2.make_monic());
                        break;
                    }
                }
            }
        }
        d += 1;
    }
    out.sort_by_key(|p| (p.deg(), p.lo, p.hi));
    out
}

/// Factor x^m - lam over GF(4)[x] for odd m (3 <= m <= 125 for lam != 1, up to 127 for lam == 1).
pub fn factor4_xmlam(m: usize, lam: u8) -> Vec<Poly4> {
    if lam == 1 {
        return factor4_xm1(m);
    }
    assert!(m >= 3 && m <= 125 && m % 2 == 1 && (lam == 2 || lam == 3));
    let mut xmlam = Poly4::ZERO;
    xmlam.set_coeff(m, 1);
    xmlam.set_coeff(0, lam);
    let mut factors = factor4_squarefree(xmlam);
    let mut prod = Poly4::ONE;
    for &p in &factors {
        prod = poly4_mul(prod, p);
    }
    assert_eq!(prod, xmlam, "GF(4) x^m - {} factorization mismatch for m={}", lam, m);
    factors.sort_by_key(|p| (p.deg(), p.lo, p.hi));
    factors
}

/// Optional automorphism perm (returns None if x->x^a (with conj) does not stabilize the factor set).
pub fn try_factor4_automorphism_perm(m: usize, factors: &[Poly4], a: usize, conj: bool) -> Option<Vec<usize>> {
    let mut a_inv = 0usize;
    for x in 1..m {
        if (x * a) % m == 1 {
            a_inv = x;
            break;
        }
    }
    if a_inv == 0 {
        return None;
    }
    let mut perm = vec![0usize; factors.len()];
    for (i, &p0) in factors.iter().enumerate() {
        let p = if conj { p0.conj_coeffs() } else { p0 };
        let dp = p.deg();
        let mut found = None;
        for (j, &q) in factors.iter().enumerate() {
            if q.deg() != dp {
                continue;
            }
            let xa = poly4_powmod(Poly4::X, a_inv as u128, q);
            let mut cur = Poly4::ONE;
            let mut val = Poly4::ZERO;
            for bit in 0..=(dp as usize) {
                let c = p.coeff(bit);
                if c != 0 {
                    val = val.add(cur.scale(c));
                }
                cur = poly4_mulmod(cur, xa, q);
            }
            if val.is_zero() {
                found = Some(j);
                break;
            }
        }
        perm[i] = found?;
    }
    Some(perm)
}

/// Factor x^m - 1 over GF(4)[x] for odd m (3 <= m <= 127).
pub fn factor4_xm1(m: usize) -> Vec<Poly4> {
    assert!(m >= 3 && m <= 127 && m % 2 == 1);
    let xm1 = Poly4 { lo: (1u128 << m) ^ 1u128, hi: 0 };
    let xp1 = Poly4 { lo: 3, hi: 0 };
    let (quot, rem) = poly4_divmod(xm1, xp1);
    assert!(rem.is_zero());
    let mut factors = vec![xp1];
    factors.extend(factor4_squarefree(quot));
    // Verify product
    let mut prod = Poly4::ONE;
    for &p in &factors {
        prod = poly4_mul(prod, p);
    }
    assert_eq!(prod, xm1, "GF(4) factorization mismatch for m={}", m);
    factors.sort_by_key(|p| (p.deg(), p.lo, p.hi));
    factors
}

/// Compute factor permutation induced by x -> x^a (gcd(a, m) == 1) and optional Frobenius conjugation.
pub fn factor4_automorphism_perm(m: usize, factors: &[Poly4], a: usize, conj: bool) -> Vec<usize> {
    let mut a_inv = 0usize;
    for x in 1..m {
        if (x * a) % m == 1 {
            a_inv = x;
            break;
        }
    }
    assert!(a_inv != 0);
    let mut perm = vec![0usize; factors.len()];
    for (i, &p0) in factors.iter().enumerate() {
        let p = if conj { p0.conj_coeffs() } else { p0 };
        let dp = p.deg();
        let mut found = None;
        for (j, &q) in factors.iter().enumerate() {
            if q.deg() != dp {
                continue;
            }
            let xa = poly4_powmod(Poly4::X, a_inv as u128, q);
            let mut cur = Poly4::ONE;
            let mut val = Poly4::ZERO;
            for bit in 0..=(dp as usize) {
                let c = p.coeff(bit);
                if c != 0 {
                    val = val.add(cur.scale(c));
                }
                cur = poly4_mulmod(cur, xa, q);
            }
            if val.is_zero() {
                found = Some(j);
                break;
            }
        }
        perm[i] = found.expect("GF(4) automorphism image not found");
    }
    perm
}

/// Hermitian conjugate reciprocal p^\dagger(x) = monic(x^{deg p} * conj(p)(x^{-1})).
pub fn poly4_hermitian_recip(p: Poly4) -> Poly4 {
    let d = p.deg() as usize;
    let mut r = Poly4::ZERO;
    for i in 0..=d {
        let c = p.coeff(i);
        // conj(c) = c^2
        let cc = match c {
            0 => 0,
            1 => 1,
            2 => 3,
            3 => 2,
            _ => unreachable!(),
        };
        if cc != 0 {
            r.set_coeff(d - i, cc);
        }
    }
    r.make_monic()
}

pub fn poly4_to_string(p: Poly4) -> String {
    if p.is_zero() {
        return "0".to_string();
    }
    let mut terms = Vec::new();
    for i in (0..128).rev() {
        let c = p.coeff(i);
        if c != 0 {
            let cs = match c {
                1 => if i == 0 { "1" } else { "" },
                2 => if i == 0 { "w" } else { "w*" },
                3 => if i == 0 { "w^2" } else { "w^2*" },
                _ => unreachable!(),
            };
            if i == 0 {
                terms.push(cs.to_string());
            } else if i == 1 {
                terms.push(format!("{}x", cs));
            } else {
                terms.push(format!("{}x^{}", cs, i));
            }
        }
    }
    terms.join(" + ")
}
