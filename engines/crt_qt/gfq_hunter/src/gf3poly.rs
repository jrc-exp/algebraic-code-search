/// Exact GF(3)[x] polynomial arithmetic using bitplane pairs (p1: u128, p2: u128)
/// where bit i in p1 means coeff = 1, bit i in p2 means coeff = 2 (never both set).
/// Supports degrees up to 127 (all m <= 127 coprime to 3!).

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Poly3 {
    pub p1: u128,
    pub p2: u128,
}

impl Poly3 {
    pub const ZERO: Self = Self { p1: 0, p2: 0 };
    pub const ONE: Self = Self { p1: 1, p2: 0 };
    pub const X: Self = Self { p1: 2, p2: 0 };

    #[inline(always)]
    pub fn is_zero(self) -> bool {
        (self.p1 | self.p2) == 0
    }

    #[inline(always)]
    pub fn deg(self) -> i32 {
        let m = self.p1 | self.p2;
        if m == 0 {
            -1
        } else {
            127 - m.leading_zeros() as i32
        }
    }

    #[inline(always)]
    pub fn weight(self) -> u32 {
        (self.p1 | self.p2).count_ones()
    }

    #[inline(always)]
    pub fn coeff(self, i: usize) -> u8 {
        if ((self.p1 >> i) & 1) != 0 {
            1
        } else if ((self.p2 >> i) & 1) != 0 {
            2
        } else {
            0
        }
    }

    #[inline(always)]
    pub fn set_coeff(&mut self, i: usize, c: u8) {
        let mask = !(1u128 << i);
        self.p1 &= mask;
        self.p2 &= mask;
        match c % 3 {
            1 => self.p1 |= 1u128 << i,
            2 => self.p2 |= 1u128 << i,
            _ => {}
        }
    }

    /// Bit-parallel 128-wide addition mod 3 in 6 bitwise ops!
    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        let a0 = !(self.p1 | self.p2);
        let b0 = !(other.p1 | other.p2);
        Self {
            p1: (self.p1 & b0) | (a0 & other.p1) | (self.p2 & other.p2),
            p2: (self.p2 & b0) | (a0 & other.p2) | (self.p1 & other.p1),
        }
    }

    #[inline(always)]
    pub fn neg(self) -> Self {
        Self { p1: self.p2, p2: self.p1 }
    }

    #[inline(always)]
    pub fn sub(self, other: Self) -> Self {
        self.add(other.neg())
    }

    #[inline(always)]
    pub fn scale(self, c: u8) -> Self {
        match c % 3 {
            0 => Self::ZERO,
            1 => self,
            2 => self.neg(),
            _ => unreachable!(),
        }
    }

    #[inline(always)]
    pub fn shl(self, s: u32) -> Self {
        if s >= 128 {
            Self::ZERO
        } else {
            Self { p1: self.p1 << s, p2: self.p2 << s }
        }
    }

    #[inline(always)]
    pub fn make_monic(self) -> Self {
        let d = self.deg();
        if d < 0 {
            return Self::ZERO;
        }
        let lc = self.coeff(d as usize);
        self.scale(lc) // in GF(3), 1^-1 = 1 and 2^-1 = 2!
    }

    /// Pack degree < deg into base-3 integer in 0..3^deg.
    pub fn pack(self, deg: usize) -> usize {
        let mut out = 0usize;
        let mut mul = 1usize;
        for b in 0..deg {
            out += (self.coeff(b) as usize) * mul;
            mul *= 3;
        }
        out
    }

    pub fn unpack(mut v: usize, deg: usize) -> Self {
        let mut p = Self::ZERO;
        for b in 0..deg {
            let c = (v % 3) as u8;
            if c != 0 {
                p.set_coeff(b, c);
            }
            v /= 3;
        }
        p
    }
}

pub fn poly3_mul(a: Poly3, b: Poly3) -> Poly3 {
    let db = b.deg();
    if db < 0 || a.is_zero() {
        return Poly3::ZERO;
    }
    let mut res = Poly3::ZERO;
    for i in 0..=(db as usize) {
        let c = b.coeff(i);
        if c != 0 {
            res = res.add(a.scale(c).shl(i as u32));
        }
    }
    res
}

pub fn poly3_divmod(mut a: Poly3, m: Poly3) -> (Poly3, Poly3) {
    let dm = m.deg();
    assert!(dm >= 0);
    let m_monic = m.make_monic();
    let inv_lc = m.coeff(dm as usize); // 1->1, 2->2
    let mut q = Poly3::ZERO;
    while a.deg() >= dm {
        let da = a.deg() as usize;
        let shift = da - (dm as usize);
        let c = a.coeff(da);
        let qc = (c * inv_lc) % 3;
        let cur_q = (q.coeff(shift) + qc) % 3;
        q.set_coeff(shift, cur_q);
        a = a.sub(m_monic.scale(c).shl(shift as u32));
    }
    (q, a)
}

pub fn poly3_mod(a: Poly3, m: Poly3) -> Poly3 {
    poly3_divmod(a, m).1
}

pub fn poly3_mulmod(a: Poly3, b: Poly3, m: Poly3) -> Poly3 {
    let dm = m.deg() as usize;
    assert!(dm >= 1 && dm <= 126);
    let m_monic = m.make_monic();
    let mut cur = poly3_mod(a, m_monic);
    let mut res = Poly3::ZERO;
    let db = b.deg();
    if db < 0 {
        return Poly3::ZERO;
    }
    for i in 0..=(db as usize) {
        let c = b.coeff(i);
        if c != 0 {
            res = res.add(cur.scale(c));
        }
        cur = cur.shl(1);
        let top = cur.coeff(dm);
        if top != 0 {
            cur = cur.sub(m_monic.scale(top));
        }
    }
    res
}

/// Multiply a and b modulo x^m - lam over GF(3) (m <= 125, lam=1 -> x^m-1, lam=2 -> x^m+1 negacyclic!).
pub fn poly3_mulmod_xmlam(a: Poly3, b: Poly3, m: usize, lam: u8) -> Poly3 {
    assert!(m >= 1 && m <= 127 && (lam == 1 || lam == 2));
    let mask = (1u128 << m) - 1;
    let mut cur = Poly3 { p1: a.p1 & mask, p2: a.p2 & mask };
    let mut res = Poly3::ZERO;
    let db = b.deg();
    if db < 0 {
        return Poly3::ZERO;
    }
    for i in 0..=(db as usize) {
        let c = b.coeff(i);
        if c != 0 {
            res = res.add(cur.scale(c));
        }
        let top1 = (cur.p1 >> (m - 1)) & 1;
        let top2 = (cur.p2 >> (m - 1)) & 1;
        if lam == 1 {
            cur = Poly3 {
                p1: ((cur.p1 << 1) & mask) | top1,
                p2: ((cur.p2 << 1) & mask) | top2,
            };
        } else {
            // Negacyclic: x^m == -1 == 2, so wrap-around negates (p1 <-> p2)!
            cur = Poly3 {
                p1: ((cur.p1 << 1) & mask) | top2,
                p2: ((cur.p2 << 1) & mask) | top1,
            };
        }
    }
    res
}

pub fn poly3_mulmod_xm1(a: Poly3, b: Poly3, m: usize) -> Poly3 {
    poly3_mulmod_xmlam(a, b, m, 1)
}

pub fn poly3_gcd(mut a: Poly3, mut b: Poly3) -> Poly3 {
    while !b.is_zero() {
        let r = poly3_mod(a, b);
        a = b;
        b = r;
    }
    a.make_monic()
}

pub fn poly3_egcd(a: Poly3, b: Poly3) -> (Poly3, Poly3, Poly3) {
    let (mut old_r, mut r) = (a, b);
    let (mut old_s, mut s) = (Poly3::ONE, Poly3::ZERO);
    let (mut old_t, mut t) = (Poly3::ZERO, Poly3::ONE);
    while !r.is_zero() {
        let (q, rem) = poly3_divmod(old_r, r);
        old_r = r;
        r = rem;
        let new_s = old_s.sub(poly3_mul(q, s));
        old_s = s;
        s = new_s;
        let new_t = old_t.sub(poly3_mul(q, t));
        old_t = t;
        t = new_t;
    }
    let d = old_r.deg();
    if d >= 0 {
        let inv = old_r.coeff(d as usize);
        (old_r.scale(inv), old_s.scale(inv), old_t.scale(inv))
    } else {
        (old_r, old_s, old_t)
    }
}

pub fn poly3_invmod(a: Poly3, m: Poly3) -> Poly3 {
    let (g, s, _) = poly3_egcd(poly3_mod(a, m), m);
    assert_eq!(g, Poly3::ONE, "not invertible mod m in GF(3)");
    poly3_mod(s, m)
}

pub fn poly3_powmod(mut base: Poly3, mut exp: u128, m: Poly3) -> Poly3 {
    let mut res = Poly3::ONE;
    base = poly3_mod(base, m);
    while exp != 0 {
        if (exp & 1) != 0 {
            res = poly3_mulmod(res, base, m);
        }
        base = poly3_mulmod(base, base, m);
        exp >>= 1;
    }
    res
}

/// Compute a^(3^k) mod m by repeated cubing.
fn poly3_pow_3k_mod(mut cur: Poly3, k: usize, m: Poly3) -> Poly3 {
    cur = poly3_mod(cur, m);
    for _ in 0..k {
        let sq = poly3_mulmod(cur, cur, m);
        cur = poly3_mulmod(sq, cur, m);
    }
    cur
}

/// Compute r^((3^d - 1)/2) mod m for Cantor-Zassenhaus equal-degree splitting in char 3!
/// Note: (3^d - 1)/2 = 1 + 3 + 3^2 + ... + 3^{d-1}, so r^((3^d-1)/2) = prod_{j=0}^{d-1} r^(3^j)!
fn poly3_cz_half_power(r: Poly3, d: usize, m: Poly3) -> Poly3 {
    let mut cur = poly3_mod(r, m);
    let mut prod = cur;
    for _ in 1..d {
        let sq = poly3_mulmod(cur, cur, m);
        cur = poly3_mulmod(sq, cur, m);
        prod = poly3_mulmod(prod, cur, m);
    }
    prod
}

/// Factor a squarefree monic polynomial f over GF(3)[x] into monic irreducibles.
pub fn factor3_squarefree(mut f: Poly3) -> Vec<Poly3> {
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

    while f != Poly3::ONE {
        let df = f.deg() as usize;
        if 2 * d > df {
            out.push(f.make_monic());
            break;
        }
        let xp = poly3_pow_3k_mod(Poly3::X, d, f).sub(poly3_mod(Poly3::X, f));
        let g = poly3_gcd(f, xp);
        if g != Poly3::ONE {
            let (q, rem) = poly3_divmod(f, g);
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
                    let mut r = Poly3::ZERO;
                    for bit in 0..dc {
                        let c = (next_u64() % 3) as u8;
                        if c != 0 {
                            r.set_coeff(bit, c);
                        }
                    }
                    if r.deg() <= 0 {
                        continue;
                    }
                    let g0 = poly3_gcd(cur, r);
                    if g0 != Poly3::ONE && g0 != cur {
                        let (q2, rem2) = poly3_divmod(cur, g0);
                        assert!(rem2.is_zero());
                        stack.push(g0.make_monic());
                        stack.push(q2.make_monic());
                        break;
                    }
                    let hp = poly3_cz_half_power(r, d, cur).sub(Poly3::ONE);
                    let split = poly3_gcd(cur, hp);
                    if split != Poly3::ONE && split != cur {
                        let (q2, rem2) = poly3_divmod(cur, split);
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
    out.sort_by_key(|p| (p.deg(), p.p1, p.p2));
    out
}

/// Factor x^m - lam over GF(3)[x] for m coprime to 3 (lam=1: x^m-1; lam=2: negacyclic x^m+1!).
pub fn factor3_xmlam(m: usize, lam: u8) -> Vec<Poly3> {
    if lam == 1 {
        return factor3_xm1(m);
    }
    assert!(m >= 4 && m <= 124 && m % 3 != 0 && lam == 2);
    // x^m + 1 in GF(3)
    let xmp1 = Poly3 { p1: (1u128 << m) | 1u128, p2: 0 };
    let mut factors = factor3_squarefree(xmp1);
    let mut prod = Poly3::ONE;
    for &p in &factors {
        prod = poly3_mul(prod, p);
    }
    assert_eq!(prod, xmp1, "GF(3) negacyclic x^m+1 factorization mismatch for m={}", m);
    factors.sort_by_key(|p| (p.deg(), p.p1, p.p2));
    factors
}

pub fn try_factor3_automorphism_perm(m: usize, factors: &[Poly3], a: usize) -> Option<Vec<usize>> {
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
    for (i, &p) in factors.iter().enumerate() {
        let dp = p.deg();
        let mut found = None;
        for (j, &q) in factors.iter().enumerate() {
            if q.deg() != dp {
                continue;
            }
            let xa = poly3_powmod(Poly3::X, a_inv as u128, q);
            let mut cur = Poly3::ONE;
            let mut val = Poly3::ZERO;
            for bit in 0..=(dp as usize) {
                let c = p.coeff(bit);
                if c != 0 {
                    val = val.add(cur.scale(c));
                }
                cur = poly3_mulmod(cur, xa, q);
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

/// Factor x^m - 1 over GF(3)[x] for m coprime to 3 (4 <= m <= 121).
pub fn factor3_xm1(m: usize) -> Vec<Poly3> {
    assert!(m >= 4 && m <= 125 && m % 3 != 0);
    // x^m - 1 = x^m + 2 in GF(3)
    let xm1 = Poly3 { p1: 1u128 << m, p2: 1u128 };
    // Divide out x - 1 = x + 2 first so remaining degree <= 124
    let xm_lin = Poly3 { p1: 2u128, p2: 1u128 };
    let (quot, rem) = poly3_divmod(xm1, xm_lin);
    assert!(rem.is_zero());
    let mut factors = vec![xm_lin];
    factors.extend(factor3_squarefree(quot));
    let mut prod = Poly3::ONE;
    for &p in &factors {
        prod = poly3_mul(prod, p);
    }
    assert_eq!(prod, xm1, "GF(3) factorization mismatch for m={}", m);
    factors.sort_by_key(|p| (p.deg(), p.p1, p.p2));
    factors
}

pub fn factor3_automorphism_perm(m: usize, factors: &[Poly3], a: usize) -> Vec<usize> {
    let mut a_inv = 0usize;
    for x in 1..m {
        if (x * a) % m == 1 {
            a_inv = x;
            break;
        }
    }
    assert!(a_inv != 0);
    let mut perm = vec![0usize; factors.len()];
    for (i, &p) in factors.iter().enumerate() {
        let dp = p.deg();
        let mut found = None;
        for (j, &q) in factors.iter().enumerate() {
            if q.deg() != dp {
                continue;
            }
            let xa = poly3_powmod(Poly3::X, a_inv as u128, q);
            let mut cur = Poly3::ONE;
            let mut val = Poly3::ZERO;
            for bit in 0..=(dp as usize) {
                let c = p.coeff(bit);
                if c != 0 {
                    val = val.add(cur.scale(c));
                }
                cur = poly3_mulmod(cur, xa, q);
            }
            if val.is_zero() {
                found = Some(j);
                break;
            }
        }
        perm[i] = found.expect("GF(3) automorphism image not found");
    }
    perm
}

pub fn poly3_to_string(p: Poly3) -> String {
    if p.is_zero() {
        return "0".to_string();
    }
    let mut terms = Vec::new();
    for i in (0..128).rev() {
        let c = p.coeff(i);
        if c != 0 {
            let cs = if c == 2 {
                if i == 0 { "2" } else { "2*" }
            } else if i == 0 {
                "1"
            } else {
                ""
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
