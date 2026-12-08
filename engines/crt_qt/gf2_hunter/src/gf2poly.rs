/// Exact GF(2)[x] polynomial arithmetic using u128 (for degrees up to 127)
/// and [u64; 4] (for degrees up to 255).

pub fn poly_deg(a: u128) -> i32 {
    if a == 0 {
        -1
    } else {
        127 - a.leading_zeros() as i32
    }
}

pub fn poly_mul(mut a: u128, mut b: u128) -> u128 {
    let mut r = 0u128;
    while b != 0 {
        if (b & 1) != 0 {
            r ^= a;
        }
        a <<= 1;
        b >>= 1;
    }
    r
}

/// Multiply two polynomials (degrees < 128) and reduce modulo m (degree <= 127).
pub fn poly_mulmod(a: u128, mut b: u128, m: u128) -> u128 {
    let dm = poly_deg(m);
    assert!(dm > 0 && dm <= 127);
    let mut cur = poly_mod(a, m);
    let mut res = 0u128;
    while b != 0 {
        if (b & 1) != 0 {
            res ^= cur;
        }
        cur <<= 1;
        if ((cur >> dm) & 1) != 0 {
            cur ^= m;
        }
        b >>= 1;
    }
    res
}

/// Multiply a and b modulo x^m - 1 (where m <= 127).
pub fn poly_mulmod_xm1(a: u128, mut b: u128, m: usize) -> u128 {
    assert!(m >= 1 && m <= 127);
    let mask = (1u128 << m) - 1;
    let mut cur = a & mask;
    let mut res = 0u128;
    while b != 0 {
        if (b & 1) != 0 {
            res ^= cur;
        }
        let top = (cur >> (m - 1)) & 1;
        cur = ((cur << 1) & mask) | top;
        b >>= 1;
    }
    res
}

pub fn poly_mod(mut a: u128, m: u128) -> u128 {
    let dm = poly_deg(m);
    assert!(dm >= 0);
    while poly_deg(a) >= dm {
        let shift = (poly_deg(a) - dm) as u32;
        a ^= m << shift;
    }
    a
}

pub fn poly_divmod(mut a: u128, m: u128) -> (u128, u128) {
    let dm = poly_deg(m);
    assert!(dm >= 0);
    let mut q = 0u128;
    while poly_deg(a) >= dm {
        let shift = (poly_deg(a) - dm) as u32;
        q ^= 1u128 << shift;
        a ^= m << shift;
    }
    (q, a)
}

pub fn poly_gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = poly_mod(a, b);
        a = b;
        b = r;
    }
    a
}

/// Extended GCD: returns (g, s, t) with a*s + b*t = g.
pub fn poly_egcd(a: u128, b: u128) -> (u128, u128, u128) {
    let (mut old_r, mut r) = (a, b);
    let (mut old_s, mut s) = (1u128, 0u128);
    let (mut old_t, mut t) = (0u128, 1u128);
    while r != 0 {
        let (q, rem) = poly_divmod(old_r, r);
        old_r = r;
        r = rem;
        let new_s = old_s ^ poly_mul(q, s);
        old_s = s;
        s = new_s;
        let new_t = old_t ^ poly_mul(q, t);
        old_t = t;
        t = new_t;
    }
    (old_r, old_s, old_t)
}

pub fn poly_invmod(a: u128, m: u128) -> u128 {
    let (g, s, _) = poly_egcd(poly_mod(a, m), m);
    assert_eq!(g, 1, "not invertible");
    poly_mod(s, m)
}

pub fn poly_powmod(mut base: u128, mut exp: u128, m: u128) -> u128 {
    let mut res = 1u128;
    base = poly_mod(base, m);
    while exp != 0 {
        if (exp & 1) != 0 {
            res = poly_mulmod(res, base, m);
        }
        base = poly_mulmod(base, base, m);
        exp >>= 1;
    }
    res
}

/// Compute x^(2^k) mod m by repeated squaring.
pub fn poly_x_pow_2k_mod(k: usize, m: u128) -> u128 {
    let mut cur = poly_mod(2u128, m);
    for _ in 0..k {
        cur = poly_mulmod(cur, cur, m);
    }
    cur
}

/// Compute Tr_d(a) = a + a^2 + a^4 + ... + a^(2^(d-1)) mod m.
fn poly_trace(a: u128, d: usize, m: u128) -> u128 {
    let mut cur = poly_mod(a, m);
    let mut sum = cur;
    for _ in 1..d {
        cur = poly_mulmod(cur, cur, m);
        sum ^= cur;
    }
    sum
}

/// Factor a squarefree polynomial f over GF(2) into irreducible factors (sorted by degree, then value).
/// Uses DDF + deterministic Cantor-Zassenhaus (trace splitting in char 2).
pub fn factor_squarefree(mut f: u128) -> Vec<u128> {
    let mut out = Vec::new();
    let mut d = 1usize;
    let mut rng_state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || -> u64 {
        rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    while f != 1 {
        let df = poly_deg(f) as usize;
        if 2 * d > df {
            out.push(f);
            break;
        }
        let xp = poly_x_pow_2k_mod(d, f) ^ 2;
        let g = poly_gcd(f, xp);
        if g != 1 {
            let (q, rem) = poly_divmod(f, g);
            assert_eq!(rem, 0);
            f = q;
            // Equal-degree split of g into factors of degree d
            let mut stack = vec![g];
            while let Some(cur) = stack.pop() {
                let dc = poly_deg(cur) as usize;
                if dc == d {
                    out.push(cur);
                    continue;
                }
                loop {
                    let lo = next_u64() as u128;
                    let hi = next_u64() as u128;
                    let rand_poly = ((hi << 64) | lo) & ((1u128 << dc) - 1);
                    if rand_poly <= 1 {
                        continue;
                    }
                    let tr = poly_trace(rand_poly, d, cur);
                    let split = poly_gcd(cur, tr);
                    if split != 1 && split != cur {
                        let (q2, rem2) = poly_divmod(cur, split);
                        assert_eq!(rem2, 0);
                        stack.push(split);
                        stack.push(q2);
                        break;
                    }
                }
            }
        }
        d += 1;
    }
    out.sort_by_key(|&p| (poly_deg(p), p));
    out
}

/// Factor x^m - 1 over GF(2) for odd m (3 <= m <= 127).
/// Note: x^127 - 1 has degree 127 which fits in u128 (bit 127 is set).
pub fn factor_xm1(m: usize) -> Vec<u128> {
    assert!(m >= 3 && m <= 127 && m % 2 == 1);
    let xm1 = (1u128 << m) ^ 1u128;
    // Divide out x + 1 first so remaining degree <= 126 (avoids overflow in poly_mulmod shifts)
    let (quot, rem) = poly_divmod(xm1, 3u128);
    assert_eq!(rem, 0);
    let mut factors = vec![3u128];
    factors.extend(factor_squarefree(quot));
    // Verify product!
    let mut prod = 1u128;
    for &p in &factors {
        prod = poly_mul(prod, p);
    }
    assert_eq!(prod, xm1, "factorization product mismatch for m={}", m);
    factors.sort_by_key(|&p| (poly_deg(p), p));
    factors
}

/// Build polynomial from list of exponents.
pub fn poly_from_exps(exps: &[usize]) -> u128 {
    let mut p = 0u128;
    for &e in exps {
        p ^= 1u128 << e;
    }
    p
}

/// Format polynomial in human-readable form.
pub fn poly_to_string(p: u128) -> String {
    if p == 0 {
        return "0".to_string();
    }
    let mut terms = Vec::new();
    for i in (0..128).rev() {
        if ((p >> i) & 1) != 0 {
            if i == 0 {
                terms.push("1".to_string());
            } else if i == 1 {
                terms.push("x".to_string());
            } else {
                terms.push(format!("x^{}", i));
            }
        }
    }
    terms.join(" + ")
}

/// Multiply polynomial by x^a substitution mod x^m - 1: maps p(x) -> gcd-compatible p(x^a) mod (x^m-1).
/// Actually, for irreducible factor p(x) | x^m-1, the image of the root alpha -> alpha^a
/// gives the minimal polynomial of alpha^a, which is the unique factor q of x^m-1 dividing p(x^{a^{-1}}).
pub fn factor_automorphism_perm(m: usize, factors: &[u128], a: usize) -> Vec<usize> {
    // Compute a_inv mod m
    let mut a_inv = 0;
    for x in 1..m {
        if (x * a) % m == 1 {
            a_inv = x;
            break;
        }
    }
    assert!(a_inv != 0);
    let mut perm = vec![0usize; factors.len()];
    for (i, &p) in factors.iter().enumerate() {
        // Evaluate p(x^{a_inv}) mod each candidate factor q of same degree
        let dp = poly_deg(p);
        let mut found = None;
        for (j, &q) in factors.iter().enumerate() {
            if poly_deg(q) != dp {
                continue;
            }
            // Compute p(x^{a_inv}) mod q
            let xa = poly_powmod(2, a_inv as u128, q);
            let mut cur = 1u128;
            let mut val = 0u128;
            for bit in 0..=(dp as usize) {
                if ((p >> bit) & 1) != 0 {
                    val ^= cur;
                }
                cur = poly_mulmod(cur, xa, q);
            }
            if val == 0 {
                found = Some(j);
                break;
            }
        }
        perm[i] = found.expect("automorphism image not found");
    }
    perm
}
