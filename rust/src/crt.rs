//! Deterministic 62-bit prime selection, 4x62-bit SIMD modular arithmetic,
//! and exact arbitrary-precision Garner CRT reconstruction.

use num_bigint::BigUint;
use std::sync::{Mutex, OnceLock};

/// Branchless modular addition for `a, b < p < 2^62`.
#[inline(always)]
pub fn add_mod(a: u64, b: u64, p: u64) -> u64 {
    let s = a + b;
    if s >= p {
        s - p
    } else {
        s
    }
}

/// Branchless modular subtraction for `a, b < p < 2^62`.
#[inline(always)]
pub fn sub_mod(a: u64, b: u64, p: u64) -> u64 {
    if a >= b {
        a - b
    } else {
        a + p - b
    }
}

/// Exact modular multiplication for `a, b < p < 2^63` via `u128`.
#[inline(always)]
pub fn mul_mod(a: u64, b: u64, p: u64) -> u64 {
    ((a as u128 * b as u128) % (p as u128)) as u64
}

/// Modular exponentiation `base^exp mod p`.
pub fn pow_mod(mut base: u64, mut exp: u64, p: u64) -> u64 {
    let mut acc: u64 = 1 % p;
    base %= p;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = mul_mod(acc, base, p);
        }
        base = mul_mod(base, base, p);
        exp >>= 1;
    }
    acc
}

/// Modular inverse `a^{-1} mod p` for prime `p` and `0 < a < p`.
pub fn inv_mod_prime(a: u64, p: u64) -> u64 {
    debug_assert!(a % p != 0);
    pow_mod(a % p, p - 2, p)
}

/// Deterministic Miller-Rabin primality test for ALL 64-bit integers.
/// Proven exact for all `n < 3.317e24` using the first 12 prime bases.
pub fn is_prime_u64(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    const BASES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    for &b in &BASES {
        if n == b {
            return true;
        }
        if n % b == 0 {
            return false;
        }
    }
    let mut d = n - 1;
    let s = d.trailing_zeros();
    d >>= s;
    'witness: for &a in &BASES {
        if a >= n {
            continue;
        }
        let mut x = pow_mod(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        for _ in 1..s {
            x = mul_mod(x, x, n);
            if x == n - 1 {
                continue 'witness;
            }
        }
        return false;
    }
    true
}

static PRIME_CACHE: OnceLock<Mutex<Vec<u64>>> = OnceLock::new();

/// Return the first `count` largest primes strictly below `2^62`, deterministically verified.
/// Each prime lies in `(2^61, 2^62)`, giving > 61.99 bits of CRT capacity per prime
/// while ensuring `a + b < 2^63` never overflows `u64`.
pub fn get_62bit_primes(count: usize) -> Vec<u64> {
    let cache = PRIME_CACHE.get_or_init(|| Mutex::new(Vec::with_capacity(64)));
    let mut guard = cache.lock().unwrap();
    if guard.len() < count {
        let mut cand = if let Some(&last) = guard.last() {
            last - 2
        } else {
            (1u64 << 62) - 1
        };
        while guard.len() < count {
            if is_prime_u64(cand) {
                guard.push(cand);
            }
            cand -= 2;
        }
    }
    guard[..count].to_vec()
}

/// Select the minimal number of 62-bit primes whose product strictly exceeds `upper_bound`.
/// Always returns at least one prime. Callers pad to complete groups of four.
pub fn select_62bit_primes_for_bound(upper_bound: &BigUint) -> Vec<u64> {
    let target = upper_bound + 1u32;
    let bits = target.bits() as usize;
    // Estimate the size, then verify the actual product below.
    let mut n = (bits / 61).max(1);
    loop {
        let primes = get_62bit_primes(n);
        let mut prod = BigUint::from(1u32);
        for (idx, &p) in primes.iter().enumerate() {
            prod *= p;
            if prod > *upper_bound {
                return primes[..=idx].to_vec();
            }
        }
        n += 2;
    }
}

/// 4-lane modular vector `[u64; 4]` holding residues modulo 4 distinct 62-bit primes.
/// Processes just under 248 bits of exact precision per frontier hash-table lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mod4x62 {
    pub lanes: [u64; 4],
}

#[derive(Clone, Copy, Debug)]
pub struct Mod4x62Ctx {
    pub primes: [u64; 4],
}

impl Mod4x62 {
    pub const ZERO: Self = Self {
        lanes: [0, 0, 0, 0],
    };
    pub const ONE: Self = Self {
        lanes: [1, 1, 1, 1],
    };

    #[inline(always)]
    pub fn is_zero(&self) -> bool {
        (self.lanes[0] | self.lanes[1] | self.lanes[2] | self.lanes[3]) == 0
    }

    #[inline(always)]
    pub fn from_u64(v: u64, ctx: &Mod4x62Ctx) -> Self {
        Self {
            lanes: [
                v % ctx.primes[0],
                v % ctx.primes[1],
                v % ctx.primes[2],
                v % ctx.primes[3],
            ],
        }
    }

    #[inline(always)]
    pub fn add(self, other: Self, ctx: &Mod4x62Ctx) -> Self {
        // For reduced inputs, -p <= a + b - p < p < 2^62. Its sign bit tells
        // us whether to add p back. Wrapping operations let LLVM vectorize the
        // four lanes without requiring an unsigned 64-bit SIMD comparison.
        Self {
            lanes: std::array::from_fn(|i| {
                let p = ctx.primes[i];
                let diff = self.lanes[i].wrapping_add(other.lanes[i]).wrapping_sub(p);
                let mask = ((diff as i64) >> 63) as u64;
                diff.wrapping_add(p & mask)
            }),
        }
    }

    #[inline(always)]
    pub fn mul(self, other: Self, ctx: &Mod4x62Ctx) -> Self {
        Self {
            lanes: [
                mul_mod(self.lanes[0], other.lanes[0], ctx.primes[0]),
                mul_mod(self.lanes[1], other.lanes[1], ctx.primes[1]),
                mul_mod(self.lanes[2], other.lanes[2], ctx.primes[2]),
                mul_mod(self.lanes[3], other.lanes[3], ctx.primes[3]),
            ],
        }
    }
}

/// Precomputed Garner CRT plan for fast reconstruction of one or many residue vectors.
pub struct GarnerPlan {
    pub primes: Vec<u64>,
    /// `inv_prod[j] = (p_0 * ... * p_{j-1})^{-1} mod p_j`
    inv_prod: Vec<u64>,
}

impl GarnerPlan {
    pub fn new(primes: Vec<u64>) -> Self {
        let k = primes.len();
        let mut inv_prod = vec![1u64; k];
        for j in 1..k {
            let pj = primes[j];
            let mut prod: u64 = 1;
            for &p in &primes[..j] {
                prod = mul_mod(prod, p % pj, pj);
            }
            inv_prod[j] = inv_mod_prime(prod, pj);
        }
        Self { primes, inv_prod }
    }

    /// Reconstruct the unique nonnegative `BigUint` in `[0, prod(primes))` matching `residues`.
    pub fn reconstruct(&self, residues: &[u64]) -> BigUint {
        let k = self.primes.len();
        debug_assert_eq!(residues.len(), k);
        if k == 0 {
            return BigUint::from(0u32);
        }
        if k == 1 {
            return BigUint::from(residues[0] % self.primes[0]);
        }

        // Mixed-radix coefficients v[0..k]
        let mut v = Vec::with_capacity(k);
        v.push(residues[0] % self.primes[0]);

        for j in 1..k {
            let pj = self.primes[j];
            // Evaluate current mixed-radix number modulo pj via Horner's rule:
            // cur = (...((v[j-1] * p[j-2] + v[j-2]) * p[j-3] + ...) * p[0] + v[0]) mod pj
            let mut cur = v[j - 1] % pj;
            for i in (0..j - 1).rev() {
                cur = mul_mod(cur, self.primes[i] % pj, pj);
                cur = add_mod(cur, v[i] % pj, pj);
            }
            let rj = residues[j] % pj;
            let diff = sub_mod(rj, cur, pj);
            let vj = mul_mod(diff, self.inv_prod[j], pj);
            v.push(vj);
        }

        // Reconstruct BigUint via Horner's rule in O(k) big-by-u64 multiplications
        let mut acc = BigUint::from(v[k - 1]);
        for i in (0..k - 1).rev() {
            acc *= self.primes[i];
            acc += v[i];
        }
        acc
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lanes_match_scalar_arithmetic_across_reduction_boundaries() {
        let ctx = Mod4x62Ctx {
            primes: get_62bit_primes(4).try_into().unwrap(),
        };
        let a = Mod4x62 {
            lanes: ctx.primes.map(|p| p - 1),
        };
        let b = Mod4x62 {
            lanes: [0, 1, ctx.primes[2] - 1, 2],
        };
        let sum = a.add(b, &ctx);
        let prod = a.mul(b, &ctx);
        for (i, &p) in ctx.primes.iter().enumerate() {
            assert_eq!(sum.lanes[i], (a.lanes[i] + b.lanes[i]) % p);
            assert_eq!(prod.lanes[i], p.wrapping_sub(b.lanes[i]) % p);
        }
    }

    #[test]
    fn exact_bound_equal_to_four_prime_product_needs_another_lane() {
        let first = get_62bit_primes(4);
        let bound: BigUint = first.iter().copied().map(BigUint::from).product();
        let primes = select_62bit_primes_for_bound(&bound);
        assert_eq!(primes.len(), 5);
        let residues: Vec<_> = primes
            .iter()
            .map(|p| u64::try_from(&bound % p).unwrap())
            .collect();
        assert_eq!(GarnerPlan::new(primes).reconstruct(&residues), bound);
    }
}
