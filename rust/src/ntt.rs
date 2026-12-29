//! Native u64 Number Theoretic Transform (NTT) and Walsh-Hadamard Transform (WHT).

use crate::crt::{add_mod, mul_mod, pow_mod, sub_mod};

fn bit_reverse_permute(a: &mut [u64]) {
    let n = a.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            a.swap(i, j);
        }
    }
}

pub fn ntt_u64(a: &mut [u64], modulus: u64, root: u64, inverse: bool) {
    let n = a.len();
    if n <= 1 {
        return;
    }
    bit_reverse_permute(a);
    let mut len = 2usize;
    while len <= n {
        let mut wlen = pow_mod(root, (modulus - 1) / (len as u64), modulus);
        if inverse {
            wlen = pow_mod(wlen, modulus - 2, modulus);
        }
        let half = len >> 1;
        for chunk in a.chunks_exact_mut(len) {
            let mut w = 1u64;
            for j in 0..half {
                let u = chunk[j];
                let v = mul_mod(chunk[j + half], w, modulus);
                chunk[j] = add_mod(u, v, modulus);
                chunk[j + half] = sub_mod(u, v, modulus);
                w = mul_mod(w, wlen, modulus);
            }
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = pow_mod(n as u64, modulus - 2, modulus);
        for x in a.iter_mut() {
            *x = mul_mod(*x, inv_n, modulus);
        }
    }
}

pub fn ntt_convolve_many_u64(arrays: &[Vec<u64>], modulus: u64, root: u64) -> Vec<u64> {
    if arrays.is_empty() {
        return vec![1 % modulus];
    }
    if arrays.iter().any(|a| a.is_empty()) {
        return Vec::new();
    }
    let out_len: usize = arrays.iter().map(|a| a.len() - 1).sum::<usize>() + 1;
    let size = out_len.next_power_of_two();

    // Deduplicate identical arrays to turn repeated factors into modular exponentiation
    let mut counts: hashbrown::HashMap<Vec<u64>, u64, rustc_hash::FxBuildHasher> =
        hashbrown::HashMap::default();
    for arr in arrays {
        let key: Vec<u64> = arr.iter().map(|&x| x % modulus).collect();
        *counts.entry(key).or_insert(0) += 1;
    }

    let mut acc = vec![1u64; size];
    let mut buf = vec![0u64; size];
    for (key, mult) in counts {
        buf.fill(0);
        buf[..key.len()].copy_from_slice(&key);
        ntt_u64(&mut buf, modulus, root, false);
        if mult == 1 {
            for (a, &b) in acc.iter_mut().zip(buf.iter()) {
                *a = mul_mod(*a, b, modulus);
            }
        } else {
            for (a, &b) in acc.iter_mut().zip(buf.iter()) {
                *a = mul_mod(*a, pow_mod(b, mult, modulus), modulus);
            }
        }
    }
    ntt_u64(&mut acc, modulus, root, true);
    acc.truncate(out_len);
    acc
}
