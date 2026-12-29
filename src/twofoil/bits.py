"""Bit-vector, XOR cipher, and linear-code helpers."""

from __future__ import annotations

from typing import Sequence

from twofoil.ir import Expr, choose, require, table


def bits(n: int, *, prefix: str = "b") -> list[Expr]:
    """Create `n` independent binary `{0, 1}` choices."""
    return [choose((0, 1), name=f"{prefix}_{i}") for i in range(n)]


def xor_all(xs: Sequence[Expr]) -> Expr:
    """Fold XOR across a sequence of bit expressions."""
    if not xs:
        raise ValueError("xor_all requires at least one expression")
    acc = xs[0]
    for x in xs[1:]:
        acc = acc ^ x
    return acc


def xor_vec(a: Sequence[Expr | int], b: Sequence[Expr | int]) -> list[Expr]:
    """Bitwise XOR of two equal-length bit vectors."""
    if len(a) != len(b):
        raise ValueError("xor_vec inputs must have equal length")
    return [x ^ y for x, y in zip(a, b)]


def to_int(bit_vec: Sequence[Expr], *, msb_first: bool = True) -> Expr:
    """Pack a bit vector into an integer expression."""
    if not bit_vec:
        raise ValueError("to_int requires at least one bit")
    seq = bit_vec if msb_first else list(reversed(bit_vec))
    acc = seq[0]
    for b in seq[1:]:
        acc = (acc << 1) | b
    return acc


def from_int(val: Expr, width: int, *, msb_first: bool = True) -> list[Expr]:
    """Unpack an integer expression into `width` bit expressions."""
    shifts = range(width - 1, -1, -1) if msb_first else range(width)
    return [(val >> s) & 1 for s in shifts]


def sbox(x: Expr, lut: Sequence[int], *, name: str = "sbox") -> Expr:
    """Apply a lookup-table S-box to an integer expression."""
    lut_t = tuple(lut)

    def _sbox_lookup(v: int) -> int:
        return lut_t[v]

    _sbox_lookup._twofoil_lut = lut_t  # type: ignore[attr-defined]
    return table(_sbox_lookup, x, name=name, domain_size=max(1, len(set(lut_t))))


def require_parity_checks(
    bit_vec: Sequence[Expr],
    parity_matrix: Sequence[Sequence[int]],
    syndrome: Sequence[int] | None = None,
) -> None:
    """Constrain `bit_vec` to satisfy H * x = syndrome (mod 2).

    Emits pure XOR `require` constraints that automatically trigger twofoil's
    ATG Appendix A (Lemma A.4) abelian coset elimination pass!
    """
    m = len(parity_matrix)
    syn = [0] * m if syndrome is None else list(syndrome)
    for row, target in zip(parity_matrix, syn):
        terms = [bit_vec[i] for i, coeff in enumerate(row) if coeff % 2 == 1]
        if not terms:
            require(target % 2 == 0)
        elif len(terms) == 1:
            require(terms[0] == (target % 2))
        else:
            require(xor_all(terms) == (target % 2))
