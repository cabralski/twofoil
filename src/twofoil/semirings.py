"""Pluggable semiring backends for twofoil.

Every query in twofoil (exact counts, mod-p parity, exact distributions,
generating functions, exact higher moments via dual numbers, and tropical /
expectimax optimization) runs the same frontier-DP engine over a semiring.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Generic, Mapping, Protocol, TypeVar

T = TypeVar("T")


class Semiring(Protocol[T]):
    """Minimal commutative semiring interface."""

    @property
    def zero(self) -> T: ...

    @property
    def one(self) -> T: ...

    def add(self, a: T, b: T) -> T: ...

    def mul(self, a: T, b: T) -> T: ...

    def is_zero(self, a: T) -> bool: ...

    def coerce(self, value: Any) -> T: ...


class ExactIntSemiring:
    """Arbitrary-precision exact integer counting semiring (Z, +, *)."""

    zero = 0
    one = 1

    def add(self, a: int, b: int) -> int:
        return a + b

    def mul(self, a: int, b: int) -> int:
        return a * b

    def is_zero(self, a: int) -> bool:
        return a == 0

    def coerce(self, value: Any) -> int:
        return int(value)


class FractionSemiring:
    """Exact rational semiring (Q, +, *) for exact probabilities."""

    zero = Fraction(0)
    one = Fraction(1)

    def add(self, a: Fraction, b: Fraction) -> Fraction:
        return a + b

    def mul(self, a: Fraction, b: Fraction) -> Fraction:
        return a * b

    def is_zero(self, a: Fraction) -> bool:
        return a == 0

    def coerce(self, value: Any) -> Fraction:
        if isinstance(value, Fraction):
            return value
        if isinstance(value, float):
            return Fraction(str(value))
        return Fraction(value)


class FloatSemiring:
    """Standard floating-point semiring (R, +, *)."""

    zero = 0.0
    one = 1.0

    def add(self, a: float, b: float) -> float:
        return a + b

    def mul(self, a: float, b: float) -> float:
        return a * b

    def is_zero(self, a: float) -> bool:
        return a == 0.0

    def coerce(self, value: Any) -> float:
        return float(value)


class ProbabilitySemiring(FractionSemiring):
    """Rational path masses used by probability and sampling queries."""

    def coerce(self, value: Any) -> Fraction:
        mass = super().coerce(value)
        if mass < 0:
            raise ValueError("Probability weights must be nonnegative")
        return mass


@dataclass(frozen=True)
class ModPSemiring:
    """Finite-field / modular semiring (Z/pZ, +, *).

    Used both for CRT reconstruction over NTT-friendly primes and for direct
    mod-p queries where modular rank collapse can simplify contractions.
    """

    mod: int

    @property
    def zero(self) -> int:
        return 0

    @property
    def one(self) -> int:
        return 1 % self.mod

    def add(self, a: int, b: int) -> int:
        return (a + b) % self.mod

    def mul(self, a: int, b: int) -> int:
        return (a * b) % self.mod

    def is_zero(self, a: int) -> bool:
        return (a % self.mod) == 0

    def coerce(self, value: Any) -> int:
        if isinstance(value, float):
            value = Fraction(str(value))
        if isinstance(value, Fraction):
            return (value.numerator * pow(value.denominator, -1, self.mod)) % self.mod
        return int(value) % self.mod


@dataclass(frozen=True)
class Poly:
    """Exact sparse multivariate polynomial over integers or rationals.

    Monomials are stored as sorted tuples of `(var_name, exponent)` with `exponent > 0`.
    """

    terms: dict[tuple[tuple[str, int], ...], int | Fraction]

    @classmethod
    def constant(cls, c: int | Fraction) -> "Poly":
        if c == 0:
            return cls({})
        return cls({(): c})

    @classmethod
    def var(cls, name: str, power: int = 1) -> "Poly":
        if power == 0:
            return cls.constant(1)
        return cls({((name, power),): 1})

    @property
    def is_zero(self) -> bool:
        return len(self.terms) == 0

    @property
    def variables(self) -> tuple[str, ...]:
        vs: set[str] = set()
        for mon in self.terms:
            for name, _ in mon:
                vs.add(name)
        return tuple(sorted(vs))

    def coeff(self, **powers: int) -> int | Fraction:
        key = tuple(sorted((k, v) for k, v in powers.items() if v != 0))
        return self.terms.get(key, 0)

    def degree(self, var: str | None = None) -> int:
        if not self.terms:
            return -1
        if var is None:
            return max(sum(e for _, e in mon) for mon in self.terms)
        return max((dict(mon).get(var, 0) for mon in self.terms), default=0)

    def eval(self, values: Mapping[str, Any]) -> Any:
        total: Any = 0
        for mon, c in self.terms.items():
            term = c
            for name, exp in mon:
                term = term * (values[name] ** exp)
            total = total + term
        return total

    def __add__(self, other: "Poly | int | Fraction") -> "Poly":
        if not isinstance(other, Poly):
            other = Poly.constant(other)
        out = dict(self.terms)
        for mon, c in other.terms.items():
            nv = out.get(mon, 0) + c
            if nv == 0:
                out.pop(mon, None)
            else:
                out[mon] = nv
        return Poly(out)

    def __radd__(self, other: int | Fraction) -> "Poly":
        return self.__add__(other)

    def __mul__(self, other: "Poly | int | Fraction") -> "Poly":
        if not isinstance(other, Poly):
            other = Poly.constant(other)
        if not self.terms or not other.terms:
            return Poly({})
        out: dict[tuple[tuple[str, int], ...], int | Fraction] = {}
        for m1, c1 in self.terms.items():
            for m2, c2 in other.terms.items():
                merged = _mul_monomials(m1, m2)
                nv = out.get(merged, 0) + c1 * c2
                if nv == 0:
                    out.pop(merged, None)
                else:
                    out[merged] = nv
        return Poly(out)

    def __rmul__(self, other: int | Fraction) -> "Poly":
        return self.__mul__(other)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Poly):
            return self.terms == other.terms
        if isinstance(other, (int, Fraction)):
            return self.terms == Poly.constant(other).terms
        return NotImplemented

    def __hash__(self) -> int:
        return hash(tuple(sorted(self.terms.items())))

    def __repr__(self) -> str:
        if not self.terms:
            return "0"
        # Sort by total degree then lexicographically
        ordered = sorted(
            self.terms.items(),
            key=lambda kv: (sum(e for _, e in kv[0]), kv[0]),
        )
        parts: list[str] = []
        for mon, c in ordered:
            mon_str = "*".join(f"{v}^{e}" if e > 1 else v for v, e in mon)
            if not mon_str:
                parts.append(str(c))
            elif c == 1:
                parts.append(mon_str)
            elif c == -1:
                parts.append(f"-{mon_str}")
            else:
                parts.append(f"{c}*{mon_str}")
        return " + ".join(parts).replace(" + -", " - ")


def _mul_monomials(
    m1: tuple[tuple[str, int], ...],
    m2: tuple[tuple[str, int], ...],
) -> tuple[tuple[str, int], ...]:
    if not m1:
        return m2
    if not m2:
        return m1
    acc = dict(m1)
    for k, e in m2:
        acc[k] = acc.get(k, 0) + e
    return tuple(sorted(acc.items()))


class PolySemiring:
    """Multivariate polynomial semiring for exact generating functions."""

    def __init__(self, exact_rational: bool = False) -> None:
        self.exact_rational = exact_rational
        self._zero = Poly({})
        self._one = Poly.constant(Fraction(1) if exact_rational else 1)

    @property
    def zero(self) -> Poly:
        return self._zero

    @property
    def one(self) -> Poly:
        return self._one

    def add(self, a: Poly, b: Poly) -> Poly:
        return a + b

    def mul(self, a: Poly, b: Poly) -> Poly:
        return a * b

    def is_zero(self, a: Poly) -> bool:
        return a.is_zero

    def coerce(self, value: Any) -> Poly:
        if isinstance(value, Poly):
            return value
        if isinstance(value, str):
            return Poly.var(value)
        if self.exact_rational:
            return Poly.constant(Fraction(str(value)) if isinstance(value, float) else Fraction(value))
        if isinstance(value, Fraction):
            return Poly.constant(value)
        if isinstance(value, float):
            return Poly.constant(Fraction(str(value)))
        return Poly.constant(int(value))


@dataclass(frozen=True)
class Dual:
    """Truncated Taylor / dual-number element in R[eps] / (eps^(order+1)).

    Used both for exact higher moments (exp(eps * X) in a single pass) and
    exact border-rank / Laurent-family degenerations (ATG Section 16.1).
    """

    coeffs: tuple[Fraction, ...]

    @classmethod
    def constant(cls, c: int | Fraction | float, order: int) -> "Dual":
        fc = c if isinstance(c, Fraction) else Fraction(str(c)) if isinstance(c, float) else Fraction(c)
        return cls((fc,) + (Fraction(0),) * order)

    @classmethod
    def exp_linear(cls, x: int | Fraction | float, order: int) -> "Dual":
        """Compute exp(eps * x) mod eps^(order + 1) = sum_{k=0..order} (x^k / k!) eps^k."""
        fx = x if isinstance(x, Fraction) else Fraction(str(x)) if isinstance(x, float) else Fraction(x)
        cs = [Fraction(1)]
        term = Fraction(1)
        for k in range(1, order + 1):
            term = term * fx / k
            cs.append(term)
        return cls(tuple(cs))

    def __add__(self, other: "Dual") -> "Dual":
        return Dual(tuple(a + b for a, b in zip(self.coeffs, other.coeffs)))

    def __mul__(self, other: "Dual") -> "Dual":
        n = len(self.coeffs)
        out = [Fraction(0)] * n
        for i, ai in enumerate(self.coeffs):
            if ai == 0:
                continue
            for j in range(n - i):
                bj = other.coeffs[j]
                if bj != 0:
                    out[i + j] += ai * bj
        return Dual(tuple(out))

    @property
    def is_zero(self) -> bool:
        return all(c == 0 for c in self.coeffs)


@dataclass(frozen=True)
class DualSemiring:
    """Truncated power-series semiring Q[eps]/(eps^(order+1))."""

    order: int
    nonnegative_weights: bool = False

    @property
    def zero(self) -> Dual:
        return Dual((Fraction(0),) * (self.order + 1))

    @property
    def one(self) -> Dual:
        return Dual.constant(1, self.order)

    def add(self, a: Dual, b: Dual) -> Dual:
        return a + b

    def mul(self, a: Dual, b: Dual) -> Dual:
        return a * b

    def is_zero(self, a: Dual) -> bool:
        return a.is_zero

    def coerce(self, value: Any) -> Dual:
        if isinstance(value, Dual):
            return value
        d = Dual.constant(value, self.order)
        if self.nonnegative_weights and d.coeffs[0] < 0:
            raise ValueError("Probability weights must be nonnegative")
        return d


@dataclass(frozen=True)
class BivariateDual:
    """First-order bivariate dual element in Q[eps1, eps2] / (eps1^2, eps2^2).

    Represents `c0 + c1*eps1 + c2*eps2 + c12*eps1*eps2`, enabling exact
    single-pass E[X], E[Y], E[X*Y], and Cov(X, Y) without materializing
    the joint distribution.
    """

    c0: Fraction
    c1: Fraction
    c2: Fraction
    c12: Fraction

    @classmethod
    def constant(cls, c: int | Fraction | float) -> "BivariateDual":
        fc = c if isinstance(c, Fraction) else Fraction(str(c)) if isinstance(c, float) else Fraction(c)
        z = Fraction(0)
        return cls(fc, z, z, z)

    @classmethod
    def factor_x(cls, x: int | Fraction | float) -> "BivariateDual":
        """Factor `1 + x * eps1`."""
        fx = x if isinstance(x, Fraction) else Fraction(str(x)) if isinstance(x, float) else Fraction(x)
        z = Fraction(0)
        return cls(Fraction(1), fx, z, z)

    @classmethod
    def factor_y(cls, y: int | Fraction | float) -> "BivariateDual":
        """Factor `1 + y * eps2`."""
        fy = y if isinstance(y, Fraction) else Fraction(str(y)) if isinstance(y, float) else Fraction(y)
        z = Fraction(0)
        return cls(Fraction(1), z, fy, z)

    @classmethod
    def factor_xy(cls, x: int | Fraction | float, y: int | Fraction | float) -> "BivariateDual":
        """Factor `(1 + x * eps1)(1 + y * eps2) = 1 + x*eps1 + y*eps2 + (x*y)*eps1*eps2`."""
        fx = x if isinstance(x, Fraction) else Fraction(str(x)) if isinstance(x, float) else Fraction(x)
        fy = y if isinstance(y, Fraction) else Fraction(str(y)) if isinstance(y, float) else Fraction(y)
        return cls(Fraction(1), fx, fy, fx * fy)

    def __add__(self, other: "BivariateDual") -> "BivariateDual":
        return BivariateDual(
            self.c0 + other.c0,
            self.c1 + other.c1,
            self.c2 + other.c2,
            self.c12 + other.c12,
        )

    def __mul__(self, other: "BivariateDual") -> "BivariateDual":
        return BivariateDual(
            self.c0 * other.c0,
            self.c0 * other.c1 + self.c1 * other.c0,
            self.c0 * other.c2 + self.c2 * other.c0,
            self.c0 * other.c12 + self.c1 * other.c2 + self.c2 * other.c1 + self.c12 * other.c0,
        )

    @property
    def is_zero(self) -> bool:
        return self.c0 == 0 and self.c1 == 0 and self.c2 == 0 and self.c12 == 0


@dataclass(frozen=True)
class BivariateDualSemiring:
    """Exact bivariate dual semiring Q[eps1, eps2] / (eps1^2, eps2^2)."""

    nonnegative_weights: bool = False

    @property
    def zero(self) -> BivariateDual:
        z = Fraction(0)
        return BivariateDual(z, z, z, z)

    @property
    def one(self) -> BivariateDual:
        z = Fraction(0)
        return BivariateDual(Fraction(1), z, z, z)

    def add(self, a: BivariateDual, b: BivariateDual) -> BivariateDual:
        return a + b

    def mul(self, a: BivariateDual, b: BivariateDual) -> BivariateDual:
        return a * b

    def is_zero(self, a: BivariateDual) -> bool:
        return a.is_zero

    def coerce(self, value: Any) -> BivariateDual:
        if isinstance(value, BivariateDual):
            return value
        d = BivariateDual.constant(value)
        if self.nonnegative_weights and d.c0 < 0:
            raise ValueError("Probability weights must be nonnegative")
        return d


@dataclass(frozen=True)
class ModDual:
    """Truncated dual / Taylor polynomial over F_p[eps]/(eps^(order+1)).

    Enables exact, cancellation-free border-rank contractions (ATG Section 16.1).
    """

    coeffs: tuple[int, ...]
    mod: int

    def __add__(self, other: "ModDual") -> "ModDual":
        p = self.mod
        return ModDual(tuple((a + b) % p for a, b in zip(self.coeffs, other.coeffs)), p)

    def __mul__(self, other: "ModDual") -> "ModDual":
        p = self.mod
        n = len(self.coeffs)
        out = [0] * n
        for i, ai in enumerate(self.coeffs):
            if ai == 0:
                continue
            for j in range(n - i):
                out[i + j] = (out[i + j] + ai * other.coeffs[j]) % p
        return ModDual(tuple(out), p)

    @property
    def is_zero(self) -> bool:
        return all(c == 0 for c in self.coeffs)


@dataclass(frozen=True)
class ModDualSemiring:
    """Exact modular truncated-series semiring F_p[eps]/(eps^(order+1))."""

    mod: int
    order: int

    @property
    def zero(self) -> ModDual:
        return ModDual((0,) * (self.order + 1), self.mod)

    @property
    def one(self) -> ModDual:
        return ModDual((1 % self.mod,) + (0,) * self.order, self.mod)

    def add(self, a: ModDual, b: ModDual) -> ModDual:
        return a + b

    def mul(self, a: ModDual, b: ModDual) -> ModDual:
        return a * b

    def is_zero(self, a: ModDual) -> bool:
        return a.is_zero

    def coerce(self, value: Any) -> ModDual:
        if isinstance(value, ModDual):
            return value
        return ModDual((int(value) % self.mod,) + (0,) * self.order, self.mod)
