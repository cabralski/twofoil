"""Exact sparse factor algebra over arbitrary Twofoil semirings.

Provides `Factor(scope, entries)` supporting exact hash-join multiplication,
variable elimination (sum-out), restriction (conditioning), projection, and
scalar scaling over any Twofoil `Semiring[T]`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from twofoil.semirings import (
    ExactIntSemiring,
    FractionSemiring,
    ModPSemiring,
    Semiring,
)

T = TypeVar("T")


class FactorTooLargeError(RuntimeError):
    """Raised when a sparse factor join exceeds a configured entry budget."""

    def __init__(self, actual_entries: int, max_entries: int, scope: tuple[int, ...]) -> None:
        super().__init__(
            f"Factor over {len(scope)} variable(s) exceeded limit of {max_entries:,} entries "
            f"(reached {actual_entries:,})"
        )
        self.actual_entries = actual_entries
        self.max_entries = max_entries
        self.scope = scope


@dataclass(frozen=True)
class Factor(Generic[T]):
    """Sparse exact tensor / factor over a tuple of variable IDs `scope`.

    `entries` maps assignment tuples `key` (of length `len(scope)`) to nonzero
    semiring weights `T`. A scalar factor has `scope = ()` and `entries = {(): val}`
    (or `{}` for zero).
    """

    scope: tuple[int, ...]
    entries: dict[tuple[Any, ...], T]

    @classmethod
    def zero(cls) -> "Factor[T]":
        return cls((), {})

    @classmethod
    def one(cls, semiring: Semiring[T]) -> "Factor[T]":
        return cls((), {(): semiring.one})

    @classmethod
    def scalar(cls, value: T, semiring: Semiring[T]) -> "Factor[T]":
        if semiring.is_zero(value):
            return cls((), {})
        return cls((), {(): value})

    @classmethod
    def from_unary(
        cls,
        var: int,
        domain: Sequence[Any],
        weights: Sequence[Any] | None,
        semiring: Semiring[T],
    ) -> "Factor[T]":
        """Build a 1-variable sparse factor, merging duplicate domain values cleanly."""
        entries: dict[tuple[Any, ...], T] = {}
        add = semiring.add
        is_zero = semiring.is_zero
        if weights is None:
            one = semiring.one
            for val in domain:
                k = (val,)
                prev = entries.get(k)
                entries[k] = one if prev is None else add(prev, one)
        else:
            coerce = semiring.coerce
            for val, raw_w in zip(domain, weights):
                w = coerce(raw_w)
                if is_zero(w):
                    continue
                k = (val,)
                prev = entries.get(k)
                entries[k] = w if prev is None else add(prev, w)
        # Drop any exact cancellations (e.g. modular or signed weights)
        entries = {k: v for k, v in entries.items() if not is_zero(v)}
        return cls((var,), entries)

    @property
    def is_zero(self) -> bool:
        return not self.entries

    @property
    def support_size(self) -> int:
        return len(self.entries)

    @property
    def arity(self) -> int:
        return len(self.scope)

    def scalar_value(self, semiring: Semiring[T]) -> T:
        """Return the scalar value of a 0-arity factor."""
        if self.scope:
            raise ValueError(f"Expected scalar factor with empty scope, got scope={self.scope}")
        return self.entries.get((), semiring.zero)

    def scale(self, factor_val: T, semiring: Semiring[T]) -> "Factor[T]":
        """Multiply every entry in this factor by scalar `factor_val`."""
        if not self.entries or semiring.is_zero(factor_val):
            return Factor(self.scope, {})
        mul = semiring.mul
        is_zero = semiring.is_zero
        out: dict[tuple[Any, ...], T] = {}
        for k, v in self.entries.items():
            nv = mul(v, factor_val)
            if not is_zero(nv):
                out[k] = nv
        return Factor(self.scope, out)

    def align(self, new_scope: Sequence[int]) -> "Factor[T]":
        """Permute axes to match `new_scope` (must be a permutation of `self.scope`)."""
        target = tuple(new_scope)
        if target == self.scope:
            return self
        if len(target) != len(self.scope):
            raise ValueError(f"Cannot align scope {self.scope} to {target}")
        pos = {v: i for i, v in enumerate(self.scope)}
        try:
            perm = tuple(pos[v] for v in target)
        except KeyError as exc:
            raise ValueError(f"Scope mismatch: {self.scope} vs {target}") from exc
        if not self.entries:
            return Factor(target, {})
        if len(perm) == 1:
            return Factor(target, dict(self.entries))
        if len(perm) == 2:
            p0, p1 = perm
            return Factor(target, {(k[p0], k[p1]): v for k, v in self.entries.items()})
        return Factor(target, {tuple(k[i] for i in perm): v for k, v in self.entries.items()})

    def restrict(self, assignment: Mapping[int, Any], semiring: Semiring[T]) -> "Factor[T]":
        """Condition on fixed variable assignments, removing restricted vars from `scope`."""
        if not self.entries or not assignment:
            return self
        check_pairs: list[tuple[int, Any]] = []
        keep_indices: list[int] = []
        new_scope_list: list[int] = []
        for idx, var in enumerate(self.scope):
            if var in assignment:
                check_pairs.append((idx, assignment[var]))
            else:
                keep_indices.append(idx)
                new_scope_list.append(var)
        if not check_pairs:
            return self
        new_scope = tuple(new_scope_list)
        keep_t = tuple(keep_indices)
        out: dict[tuple[Any, ...], T] = {}
        if not keep_t:
            acc = semiring.zero
            add = semiring.add
            has_any = False
            for k, v in self.entries.items():
                if all(k[i] == val for i, val in check_pairs):
                    acc = v if not has_any else add(acc, v)
                    has_any = True
            if has_any and not semiring.is_zero(acc):
                out[()] = acc
            return Factor((), out)
        for k, v in self.entries.items():
            if all(k[i] == val for i, val in check_pairs):
                nk = tuple(k[i] for i in keep_t)
                out[nk] = v
        return Factor(new_scope, out)

    def eliminate(
        self,
        vars_to_sum: Iterable[int],
        semiring: Semiring[T],
    ) -> "Factor[T]":
        """Sum out every variable in `vars_to_sum` that appears in `self.scope`."""
        drop = set(vars_to_sum)
        if not drop:
            return self
        keep_indices: list[int] = []
        new_scope_list: list[int] = []
        for idx, var in enumerate(self.scope):
            if var not in drop:
                keep_indices.append(idx)
                new_scope_list.append(var)
        if len(new_scope_list) == len(self.scope):
            return self
        new_scope = tuple(new_scope_list)
        if not self.entries:
            return Factor(new_scope, {})

        is_int = isinstance(semiring, ExactIntSemiring)
        is_mod = isinstance(semiring, ModPSemiring)
        is_frac = isinstance(semiring, FractionSemiring)

        if not keep_indices:
            if is_int:
                total = sum(self.entries.values())  # type: ignore[arg-type]
                return Factor((), {(): total} if total != 0 else {})  # type: ignore[dict-item]
            if is_mod:
                mod = semiring.mod
                total_m = sum(self.entries.values()) % mod  # type: ignore[arg-type]
                return Factor((), {(): total_m} if total_m != 0 else {})  # type: ignore[dict-item]
            add = semiring.add
            it = iter(self.entries.values())
            acc = next(it)
            for v in it:
                acc = add(acc, v)
            return Factor((), {} if semiring.is_zero(acc) else {(): acc})

        keep_t = tuple(keep_indices)
        out: dict[tuple[Any, ...], Any] = {}
        k_len = len(keep_t)

        if is_int:
            if k_len == 1:
                i0 = keep_t[0]
                for k, v in self.entries.items():
                    nk = (k[i0],)
                    out[nk] = out.get(nk, 0) + v
            elif k_len == 2:
                i0, i1 = keep_t
                for k, v in self.entries.items():
                    nk = (k[i0], k[i1])
                    out[nk] = out.get(nk, 0) + v
            else:
                for k, v in self.entries.items():
                    nk = tuple(k[i] for i in keep_t)
                    out[nk] = out.get(nk, 0) + v
            out = {k: v for k, v in out.items() if v != 0}
            return Factor(new_scope, out)

        if is_mod:
            mod = semiring.mod
            if k_len == 1:
                i0 = keep_t[0]
                for k, v in self.entries.items():
                    nk = (k[i0],)
                    out[nk] = (out.get(nk, 0) + v) % mod
            elif k_len == 2:
                i0, i1 = keep_t
                for k, v in self.entries.items():
                    nk = (k[i0], k[i1])
                    out[nk] = (out.get(nk, 0) + v) % mod
            else:
                for k, v in self.entries.items():
                    nk = tuple(k[i] for i in keep_t)
                    out[nk] = (out.get(nk, 0) + v) % mod
            out = {k: v for k, v in out.items() if v != 0}
            return Factor(new_scope, out)

        if is_frac:
            if k_len == 1:
                i0 = keep_t[0]
                for k, v in self.entries.items():
                    nk = (k[i0],)
                    prev = out.get(nk)
                    out[nk] = v if prev is None else prev + v
            else:
                for k, v in self.entries.items():
                    nk = tuple(k[i] for i in keep_t)
                    prev = out.get(nk)
                    out[nk] = v if prev is None else prev + v
            out = {k: v for k, v in out.items() if v != 0}
            return Factor(new_scope, out)

        add = semiring.add
        is_zero = semiring.is_zero
        for k, v in self.entries.items():
            nk = tuple(k[i] for i in keep_t)
            prev = out.get(nk)
            out[nk] = v if prev is None else add(prev, v)
        out = {k: v for k, v in out.items() if not is_zero(v)}
        return Factor(new_scope, out)

    def project(
        self,
        keep_vars: Sequence[int],
        semiring: Semiring[T],
    ) -> "Factor[T]":
        """Sum out all variables not in `keep_vars` and align to `keep_vars` order."""
        keep_set = set(keep_vars)
        drop = [v for v in self.scope if v not in keep_set]
        reduced = self.eliminate(drop, semiring) if drop else self
        ordered_keep = tuple(v for v in keep_vars if v in reduced.scope)
        return reduced.align(ordered_keep)

    def multiply(
        self,
        other: "Factor[T]",
        semiring: Semiring[T],
        *,
        max_entries: int | None = None,
    ) -> "Factor[T]":
        """Exact sparse hash-join product of `self` and `other` over `semiring`."""
        if not self.entries or not other.entries:
            out_scope = self.scope + tuple(v for v in other.scope if v not in self.scope)
            return Factor(out_scope, {})

        if not self.scope:
            return other.scale(self.entries[()], semiring)
        if not other.scope:
            return self.scale(other.entries[()], semiring)

        is_int = isinstance(semiring, ExactIntSemiring)
        is_mod = isinstance(semiring, ModPSemiring)
        is_frac = isinstance(semiring, FractionSemiring)
        mul = semiring.mul
        is_zero = semiring.is_zero

        # Fast path: identical scopes -> pointwise intersection
        if self.scope == other.scope:
            a_ent = self.entries
            b_ent = other.entries
            if len(a_ent) > len(b_ent):
                a_ent, b_ent = b_ent, a_ent
            out: dict[tuple[Any, ...], Any] = {}
            if is_int:
                for k, va in a_ent.items():
                    vb = b_ent.get(k)
                    if vb is not None:
                        nv = va * vb
                        if nv != 0:
                            out[k] = nv
            elif is_mod:
                mod = semiring.mod
                for k, va in a_ent.items():
                    vb = b_ent.get(k)
                    if vb is not None:
                        nv = (va * vb) % mod
                        if nv != 0:
                            out[k] = nv
            elif is_frac:
                for k, va in a_ent.items():
                    vb = b_ent.get(k)
                    if vb is not None:
                        nv = va * vb
                        if nv != 0:
                            out[k] = nv
            else:
                for k, va in a_ent.items():
                    vb = b_ent.get(k)
                    if vb is not None:
                        nv = mul(va, vb)
                        if not is_zero(nv):
                            out[k] = nv
            return Factor(self.scope, out)

        other_pos = {v: i for i, v in enumerate(other.scope)}
        shared_self_idx: list[int] = []
        shared_other_idx: list[int] = []
        for i, v in enumerate(self.scope):
            j = other_pos.get(v)
            if j is not None:
                shared_self_idx.append(i)
                shared_other_idx.append(j)
        shared_set = {self.scope[i] for i in shared_self_idx}
        other_extra_idx = tuple(j for j, v in enumerate(other.scope) if v not in shared_set)
        out_scope = self.scope + tuple(other.scope[j] for j in other_extra_idx)

        # Case 1: Disjoint scopes -> Cartesian product
        if not shared_self_idx:
            if max_entries is not None and len(self.entries) * len(other.entries) > max_entries:
                raise FactorTooLargeError(len(self.entries) * len(other.entries), max_entries, out_scope)
            out = {}
            if is_int:
                for ka, va in self.entries.items():
                    for kb, vb in other.entries.items():
                        nv = va * vb
                        if nv != 0:
                            out[ka + kb] = nv
            elif is_mod:
                mod = semiring.mod
                for ka, va in self.entries.items():
                    for kb, vb in other.entries.items():
                        nv = (va * vb) % mod
                        if nv != 0:
                            out[ka + kb] = nv
            elif is_frac:
                for ka, va in self.entries.items():
                    for kb, vb in other.entries.items():
                        nv = va * vb
                        if nv != 0:
                            out[ka + kb] = nv
            else:
                for ka, va in self.entries.items():
                    for kb, vb in other.entries.items():
                        nv = mul(va, vb)
                        if not is_zero(nv):
                            out[ka + kb] = nv
            return Factor(out_scope, out)

        # Case 2: Subset join where other.scope <= self.scope
        if not other_extra_idx:
            # Align shared_self_idx to match other.scope order!
            self_pos = {v: i for i, v in enumerate(self.scope)}
            lookup_idx = tuple(self_pos[v] for v in other.scope)
            b_ent = other.entries
            out = {}
            l_len = len(lookup_idx)
            if is_int:
                if l_len == 1:
                    i0 = lookup_idx[0]
                    for ka, va in self.entries.items():
                        vb = b_ent.get((ka[i0],))
                        if vb is not None:
                            nv = va * vb
                            if nv != 0:
                                out[ka] = nv
                else:
                    for ka, va in self.entries.items():
                        vb = b_ent.get(tuple(ka[i] for i in lookup_idx))
                        if vb is not None:
                            nv = va * vb
                            if nv != 0:
                                out[ka] = nv
            elif is_mod:
                mod = semiring.mod
                for ka, va in self.entries.items():
                    vb = b_ent.get(tuple(ka[i] for i in lookup_idx))
                    if vb is not None:
                        nv = (va * vb) % mod
                        if nv != 0:
                            out[ka] = nv
            else:
                for ka, va in self.entries.items():
                    vb = b_ent.get(tuple(ka[i] for i in lookup_idx))
                    if vb is not None:
                        nv = mul(va, vb)
                        if not is_zero(nv):
                            out[ka] = nv
            return Factor(self.scope, out)

        # Case 3: General hash join on shared variables
        s_self = tuple(shared_self_idx)
        s_other = tuple(shared_other_idx)
        s_len = len(s_self)
        e_len = len(other_extra_idx)

        # Build hash index on `other` keyed by shared tuple
        bucket: dict[tuple[Any, ...], list[tuple[tuple[Any, ...], Any]]] = {}
        if s_len == 1 and e_len == 1:
            so0 = s_other[0]
            eo0 = other_extra_idx[0]
            for kb, vb in other.entries.items():
                sk = (kb[so0],)
                lst = bucket.get(sk)
                if lst is None:
                    bucket[sk] = [((kb[eo0],), vb)]
                else:
                    lst.append(((kb[eo0],), vb))
        else:
            for kb, vb in other.entries.items():
                sk = tuple(kb[j] for j in s_other)
                ek = tuple(kb[j] for j in other_extra_idx)
                lst = bucket.get(sk)
                if lst is None:
                    bucket[sk] = [(ek, vb)]
                else:
                    lst.append((ek, vb))

        out = {}
        if is_int:
            if s_len == 1:
                ss0 = s_self[0]
                for ka, va in self.entries.items():
                    matches = bucket.get((ka[ss0],))
                    if matches is None:
                        continue
                    for ek, vb in matches:
                        nv = va * vb
                        if nv != 0:
                            out[ka + ek] = nv
                    if max_entries is not None and len(out) > max_entries:
                        raise FactorTooLargeError(len(out), max_entries, out_scope)
            else:
                for ka, va in self.entries.items():
                    matches = bucket.get(tuple(ka[i] for i in s_self))
                    if matches is None:
                        continue
                    for ek, vb in matches:
                        nv = va * vb
                        if nv != 0:
                            out[ka + ek] = nv
                    if max_entries is not None and len(out) > max_entries:
                        raise FactorTooLargeError(len(out), max_entries, out_scope)
        elif is_mod:
            mod = semiring.mod
            for ka, va in self.entries.items():
                matches = bucket.get(tuple(ka[i] for i in s_self))
                if matches is None:
                    continue
                for ek, vb in matches:
                    nv = (va * vb) % mod
                    if nv != 0:
                        out[ka + ek] = nv
                if max_entries is not None and len(out) > max_entries:
                    raise FactorTooLargeError(len(out), max_entries, out_scope)
        else:
            for ka, va in self.entries.items():
                matches = bucket.get(tuple(ka[i] for i in s_self))
                if matches is None:
                    continue
                for ek, vb in matches:
                    nv = mul(va, vb)
                    if not is_zero(nv):
                        out[ka + ek] = nv
                if max_entries is not None and len(out) > max_entries:
                    raise FactorTooLargeError(len(out), max_entries, out_scope)
        return Factor(out_scope, out)


def multiply_factors(
    factors: Sequence[Factor[T]],
    semiring: Semiring[T],
    *,
    max_entries: int | None = None,
) -> Factor[T]:
    """Multiply a sequence of sparse factors in greedy minimum-expansion order."""
    if not factors:
        return Factor.one(semiring)
    scalar_acc = semiring.one
    active: list[Factor[T]] = []
    for f in factors:
        if f.is_zero:
            return Factor.zero()
        if not f.scope:
            scalar_acc = semiring.mul(scalar_acc, f.entries[()])
            if semiring.is_zero(scalar_acc):
                return Factor.zero()
        else:
            active.append(f)
    if not active:
        return Factor.scalar(scalar_acc, semiring)

    # Greedy pairwise join minimizing estimated output scope size & entry count
    while len(active) > 1:
        best_pair = (0, 1)
        best_key: tuple[int, int, int] | None = None
        n = len(active)
        if n <= 16:
            scopes = [set(f.scope) for f in active]
            for i in range(n):
                si = scopes[i]
                li = active[i].support_size
                for j in range(i + 1, n):
                    sj = scopes[j]
                    lj = active[j].support_size
                    union_sz = len(si | sj)
                    shared_sz = len(si) + len(sj) - union_sz
                    # Prefer subset joins (union == max(|si|, |sj|)), then smallest union, then smallest product
                    is_subset = 0 if union_sz == max(len(si), len(sj)) else 1
                    est = li * lj if shared_sz == 0 else max(li, lj)
                    key = (is_subset, union_sz, est)
                    if best_key is None or key < best_key:
                        best_key = key
                        best_pair = (i, j)
        else:
            # For many factors, pick two smallest by (arity, support_size)
            ranked = sorted(range(n), key=lambda idx: (active[idx].arity, active[idx].support_size))
            best_pair = (ranked[0], ranked[1])
        i, j = best_pair
        fi = active[i]
        fj = active[j]
        # Keep larger index pop first
        if i < j:
            active.pop(j)
            active.pop(i)
        else:
            active.pop(i)
            active.pop(j)
        prod = fi.multiply(fj, semiring, max_entries=max_entries)
        if prod.is_zero:
            return Factor.zero()
        active.append(prod)

    res = active[0]
    if scalar_acc != semiring.one:
        res = res.scale(scalar_acc, semiring)
    return res
