"""ATG-inspired compiler: DCE, abelian coset elimination, geometric sweep, liveness & bypass wires."""

from __future__ import annotations

import heapq
import math
import operator
import sys
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import reduce
from itertools import pairwise, zip_longest
from typing import Any

from twofoil.abelian import abelian_trellis_order, successive_digits
from twofoil.gaussian import gaussian_sweep_order
from twofoil.geometry import (
    Point2D,
    SlicingCandidate,
    SweepLayout,
    _cut_profile,
    geometric_sweep_order,
    greedy_frontier_order,
    log2_sum_exp2,
    min_fill_order,
    refine_order_local,
    select_slicing_variables,
)
from twofoil.ir import Node, TracedProgram
from twofoil.optimizer import optimize_linear_order
from twofoil.semirings import Poly

VALID_PLANNERS = (
    "auto",
    "trace",
    "none",
    "geometric",
    "gaussian",
    "greedy",
    "min_fill",
    "light",
    "heavy",
)

VALID_BACKENDS = (
    "auto",
    "frontier",
    "tree",
    "factored",
    "native",
    "dense",
    "circuit",
)


@dataclass(frozen=True)
class Step:
    """Single compiled frontier-DP step."""

    kind: str  # "CONST", "CHOOSE", "DECIDE", "OP", "REQUIRE", "WEIGHT"
    nid: int
    node: Node
    live_in: tuple[int, ...]
    live_out: tuple[int, ...]
    drop_after: tuple[int, ...]
    # Map from live_in nid -> index in frontier key tuple
    in_index: dict[int, int]
    # Tuple of indices to keep when projecting from (live_in + [nid]) -> live_out
    keep_indices: tuple[int, ...]


@dataclass(frozen=True)
class BypassWire:
    """Variable carried untouched across a multi-step phase (ATG Section 17)."""

    nid: int
    name: str | None
    start_step: int
    end_step: int
    skipped_branches: int


@dataclass(frozen=True)
class PlannerCandidate:
    """Simulated schedule cost metrics for one candidate variable-ordering planner."""

    name: str
    peak_cut_bits: float
    total_work_bits: float
    total_bit_rent: float
    peak_live_vars: int
    num_steps: int
    selected: bool = False


@dataclass(frozen=True)
class BackendCandidate:
    """Side-by-side exact backend comparison entry (frontier DP vs tree vs factored)."""

    name: str
    peak_width_bits: float
    total_work_bits: float
    estimated_states: float
    estimated_memory_mb: float
    details: str = ""
    selected: bool = False


@dataclass(frozen=True)
class NttSubdagFold:
    """Independent additive or XOR sub-DAG collapsed via NTT / WHT."""

    kind: str  # "ADD" or "XOR"
    root_nid: int
    choice_nids: tuple[int, ...]
    arrays: tuple[tuple[int, ...], ...]
    const_offset: int
    prior_product: int
    total_mass_bound: int
    out_span: int
    has_unary_filters: bool = False


@dataclass(frozen=True)
class CompiledPlan:
    """Compiled frontier-DP schedule and ATG diagnostic metrics."""

    program_name: str
    nodes: tuple[Node, ...]
    steps: tuple[Step, ...]
    output_nid: int | None
    output_structure: Any
    keep_output: bool
    # ATG diagnostics
    peak_live_vars: int
    peak_cut_bits: float
    perimeter_lower_bound: float
    sweep_angle: float
    positions_2d: dict[int, Point2D]
    eliminated_abelian_vars: tuple[int, ...]
    bypass_wires: tuple[BypassWire, ...]
    has_decisions: bool
    max_possible_paths: int
    ntt_fastpath: tuple[str, int, tuple[int, ...]] | None = None
    # If not None: ("ADD" or "XOR", target_nid, choice_nids)
    ntt_folds: tuple[NttSubdagFold, ...] = ()
    unconstrained_cut_bits: float = 0.0
    # Prior factors for uniform choices that no longer have a CHOOSE step.
    eliminated_uniform_domain_sizes: tuple[int, ...] = ()
    # Work-aware schedule cost & planner comparison diagnostics (v0.2)
    total_work_bits: float = 0.0
    total_bit_rent: float = 0.0
    planning_time_s: float = 0.0
    selected_planner: str = "trace"
    candidate_plans: tuple[PlannerCandidate, ...] = ()
    # Hooked ATG diagnostics: Cauchy-Crofton cut estimate, perimeter slicing, abelian trellis
    geometric_cut_bits: float = 0.0
    slicing_candidates: tuple[SlicingCandidate, ...] = ()
    abelian_blocks: int = 0
    abelian_peak_cut_rank: int = 1
    # Phase 2 unified backend selection & preprocessing diagnostics (v0.8 - v1.0)
    selected_backend: str = "frontier"
    backend_candidates: tuple[BackendCandidate, ...] = ()
    tree_plan: Any = None
    preprocess_summary: str = ""
    preprocess_unsat: bool = False
    preprocess_prior_ratio: Fraction = Fraction(1)
    preprocess_components: int = 1

    def peak_bottleneck_nids(self, limit: int | None = None) -> tuple[int, ...]:
        """Return node IDs live at the first peak frontier step."""
        if not self.peak_live_vars or not self.steps:
            return ()
        live: tuple[int, ...] = ()
        for step in self.steps:
            writes = step.kind in ("CHOOSE", "DECIDE", "NTT_FOLD", "OP")
            cand = step.live_in + ((step.nid,) if writes and step.nid not in step.in_index else ())
            if len(cand) == self.peak_live_vars:
                live = cand
                break
        if limit is not None:
            live = live[:limit]
        return live

    def peak_bottleneck_vars(self, limit: int | None = None) -> tuple[str, ...]:
        """Return variable labels live at the first peak frontier step."""
        live = self.peak_bottleneck_nids(limit=limit)
        return tuple(
            self.nodes[i].name or f"{self.nodes[i].op.lower()}#{i}"
            for i in live
        )

    def estimate_bytes_per_state(self, *, semiring_kind: str = "int", double_buffered: bool = True) -> int:
        """Estimate bytes per state for the selected frontier implementation."""
        value_bits = float(max(64, int(self.max_possible_paths).bit_length()))
        return estimate_frontier_bytes_per_state(
            self.peak_live_vars,
            semiring_kind=semiring_kind,
            value_bits=value_bits,
            double_buffered=double_buffered,
            native=self.selected_backend == "native",
        )

    def estimate_memory_mb(
        self,
        states: int | None = None,
        *,
        semiring_kind: str = "int",
        double_buffered: bool = True,
    ) -> float:
        """Estimate frontier RAM in MiB for `states` (or estimated peak cut states)."""
        if states is None:
            est_states = 2.0 ** min(max(0.0, self.peak_cut_bits), 60.0)
        else:
            est_states = float(max(0, states))
        bps = self.estimate_bytes_per_state(semiring_kind=semiring_kind, double_buffered=double_buffered)
        return (est_states * bps) / (1024.0 * 1024.0)

    def estimate_states_for_memory(
        self,
        memory_budget_mb: float,
        *,
        semiring_kind: str = "int",
        double_buffered: bool = True,
    ) -> int:
        """Estimate maximum frontier states that fit within `memory_budget_mb` MB."""
        bytes_per_state = self.estimate_bytes_per_state(
            semiring_kind=semiring_kind,
            double_buffered=double_buffered,
        )
        return max(1, int((memory_budget_mb * 1024.0 * 1024.0) // bytes_per_state))

    def format_candidate_comparison(self, *, limit: int = 8) -> list[str]:
        """Format evaluated candidate planners sorted by work-aware schedule cost."""
        if len(self.candidate_plans) <= 1:
            return []
        lines = ["  candidate planners (peak / work / rent bits, live vars):"]
        for cand in self.candidate_plans[:limit]:
            marker = "*" if cand.selected else " "
            lines.append(
                f"    {marker} {cand.name}: {cand.peak_cut_bits:.2f} / "
                f"{cand.total_work_bits:.2f} / {cand.total_bit_rent:.2f} "
                f"({cand.peak_live_vars} vars, {cand.num_steps} steps)"
            )
        if len(self.candidate_plans) > limit:
            lines.append(f"      … +{len(self.candidate_plans) - limit} more candidates")
        return lines

    def format_backend_comparison(self) -> list[str]:
        """Format side-by-side backend comparison (frontier DP vs tree vs factored)."""
        if len(self.backend_candidates) <= 1:
            return []
        lines = ["  candidate backends (peak / work bits, est RAM):"]
        for bc in self.backend_candidates:
            marker = "*" if bc.selected else " "
            detail = f" — {bc.details}" if bc.details else ""
            lines.append(
                f"    {marker} {bc.name}: {bc.peak_width_bits:.2f} / "
                f"{bc.total_work_bits:.2f} bits (~{bc.estimated_memory_mb:.2f} MiB){detail}"
            )
        return lines

    def summary(self, *, compare_planners: bool = True) -> str:
        lines = [
            f"Twofoil Plan: {self.program_name}",
            f"  backend: {self.selected_backend} (planner={self.selected_planner}, {self.planning_time_s * 1000:.2f} ms)",
            f"  steps: {len(self.steps)} (decisions={self.has_decisions})",
            f"  raw paths: ~{self.max_possible_paths:,}" if self.max_possible_paths < 10**18 else f"  raw paths: ~10^{math.log10(max(1, self.max_possible_paths)):.1f}",
            f"  peak live frontier vars: {self.peak_live_vars}",
            f"  peak cut width (est): {self.peak_cut_bits:.2f} bits (work {self.total_work_bits:.2f} bits, rent {self.total_bit_rent:.2f} bits, ~{self.estimate_memory_mb():.2f} MiB)",
            f"  ATG planar perimeter bound: {self.perimeter_lower_bound:.2f} bits (sweep={math.degrees(self.sweep_angle):.1f} deg)",
            f"  abelian eliminated vars (Lemma A.4): {len(self.eliminated_abelian_vars)}",
            f"  bypass wires (Sec 17): {len(self.bypass_wires)}",
        ]
        if self.preprocess_summary:
            lines.append(f"  {self.preprocess_summary}")
        if self.geometric_cut_bits > 0.0:
            lines.append(f"  ATG geometric cut estimate: {self.geometric_cut_bits:.2f} bits")
        if self.abelian_blocks > 0:
            lines.append(
                f"  abelian trellis (Thm A.1): {self.abelian_blocks} block(s), "
                f"peak cut rank {self.abelian_peak_cut_rank}"
            )
        if self.slicing_candidates:
            top_slice = ", ".join(
                f"{c.name or f'choose#{c.nid}'} (-{c.perimeter_drop:.2f} perim)"
                for c in self.slicing_candidates[:3]
            )
            lines.append(f"  top perimeter slicing vars: {top_slice}")
        if compare_planners:
            lines.extend(self.format_backend_comparison())
            lines.extend(self.format_candidate_comparison())
        if self.ntt_fastpath is not None:
            kind, _, cids = self.ntt_fastpath
            lines.append(f"  NTT/WHT diagonalization fastpath: {kind} over {len(cids)} independent choices")
        elif self.ntt_folds:
            total_c = sum(len(f.choice_nids) for f in self.ntt_folds)
            lines.append(
                f"  NTT/WHT collapsed sub-DAGs: {len(self.ntt_folds)} fold(s) covering {total_c} choices"
            )
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def estimate_frontier_bytes_per_state(
    peak_live_vars: int,
    *,
    semiring_kind: str = "int",
    value_bits: float = 64.0,
    double_buffered: bool = True,
    native: bool = False,
) -> int:
    """Estimate realistic heap bytes per live frontier entry (CPython or native Rust).

    When `native=True`, models Rust's bit-packed `u64`/`u128` SwissTable or flat arena
    (~16-48 B/state instead of ~200-500 B/state in CPython).
    """
    k = max(1, int(peak_live_vars))
    if native:
        # Bit-packed u64/u128 key (8-16 B) or flat arena + u64/u128/[u64;4] value + hashbrown ctrl (~12% overhead)
        key_bytes = 8 if k <= 8 else (16 if k <= 16 else 8 * k)
        val_bytes = 8 if value_bits <= 64 else (16 if value_bits <= 128 else 32)
        single = int(math.ceil((key_bytes + val_bytes + 4) * 1.15))
        return int(round(single * (2.0 if double_buffered else 1.0)))
    tuple_base = sys.getsizeof(())
    # Key tuple + pointer array (8 B/elem) + amortized element objects (~32 B/elem)
    key_bytes = tuple_base + 40 * k
    limbs = max(1, int(math.ceil(max(1.0, float(value_bits)) / 30.0)))
    if semiring_kind == "fraction":
        val_bytes = 192 + 8 * limbs
    elif semiring_kind == "poly":
        val_bytes = 512
    elif semiring_kind == "dual":
        val_bytes = 256
    elif semiring_kind == "float":
        val_bytes = 24
    else:
        # Python int: 28 B header + 4 B per 30-bit limb
        val_bytes = 28 + 4 * limbs
    # Dict table slot (~24 B) / 0.55 load factor + GC/allocator overhead
    dict_slot_bytes = 48
    single_table_bytes = key_bytes + val_bytes + dict_slot_bytes
    return int(round(single_table_bytes * (2.15 if double_buffered else 1.15)))


def dependency_order(nodes: Sequence[Node], roots: Sequence[int]) -> list[Node]:
    """Visit the requested subgraph once, even when decoding uses a later choice."""
    seen = set()
    ordered = []
    for root in roots:
        stack = [root]
        while stack:
            u = stack[-1]
            if u in seen:
                stack.pop()
                continue
            pending = [a for a in nodes[u].args if a not in seen]
            if pending:
                stack.extend(pending)
            else:
                ordered.append(nodes[u])
                seen.add(u)
                stack.pop()
    return ordered


# A packed word is a tuple of affine F2 forms, least significant bit first.
# In each form bit zero is the constant and bit (nid + 1) selects a choice.
_Bits = tuple[int, ...]
_Terms = tuple[dict[int, int], int]
_Equation = tuple[int, dict[int, int], int]  # require nid, coefficients, RHS
_FOLD = {
    "ADD": operator.add, "SUB": operator.sub, "MUL": operator.mul, "NEG": operator.neg,
    "EQ": operator.eq, "NE": operator.ne, "LT": operator.lt, "LE": operator.le,
    "GT": operator.gt, "GE": operator.ge, "LNOT": operator.not_,
    "XOR": operator.xor, "BAND": operator.and_, "BOR": operator.or_,
}


def _bit_terms(mask: int) -> _Terms:
    coeffs = {}
    rest = mask >> 1
    while rest:
        bit = rest & -rest
        coeffs[bit.bit_length() - 1] = 1
        rest -= bit
    return coeffs, mask & 1


def _bit_op(node: Node, bits: dict[int, _Bits], known: dict[int, int]) -> _Bits | None:
    op = node.op
    if op == "AFFINE_MOD" and node.data[0] == 2:
        mask = node.data[2]
        for a in node.args:
            if a not in bits:
                return None
            mask ^= bits[a][0]
        return (mask,)
    if not node.args or node.args[0] not in bits:
        return None
    left = bits[node.args[0]]
    if op == "LNOT" and len(left) == 1:
        return (left[0] ^ 1,)
    if len(node.args) != 2:
        return None
    b = node.args[1]
    if op in ("LSHIFT", "RSHIFT") and b in known:
        shift = known[b]
        if 0 <= shift <= 4096:
            return (0,) * shift + left if op == "LSHIFT" else left[shift:] or (0,)
    if b not in bits:
        return None
    right = bits[b]
    if op in ("EQ", "NE") and len(left) == len(right) == 1:
        return (left[0] ^ right[0] ^ int(op == "EQ"),)
    if op == "XOR":
        return tuple(x ^ y for x, y in zip_longest(left, right, fillvalue=0))
    if op in ("BAND", "BOR"):
        # A mask or disjoint fields (as in bits.to_int) are linear. An
        # arbitrary AND/OR of two unknown bits is not.
        result = []
        for x, y in zip_longest(left, right, fillvalue=0):
            if x == y:
                result.append(x)
            elif min(x, y) <= 1:
                if op == "BOR":
                    result.append(1 if min(x, y) else max(x, y))
                else:
                    result.append(max(x, y) if min(x, y) else 0)
            else:
                return None
        return tuple(result)
    return None


def _analyze(
    nodes: Sequence[Node], requires: list[int],
) -> tuple[dict[int, int], dict[int, _Bits], dict[int, int]]:
    """Propagate integer constants and bit identities without running user code."""
    known: dict[int, int] = {}
    bits: dict[int, _Bits] = {}
    domains: dict[int, int] = {}
    for node in dependency_order(nodes, requires):
        u, op, args = node.nid, node.op, node.args
        if op == "CHOOSE":
            dom, weights = node.data
            if weights and any(isinstance(w, Poly) for w in weights):
                continue  # Polynomial factors cannot be stored in a frontier key.
            # Repeated values, bools and numeric lookalikes must retain
            # their multiplicities and Python types.
            if (len(dom) >= 2 and all(type(x) is int and 0 <= x < len(dom) for x in dom)
                    and len(set(dom)) == len(dom)):
                domains[u] = len(dom)
                if len(dom) == 2:
                    bits[u] = (2 << u,)
            continue
        if op == "CONST" and type(node.data) in (bool, int):
            known[u] = int(node.data)
        elif op in ("LAND", "LOR"):
            stop = int(op == "LOR")
            if any(a in known and bool(known[a]) == stop for a in args):
                known[u] = stop
            elif all(a in known for a in args):
                known[u] = 1 - stop
        elif all(a in known for a in args):
            if op in _FOLD:
                known[u] = int(_FOLD[op](*(known[a] for a in args)))
            elif op == "MOD" and known[args[1]]:
                known[u] = known[args[0]] % known[args[1]]
            elif op == "AFFINE_XOR":
                known[u] = reduce(operator.xor, (known[a] for a in args), node.data)
            elif op in ("AFFINE_MOD", "AFFINE_BIT"):
                q, coeffs, rhs = node.data
                value = (rhs - sum(c * known[a] for a, c in zip(args, coeffs))) % q
                known[u] = value if op == "AFFINE_MOD" else value // (q // 2)
        if u in known:
            value = known[u]
            if 0 <= value and value.bit_length() <= 4096:
                bits[u] = tuple((value >> i) & 1 for i in range(max(1, value.bit_length())))
        elif (forms := _bit_op(node, bits, known)) is not None:
            bits[u] = forms
            if all(mask <= 1 for mask in forms):
                known[u] = sum(mask << i for i, mask in enumerate(forms))
    return known, bits, domains


def _combine(left: _Terms, right: _Terms, factor: int, q: int) -> _Terms:
    coeffs = left[0].copy()
    for v, c in right[0].items():
        value = (coeffs.get(v, 0) + factor * c) % q
        if value:
            coeffs[v] = value
        else:
            coeffs.pop(v, None)
    return coeffs, (left[1] + factor * right[1]) % q


def _modulus(node: Node, known: dict[int, int], domains: dict[int, int]) -> int | None:
    """Return q only for expressions known to be canonical residues."""
    if node.op == "AFFINE_MOD":
        return node.data[0]
    if node.op == "MOD":
        q = known.get(node.args[1], 0)
        if q >= 2:
            return q
    if node.op == "BAND":
        for a in node.args:
            mask = known.get(a, 0)
            if mask > 0 and mask & (mask + 1) == 0:
                return mask + 1
    return domains.get(node.nid)


def _mod_terms(
    nodes: Sequence[Node], roots: tuple[int, ...], q: int, known: dict[int, int],
    bits: dict[int, _Bits], domains: dict[int, int],
) -> _Terms | None:
    """Normalize an equality of two canonical residues, preserving integer carries."""
    terms: dict[int, _Terms] = {}
    for node in dependency_order(nodes, roots):
        u, op, args = node.nid, node.op, node.args
        if u in known:
            terms[u] = {}, known[u] % q
        elif domains.get(u) == q:
            terms[u] = {u: 1}, 0
        elif op in ("MOD", "BAND") and _modulus(node, known, domains) == q:
            a = args[1] if op == "BAND" and args[0] in known else args[0]
            if a in terms:
                terms[u] = terms[a]
        elif op == "AFFINE_MOD" and node.data[0] == q and all(a in terms for a in args):
            acc = ({}, node.data[2])
            for a, c in zip(args, node.data[1]):
                acc = _combine(acc, terms[a], -c, q)
            terms[u] = acc
        elif op in ("ADD", "SUB") and all(a in terms for a in args):
            terms[u] = _combine(terms[args[0]], terms[args[1]], 1 if op == "ADD" else -1, q)
        elif op == "NEG" and args[0] in terms:
            terms[u] = _combine(({}, 0), terms[args[0]], -1, q)
        elif op == "MUL":
            for a, b in (args, args[::-1]):
                if a in known and b in terms:
                    terms[u] = _combine(({}, 0), terms[b], known[a], q)
                    break
        elif u in bits and q & (q - 1) == 0:
            # Each packed bit must itself be integer-affine, e.g. x or 1-x.
            acc = ({}, 0)
            for i, mask in enumerate(bits[u][:q.bit_length() - 1]):
                coeffs, c = _bit_terms(mask)
                if q > 2 and len(coeffs) > 1:
                    break
                if c:
                    coeffs = {v: -1 for v in coeffs}
                acc = _combine(acc, (coeffs, c), 1 << i, q)
            else:
                terms[u] = acc
    a, b = roots
    if a in terms and b in terms:
        return _combine(terms[a], terms[b], -1, q)
    return None


def _word_xor(
    nodes: Sequence[Node], roots: tuple[int, ...], known: dict[int, int], domains: dict[int, int],
) -> _Terms | None:
    """Collect parallel XOR equations on whole, equal-width unsigned words."""
    if not any(nodes[a].op in ("XOR", "AFFINE_XOR") for a in roots):
        return None
    terms: dict[int, tuple[set[int], int]] = {}
    for node in dependency_order(nodes, roots):
        u = node.nid
        if u in known:
            terms[u] = set(), known[u]
        elif u in domains:
            terms[u] = {u}, 0
        elif node.op in ("XOR", "AFFINE_XOR") and all(a in terms for a in node.args):
            variables: set[int] = set()
            value = node.data if node.op == "AFFINE_XOR" else 0
            for a in node.args:
                variables ^= terms[a][0]
                value ^= terms[a][1]
            terms[u] = variables, value
    a, b = roots
    if a not in terms or b not in terms:
        return None
    variables = terms[a][0] ^ terms[b][0]
    rhs = terms[a][1] ^ terms[b][1]
    if not variables:
        return {}, rhs
    q = domains[next(iter(variables))]
    if q & (q - 1) or not 0 <= rhs < q or any(domains[v] != q for v in variables):
        return None
    return {v: 1 for v in sorted(variables)}, rhs


def _equations(
    nodes: Sequence[Node], requires: list[int],
) -> tuple[dict[int, list[_Equation]], list[tuple[int | None, _Equation]], set[int]]:
    known, bits, domains = _analyze(nodes, requires)
    systems: dict[int, list[_Equation]] = {}
    packed: list[tuple[int | None, _Equation]] = []
    satisfied = set()
    for r in requires:
        node = nodes[r]
        # when(g) emits (!g or body). Only promote the body when g is proven.
        if node.op == "LOR" and node.args[0] in known and not known[node.args[0]]:
            node = nodes[node.args[1]]
        u = node.nid
        if u in known:
            if known[u]:
                satisfied.add(r)
            else:
                systems.setdefault(2, []).append((r, {}, 1))
            continue
        if u in bits and len(bits[u]) == 1:
            coeffs, c = _bit_terms(bits[u][0])
            systems.setdefault(2, []).append((r, coeffs, 1 ^ c))
            continue
        if node.op != "EQ":
            continue
        a, b = node.args
        if a in bits and b in bits:
            for x, y in zip_longest(bits[a], bits[b], fillvalue=0):
                coeffs, c = _bit_terms(x ^ y)
                systems.setdefault(2, []).append((r, coeffs, c))
            continue
        word = _word_xor(nodes, node.args, known, domains)
        if word is not None:
            coeffs, c = word
            if coeffs:
                packed.append((None, (r, coeffs, c)))
            else:
                systems.setdefault(2, []).append((r, {}, int(bool(c))))
            continue
        q = _modulus(nodes[a], known, domains) or _modulus(nodes[b], known, domains)
        if not q:
            continue
        # Equality with an out-of-range integer is not a congruence.
        if not all(_modulus(nodes[v], known, domains) == q or 0 <= known.get(v, -1) < q
                   or (v in bits and 1 << len(bits[v]) <= q) for v in (a, b)):
            continue
        parsed = _mod_terms(nodes, node.args, q, known, bits, domains)
        if parsed is None:
            continue
        coeffs, c = parsed
        eq = (r, coeffs, -c % q)
        if not coeffs:
            systems.setdefault(2, []).append((r, {}, int(bool(c))))
        elif all(domains[v] == q for v in coeffs):
            systems.setdefault(q, []).append(eq)
        elif all(domains[v] == 2 for v in coeffs):
            packed.append((q, eq))
    return systems, packed, satisfied


def _decode_bits(nodes: list[Node], eq: _Equation) -> list[int]:
    """Solve one binary pivot per bit of an integer sum modulo 2**k."""
    _, coeffs, rhs = eq
    pivots = {}
    for v, c in sorted(coeffs.items()):
        pivots[c & -c] = v
    for place, v in pivots.items():
        # Modulo twice its place, the pivot coefficient equals place. All
        # higher pivots vanish and lower pivots supply the actual carry.
        mod = 2 * place
        pred = {a: c % mod for a, c in coeffs.items() if a != v and c % mod}
        nodes[v] = Node(v, "AFFINE_BIT", tuple(pred),
                        (mod, tuple(pred.values()), rhs % mod), nodes[v].name)
    return list(pivots.values())


def _split_equation_components(
    equations: Sequence[_Equation],
) -> list[tuple[list[int], list[_Equation]]]:
    """Split linear equations into syntactic connected components over their variables."""
    var_to_eqs: dict[int, list[int]] = {}
    empty_eqs: list[_Equation] = []
    for idx, eq in enumerate(equations):
        coeffs = eq[1]
        if not coeffs:
            empty_eqs.append(eq)
            continue
        for v in coeffs:
            var_to_eqs.setdefault(v, []).append(idx)

    components: list[tuple[list[int], list[_Equation]]] = []
    if empty_eqs:
        components.append(([], empty_eqs))

    seen_v: set[int] = set()
    seen_e: set[int] = set()
    for start_v in sorted(var_to_eqs):
        if start_v in seen_v:
            continue
        comp_vars: list[int] = []
        comp_eq_ids: list[int] = []
        queue = deque([start_v])
        seen_v.add(start_v)
        while queue:
            v = queue.popleft()
            comp_vars.append(v)
            for e_idx in var_to_eqs[v]:
                if e_idx in seen_e:
                    continue
                seen_e.add(e_idx)
                comp_eq_ids.append(e_idx)
                for nb in equations[e_idx][1]:
                    if nb not in seen_v:
                        seen_v.add(nb)
                        queue.append(nb)
        comp_vars.sort()
        comp_eq_ids.sort()
        components.append((comp_vars, [equations[i] for i in comp_eq_ids]))
    return components


@dataclass(frozen=True)
class _AbelianPassMeta:
    """Diagnostics & trellis ordering produced by the abelian coset pass."""

    num_blocks: int = 0
    peak_cut_rank: int = 1
    trellis_var_order: tuple[int, ...] = ()


def _apply_abelian_coset_pass(
    prog: TracedProgram,
) -> tuple[list[Node], list[int], tuple[int, ...], _AbelianPassMeta]:
    """Eliminate forced choices using Theorem A.1 trellis ordering before Lemma A.4."""
    nodes = list(prog.nodes)
    requires = list(prog.requires)
    eliminated: list[int] = []
    seen_block_keys: set[tuple[int, tuple[int, ...]]] = set()
    peak_cut_rank = 1
    trellis_vars: list[int] = []
    seen_trellis: set[int] = set()

    while requires:
        systems, packed, consumed = _equations(nodes, requires)
        before = len(eliminated)
        for q, equations in systems.items():
            for comp_vars, comp_eqs in _split_equation_components(equations):
                if not comp_vars:
                    if any(b % q != 0 for _, _, b in comp_eqs):
                        false = len(nodes)
                        nodes.append(Node(false, "CONST", data=False))
                        return (
                            nodes,
                            [false],
                            tuple(sorted(eliminated)),
                            _AbelianPassMeta(len(seen_block_keys), peak_cut_rank, tuple(trellis_vars)),
                        )
                    consumed.update(r for r, _, _ in comp_eqs)
                    continue

                # Compute per-variable coefficient gcd mod q: non-unit divisors cannot
                # serve as unit pivots and stay in the locked prefix. Weighted choices
                # stay free on cut-rank ties to avoid unnecessary PRIOR nodes.
                divisors: dict[int, int] = {}
                for _, coeffs, _ in comp_eqs:
                    for v, c in coeffs.items():
                        divisors[v] = math.gcd(divisors.get(v, q), c)
                matrix = [[coeffs.get(v, 0) for v in comp_vars] for _, coeffs, _ in comp_eqs]
                rhs_vec = [b for _, _, b in comp_eqs]
                locked_prefix = [idx for idx, v in enumerate(comp_vars) if divisors[v] != 1]
                prefer_free = [idx for idx, v in enumerate(comp_vars) if nodes[v].data[1] is not None]

                trellis = abelian_trellis_order(
                    matrix,
                    modulus=q,
                    locked_prefix=locked_prefix,
                    prefer_free=prefer_free,
                )
                for blk in trellis.blocks:
                    seen_block_keys.add((q, tuple(sorted(comp_vars[i] for i in blk))))
                if trellis.peak_cut_rank > peak_cut_rank:
                    peak_cut_rank = trellis.peak_cut_rank
                for col in trellis.order:
                    v = comp_vars[col]
                    if v not in seen_trellis:
                        seen_trellis.add(v)
                        trellis_vars.append(v)

                spec = successive_digits(matrix, rhs_vec, order=trellis.order, modulus=q)
                if not spec.code_size:
                    false = len(nodes)
                    nodes.append(Node(false, "CONST", data=False))
                    return (
                        nodes,
                        [false],
                        tuple(sorted(eliminated)),
                        _AbelianPassMeta(len(seen_block_keys), peak_cut_rank, tuple(trellis_vars)),
                    )
                for col, (_, coeffs, rhs) in spec.forced_rules.items():
                    v = comp_vars[col]
                    args = tuple(comp_vars[j] for j in coeffs)
                    nodes[v] = Node(v, "AFFINE_MOD", args, (q, tuple(coeffs.values()), rhs), nodes[v].name)
                    eliminated.append(v)
                # Partial digits impose residual restrictions on the free choices.
                # Retain the checks until every free tuple is a valid prefix.
                if all(size in (1, q) for size in spec.digit_sizes):
                    consumed.update(r for r, _, _ in comp_eqs)
        for modulus, eq in packed:
            # Equations sharing a pivot must be re-normalized after substitution.
            if any(nodes[v].op != "CHOOSE" for v in eq[1]):
                continue
            if modulus is None:
                # The same F2 pivot works independently at every bit position.
                v = max(eq[1])
                args = tuple(a for a in eq[1] if a != v)
                nodes[v] = Node(v, "AFFINE_XOR", args, eq[2], nodes[v].name)
                eliminated.append(v)
                consumed.add(eq[0])
            else:
                decoded = _decode_bits(nodes, eq)
                eliminated.extend(decoded)
                if 1 << len(decoded) == modulus:
                    consumed.add(eq[0])
        requires = [r for r in requires if r not in consumed]
        if len(eliminated) == before:
            break
    return (
        nodes,
        requires,
        tuple(sorted(eliminated)),
        _AbelianPassMeta(len(seen_block_keys), peak_cut_rank, tuple(trellis_vars)),
    )


_SAFE_UNARY_INT_OPS = frozenset({
    "ADD", "SUB", "MUL", "NEG", "BAND", "BOR", "XOR", "LAND", "LOR", "LNOT",
    "EQ", "NE", "LT", "LE", "GT", "GE", "WHERE",
})
_INT_RESULT_OPS = frozenset({
    "ADD", "SUB", "MUL", "FLOORDIV", "MOD", "NEG", "BAND", "BOR", "XOR",
    "LSHIFT", "RSHIFT", "LAND", "LOR", "LNOT", "EQ", "NE", "LT", "LE", "GT", "GE",
    "AFFINE_MOD", "AFFINE_BIT", "AFFINE_XOR",
})


def _eval_pure_unary(node: Node, env: dict[int, Any]) -> Any:
    op = node.op
    if op == "CONST":
        return node.data
    args = node.args
    if op == "ADD":
        return env[args[0]] + env[args[1]]
    if op == "SUB":
        return env[args[0]] - env[args[1]]
    if op == "MUL":
        return env[args[0]] * env[args[1]]
    if op == "FLOORDIV":
        return env[args[0]] // env[args[1]]
    if op == "MOD":
        return env[args[0]] % env[args[1]]
    if op == "NEG":
        return -env[args[0]]
    if op == "BAND":
        return env[args[0]] & env[args[1]]
    if op == "BOR":
        return env[args[0]] | env[args[1]]
    if op == "XOR":
        return env[args[0]] ^ env[args[1]]
    if op == "LNOT":
        return not bool(env[args[0]])
    if op == "LAND":
        return bool(env[args[0]]) and bool(env[args[1]])
    if op == "LOR":
        return bool(env[args[0]]) or bool(env[args[1]])
    if op == "EQ":
        return env[args[0]] == env[args[1]]
    if op == "NE":
        return env[args[0]] != env[args[1]]
    if op == "LT":
        return env[args[0]] < env[args[1]]
    if op == "LE":
        return env[args[0]] <= env[args[1]]
    if op == "GT":
        return env[args[0]] > env[args[1]]
    if op == "GE":
        return env[args[0]] >= env[args[1]]
    if op == "WHERE":
        return env[args[1]] if env[args[0]] else env[args[2]]
    raise ValueError(f"Unsupported unary fold op: {op}")


def _unary_cone(nodes: Sequence[Node], root: int) -> tuple[int, set[int]] | None:
    """Return `(choice_nid, non_const_cone_nids)` if `root` is a pure unary cone over one CHOOSE."""
    choice_nid: int | None = None
    cone: set[int] = set()
    stack = [root]
    seen: set[int] = set()
    while stack:
        nid = stack.pop()
        if nid in seen:
            continue
        seen.add(nid)
        node = nodes[nid]
        op = node.op
        if op == "CONST":
            if type(node.data) not in (int, bool):
                return None
            continue
        if op == "CHOOSE":
            if choice_nid is not None and choice_nid != nid:
                return None
            choice_nid = nid
            continue
        if op in _SAFE_UNARY_INT_OPS:
            cone.add(nid)
            stack.extend(node.args)
            continue
        if op in ("MOD", "FLOORDIV"):
            divisor = nodes[node.args[1]]
            if divisor.op == "CONST" and type(divisor.data) is int and divisor.data != 0:
                cone.add(nid)
                stack.extend(node.args)
                continue
        return None
    if choice_nid is None:
        return None
    return choice_nid, cone


def _is_known_int_node(nodes: Sequence[Node], nid: int) -> bool:
    node = nodes[nid]
    op = node.op
    if op == "CONST":
        return type(node.data) in (int, bool)
    if op in ("CHOOSE", "DECIDE"):
        dom = node.data[0]
        return bool(dom) and all(type(v) in (int, bool) for v in dom)
    if op == "NTT_FOLD":
        return True
    return op in _INT_RESULT_OPS


def _collapse_ntt_subdags(
    nodes: list[Node],
    requires: list[int],
    weights: list[int],
    *,
    output_nid: int | None,
    extra_protected_roots: Sequence[int] = (),
    min_fold_choices: int = 8,
) -> tuple[list[Node], list[int], list[int], tuple[NttSubdagFold, ...], set[int]]:
    """Detect and collapse independent ADD / XOR sub-DAGs (with unary filters/weights) via NTT/WHT."""
    init_roots: set[int] = set(requires) | set(weights)
    if output_nid is not None:
        init_roots.add(output_nid)
    init_roots.update(extra_protected_roots)
    init_roots.update(n.nid for n in nodes if n.op in ("CHOOSE", "DECIDE"))
    ordered = dependency_order(nodes, sorted(init_roots))
    needed = {node.nid for node in ordered}

    # Build consumer lists with multiplicity over `needed`.
    dag_consumers: dict[int, list[int]] = {u: [] for u in needed}
    for node in ordered:
        for a in node.args:
            if a in dag_consumers:
                dag_consumers[a].append(node.nid)

    req_indices_by_nid: dict[int, list[int]] = {}
    for idx, r in enumerate(requires):
        if r in needed:
            req_indices_by_nid.setdefault(r, []).append(idx)
    wt_indices_by_nid: dict[int, list[int]] = {}
    for idx, w in enumerate(weights):
        if w in needed:
            wt_indices_by_nid.setdefault(w, []).append(idx)

    protected_set: set[int] = set(extra_protected_roots)
    if output_nid is not None:
        protected_set.add(output_nid)

    # Identify pure unary requires and weights on individual CHOOSE nodes.
    unary_req_idx: dict[int, list[int]] = {}
    unary_wt_idx: dict[int, list[int]] = {}
    unary_cone_nodes: dict[int, set[int]] = {}

    for idx, r in enumerate(requires):
        if r not in needed:
            continue
        parsed = _unary_cone(nodes, r)
        if parsed is not None:
            cid, cone = parsed
            unary_req_idx.setdefault(cid, []).append(idx)
            unary_cone_nodes.setdefault(cid, set()).update(cone)

    for idx, w in enumerate(weights):
        if w not in needed:
            continue
        parsed = _unary_cone(nodes, w)
        if parsed is not None:
            cid, cone = parsed
            unary_wt_idx.setdefault(cid, []).append(idx)
            unary_cone_nodes.setdefault(cid, set()).update(cone)

    # Check which CHOOSE nodes are exclusively owned (aside from their own unary cones)
    # by a single DAG consumer.
    exclusive_choice_parent: dict[int, int] = {}
    for node in ordered:
        if node.op != "CHOOSE":
            continue
        c = node.nid
        if c in protected_set:
            continue
        dom, wts = node.data
        if not dom or not all(type(v) in (int, bool) for v in dom):
            continue
        if wts is not None and not all(type(w) is int and w >= 0 for w in wts):
            continue
        cone = unary_cone_nodes.get(c, set())
        # Verify no node in `cone` is referenced outside `cone` or outside this choice's unary reqs/wts.
        if any(u in protected_set for u in cone):
            continue
        if any(cons not in cone for u in cone for cons in dag_consumers[u]):
            continue
        # Any require/weight on `c` itself is already counted in `unary_req_idx[c]` / `unary_wt_idx[c]`
        # because `_unary_cone(nodes, c)` returns `(c, set())`.
        ext_consumers = [cons for cons in dag_consumers[c] if cons not in cone]
        if len(ext_consumers) == 1:
            exclusive_choice_parent[c] = ext_consumers[0]

    def _eval_choice_distribution(
        cid: int, kind: str
    ) -> tuple[int, tuple[int, ...], int, int, bool] | None:
        """Return `(offset, arr, prior_mass, mass_sum, had_unary)` for one choice, or None."""
        dom, wts = nodes[cid].data
        if kind == "XOR" and any(int(v) < 0 for v in dom):
            return None
        prior_mass = len(dom) if wts is None else sum(wts)
        u_reqs = [requires[i] for i in unary_req_idx.get(cid, ())]
        u_wts = [weights[i] for i in unary_wt_idx.get(cid, ())]
        had_unary = bool(u_reqs or u_wts)
        cone_nodes = [nodes[u] for u in sorted(unary_cone_nodes.get(cid, ()))]
        const_env: dict[int, Any] = {}
        for cn in cone_nodes:
            for a in cn.args:
                if nodes[a].op == "CONST" and a not in const_env:
                    const_env[a] = nodes[a].data

        mass_by_val: dict[int, int] = {}
        for i, raw_v in enumerate(dom):
            w_prior = 1 if wts is None else wts[i]
            if w_prior == 0:
                continue
            if had_unary:
                env = dict(const_env)
                env[cid] = raw_v
                for cn in cone_nodes:
                    env[cn.nid] = _eval_pure_unary(cn, env)
                if any(not env[r] for r in u_reqs):
                    continue
                mult = 1
                for wn in u_wts:
                    wv = env[wn]
                    if type(wv) is not int or wv < 0:
                        return None
                    mult *= wv
                    if mult == 0:
                        break
                eff_w = w_prior * mult
                if eff_w == 0:
                    continue
            else:
                eff_w = w_prior
            iv = int(raw_v)
            mass_by_val[iv] = mass_by_val.get(iv, 0) + eff_w

        if not mass_by_val:
            return 0, (0,), prior_mass, 0, had_unary

        min_v = min(mass_by_val)
        max_v = max(mass_by_val)
        offset = min_v if kind == "ADD" else 0
        span = (max_v - offset) + 1
        if span > 2**21:
            return None
        arr = [0] * span
        mass_sum = 0
        for v, w in mass_by_val.items():
            arr[v - offset] = w
            mass_sum += w
        return offset, tuple(arr), prior_mass, mass_sum, had_unary

    def _root_use_count(u: int) -> int:
        return (
            (1 if u in protected_set else 0)
            + len(req_indices_by_nid.get(u, ()))
            + len(wt_indices_by_nid.get(u, ()))
        )

    folds: list[NttSubdagFold] = []
    absorbed_choices: set[int] = set()
    consumed_req_indices: set[int] = set()
    consumed_wt_indices: set[int] = set()
    visited_internal: set[int] = set()

    # Traverse in reverse topological order so maximal outer ADD/XOR roots are processed first.
    for node in reversed(ordered):
        root = node.nid
        kind = node.op
        if kind not in ("ADD", "XOR") or root in visited_internal:
            continue

        # Collect maximal associative `kind`-tree rooted at `root`.
        fold_choices: list[int] = []
        seen_choices: set[int] = set()
        residuals: list[int] = []
        const_acc = 0
        internal_nodes: list[int] = []

        stack = [node.args[1], node.args[0]]
        while stack:
            u = stack.pop()
            unode = nodes[u]
            if unode.op == "CONST" and type(unode.data) in (int, bool):
                iv = int(unode.data)
                if kind == "ADD":
                    const_acc += iv
                elif iv >= 0:
                    const_acc ^= iv
                else:
                    residuals.append(u)
            elif (
                unode.op == kind
                and len(dag_consumers[u]) == 1
                and _root_use_count(u) == 0
                and u not in visited_internal
            ):
                internal_nodes.append(u)
                stack.append(unode.args[1])
                stack.append(unode.args[0])
            elif (
                unode.op == "CHOOSE"
                and u in exclusive_choice_parent
                and u not in seen_choices
                and u not in absorbed_choices
            ):
                seen_choices.add(u)
                fold_choices.append(u)
            else:
                residuals.append(u)

        if len(fold_choices) < min_fold_choices:
            continue

        # If there are residual operands, ensure regrouping is strictly associative (integer-valued).
        if residuals and not all(_is_known_int_node(nodes, r) for r in residuals):
            continue

        # Evaluate per-choice unary distributions and check dense transform budget.
        is_pure_top = (
            not residuals
            and root == output_nid
            and len(req_indices_by_nid) <= sum(len(unary_req_idx.get(c, ())) for c in fold_choices)
        )
        span_budget = 2**21 if is_pure_top else 2**18

        kept_choices: list[int] = []
        kept_arrays: list[tuple[int, ...]] = []
        total_offset = const_acc
        prior_prod = 1
        mass_bound = 1
        total_span = 0
        any_unary = False

        for cid in fold_choices:
            parsed = _eval_choice_distribution(cid, kind)
            if parsed is None:
                residuals.append(cid)
                continue
            off, arr, prior_m, mass_s, had_u = parsed
            # Dense budget check before absorbing `cid`.
            if kind == "ADD":
                next_span = total_span + len(arr)
                if next_span > span_budget:
                    residuals.append(cid)
                    continue
                total_span = next_span
                total_offset += off
            else:
                next_span = max(total_span, len(arr))
                if next_span > span_budget:
                    residuals.append(cid)
                    continue
                total_span = next_span
            kept_choices.append(cid)
            kept_arrays.append(arr)
            prior_prod *= prior_m
            mass_bound *= mass_s
            any_unary = any_unary or had_u

        if len(kept_choices) < min_fold_choices:
            continue
        if residuals and not all(_is_known_int_node(nodes, r) for r in residuals):
            continue

        if mass_bound == 0:
            out_span = 1
        elif kind == "ADD":
            out_span = sum(len(a) - 1 for a in kept_arrays) + 1
        else:
            max_len = max(len(a) for a in kept_arrays)
            size = 1
            while size < max_len:
                size <<= 1
            out_span = size

        visited_internal.update(internal_nodes)
        absorbed_choices.update(kept_choices)
        for cid in kept_choices:
            consumed_req_indices.update(unary_req_idx.get(cid, ()))
            consumed_wt_indices.update(unary_wt_idx.get(cid, ()))

        if not residuals:
            fold = NttSubdagFold(
                kind=kind,
                root_nid=root,
                choice_nids=tuple(kept_choices),
                arrays=tuple(kept_arrays),
                const_offset=total_offset,
                prior_product=prior_prod,
                total_mass_bound=mass_bound,
                out_span=out_span,
                has_unary_filters=any_unary,
            )
            nodes[root] = Node(root, "NTT_FOLD", (), fold, nodes[root].name)
            folds.append(fold)
        else:
            fold_nid = len(nodes)
            fold = NttSubdagFold(
                kind=kind,
                root_nid=fold_nid,
                choice_nids=tuple(kept_choices),
                arrays=tuple(kept_arrays),
                const_offset=total_offset,
                prior_product=prior_prod,
                total_mass_bound=mass_bound,
                out_span=out_span,
                has_unary_filters=any_unary,
            )
            nodes.append(Node(fold_nid, "NTT_FOLD", (), fold))
            acc_nid = fold_nid
            for r_nid in residuals[:-1]:
                new_id = len(nodes)
                nodes.append(Node(new_id, kind, (acc_nid, r_nid)))
                acc_nid = new_id
            nodes[root] = Node(root, kind, (acc_nid, residuals[-1]), None, nodes[root].name)
            folds.append(fold)

    if not folds:
        return nodes, requires, weights, (), set()

    new_requires = [r for i, r in enumerate(requires) if i not in consumed_req_indices]
    new_weights = [w for i, w in enumerate(weights) if i not in consumed_wt_indices]
    return nodes, new_requires, new_weights, tuple(folds), absorbed_choices


def _simulate_factored_metrics(
    steps: Sequence[Step],
    nodes: Sequence[Node],
    node_bits: dict[int, float],
) -> tuple[float, float, int]:
    """Estimate `(peak_bits, total_work_bits, peak_components)` for exact dynamic factored frontiers."""
    const_nids = {n.nid for n in nodes if n.op == "CONST"}
    groups: list[set[int]] = []
    peak_bits = 0.0
    step_bits: list[float] = []
    peak_comps = 1

    def _current_bits() -> float:
        if not groups:
            return 0.0
        g_bits = [sum(node_bits.get(v, 1.0) for v in g) for g in groups if g]
        return log2_sum_exp2(g_bits) if g_bits else 0.0

    for step in steps:
        kind = step.kind
        if kind == "CONST":
            continue
        if kind in ("CHOOSE", "NTT_FOLD", "DECIDE"):
            if step.nid in step.drop_after:
                cur = log2_sum_exp2(
                    [sum(node_bits.get(v, 1.0) for v in g) for g in groups if g]
                    + [node_bits.get(step.nid, 1.0)]
                )
            else:
                groups.append({step.nid})
                cur = _current_bits()
            if cur > peak_bits:
                peak_bits = cur
            step_bits.append(cur)
            if len(groups) > peak_comps:
                peak_comps = len(groups)
            continue

        reads = [a for a in _step_reads(kind, step.nid, nodes) if a not in const_nids]
        touched_idx = [i for i, g in enumerate(groups) if any(r in g for r in reads)]
        merged: set[int] = set()
        for i in reversed(touched_idx):
            merged.update(groups.pop(i))
        writes = _step_writes(kind, step.nid)
        if writes is not None and writes not in step.drop_after:
            merged.add(writes)
        if merged:
            # Record pre-drop join peak
            groups.append(merged)
            cur = _current_bits()
            if cur > peak_bits:
                peak_bits = cur
            step_bits.append(cur)
            # Apply drops
            for d in step.drop_after:
                merged.discard(d)
            if not merged:
                groups.pop()
        else:
            step_bits.append(_current_bits())
        # Also remove any drop_after from other groups
        if step.drop_after:
            drop_set = set(step.drop_after)
            groups = [g - drop_set for g in groups]
            groups = [g for g in groups if g]
        if len(groups) > peak_comps:
            peak_comps = len(groups)

    total_work = log2_sum_exp2(step_bits) if step_bits else 0.0
    return peak_bits, total_work, peak_comps


def compile_program(
    prog: TracedProgram,
    *,
    keep_output: bool = True,
    use_abelian_pass: bool = True,
    use_geometric_planner: bool = True,
    keep_assignments: bool = False,
    extra_protected_roots: Sequence[int] = (),
    planner: str = "auto",
    backend: str = "auto",
    preprocess: bool | str = "auto",
    trials: int = 64,
    radius: int = 3,
    seed: int = 0,
    planning_budget_ms: float | None = None,
) -> CompiledPlan:
    """Compile a `TracedProgram` into a liveness-scheduled frontier-DP `CompiledPlan`."""
    if planner not in VALID_PLANNERS:
        raise ValueError(
            f"Unknown planner {planner!r}. Choose from {', '.join(VALID_PLANNERS)}"
        )
    if backend not in VALID_BACKENDS:
        raise ValueError(
            f"Unknown backend {backend!r}. Choose from {', '.join(VALID_BACKENDS)}"
        )
    if type(trials) is not int or trials < 1:
        raise ValueError("trials must be a positive integer")
    if type(radius) is not int or radius < 1:
        raise ValueError("radius must be a positive integer")
    if planning_budget_ms is not None and (
        isinstance(planning_budget_ms, bool)
        or not isinstance(planning_budget_ms, (int, float))
        or not math.isfinite(planning_budget_ms)
        or planning_budget_ms <= 0.0
    ):
        raise ValueError("planning_budget_ms must be a positive finite number or None")

    if not use_geometric_planner and planner == "auto":
        effective_planner = "trace"
    elif planner == "none":
        effective_planner = "trace"
    else:
        effective_planner = planner

    t_plan_start = time.perf_counter()
    if use_abelian_pass:
        nodes, requires, eliminated_abelian, abelian_meta = _apply_abelian_coset_pass(prog)
    else:
        nodes = list(prog.nodes)
        requires = list(prog.requires)
        eliminated_abelian = ()
        abelian_meta = _AbelianPassMeta()

    weights = list(prog.weights)
    uniform_sizes = []
    for v in eliminated_abelian:
        dom, wts = prog.nodes[v].data
        if wts is None:
            uniform_sizes.append(len(dom))
        else:
            # A forced weighted branch contributes the weight of the decoded
            # value exactly once, even when that choice has no other uses.
            lookup = tuple(w for _, w in sorted(zip(dom, wts)))
            weights.append(len(nodes))
            nodes.append(Node(len(nodes), "PRIOR", (v,), lookup))

    has_any_decisions = any(n.op == "DECIDE" for n in nodes)
    ntt_folds: tuple[NttSubdagFold, ...] = ()
    absorbed_choices: set[int] = set()
    if not keep_assignments and not has_any_decisions:
        nodes, requires, weights, ntt_folds, absorbed_choices = _collapse_ntt_subdags(
            nodes,
            requires,
            weights,
            output_nid=prog.output_nid if keep_output else None,
            extra_protected_roots=extra_protected_roots,
        )

    # 0. Exact pre-contraction preprocessing (constant folding, AC-3, unit prop, equivalence merge)
    eff_output_nid = prog.output_nid
    eff_output_structure = prog.output_structure
    preprocess_summary = ""
    preprocess_unsat = False
    preprocess_prior_ratio = Fraction(1)
    preprocess_components = 1

    if preprocess not in (True, False, "auto"):
        raise ValueError("preprocess must be True, False, or 'auto'")
    if preprocess and not has_any_decisions and not extra_protected_roots and requires:
        from twofoil.preprocess import preprocess_program

        residual_traced = replace(
            prog,
            nodes=tuple(nodes),
            requires=tuple(requires),
            weights=tuple(weights),
            output_nid=eff_output_nid,
            output_structure=eff_output_structure,
        )
        pr = preprocess_program(
            residual_traced,
            keep_output=keep_output,
            keep_assignments=keep_assignments,
            run_unary=(preprocess is True),
        )
        preprocess_components = pr.num_components
        preprocess_unsat = pr.is_unsat
        if pr.modified:
            preprocess_summary = pr.summary()
            nodes = list(pr.program.nodes)
            requires = list(pr.program.requires)
            weights = list(pr.program.weights)
            eff_output_nid = pr.program.output_nid
            eff_output_structure = pr.program.output_structure
            if (
                not pr.is_unsat
                and pr.original_prior is not None
                and pr.residual_prior is not None
                and pr.residual_prior != 0
            ):
                preprocess_prior_ratio = Fraction(pr.original_prior) / Fraction(pr.residual_prior)

    # 1. Reachability / Dead-Code Elimination
    roots: set[int] = set(requires) | set(weights)
    if keep_output and eff_output_nid is not None:
        roots.add(eff_output_nid)
    # Free choices multiply path mass even after their only constraint was eliminated.
    roots.update(
        n.nid for n in nodes
        if (n.op in ("CHOOSE", "DECIDE") and n.nid not in absorbed_choices) or n.op == "NTT_FOLD"
    )
    if keep_assignments:
        roots.update(eliminated_abelian)
    ordered = dependency_order(nodes, sorted(roots))
    needed = {node.nid for node in ordered}

    # Compute raw path-count upper bound and check for decisions
    max_paths = 1
    has_decisions = False
    branch_nodes: list[int] = []
    for u in sorted(needed):
        op = nodes[u].op
        if op == "CHOOSE":
            dom, _ = nodes[u].data
            max_paths *= len(dom)
            branch_nodes.append(u)
        elif op == "DECIDE":
            dom, _ = nodes[u].data
            max_paths *= len(dom)
            has_decisions = True
            branch_nodes.append(u)
        elif op == "NTT_FOLD":
            max_paths *= max(1, nodes[u].data.out_span)
            branch_nodes.append(u)

    # 1b. Propagate domain-size / bit-width upper bounds across the DAG.
    node_bits = _estimate_all_node_bits(nodes, ordered)

    # 2. Scalable DAG-driven hypergraph & multi-start ordering (no 120-var shutoff)
    out_keep = eff_output_nid if (keep_output and eff_output_nid in needed) else None
    protected_nids: set[int] = set(eliminated_abelian)
    if out_keep is not None:
        protected_nids.add(out_keep)

    hyperedges: list[tuple[tuple[int, ...], float]] = []
    if effective_planner != "trace" and len(branch_nodes) >= 2:
        hyperedges = _build_dag_hypergraph(
            nodes, ordered, needed, requires, weights, node_bits
        )
        sweep: SweepLayout = geometric_sweep_order(
            branch_nodes,
            hyperedges,
            refine_perimeter=(effective_planner in ("auto", "geometric", "light", "heavy")),
        )
    else:
        sweep = SweepLayout(
            positions={u: (float(i), 0.0) for i, u in enumerate(branch_nodes)},
            sweep_angle=0.0,
            order=tuple(branch_nodes),
            perimeter_cost=0.0,
            peak_cut_bits=0.0,
        )

    # 3. Multi-start ordering + demand-driven scheduling + JIT rematerialization.
    # (If there are DECIDE nodes, preserve original trace order so causal decision order
    #  between chance and decision nodes is respected.)
    orig_order = tuple(branch_nodes)
    orig_priority = {u: i for i, u in enumerate(orig_order)}
    best_schedule = _build_eager_schedule(
        nodes, needed, requires, weights, orig_priority, node_bits=node_bits, output_nid=out_keep
    )
    best_schedule, best_nodes, best_bits = _rematerialize_cheap_ops(
        best_schedule, nodes, node_bits, out_keep, protected_nids
    )
    selected_planner = "trace"
    evaluated_candidates: list[tuple[str, float, float, float, int, int]] = []

    if not has_decisions and effective_planner != "trace" and len(branch_nodes) >= 2:
        branch_bits = {u: node_bits.get(u, 1.0) for u in branch_nodes}
        # Track undirected base orders separately so large-DAG pre-filtering keeps
        # both forward and reversed directions (critical for directed streaming automata).
        base_orders: list[tuple[str, tuple[int, ...]]] = []
        seen_base: set[tuple[int, ...]] = set()

        def _add_base(name: str, order: tuple[int, ...]) -> None:
            if len(order) != len(orig_order):
                return
            rev = tuple(reversed(order))
            canon = order if order <= rev else rev
            if canon not in seen_base:
                seen_base.add(canon)
                base_orders.append((name, order))

        single_strategy = effective_planner in ("geometric", "gaussian", "greedy", "min_fill")
        include_trace = (not single_strategy) or (not hyperedges)

        if include_trace:
            _add_base("trace", orig_order)

        if effective_planner == "geometric":
            _add_base("geometric", sweep.order)
        elif effective_planner == "gaussian":
            if hyperedges:
                g_res = gaussian_sweep_order(
                    branch_nodes,
                    hyperedges,
                    trials=trials,
                    radius=radius,
                    seed=seed,
                    top_k=4,
                )
                for idx_g, g_ord in enumerate(g_res.candidates):
                    _add_base("gaussian" if idx_g == 0 else f"gaussian_{idx_g + 1}", g_ord)
        elif effective_planner == "greedy":
            if hyperedges:
                _add_base(
                    "greedy",
                    greedy_frontier_order(branch_nodes, hyperedges, node_weights=branch_bits),
                )
        elif effective_planner == "min_fill":
            if hyperedges:
                _add_base(
                    "min_fill",
                    min_fill_order(branch_nodes, hyperedges, node_weights=branch_bits),
                )
        else:
            # Composite planners: "auto", "light", "heavy"
            _add_base("geometric", sweep.order)
            if abelian_meta.trellis_var_order:
                branch_set = set(branch_nodes)
                trellis_surviving = [u for u in abelian_meta.trellis_var_order if u in branch_set]
                if trellis_surviving:
                    t_set = set(trellis_surviving)
                    trellis_full = tuple(trellis_surviving + [u for u in branch_nodes if u not in t_set])
                    _add_base("abelian_trellis", trellis_full)
            if hyperedges:
                _add_base("greedy", greedy_frontier_order(branch_nodes, hyperedges, node_weights=branch_bits))
                if sweep.order:
                    _add_base(
                        "greedy_sweep_start",
                        greedy_frontier_order(
                            branch_nodes, hyperedges, node_weights=branch_bits, start=sweep.order[0]
                        ),
                    )
                    if sweep.order[-1] != sweep.order[0]:
                        _add_base(
                            "greedy_sweep_end",
                            greedy_frontier_order(
                                branch_nodes, hyperedges, node_weights=branch_bits, start=sweep.order[-1]
                            ),
                        )
                _add_base("min_fill", min_fill_order(branch_nodes, hyperedges, node_weights=branch_bits))

                # Correlated Gaussian sweep candidates (v0.3)
                if len(branch_nodes) >= 4:
                    if effective_planner == "heavy":
                        g_trials = trials
                        g_top_k = 4
                    elif effective_planner == "light":
                        g_trials = min(trials, 24)
                        g_top_k = 2
                    else:
                        if planning_budget_ms is not None:
                            g_trials = trials
                        elif len(branch_nodes) <= 10:
                            g_trials = min(trials, 16)
                        elif len(branch_nodes) > 400:
                            g_trials = min(trials, 24)
                        else:
                            g_trials = trials
                        g_top_k = 2
                    g_res = gaussian_sweep_order(
                        branch_nodes,
                        hyperedges,
                        trials=g_trials,
                        radius=radius,
                        seed=seed,
                        top_k=g_top_k,
                    )
                    for idx_g, g_ord in enumerate(g_res.candidates):
                        _add_base("gaussian" if idx_g == 0 else f"gaussian_{idx_g + 1}", g_ord)

                # ArcTN-inspired time-budgeted linear-order optimization (v0.4)
                use_vertex_obj = len(hyperedges) > 1.5 * len(branch_nodes)
                if effective_planner == "light":
                    opt_budget = planning_budget_ms if planning_budget_ms is not None else 40.0
                    edge_budget = opt_budget * (0.6 if use_vertex_obj else 1.0)
                    opt_res = optimize_linear_order(
                        branch_nodes,
                        hyperedges,
                        initial_orders=[o for _, o in base_orders],
                        node_weights=branch_bits,
                        tier="light",
                        objective="hyperedge",
                        planning_budget_ms=edge_budget,
                        seed=seed,
                        top_k=2 if use_vertex_obj else 3,
                    )
                    for idx_o, o_ord in enumerate(opt_res.candidates):
                        _add_base("light_opt" if idx_o == 0 else f"light_opt_{idx_o + 1}", o_ord)
                    if use_vertex_obj:
                        v_res = optimize_linear_order(
                            branch_nodes,
                            hyperedges,
                            initial_orders=[o for _, o in base_orders],
                            node_weights=branch_bits,
                            tier="light",
                            objective="vertex",
                            planning_budget_ms=opt_budget * 0.4,
                            seed=seed + 31,
                            top_k=2,
                        )
                        for idx_v, v_ord in enumerate(v_res.candidates):
                            _add_base("light_vopt" if idx_v == 0 else f"light_vopt_{idx_v + 1}", v_ord)
                elif effective_planner == "heavy":
                    opt_budget = planning_budget_ms if planning_budget_ms is not None else 500.0
                    edge_budget = opt_budget * (0.55 if use_vertex_obj else 1.0)
                    opt_res = optimize_linear_order(
                        branch_nodes,
                        hyperedges,
                        initial_orders=[o for _, o in base_orders],
                        node_weights=branch_bits,
                        tier="heavy",
                        objective="hyperedge",
                        planning_budget_ms=edge_budget,
                        seed=seed,
                        top_k=3 if use_vertex_obj else 4,
                    )
                    for idx_o, o_ord in enumerate(opt_res.candidates):
                        _add_base("heavy_opt" if idx_o == 0 else f"heavy_opt_{idx_o + 1}", o_ord)
                    if use_vertex_obj:
                        v_res = optimize_linear_order(
                            branch_nodes,
                            hyperedges,
                            initial_orders=[o for _, o in base_orders],
                            node_weights=branch_bits,
                            tier="heavy",
                            objective="vertex",
                            planning_budget_ms=opt_budget * 0.45,
                            seed=seed + 31,
                            top_k=3,
                        )
                        for idx_v, v_ord in enumerate(v_res.candidates):
                            _add_base("heavy_vopt" if idx_v == 0 else f"heavy_vopt_{idx_v + 1}", v_ord)
                else:
                    # "auto" tier
                    if planning_budget_ms is not None:
                        elapsed_ms = (time.perf_counter() - t_plan_start) * 1000.0
                        rem_ms = max(2.0, planning_budget_ms - elapsed_ms)
                        auto_tier = "heavy" if planning_budget_ms >= 150.0 else "light"
                        edge_ms = rem_ms * (0.55 if use_vertex_obj else 1.0)
                        opt_res = optimize_linear_order(
                            branch_nodes,
                            hyperedges,
                            initial_orders=[o for _, o in base_orders],
                            node_weights=branch_bits,
                            tier=auto_tier,
                            objective="hyperedge",
                            planning_budget_ms=edge_ms,
                            seed=seed,
                            top_k=2 if use_vertex_obj else 3,
                        )
                        for idx_o, o_ord in enumerate(opt_res.candidates):
                            _add_base("optimized" if idx_o == 0 else f"optimized_{idx_o + 1}", o_ord)
                        if use_vertex_obj and rem_ms > 4.0:
                            v_res = optimize_linear_order(
                                branch_nodes,
                                hyperedges,
                                initial_orders=[o for _, o in base_orders],
                                node_weights=branch_bits,
                                tier=auto_tier,
                                objective="vertex",
                                planning_budget_ms=rem_ms * 0.45,
                                seed=seed + 31,
                                top_k=2,
                            )
                            for idx_v, v_ord in enumerate(v_res.candidates):
                                _add_base("v_optimized" if idx_v == 0 else f"v_optimized_{idx_v + 1}", v_ord)
                    elif len(branch_nodes) <= 250:
                        best_base_cost, best_base_ord = min(
                            ((_cut_profile(ord_b, hyperedges), ord_b) for _, ord_b in base_orders),
                            key=lambda item: item[0],
                        )
                        _add_base("perimeter_refined", refine_order_local(best_base_ord, hyperedges))
                        if len(branch_nodes) >= 6 and best_base_cost[0] > 2.0:
                            opt_obj = "vertex" if use_vertex_obj else "hyperedge"
                            opt_res = optimize_linear_order(
                                branch_nodes,
                                hyperedges,
                                initial_orders=[o for _, o in base_orders],
                                node_weights=branch_bits,
                                tier="light",
                                objective=opt_obj,
                                planning_budget_ms=15.0,
                                seed=seed,
                                top_k=2,
                            )
                            for idx_o, o_ord in enumerate(opt_res.candidates):
                                _add_base("light_opt" if idx_o == 0 else f"light_opt_{idx_o + 1}", o_ord)

        # Pre-filter undirected base orders by O(n + sum|e|) cut profile on large DAGs
        if len(needed) > 1500 and len(base_orders) > 7 and hyperedges:
            def _keep_diverse_top(items: list[tuple[str, tuple[int, ...]]], k: int) -> list[tuple[str, tuple[int, ...]]]:
                by_edge = sorted(items, key=lambda item: _cut_profile(item[1], hyperedges))
                kept: list[tuple[str, tuple[int, ...]]] = []
                seen_k: set[tuple[int, ...]] = set()
                # Preserve the #1 winner of each distinct planner family before filling by edge cut
                priority_names = (
                    "heavy_vopt",
                    "heavy_opt",
                    "light_vopt",
                    "light_opt",
                    "v_optimized",
                    "optimized",
                    "gaussian",
                    "greedy",
                )
                by_name = {item[0]: item for item in items}
                for pname in priority_names:
                    item = by_name.get(pname)
                    if item is not None and item[1] not in seen_k:
                        seen_k.add(item[1])
                        kept.append(item)
                        if len(kept) >= k:
                            return kept
                for item in by_edge:
                    if item[1] not in seen_k:
                        seen_k.add(item[1])
                        kept.append(item)
                        if len(kept) >= k:
                            break
                return kept

            if include_trace:
                base_orders = [base_orders[0], *_keep_diverse_top(base_orders[1:], 6)]
            else:
                base_orders = _keep_diverse_top(base_orders, 6)

        candidate_orders: list[tuple[str, tuple[int, ...]]] = []
        seen_orders: set[tuple[int, ...]] = {orig_order} if include_trace else set()
        for name, order in base_orders:
            for cand_name, oriented in ((name, order), (f"{name}_rev", tuple(reversed(order)))):
                if oriented not in seen_orders:
                    seen_orders.add(oriented)
                    candidate_orders.append((cand_name, oriented))

        best_score: tuple[float, float, float] | None = None
        if include_trace:
            best_score, trace_peak_vars = _simulate_schedule_metrics(
                best_schedule, best_nodes, out_keep, node_bits=best_bits
            )
            evaluated_candidates.append(
                ("trace", best_score[0], best_score[1], best_score[2], trace_peak_vars, len(best_schedule))
            )

        for cand_name, cand_order in candidate_orders:
            prio = {u: i for i, u in enumerate(cand_order)}
            cand_sched = _build_eager_schedule(
                nodes, needed, requires, weights, prio, node_bits=node_bits, output_nid=out_keep
            )
            cand_sched, cand_nodes, cand_bits = _rematerialize_cheap_ops(
                cand_sched, nodes, node_bits, out_keep, protected_nids
            )
            cand_score, cand_peak_vars = _simulate_schedule_metrics(
                cand_sched, cand_nodes, out_keep, node_bits=cand_bits
            )
            evaluated_candidates.append(
                (cand_name, cand_score[0], cand_score[1], cand_score[2], cand_peak_vars, len(cand_sched))
            )
            if best_score is None or cand_score < best_score:
                best_score = cand_score
                best_schedule = cand_sched
                best_nodes = cand_nodes
                best_bits = cand_bits
                selected_planner = cand_name

    ntt_fastpath: tuple[str, int, tuple[int, ...]] | None = None
    if (
        keep_output
        and not has_decisions
        and eff_output_nid is not None
        and not requires
        and not weights
        and len(ntt_folds) == 1
        and ntt_folds[0].root_nid == eff_output_nid
        and branch_nodes == [eff_output_nid]
    ):
        fold0 = ntt_folds[0]
        ntt_fastpath = (fold0.kind, fold0.root_nid, fold0.choice_nids)

    nodes = best_nodes
    node_bits = best_bits
    schedule = best_schedule

    # 4. Exact Liveness Analysis + Bypass-Wire Detection (ATG Section 17)
    steps, peak_live, peak_bits, total_work_bits, total_bit_rent, bypass_wires = _compute_liveness_and_bypass(
        schedule, nodes, out_keep, node_bits=node_bits
    )
    unconstrained_bits = _compute_unconstrained_cut_bits(steps, nodes, bypass_wires)

    # 5. ATG half_perimeter slicing variable ranking (only sliceable CHOOSE nodes)
    slicing_cands: tuple[SlicingCandidate, ...] = ()
    if hyperedges and sweep.positions:
        sliceable_nodes = [
            u for u in branch_nodes
            if nodes[u].op == "CHOOSE" and len(nodes[u].data[0]) >= 2
        ]
        if sliceable_nodes:
            peak_nids: tuple[int, ...] = ()
            for st in steps:
                writes = st.kind in ("CHOOSE", "DECIDE", "NTT_FOLD", "OP")
                cand = st.live_in + ((st.nid,) if writes and st.nid not in st.in_index else ())
                if len(cand) == peak_live:
                    peak_nids = cand
                    break
            slicing_cands = select_slicing_variables(
                sliceable_nodes,
                hyperedges,
                sweep.positions,
                node_bits=node_bits,
                node_names={u: nodes[u].name for u in sliceable_nodes},
                peak_vars=peak_nids,
                limit=8,
            )

    if evaluated_candidates:
        evaluated_candidates.sort(key=lambda c: (c[1], c[2], c[3], c[4], c[0]))
        candidate_plans = tuple(
            PlannerCandidate(
                name=cname,
                peak_cut_bits=p_bits,
                total_work_bits=w_bits,
                total_bit_rent=r_bits,
                peak_live_vars=p_vars,
                num_steps=n_steps,
                selected=(cname == selected_planner),
            )
            for cname, p_bits, w_bits, r_bits, p_vars, n_steps in evaluated_candidates
        )
    else:
        candidate_plans = (
            PlannerCandidate(
                name=selected_planner,
                peak_cut_bits=round(peak_bits, 9),
                total_work_bits=round(total_work_bits, 9),
                total_bit_rent=round(total_bit_rent, 9),
                peak_live_vars=peak_live,
                num_steps=len(steps),
                selected=True,
            ),
        )

    # 6. Unified exact backend comparison (frontier DP vs tree decomposition vs factored frontier)
    value_bits = float(max(64, int(max_paths).bit_length()))
    frontier_est_states = 2.0 ** min(max(0.0, peak_bits), 60.0)
    frontier_mem_mb = (
        frontier_est_states
        * estimate_frontier_bytes_per_state(max(1, peak_live), value_bits=value_bits)
    ) / (1024.0 * 1024.0)

    tree_plan_obj: Any = None
    if not has_decisions and backend in ("auto", "tree", "dense"):
        n_choices = sum(1 for n in prog.nodes if n.op == "CHOOSE")
        if backend in ("tree", "dense") or (3 <= n_choices <= 400 and not ntt_fastpath and not preprocess_unsat):
            from twofoil.treecompiler import compile_tree_program

            tree_plan_obj = compile_tree_program(
                prog, keep_output=keep_output, keep_assignments=keep_assignments
            )

    factored_peak_bits, factored_work_bits, factored_comps = _simulate_factored_metrics(
        steps, nodes, node_bits
    )
    factored_est_states = 2.0 ** min(max(0.0, factored_peak_bits), 60.0)
    factored_mem_mb = (
        factored_est_states
        * estimate_frontier_bytes_per_state(max(1, peak_live), value_bits=value_bits)
    ) / (1024.0 * 1024.0)

    if backend == "tree":
        if tree_plan_obj is None:
            raise TypeError("Tree decomposition backend does not support decide() or unhashable domains")
        selected_backend = "tree"
    elif backend == "dense":
        if tree_plan_obj is None or tree_plan_obj.has_poly:
            raise TypeError("Dense tensor backend does not support decide(), polynomials, or unhashable domains")
        selected_backend = "dense"
    elif backend == "native":
        if has_decisions:
            raise TypeError("Native frontier backend does not support decide()")
        selected_backend = "native"
    elif backend == "factored":
        if has_decisions:
            raise TypeError("Factored frontier backend does not support decide()")
        selected_backend = "factored"
    elif backend == "circuit":
        if has_decisions:
            raise TypeError("Knowledge-compilation circuit backend does not support decide()")
        selected_backend = "circuit"
    elif backend == "frontier":
        selected_backend = "frontier"
    else:
        selected_backend = "frontier"
        if (
            not has_decisions
            and not ntt_fastpath
            and not preprocess_unsat
            and tree_plan_obj is not None
            and len(tree_plan_obj.choice_nids) >= 4
            and tree_plan_obj.treewidth < len(tree_plan_obj.choice_nids) - 1
            and peak_bits >= 6.0
            and tree_plan_obj.peak_bag_bits <= peak_bits - 1.5
        ):
            selected_backend = "tree"
        if (
            not has_decisions
            and not ntt_fastpath
            and not preprocess_unsat
            and factored_comps >= 2
            and peak_bits >= 6.0
            and factored_peak_bits <= peak_bits - 1.5
            and (
                selected_backend != "tree"
                or factored_peak_bits < tree_plan_obj.peak_bag_bits - 0.5
            )
        ):
            selected_backend = "factored"

    raw_backends: list[tuple[str, float, float, float, float, str]] = [
        (
            "frontier",
            round(peak_bits, 9),
            round(total_work_bits, 9),
            frontier_est_states,
            frontier_mem_mb,
            f"planner={selected_planner}, {peak_live} live vars",
        )
    ]
    if tree_plan_obj is not None:
        t_states = 2.0 ** min(max(0.0, tree_plan_obj.peak_bag_bits), 60.0)
        raw_backends.append(
            (
                "tree",
                round(tree_plan_obj.peak_bag_bits, 9),
                round(tree_plan_obj.total_work_bits, 9),
                t_states,
                tree_plan_obj.estimate_memory_mb(),
                f"treewidth={tree_plan_obj.treewidth}, {len(tree_plan_obj.bags)} bags, {tree_plan_obj.method}",
            )
        )
    if not has_decisions and (backend == "factored" or factored_peak_bits < peak_bits - 0.25 or factored_comps > 1):
        raw_backends.append(
            (
                "factored",
                round(factored_peak_bits, 9),
                round(factored_work_bits, 9),
                factored_est_states,
                factored_mem_mb,
                f"up to {factored_comps} independent factor(s)",
            )
        )
    if selected_backend == "native":
        bps = estimate_frontier_bytes_per_state(peak_live, native=True, value_bits=value_bits)
        raw_backends.append((
            "native", peak_bits, total_work_bits, frontier_est_states,
            frontier_est_states * bps / (1024 * 1024), "Rust frontier",
        ))
    elif selected_backend == "dense":
        from twofoil.tensor import compile_dense_plan

        dense = compile_dense_plan(tree_plan_obj, keep_output=keep_output)
        assert dense is not None
        raw_backends.append((
            "dense", dense.peak_bits, dense.total_work_bits, dense.peak_entries,
            dense.estimate_memory_mb(), f"{len(dense.contractions)} contractions (f64 estimate)",
        ))
    elif selected_backend == "circuit":
        raw_backends.append((
            "circuit", peak_bits, total_work_bits, frontier_est_states,
            frontier_mem_mb, "canonical smooth d-DNNF / BDD circuit (O(|C|) repeated queries)",
        ))
    raw_backends.sort(key=lambda item: (item[1], item[2], item[0]))
    backend_candidates = tuple(
        BackendCandidate(
            name=bname,
            peak_width_bits=pw,
            total_work_bits=tw_b,
            estimated_states=es,
            estimated_memory_mb=em,
            details=det,
            selected=(bname == selected_backend),
        )
        for bname, pw, tw_b, es, em, det in raw_backends
    )

    planning_time_s = time.perf_counter() - t_plan_start

    return CompiledPlan(
        program_name=prog.name,
        nodes=tuple(nodes),
        steps=tuple(steps),
        output_nid=eff_output_nid,
        output_structure=eff_output_structure,
        keep_output=keep_output,
        peak_live_vars=peak_live,
        peak_cut_bits=peak_bits,
        perimeter_lower_bound=sweep.perimeter_cost,
        sweep_angle=sweep.sweep_angle,
        positions_2d=sweep.positions,
        eliminated_abelian_vars=eliminated_abelian,
        eliminated_uniform_domain_sizes=tuple(uniform_sizes),
        bypass_wires=tuple(bypass_wires),
        has_decisions=has_decisions,
        max_possible_paths=max_paths,
        ntt_fastpath=ntt_fastpath,
        ntt_folds=ntt_folds,
        unconstrained_cut_bits=unconstrained_bits,
        total_work_bits=total_work_bits,
        total_bit_rent=total_bit_rent,
        planning_time_s=planning_time_s,
        selected_planner=selected_planner,
        candidate_plans=candidate_plans,
        geometric_cut_bits=sweep.geometric_cut_bits,
        slicing_candidates=slicing_cands,
        abelian_blocks=abelian_meta.num_blocks,
        abelian_peak_cut_rank=abelian_meta.peak_cut_rank,
        selected_backend=selected_backend,
        backend_candidates=backend_candidates,
        tree_plan=tree_plan_obj,
        preprocess_summary=preprocess_summary,
        preprocess_unsat=preprocess_unsat,
        preprocess_prior_ratio=preprocess_prior_ratio,
        preprocess_components=preprocess_components,
    )


def _build_dag_hypergraph(
    nodes: Sequence[Node],
    ordered: Sequence[Node],
    needed: set[int],
    requires: Sequence[int],
    weights: Sequence[int],
    node_bits: dict[int, float],
) -> list[tuple[tuple[int, ...], float]]:
    """Build an O(|V| + |E|) bit-weighted hypergraph over branch nodes from the full DAG.

    Combines:
    - Bounded-support hyperedges for multi-variable constraints and deterministic sub-DAGs.
    - Sequential / streaming chain edges connecting branch boundaries across arbitrarily
      wide accumulators, automata, and reduction trees (never dropping wide chains and
      never building quadratic transitive closure sets).
    """
    max_dep_set = 16
    small_deps: dict[int, tuple[int, ...]] = {}
    first_branch: dict[int, int] = {}
    last_branch: dict[int, int] = {}
    chain_depth: dict[int, int] = {}
    edge_weights: dict[tuple[int, ...], float] = {}

    def _add_edge(verts: Sequence[int], w: float) -> None:
        if w <= 0.0:
            return
        key = tuple(sorted(set(verts)))
        if len(key) >= 2:
            edge_weights[key] = edge_weights.get(key, 0.0) + w

    for node in ordered:
        u = node.nid
        op = node.op
        if op in ("CHOOSE", "DECIDE", "NTT_FOLD"):
            small_deps[u] = (u,)
            first_branch[u] = u
            last_branch[u] = u
            chain_depth[u] = 0
            continue

        b_args = [a for a in node.args if a in last_branch]
        if not b_args:
            continue

        if len(b_args) == 1:
            a0 = b_args[0]
            first_branch[u] = first_branch[a0]
            last_branch[u] = last_branch[a0]
            chain_depth[u] = chain_depth[a0]
            if a0 in small_deps:
                small_deps[u] = small_deps[a0]
            continue

        # Multi-branch op: link consecutive operand boundaries (handles streaming
        # automata, grids, chains, and reduction trees in O(arity) per node).
        # Order deeper streaming state first so reversed arg order works identically.
        ordered_args = sorted(b_args, key=lambda a: (-chain_depth[a], a))
        first_branch[u] = first_branch[ordered_args[0]]
        last_branch[u] = last_branch[ordered_args[-1]]
        chain_depth[u] = max(chain_depth[a] for a in b_args) + 1

        for prev_a, cur_a in pairwise(ordered_args):
            u_b = last_branch[prev_a]
            v_b = first_branch[cur_a] if chain_depth[cur_a] > 0 else last_branch[cur_a]
            if u_b != v_b:
                carry_w = max(0.5, node_bits.get(prev_a, 1.0))
                _add_edge((u_b, v_b), carry_w)

        if all(a in small_deps for a in b_args):
            merged_set: set[int] = set()
            for a in b_args:
                merged_set.update(small_deps[a])
                if len(merged_set) > max_dep_set:
                    break
            else:
                merged = tuple(sorted(merged_set))
                small_deps[u] = merged
                # Small deterministic sub-DAG joins (e.g. clauses, parity, S-box layers)
                if 2 <= len(merged) <= 8 and chain_depth[u] <= 4:
                    op_w = max(0.5, min(node_bits.get(u, 1.0), sum(node_bits.get(v, 1.0) for v in merged)))
                    _add_edge(merged, 0.5 * op_w)

    for root_list in (requires, weights):
        for r in root_list:
            if r not in needed:
                continue
            deps = small_deps.get(r)
            if deps is not None and 2 <= len(deps) <= max_dep_set:
                avg_bits = sum(node_bits.get(v, 1.0) for v in deps) / len(deps)
                # Keep small-arity constraints crisp while preventing long streaming
                # automaton prefixes from drowning out sequential chain edges.
                scale = 1.0 if len(deps) <= 6 else 1.0 / len(deps)
                _add_edge(deps, max(1.0, avg_bits) * scale)

    return list(edge_weights.items())


def _build_eager_schedule(
    nodes: Sequence[Node],
    needed: set[int],
    requires: Sequence[int],
    weights: Sequence[int],
    branch_priority: dict[int, int],
    *,
    node_bits: dict[int, float] | None = None,
    output_nid: int | None = None,
) -> list[tuple[str, int]]:
    """Build a valid topological schedule with eager pruning and demand-driven derived ops.

    - All CONST nodes emit first (zero frontier cost; preserves repeated_blocks).
    - Ready PRIOR, REQUIRE, and WEIGHT nodes (and their unscheduled ancestor cones)
      fire immediately before the next branch so invalid paths prune early.
    - Other ready deterministic ops fire immediately only when they compress/preserve
      frontier width (killing inputs of >= equal bit-width, singly or as a small sink
      cone); otherwise they are deferred until their consumer needs them.
    """
    if node_bits is None:
        node_bits = {u: _estimate_node_bits(nodes[u]) for u in needed}

    unique_deps: dict[int, tuple[int, ...]] = {}
    children: dict[int, list[int]] = {u: [] for u in needed}
    sched_indeg: dict[int, int] = {}
    comp_indeg: dict[int, int] = {}
    rem_uses: dict[int, int] = {u: 0 for u in needed}

    for u in needed:
        deps = tuple(dict.fromkeys(a for a in nodes[u].args if a in needed))
        unique_deps[u] = deps
        sched_indeg[u] = len(deps)
        comp_indeg[u] = len(deps)
        for a in deps:
            children[a].append(u)
            rem_uses[a] += 1

    if output_nid is not None and output_nid in rem_uses:
        rem_uses[output_nid] += 1

    req_by_nid: dict[int, int] = {}
    for r in requires:
        if r in needed:
            req_by_nid[r] = req_by_nid.get(r, 0) + 1
    wt_by_nid: dict[int, int] = {}
    for w in weights:
        if w in needed:
            wt_by_nid[w] = wt_by_nid.get(w, 0) + 1

    const_nodes: list[int] = []
    ready_branch: list[int] = []
    init_det: list[int] = []
    for u in sorted(needed):
        op = nodes[u].op
        if op == "CONST":
            const_nodes.append(u)
        elif op in ("CHOOSE", "DECIDE", "NTT_FOLD"):
            ready_branch.append(u)
        elif sched_indeg[u] == 0:
            init_det.append(u)

    ready_branch.sort(key=lambda u: (branch_priority.get(u, u), u), reverse=True)

    schedule: list[tuple[str, int]] = []
    scheduled: set[int] = set()
    computable: set[int] = set()
    comp_unsched: set[int] = set()
    must_targets: set[int] = set()
    dirty_opt: set[int] = set()
    comp_child_count: dict[int, int] = {u: 0 for u in needed}

    def _is_must(u: int) -> bool:
        return nodes[u].op == "PRIOR" or u in req_by_nid or u in wt_by_nid

    def _mark_computable_from(roots_list: Sequence[int]) -> None:
        queue = deque(roots_list)
        while queue:
            u = queue.popleft()
            if u in computable:
                continue
            computable.add(u)
            if u not in scheduled and nodes[u].op not in ("CONST", "CHOOSE", "DECIDE", "NTT_FOLD"):
                comp_unsched.add(u)
                dirty_opt.add(u)
                for a in unique_deps[u]:
                    if a in comp_unsched:
                        comp_child_count[a] += 1
                if _is_must(u):
                    must_targets.add(u)
            for ch in children[u]:
                comp_indeg[ch] -= 1
                if comp_indeg[ch] == 0 and nodes[ch].op not in ("CHOOSE", "DECIDE", "NTT_FOLD"):
                    queue.append(ch)

    def _emit_node(u: int) -> None:
        scheduled.add(u)
        if u in comp_unsched:
            comp_unsched.remove(u)
            for a in unique_deps[u]:
                if a in comp_unsched:
                    comp_child_count[a] -= 1
                    dirty_opt.add(a)
        must_targets.discard(u)
        dirty_opt.discard(u)

        op = nodes[u].op
        if op == "CONST":
            schedule.append(("CONST", u))
        elif op == "CHOOSE":
            schedule.append(("CHOOSE", u))
        elif op == "DECIDE":
            schedule.append(("DECIDE", u))
        elif op == "NTT_FOLD":
            schedule.append(("NTT_FOLD", u))
        else:
            schedule.append(("OP", u))
        for _ in range(req_by_nid.get(u, 0)):
            schedule.append(("REQUIRE", u))
        for _ in range(wt_by_nid.get(u, 0)):
            schedule.append(("WEIGHT", u))

        for a in unique_deps[u]:
            rem_uses[a] -= 1
            if rem_uses[a] == 1:
                for ch in children[a]:
                    if ch in comp_unsched:
                        dirty_opt.add(ch)

        for ch in children[u]:
            sched_indeg[ch] -= 1
            if sched_indeg[ch] == 0 and ch in comp_unsched:
                dirty_opt.add(ch)

        if u not in computable:
            _mark_computable_from((u,))

    def _emit_subset_topo(subset: set[int]) -> None:
        heap: list[tuple[bool, bool, bool, int]] = []
        for u in subset:
            if sched_indeg[u] == 0:
                heapq.heappush(
                    heap,
                    (nodes[u].op != "PRIOR", u not in req_by_nid, u not in wt_by_nid, u),
                )
        emitted = 0
        target = len(subset)
        while emitted < target:
            _, _, _, u = heapq.heappop(heap)
            if u in scheduled:
                continue
            _emit_node(u)
            emitted += 1
            for ch in children[u]:
                if ch in subset and ch not in scheduled and sched_indeg[ch] == 0:
                    heapq.heappush(
                        heap,
                        (nodes[ch].op != "PRIOR", ch not in req_by_nid, ch not in wt_by_nid, ch),
                    )

    def _collect_unscheduled_cone(targets: Sequence[int], limit: int | None = None) -> set[int] | None:
        cone: set[int] = set()
        stack = [t for t in targets if t not in scheduled]
        while stack:
            v = stack.pop()
            if v in cone or v in scheduled:
                continue
            cone.add(v)
            if limit is not None and len(cone) > limit:
                return None
            for a in unique_deps[v]:
                if a not in scheduled and a not in cone:
                    stack.append(a)
        return cone

    # 1. Always emit all CONST nodes first (preserves repeated_blocks compatibility).
    for c in const_nodes:
        _emit_node(c)
    if init_det:
        _mark_computable_from(init_det)

    def _drain_ready() -> None:
        while True:
            # Phase A: Fire all computable PRIOR / REQUIRE / WEIGHT cones immediately.
            if must_targets:
                cone = _collect_unscheduled_cone(list(must_targets))
                assert cone is not None
                _emit_subset_topo(cone)
                continue

            # Phase B: Fire compressing single ops or small sink cones in comp_unsched.
            if not dirty_opt:
                break

            fired = False
            # Fast pass: single ready ops whose dying inputs >= output bits
            candidates = sorted(dirty_opt)
            dirty_opt.clear()
            for u in candidates:
                if u not in comp_unsched or sched_indeg[u] != 0:
                    continue
                dying_bits = 0.0
                has_dying = False
                for a in unique_deps[u]:
                    if nodes[a].op != "CONST" and rem_uses[a] == 1:
                        has_dying = True
                        dying_bits += node_bits.get(a, 1.0)
                if has_dying and dying_bits >= node_bits.get(u, 1.0) - 1e-9:
                    _emit_node(u)
                    fired = True
                    if must_targets:
                        break
            if fired:
                continue

            # Second pass: small multi-op sink cones (e.g., `where(x > 30, 30, x)`)
            for v in candidates:
                if v not in comp_unsched or comp_child_count[v] > 0:
                    continue
                cone = _collect_unscheduled_cone((v,), limit=16)
                if cone is None or len(cone) < 2:
                    continue
                ext_uses: dict[int, int] = {}
                int_uses: dict[int, int] = {w: 0 for w in cone}
                for w in cone:
                    for a in unique_deps[w]:
                        if a in cone:
                            int_uses[a] += 1
                        elif nodes[a].op != "CONST":
                            ext_uses[a] = ext_uses.get(a, 0) + 1
                dying_bits = sum(
                    node_bits.get(a, 1.0)
                    for a, cnt in ext_uses.items()
                    if cnt == rem_uses[a]
                )
                if dying_bits <= 0.0:
                    continue
                esc_bits = sum(
                    node_bits.get(w, 1.0)
                    for w in cone
                    if rem_uses[w] > int_uses[w]
                )
                if dying_bits >= esc_bits - 1e-9:
                    _emit_subset_topo(cone)
                    fired = True
                    break

            if not fired:
                break

    # 2. Main loop: drain must/compressing ops, then emit next branch.
    while ready_branch:
        _drain_ready()
        _emit_node(ready_branch.pop())

    # 3. Flush all remaining deterministic ops (including output_nid and its cone).
    _drain_ready()
    if comp_unsched:
        _emit_subset_topo(set(comp_unsched))

    assert len(scheduled) == len(needed), "Cycle detected in traced DAG"
    return schedule


_CHEAP_REMATERIALIZE_OPS = frozenset({
    "NEG", "LNOT", "ADD", "SUB", "MUL", "XOR", "BAND", "BOR",
    "EQ", "NE", "LT", "LE", "GT", "GE", "LSHIFT", "RSHIFT",
})


def _rematerialize_cheap_ops(
    schedule: list[tuple[str, int]],
    nodes: Sequence[Node],
    node_bits: dict[int, float],
    output_nid: int | None,
    protected_nids: set[int],
) -> tuple[list[tuple[str, int]], list[Node], dict[int, float]]:
    """Avoid carrying cheap 1-input derived ops (e.g. `1 - x`, shifts, masks) across branches.

    When a cheap pure op `u = f(a, consts)` crosses branch boundaries while its
    source `a` is already live (or `bits[a] <= bits[u]`), clones `u` just-in-time
    inside each consumer epoch so `u` never bloats the frontier tuple alongside `a`.
    Preserves strict SSA by assigning fresh node IDs to clones.
    """
    cur_sched = schedule
    cur_nodes: list[Node] | None = None
    cur_bits: dict[int, float] | None = None

    for _ in range(4):
        n_steps = len(cur_sched)
        active_nodes = cur_nodes if cur_nodes is not None else nodes
        active_bits = cur_bits if cur_bits is not None else node_bits

        epoch = [0] * n_steps
        ep = 0
        write_t: dict[int, int] = {}
        reads_of: dict[int, list[int]] = {}
        for t, (kind, nid) in enumerate(cur_sched):
            if kind in ("CHOOSE", "DECIDE", "NTT_FOLD"):
                ep += 1
            epoch[t] = ep
            w = _step_writes(kind, nid)
            if w is not None and active_nodes[w].op != "CONST":
                write_t[w] = t
            for r in _step_reads(kind, nid, active_nodes):
                if active_nodes[r].op != "CONST":
                    reads_of.setdefault(r, []).append(t)

        if ep == 0:
            break

        removed_indices: set[int] = set()
        insert_before: dict[int, list[tuple[str, int]]] = {}
        insert_after: dict[int, list[tuple[str, int]]] = {}
        touched_steps: set[int] = set()
        rewritten_sched = list(cur_sched)
        changed = False

        # Scan in reverse schedule order (consumers before producers)
        for t in range(n_steps - 1, -1, -1):
            kind, u = cur_sched[t]
            if kind != "OP" or u == output_nid or u in protected_nids:
                continue
            if t in touched_steps:
                continue
            node = active_nodes[u]
            if node.op not in _CHEAP_REMATERIALIZE_OPS:
                continue

            non_const_args = [a for a in node.args if active_nodes[a].op != "CONST"]
            if len(non_const_args) != 1:
                continue
            if node.op in ("LSHIFT", "RSHIFT"):
                # Only rematerialize shifts by safe small nonnegative integer constants.
                shift_arg = node.args[1]
                if active_nodes[shift_arg].op != "CONST":
                    continue
                sv = active_nodes[shift_arg].data
                if type(sv) is not int or not (0 <= sv <= 4096):
                    continue

            a = non_const_args[0]
            if a not in write_t:
                continue
            reads = reads_of.get(u)
            if not reads:
                continue
            if any(rt in touched_steps for rt in reads):
                continue

            # Group reads by branch epoch
            groups: list[tuple[int, list[int]]] = []
            for rt in reads:
                e_rt = epoch[rt]
                if groups and groups[-1][0] == e_rt:
                    groups[-1][1].append(rt)
                else:
                    groups.append((e_rt, [rt]))

            # If u never crosses a branch from its birth to its last read, nothing to do.
            if len(groups) == 1 and groups[0][0] == epoch[t]:
                continue

            # Find last use of `a` outside of `t` itself
            if a == output_nid:
                t_a_other = n_steps
            else:
                a_reads = reads_of.get(a, ())
                t_a_other = -1
                for ar in a_reads:
                    if ar != t and ar > t_a_other:
                        t_a_other = ar

            # If `a` has no uses after `t`, `a` already dies at `t` (no overlap with `u`).
            if t_a_other <= t:
                continue

            ba = active_bits.get(a, 1.0)
            bu = active_bits.get(u, 1.0)
            remat_all = ba <= bu + 1e-9

            if remat_all:
                remat_groups = groups
                tail_groups: list[tuple[int, list[int]]] = []
            else:
                # Only rematerialize in epochs where `a` is already alive past the group.
                remat_groups = [g for g in groups if g[1][-1] < t_a_other]
                tail_groups = [g for g in groups if g[1][-1] >= t_a_other]
                if not remat_groups:
                    continue

            if cur_nodes is None:
                cur_nodes = list(nodes)
                cur_bits = dict(node_bits)
                active_nodes = cur_nodes
                active_bits = cur_bits

            changed = True
            removed_indices.add(t)
            touched_steps.add(t)
            touched_steps.update(reads)

            # Reuse original `u` for the first remat group (or tail) and clone for the rest.
            def _rewrite_group(target_nid: int, group_reads: list[int]) -> None:
                if target_nid == u:
                    return
                for rt in group_reads:
                    rk, rn = rewritten_sched[rt]
                    if rk in ("REQUIRE", "WEIGHT") and rn == u:
                        rewritten_sched[rt] = (rk, target_nid)
                    elif rk == "OP":
                        cnode = active_nodes[rn]
                        new_args = tuple(target_nid if x == u else x for x in cnode.args)
                        if new_args != cnode.args:
                            active_nodes[rn] = Node(
                                cnode.nid,
                                cnode.op,
                                new_args,
                                cnode.data,
                                cnode.name,
                                cnode.domain_bits,
                            )

            reuse_u_used = False
            for _, g_reads in remat_groups:
                if not reuse_u_used and not tail_groups:
                    reuse_u_used = True
                    target_nid = u
                else:
                    target_nid = len(active_nodes)
                    active_nodes.append(
                        Node(target_nid, node.op, node.args, node.data, node.name, node.domain_bits)
                    )
                    active_bits[target_nid] = bu
                insert_before.setdefault(g_reads[0], []).append(("OP", target_nid))
                _rewrite_group(target_nid, g_reads)

            if tail_groups:
                # Place original `u` right after `t_a_other` (or right before first tail read
                # if earlier) so larger `a` dies immediately before the next branch.
                first_tail_t = tail_groups[0][1][0]
                if 0 <= t_a_other < first_tail_t:
                    insert_after.setdefault(t_a_other, []).append(("OP", u))
                else:
                    insert_before.setdefault(first_tail_t, []).append(("OP", u))

        if not changed:
            break

        new_sched: list[tuple[str, int]] = []
        for t, item in enumerate(rewritten_sched):
            if t in insert_before:
                new_sched.extend(insert_before[t])
            if t not in removed_indices:
                new_sched.append(item)
            if t in insert_after:
                new_sched.extend(insert_after[t])
        cur_sched = new_sched

    if cur_nodes is None:
        return cur_sched, list(nodes), node_bits
    return cur_sched, cur_nodes, cur_bits


def _step_reads(kind: str, nid: int, nodes: Sequence[Node]) -> tuple[int, ...]:
    if kind in ("REQUIRE", "WEIGHT"):
        return (nid,)
    if kind in ("CONST", "CHOOSE", "DECIDE", "NTT_FOLD"):
        return ()
    return nodes[nid].args


def _step_writes(kind: str, nid: int) -> int | None:
    if kind in ("REQUIRE", "WEIGHT"):
        return None
    return nid


def _simulate_schedule_metrics(
    schedule: Sequence[tuple[str, int]],
    nodes: Sequence[Node],
    output_nid: int | None,
    *,
    node_bits: dict[int, float] | None = None,
) -> tuple[tuple[float, float, float], int]:
    """Return ((peak_cut_bits, total_work_bits, total_bit_rent), peak_live_vars) in O(|schedule|).

    Scores schedules by:
        cost(pi) = (max_t B_t, log2(sum_t 2^{B_t}), sum_t B_t)
    where B_t = sum_{v in F_t} log2(|D_v|).
    """
    if node_bits is None:
        node_bits = _estimate_all_node_bits(nodes)

    last_use: dict[int, int] = {}
    for t, (kind, nid) in enumerate(schedule):
        for r in _step_reads(kind, nid, nodes):
            if nodes[r].op != "CONST":
                last_use[r] = t
    if output_nid is not None and nodes[output_nid].op != "CONST":
        last_use[output_nid] = len(schedule)

    dies_at: dict[int, list[int]] = {}
    for v, lu in last_use.items():
        dies_at.setdefault(lu, []).append(v)

    live: set[int] = set()
    cur_bits = 0.0
    peak_bits = 0.0
    peak_vars = 0
    rent_bits = 0.0
    step_bits: list[float] = []
    for t, (kind, nid) in enumerate(schedule):
        w = _step_writes(kind, nid)
        if w is not None and nodes[w].op != "CONST" and w not in live:
            live.add(w)
            cur_bits += node_bits.get(w, 0.0)
        b_t = cur_bits if cur_bits > 0.0 else 0.0
        step_bits.append(b_t)
        if b_t > peak_bits:
            peak_bits = b_t
        if len(live) > peak_vars:
            peak_vars = len(live)
        rent_bits += b_t
        # Drop dead newly-written value (never read) and any values with last_use == t
        if w is not None and w in live and last_use.get(w, -1) <= t:
            live.discard(w)
            cur_bits -= node_bits.get(w, 0.0)
        for v in dies_at.get(t, ()):
            if v in live:
                live.discard(v)
                cur_bits -= node_bits.get(v, 0.0)
    work_bits = log2_sum_exp2(step_bits)
    return (round(peak_bits, 9), round(work_bits, 9), round(rent_bits, 9)), peak_vars


def _simulate_peak_live(
    schedule: Sequence[tuple[str, int]],
    nodes: Sequence[Node],
    output_nid: int | None,
    *,
    node_bits: dict[int, float] | None = None,
) -> tuple[float, float, float]:
    """Return work-aware schedule cost (peak_cut_bits, total_work_bits, total_bit_rent)."""
    score, _ = _simulate_schedule_metrics(schedule, nodes, output_nid, node_bits=node_bits)
    return score


def _estimate_node_bits(node: Node) -> float:
    """Single-node bit estimate fallback when full DAG propagation is unavailable."""
    if node.domain_bits is not None:
        return node.domain_bits
    if node.op == "CONST":
        return 0.0
    if node.op in ("CHOOSE", "DECIDE"):
        dom = node.data[0]
        return math.log2(max(1, len(dom)))
    if node.op == "NTT_FOLD":
        return math.log2(max(1, node.data.out_span))
    if node.op in ("EQ", "NE", "LT", "LE", "GT", "GE", "LAND", "LOR", "LNOT", "AFFINE_BIT"):
        return 1.0
    if node.op == "AFFINE_MOD":
        return math.log2(max(1, node.data[0]))
    return 2.0


def _estimate_all_node_bits(
    nodes: Sequence[Node],
    ordered: Sequence[Node] | None = None,
) -> dict[int, float]:
    """Propagate exact domain-size / range upper bounds in bits across the SSA DAG."""
    if ordered is None:
        ordered = dependency_order(nodes, range(len(nodes)))

    bits: dict[int, float] = {}
    int_range: dict[int, tuple[int, int]] = {}

    for node in ordered:
        u, op, args = node.nid, node.op, node.args
        if op == "CONST":
            bits[u] = 0.0
            if type(node.data) in (int, bool):
                v = int(node.data)
                int_range[u] = (v, v)
            continue

        if op in ("CHOOSE", "DECIDE"):
            dom, wts = node.data
            if op == "CHOOSE" and wts is not None and not any(isinstance(w, Poly) for w in wts):
                active = [x for x, w in zip(dom, wts) if w != 0]
            else:
                active = list(dom)
            try:
                n_vals = len(set(active))
            except TypeError:
                n_vals = len(active)
            bits[u] = math.log2(max(1, n_vals))
            if active and all(type(x) in (int, bool) for x in active):
                ints = [int(x) for x in active]
                int_range[u] = (min(ints), max(ints))
            if node.domain_bits is not None:
                bits[u] = min(bits[u], node.domain_bits)
            continue

        if op == "NTT_FOLD":
            fold = node.data
            bits[u] = math.log2(max(1, fold.out_span))
            if fold.kind == "ADD":
                int_range[u] = (fold.const_offset, fold.const_offset + max(1, fold.out_span) - 1)
            elif fold.const_offset == 0:
                int_range[u] = (0, max(1, fold.out_span) - 1)
            continue

        in_bits = sum(bits.get(a, 0.0) for a in args)

        if op in ("EQ", "NE", "LT", "LE", "GT", "GE", "LAND", "LOR", "LNOT"):
            bval = min(1.0, in_bits)
            int_range[u] = (0, 1)
        elif op == "NEG":
            a = args[0]
            bval = bits.get(a, 0.0)
            ra = int_range.get(a)
            if ra is not None:
                int_range[u] = (-ra[1], -ra[0])
        elif op == "ADD":
            a, b = args
            bval = in_bits
            ra, rb = int_range.get(a), int_range.get(b)
            if ra is not None and rb is not None:
                lo, hi = ra[0] + rb[0], ra[1] + rb[1]
                int_range[u] = (lo, hi)
                bval = min(math.log2(max(1, hi - lo + 1)), bval)
        elif op == "SUB":
            a, b = args
            bval = in_bits
            ra, rb = int_range.get(a), int_range.get(b)
            if ra is not None and rb is not None:
                lo, hi = ra[0] - rb[1], ra[1] - rb[0]
                int_range[u] = (lo, hi)
                bval = min(math.log2(max(1, hi - lo + 1)), bval)
        elif op == "MUL":
            a, b = args
            bval = in_bits
            ra, rb = int_range.get(a), int_range.get(b)
            if ra is not None and rb is not None:
                ps = (ra[0] * rb[0], ra[0] * rb[1], ra[1] * rb[0], ra[1] * rb[1])
                lo, hi = min(ps), max(ps)
                int_range[u] = (lo, hi)
                bval = min(math.log2(max(1, hi - lo + 1)), bval)
        elif op == "MOD":
            a, b = args
            bval = in_bits
            rb = int_range.get(b)
            if rb is not None and rb[0] > 0:
                hi = rb[1] - 1
                int_range[u] = (0, hi)
                bval = min(math.log2(max(1, hi + 1)), bval)
        elif op == "FLOORDIV":
            a, b = args
            bval = in_bits
            ra, rb = int_range.get(a), int_range.get(b)
            if ra is not None and rb is not None and (rb[0] > 0 or rb[1] < 0):
                qs = (ra[0] // rb[0], ra[0] // rb[1], ra[1] // rb[0], ra[1] // rb[1])
                lo, hi = min(qs), max(qs)
                int_range[u] = (lo, hi)
                bval = min(math.log2(max(1, hi - lo + 1)), bval)
        elif op == "BAND":
            a, b = args
            bval = in_bits
            ra, rb = int_range.get(a), int_range.get(b)
            if ra is not None and rb is not None and ra[0] >= 0 and rb[0] >= 0:
                hi = min(ra[1], rb[1])
                int_range[u] = (0, hi)
                cand = math.log2(max(1, hi + 1))
                if ra[0] == ra[1]:
                    cand = min(cand, float(ra[0].bit_count()))
                if rb[0] == rb[1]:
                    cand = min(cand, float(rb[0].bit_count()))
                bval = min(cand, bval)
            else:
                for rconst in (ra, rb):
                    if rconst is not None and rconst[0] == rconst[1] >= 0:
                        m = rconst[0]
                        int_range[u] = (0, m)
                        bval = min(float(m.bit_count()), math.log2(max(1, m + 1)), bval)
                        break
        elif op in ("BOR", "XOR"):
            a, b = args
            bval = in_bits
            ra, rb = int_range.get(a), int_range.get(b)
            if ra is not None and rb is not None and ra[0] >= 0 and rb[0] >= 0:
                bl = max(ra[1].bit_length(), rb[1].bit_length())
                int_range[u] = (0, (1 << bl) - 1)
                bval = min(float(bl), bval)
        elif op == "LSHIFT":
            a, b = args
            bval = in_bits
            ra, rb = int_range.get(a), int_range.get(b)
            if ra is not None and rb is not None and 0 <= rb[0] and rb[1] <= 4096:
                vs = (ra[0] << rb[0], ra[0] << rb[1], ra[1] << rb[0], ra[1] << rb[1])
                int_range[u] = (min(vs), max(vs))
        elif op == "RSHIFT":
            a, b = args
            bval = in_bits
            ra, rb = int_range.get(a), int_range.get(b)
            if ra is not None and rb is not None and rb[0] >= 0:
                vs = (ra[0] >> rb[0], ra[0] >> rb[1], ra[1] >> rb[0], ra[1] >> rb[1])
                lo, hi = min(vs), max(vs)
                int_range[u] = (lo, hi)
                bval = min(math.log2(max(1, hi - lo + 1)), bval)
        elif op == "WHERE":
            _, t_arg, f_arg = args
            bt, bf = bits.get(t_arg, 0.0), bits.get(f_arg, 0.0)
            union_bits = max(bt, bf) + math.log2(1.0 + 2.0 ** (-abs(bt - bf)))
            bval = min(union_bits, in_bits)
            rt, rf = int_range.get(t_arg), int_range.get(f_arg)
            if rt is not None and rf is not None:
                lo, hi = min(rt[0], rf[0]), max(rt[1], rf[1])
                int_range[u] = (lo, hi)
                bval = min(bval, math.log2(max(1, hi - lo + 1)))
        elif op == "TUPLE":
            bval = in_bits
        elif op == "AFFINE_MOD":
            q = node.data[0]
            int_range[u] = (0, q - 1)
            bval = min(math.log2(max(1, q)), in_bits)
        elif op == "AFFINE_BIT":
            int_range[u] = (0, 1)
            bval = min(1.0, in_bits)
        elif op == "AFFINE_XOR":
            if all(a in int_range and int_range[a][0] >= 0 for a in args):
                bl = max([int(node.data).bit_length()] + [int_range[a][1].bit_length() for a in args])
                int_range[u] = (0, (1 << bl) - 1)
                bval = min(float(bl), in_bits)
            else:
                bval = min(max((bits.get(a, 0.0) for a in args), default=0.0), in_bits)
        elif op == "PRIOR":
            try:
                n_vals = len(set(node.data))
            except TypeError:
                n_vals = len(node.data)
            bval = min(math.log2(max(1, n_vals)), in_bits)
        elif op == "CALL":
            bval = min(node.domain_bits, in_bits) if node.domain_bits is not None else in_bits
        else:
            bval = in_bits

        if node.domain_bits is not None:
            bval = min(bval, node.domain_bits)
        bits[u] = bval

    return bits


def _compute_liveness_and_bypass(
    schedule: Sequence[tuple[str, int]],
    nodes: Sequence[Node],
    output_nid: int | None,
    *,
    node_bits: dict[int, float] | None = None,
) -> tuple[list[Step], int, float, float, float, list[BypassWire]]:
    """Compute exact per-step live sets, work-aware cost metrics, and Section 17 bypass wires."""
    if node_bits is None:
        node_bits = _estimate_all_node_bits(nodes)
    # Constants never need to live on the frontier state tuple!
    const_nids = {n.nid for n in nodes if n.op == "CONST"}

    last_use: dict[int, int] = {}
    read_steps: dict[int, list[int]] = {}
    write_step: dict[int, int] = {}

    for t, (kind, nid) in enumerate(schedule):
        w = _step_writes(kind, nid)
        if w is not None and w not in const_nids:
            write_step[w] = t
        for r in _step_reads(kind, nid, nodes):
            if r not in const_nids:
                last_use[r] = t
                read_steps.setdefault(r, []).append(t)

    if output_nid is not None and output_nid not in const_nids:
        last_use[output_nid] = len(schedule)
        read_steps.setdefault(output_nid, []).append(len(schedule))

    steps: list[Step] = []
    live: list[int] = []
    peak_live = 0
    peak_bits = 0.0
    rent_bits = 0.0
    step_bits: list[float] = []

    for t, (kind, nid) in enumerate(schedule):
        live_in = tuple(live)
        in_index = {v: i for i, v in enumerate(live_in)}

        w = _step_writes(kind, nid)
        after_write = list(live_in)
        if w is not None and w not in const_nids and w not in in_index:
            after_write.append(w)

        if len(after_write) > peak_live:
            peak_live = len(after_write)
        cur_bits = sum(node_bits.get(v, 0.0) for v in after_write)
        step_bits.append(cur_bits)
        rent_bits += cur_bits
        if cur_bits > peak_bits:
            peak_bits = cur_bits

        drop: list[int] = []
        live_out_list: list[int] = []
        keep_indices: list[int] = []
        for idx, v in enumerate(after_write):
            if last_use.get(v, -1) <= t:
                drop.append(v)
            else:
                live_out_list.append(v)
                keep_indices.append(idx)

        steps.append(
            Step(
                kind=kind,
                nid=nid,
                node=nodes[nid],
                live_in=live_in,
                live_out=tuple(live_out_list),
                drop_after=tuple(drop),
                in_index=in_index,
                keep_indices=tuple(keep_indices),
            )
        )
        live = live_out_list

    # Identify bypass wires (ATG Section 17): variables live across >= 2 branching
    # steps without being read during that interval.
    branch_prefix = [0]
    for kind, _ in schedule:
        branch_prefix.append(branch_prefix[-1] + (kind in ("CHOOSE", "DECIDE", "NTT_FOLD")))
    bypass_wires: list[BypassWire] = []
    for v, t_start in write_step.items():
        r_list = read_steps.get(v, [])
        if not r_list:
            continue
        # Check intervals between consecutive touches [prev_t, next_t]
        touches = [t_start] + sorted(r_list)
        best_gap = (0, 0, 0)  # (skipped_branches, start, end)
        for a, b in pairwise(touches):
            skipped = branch_prefix[b] - branch_prefix[a + 1]
            if skipped >= 2 and skipped > best_gap[0]:
                best_gap = (skipped, a, b)
        if best_gap[0] >= 2:
            bypass_wires.append(
                BypassWire(
                    nid=v,
                    name=nodes[v].name,
                    start_step=best_gap[1],
                    end_step=best_gap[2],
                    skipped_branches=best_gap[0],
                )
            )

    work_bits = log2_sum_exp2(step_bits)
    return steps, peak_live, peak_bits, work_bits, rent_bits, bypass_wires


def _compute_unconstrained_cut_bits(
    steps: Sequence[Step],
    nodes: Sequence[Node],
    bypass_wires: Sequence[BypassWire],
) -> float:
    """Proven lower bound on log2(frontier states) prior to any pruning step.

    Before the first REQUIRE or WEIGHT step, every live CHOOSE/DECIDE variable
    ranges independently over its distinct nonzero-weight domain values.
    Variables actively factored out by a bypass wire at step `t` are excluded
    from the inner cut at `t`, and re-included once the bypass wire ends.
    """
    branch_bits: dict[int, float] = {}
    best = 0.0
    for t, step in enumerate(steps):
        if step.kind in ("REQUIRE", "WEIGHT"):
            break
        bypassed_at_t = {
            bw.nid for bw in bypass_wires if bw.start_step + 1 <= t < bw.end_step
        }
        in_bits = sum(
            branch_bits[v]
            for v in step.live_in
            if v in branch_bits and v not in bypassed_at_t
        )
        if in_bits > best:
            best = in_bits

        if step.kind in ("CHOOSE", "DECIDE"):
            dom, wts = step.node.data
            if step.kind == "DECIDE" or wts is None:
                distinct_n = len(set(dom))
            else:
                distinct_n = len({v for v, w in zip(dom, wts) if w != 0})
            branch_bits[step.nid] = math.log2(max(1, distinct_n))

        bypassed_after_t = {
            bw.nid for bw in bypass_wires if bw.start_step + 1 <= t + 1 < bw.end_step
        }
        out_bits = sum(
            branch_bits[v]
            for v in step.live_out
            if v in branch_bits and v not in bypassed_after_t
        )
        if out_bits > best:
            best = out_bits
    return best
