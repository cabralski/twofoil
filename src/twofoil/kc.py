"""Knowledge-compilation backend: canonical smooth deterministic decomposable NNF (d-DNNF / BDD / MDD).

Follows the `Dice` / `d4` compilation architecture: compiles a discrete Twofoil
`TracedProgram` once into a canonical hash-consed decision-diagram / d-DNNF
circuit (with decomposable `AND` nodes for independent connected components and
smooth deterministic `DECISION` nodes within each component) so repeated
queries—`count`, `prob`, `dist`, `marginals`, `sample`, `leakage`, conditioning
on evidence, and exact parameter `sensitivity` / `what_if`—all run in linear
time `O(|C|)` in circuit size without re-tracing or re-running DP from scratch.
"""

from __future__ import annotations

import bisect
import math
import random
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from twofoil.compiler import CompiledPlan, Step, compile_program
from twofoil.engine import (
    DEFAULT_MAX_FRONTIER_STATES,
    ExecutionStats,
    FrontierTooWideError,
    _compile_op_eval,
    _eval_op,
    _reconstruct_output,
    resolve_frontier_limit,
)
from twofoil.ir import Node, TracedProgram, trace
from twofoil.semirings import Poly

Program = Callable[[], Any] | TracedProgram


def _to_exact_num(val: Any) -> int | Fraction:
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, int):
        return val
    if isinstance(val, Fraction):
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite weight {val!r} is not supported in CompiledCircuit")
        return Fraction(str(val))
    raise TypeError(f"Unsupported weight type {type(val).__name__} in CompiledCircuit")


def _to_fraction(val: Any) -> Fraction:
    if isinstance(val, Fraction):
        return val
    if isinstance(val, bool):
        return Fraction(int(val))
    if isinstance(val, int):
        return Fraction(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite weight {val!r}")
        return Fraction(str(val))
    raise TypeError(f"Unsupported numeric value {type(val).__name__}")


def _is_hashable(value: Any) -> bool:
    try:
        hash(value)
    except TypeError:
        return False
    return True


@dataclass(frozen=True)
class CircuitNode:
    """Single canonical node in a compiled smooth d-DNNF / decision-diagram circuit.

    Node kinds:
    - ``"FALSE"``: unsatisfiable / zero-mass terminal (always ``nid == 0``).
    - ``"TRUE"``: unit-mass terminal (always ``nid == 1``).
    - ``"OUTPUT"``: unit-mass terminal tagged with a program return ``value``.
    - ``"DECISION"``: deterministic smooth decision on variable ``var_name``
      with ``branches = ((branch_idx, domain_value, child_nid), ...)``.
    - ``"AND"``: decomposable conjunction over variable-disjoint ``children``.
    - ``"SCALE"``: exact constant weight multiplier ``factor`` over ``children[0]``.
    """

    nid: int
    kind: str
    var_name: str | None = None
    var_nid: int | None = None
    # For DECISION: tuple of (branch_idx, domain_value, child_nid)
    branches: tuple[tuple[int, Any, int], ...] = ()
    # For AND / SCALE: child node IDs
    children: tuple[int, ...] = ()
    # For OUTPUT: output key; for SCALE: exact int | Fraction weight
    value: Any = None


@dataclass(frozen=True)
class CircuitStats:
    """Structural and compilation statistics for a `CompiledCircuit`."""

    program_name: str
    num_variables: int
    num_nodes: int
    num_edges: int
    num_decision_nodes: int
    num_and_nodes: int
    num_scale_nodes: int
    num_output_terminals: int
    num_components: int
    is_smooth: bool
    is_deterministic: bool
    is_decomposable: bool
    is_binary_bdd: bool
    compilation_time_s: float
    peak_compilation_states: int
    raw_frontier_states: int

    @property
    def compression_ratio(self) -> float:
        """Ratio of raw forward-frontier states to canonical compiled circuit nodes."""
        if self.num_nodes <= 0:
            return 1.0
        return self.raw_frontier_states / self.num_nodes


@dataclass(frozen=True)
class SensitivityReport:
    """Exact parameter sensitivity analysis computed in one `O(|C|)` circuit pass.

    - ``prob``: baseline constraint-satisfaction probability ``P(E)``.
    - ``total_mass``: baseline unnormalized weighted count ``Z``.
    - ``branch_dz_dw``: exact ``dZ / dw_{X, b}`` for each variable ``X`` and branch slot ``b``.
    - ``conditional_prob``: exact ``P(E | X = v)`` (averaged over duplicate slots if any).
    - ``binary_derivative``: exact ``dP(E) / dp_X = P(E | X=1) - P(E | X=0)`` for binary ``(0, 1)`` choices.
    - ``max_swing``: ``max_v P(E | X = v) - min_v P(E | X = v)`` for each variable.
    """

    prob: Fraction | float
    total_mass: Fraction | float
    branch_dz_dw: dict[str, tuple[Fraction | float, ...]]
    conditional_prob: dict[str, dict[Any, Fraction | float]]
    binary_derivative: dict[str, Fraction | float]
    max_swing: dict[str, Fraction | float]
    query_time_s: float

    def top_influential(self, k: int = 10) -> list[tuple[str, Fraction | float]]:
        """Return up to ``k`` variables ranked by descending ``max_swing``."""
        ranked = sorted(
            self.max_swing.items(),
            key=lambda kv: (-float(abs(kv[1])), kv[0]),
        )
        return ranked[:k]


class _CircuitBuilder:
    """Hash-consed bottom-up builder for canonical smooth d-DNNF circuits."""

    def __init__(self) -> None:
        self.nodes: list[CircuitNode] = [
            CircuitNode(nid=0, kind="FALSE"),
            CircuitNode(nid=1, kind="TRUE"),
        ]
        self.false_id = 0
        self.true_id = 1
        self._output_table: dict[tuple[type, Any], int] = {}
        self._decision_table: dict[tuple[str, tuple[tuple[int, int], ...]], int] = {}
        self._and_table: dict[tuple[int, ...], int] = {}
        self._scale_table: dict[tuple[type, Any, int], int] = {}

    def make_output(self, val: Any) -> int:
        key = (type(val), val)
        nid = self._output_table.get(key)
        if nid is not None:
            return nid
        nid = len(self.nodes)
        self.nodes.append(CircuitNode(nid=nid, kind="OUTPUT", value=val))
        self._output_table[key] = nid
        return nid

    def make_scale(self, factor: int | Fraction, child: int) -> int:
        if child == self.false_id or factor == 0:
            return self.false_id
        if factor == 1:
            return child
        ch_node = self.nodes[child]
        if ch_node.kind == "SCALE":
            factor = factor * ch_node.value
            child = ch_node.children[0]
            if factor == 0:
                return self.false_id
            if factor == 1:
                return child
        if isinstance(factor, Fraction) and factor.denominator == 1:
            factor = factor.numerator
        key = (type(factor), factor, child)
        nid = self._scale_table.get(key)
        if nid is not None:
            return nid
        nid = len(self.nodes)
        self.nodes.append(CircuitNode(nid=nid, kind="SCALE", children=(child,), value=factor))
        self._scale_table[key] = nid
        return nid

    def make_decision(
        self,
        var_name: str,
        var_nid: int,
        branches: Sequence[tuple[int, Any, int]],
    ) -> int:
        # Keep only branches with non-FALSE children
        live = tuple((b_idx, val, cid) for b_idx, val, cid in branches if cid != self.false_id)
        if not live:
            return self.false_id
        sig = tuple((b_idx, cid) for b_idx, _, cid in live)
        key = (var_name, sig)
        nid = self._decision_table.get(key)
        if nid is not None:
            return nid
        nid = len(self.nodes)
        self.nodes.append(
            CircuitNode(
                nid=nid,
                kind="DECISION",
                var_name=var_name,
                var_nid=var_nid,
                branches=live,
            )
        )
        self._decision_table[key] = nid
        return nid

    def make_and(self, children: Sequence[int]) -> int:
        flat: list[int] = []
        for cid in children:
            if cid == self.false_id:
                return self.false_id
            if cid == self.true_id:
                continue
            nd = self.nodes[cid]
            if nd.kind == "AND":
                flat.extend(nd.children)
            else:
                flat.append(cid)
        if not flat:
            return self.true_id
        if len(flat) == 1:
            return flat[0]
        # Canonical order preserves determinism across identical sub-circuits
        key = tuple(flat)
        nid = self._and_table.get(key)
        if nid is not None:
            return nid
        nid = len(self.nodes)
        self.nodes.append(CircuitNode(nid=nid, kind="AND", children=key))
        self._and_table[key] = nid
        return nid

    def compact_from_root(self, root_id: int) -> tuple[tuple[CircuitNode, ...], int]:
        """Prune unreachable nodes and renumber in strict bottom-up topological order."""
        if root_id == self.false_id:
            return (self.nodes[0], self.nodes[1]), 0

        # Collect reachable nodes in post-order (children strictly before parents)
        visited: set[int] = set()
        order: list[int] = []
        stack: list[tuple[int, bool]] = [(root_id, False)]
        while stack:
            u, expanded = stack.pop()
            if expanded:
                order.append(u)
                continue
            if u in visited:
                continue
            visited.add(u)
            stack.append((u, True))
            nd = self.nodes[u]
            if nd.kind == "DECISION":
                for _, _, cid in nd.branches:
                    if cid not in visited:
                        stack.append((cid, False))
            elif nd.kind in ("AND", "SCALE"):
                for cid in nd.children:
                    if cid not in visited:
                        stack.append((cid, False))

        # Keep 0=FALSE, 1=TRUE reserved at indices 0 and 1
        remap: dict[int, int] = {0: 0, 1: 1}
        new_nodes: list[CircuitNode] = [
            CircuitNode(nid=0, kind="FALSE"),
            CircuitNode(nid=1, kind="TRUE"),
        ]
        for old_id in order:
            if old_id in remap:
                continue
            nd = self.nodes[old_id]
            new_id = len(new_nodes)
            remap[old_id] = new_id
            if nd.kind == "DECISION":
                new_nodes.append(
                    CircuitNode(
                        nid=new_id,
                        kind="DECISION",
                        var_name=nd.var_name,
                        var_nid=nd.var_nid,
                        branches=tuple((b_idx, val, remap[cid]) for b_idx, val, cid in nd.branches),
                    )
                )
            elif nd.kind == "AND":
                new_nodes.append(
                    CircuitNode(
                        nid=new_id,
                        kind="AND",
                        children=tuple(remap[cid] for cid in nd.children),
                    )
                )
            elif nd.kind == "SCALE":
                new_nodes.append(
                    CircuitNode(
                        nid=new_id,
                        kind="SCALE",
                        children=(remap[nd.children[0]],),
                        value=nd.value,
                    )
                )
            else:
                new_nodes.append(
                    CircuitNode(
                        nid=new_id,
                        kind=nd.kind,
                        value=nd.value,
                    )
                )
        return tuple(new_nodes), remap[root_id]


class CompiledCircuit:
    """Reusable canonical smooth d-DNNF / decision-diagram circuit compiled from a Twofoil program.

    Every query (`count`, `prob`, `dist`, `marginals`, `sample`, `leakage`,
    `sensitivity`, `what_if`, `condition`) executes directly on the compiled
    circuit in `O(|C|)` time without re-tracing or re-running DP.
    """

    def __init__(
        self,
        *,
        program_name: str,
        nodes: tuple[CircuitNode, ...],
        root_id: int,
        var_order: tuple[str, ...],
        var_nids: dict[str, int],
        var_domains: dict[str, tuple[Any, ...]],
        var_weights: dict[str, tuple[int | Fraction, ...]],
        has_output: bool,
        output_structure: Any,
        stats: CircuitStats,
        all_weights_int: bool,
        all_weights_nonneg: bool,
    ) -> None:
        self.program_name = program_name
        self.nodes = nodes
        self.root_id = root_id
        self.var_order = var_order
        self.var_nids = dict(var_nids)
        self.var_domains = dict(var_domains)
        self.var_weights = dict(var_weights)
        self.has_output = has_output
        self.output_structure = output_structure
        self.stats = stats
        self._all_weights_int = all_weights_int
        self._all_weights_nonneg = all_weights_nonneg
        self._all_scales_int = all(
            isinstance(nd.value, int) or (isinstance(nd.value, Fraction) and nd.value.denominator == 1)
            for nd in nodes
            if nd.kind == "SCALE"
        )
        # Cache upward masses & integer sampling tables keyed by (evidence_key, override_key)
        self._up_cache: dict[tuple[Any, Any], tuple[list[Fraction], Fraction]] = {}
        self._up_int_cache: dict[tuple[Any, Any], tuple[list[int], int, dict[str, int], int]] = {}
        self._sample_cache: dict[
            tuple[Any, Any],
            tuple[Any, dict[int, tuple[list[int], list[tuple[int, Any, int]], int]]],
        ] = {}

    def _resolve_weights_and_evidence(
        self,
        evidence: Mapping[str, Any] | None,
        param_overrides: Mapping[str, Any] | None,
    ) -> tuple[
        dict[str, tuple[Fraction, ...]],
        dict[str, Any],
        Fraction,
        tuple[Any, Any],
    ]:
        ev_map: dict[str, Any] = {}
        if evidence:
            for k, v in evidence.items():
                if k not in self.var_domains:
                    raise KeyError(f"Unknown variable {k!r} in evidence")
                ev_map[k] = v

        active_weights: dict[str, tuple[Fraction, ...]] = {}
        override_key_items: list[tuple[str, tuple[Fraction, ...]]] = []
        prior = Fraction(1)
        for v in self.var_order:
            if param_overrides and v in param_overrides:
                spec = param_overrides[v]
                dom = self.var_domains[v]
                if isinstance(spec, Mapping):
                    wts = tuple(_to_fraction(spec.get(val, 0)) for val in dom)
                elif isinstance(spec, (int, float, Fraction)) and len(dom) == 2 and dom == (0, 1):
                    p = _to_fraction(spec)
                    if not (0 <= p <= 1):
                        raise ValueError(f"Bernoulli override for {v!r} must be in [0, 1], got {spec!r}")
                    wts = (Fraction(1) - p, p)
                else:
                    raw = tuple(spec)
                    if len(raw) != len(dom):
                        raise ValueError(
                            f"Weight override length ({len(raw)}) for {v!r} must match domain length ({len(dom)})"
                        )
                    wts = tuple(_to_fraction(w) for w in raw)
                for w in wts:
                    if w < 0:
                        raise ValueError(f"Override weights for {v!r} must be nonnegative")
                tot = sum(wts, Fraction(0))
                if tot <= 0:
                    raise ValueError(f"Override weights for {v!r} must have positive sum")
                active_weights[v] = wts
                override_key_items.append((v, wts))
                prior *= tot
            else:
                wts = tuple(_to_fraction(w) for w in self.var_weights[v])
                active_weights[v] = wts
                prior *= sum(wts, Fraction(0))

        ev_key = tuple(sorted((k, (type(v), v)) for k, v in ev_map.items()))
        ov_key = tuple(override_key_items)
        return active_weights, ev_map, prior, (ev_key, ov_key)

    def _upward_pass_fraction(
        self,
        evidence: Mapping[str, Any] | None = None,
        param_overrides: Mapping[str, Any] | None = None,
    ) -> tuple[list[Fraction], dict[str, tuple[Fraction, ...]], dict[str, Any], Fraction, tuple[Any, Any]]:
        active_weights, ev_map, prior, cache_key = self._resolve_weights_and_evidence(
            evidence, param_overrides
        )
        cached = self._up_cache.get(cache_key)
        if cached is not None:
            up, cached_prior = cached
            return up, active_weights, ev_map, cached_prior, cache_key

        n = len(self.nodes)
        up: list[Fraction] = [Fraction(0)] * n
        up[0] = Fraction(0)
        if n > 1:
            up[1] = Fraction(1)

        nodes = self.nodes
        for nid in range(2, n):
            nd = nodes[nid]
            kind = nd.kind
            if kind == "OUTPUT":
                up[nid] = Fraction(1)
            elif kind == "DECISION":
                vname = nd.var_name
                assert vname is not None
                wts = active_weights[vname]
                has_ev = vname in ev_map
                ev_val = ev_map[vname] if has_ev else None
                acc = Fraction(0)
                for b_idx, val, cid in nd.branches:
                    if has_ev and val != ev_val:
                        continue
                    w = wts[b_idx]
                    if w != 0:
                        uc = up[cid]
                        if uc != 0:
                            acc += w * uc
                up[nid] = acc
            elif kind == "AND":
                prod = Fraction(1)
                for cid in nd.children:
                    uc = up[cid]
                    if uc == 0:
                        prod = Fraction(0)
                        break
                    prod *= uc
                up[nid] = prod
            elif kind == "SCALE":
                uc = up[nd.children[0]]
                up[nid] = _to_fraction(nd.value) * uc if uc != 0 else Fraction(0)

        self._up_cache[cache_key] = (up, prior)
        return up, active_weights, ev_map, prior, cache_key

    def _upward_pass_int_scaled(
        self,
        evidence: Mapping[str, Any] | None = None,
        param_overrides: Mapping[str, Any] | None = None,
    ) -> tuple[
        list[int],
        dict[str, tuple[int, ...]],
        dict[str, int],
        int,
        int,
        dict[str, Any],
        tuple[Any, Any],
    ]:
        """Exact deferred-normalization pure-int upward pass (when all SCALE nodes are ints).

        Scales each variable `v`'s weights by `L_v = lcm(denominators)` so every
        circuit operation uses fast arbitrary-precision CPython `int` arithmetic.
        Returns `(up_int, int_weights, var_scales, total_scale, prior_int, ev_map, cache_key)`.
        """
        active_weights, ev_map, _, cache_key = self._resolve_weights_and_evidence(
            evidence, param_overrides
        )
        int_weights: dict[str, tuple[int, ...]] = {}
        var_scales: dict[str, int] = {}
        total_scale = 1
        prior_int = 1
        for v in self.var_order:
            wts = active_weights[v]
            lcm_v = 1
            for w in wts:
                if w.denominator != 1:
                    lcm_v = math.lcm(lcm_v, w.denominator)
            iw = tuple(w.numerator * (lcm_v // w.denominator) for w in wts)
            int_weights[v] = iw
            var_scales[v] = lcm_v
            total_scale *= lcm_v
            prior_int *= sum(iw)

        cached = self._up_int_cache.get(cache_key)
        if cached is not None:
            up_int, cached_prior_int, cached_var_scales, cached_total_scale = cached
            return up_int, int_weights, cached_var_scales, cached_total_scale, cached_prior_int, ev_map, cache_key

        n = len(self.nodes)
        up_int = [0] * n
        if n > 1:
            up_int[1] = 1
        nodes = self.nodes
        for nid in range(2, n):
            nd = nodes[nid]
            kind = nd.kind
            if kind == "OUTPUT":
                up_int[nid] = 1
            elif kind == "DECISION":
                vname = nd.var_name
                assert vname is not None
                wts_i = int_weights[vname]
                has_ev = vname in ev_map
                ev_val = ev_map[vname] if has_ev else None
                acc = 0
                for b_idx, val, cid in nd.branches:
                    if has_ev and val != ev_val:
                        continue
                    uc = up_int[cid]
                    if uc:
                        w = wts_i[b_idx]
                        if w:
                            acc += w * uc
                up_int[nid] = acc
            elif kind == "AND":
                prod = 1
                for cid in nd.children:
                    uc = up_int[cid]
                    if not uc:
                        prod = 0
                        break
                    prod *= uc
                up_int[nid] = prod
            elif kind == "SCALE":
                uc = up_int[nd.children[0]]
                up_int[nid] = int(nd.value) * uc if uc else 0

        self._up_int_cache[cache_key] = (up_int, prior_int, var_scales, total_scale)
        return up_int, int_weights, var_scales, total_scale, prior_int, ev_map, cache_key

    def _downward_pass_int_scaled(
        self,
        up_int: list[int],
        int_weights: dict[str, tuple[int, ...]],
        ev_map: dict[str, Any],
    ) -> tuple[list[int], dict[str, list[int]]]:
        """Exact division-free pure-int Darwiche downward differentiation pass in `O(|C|)`."""
        n = len(self.nodes)
        down = [0] * n
        down[self.root_id] = 1
        branch_dz_dw: dict[str, list[int]] = {
            v: [0] * len(self.var_domains[v]) for v in self.var_order
        }
        nodes = self.nodes
        for nid in range(n - 1, -1, -1):
            du = down[nid]
            if not du:
                continue
            nd = nodes[nid]
            kind = nd.kind
            if kind == "DECISION":
                vname = nd.var_name
                assert vname is not None
                wts_i = int_weights[vname]
                has_ev = vname in ev_map
                ev_val = ev_map[vname] if has_ev else None
                dz_list = branch_dz_dw[vname]
                for b_idx, val, cid in nd.branches:
                    if has_ev and val != ev_val:
                        continue
                    uc = up_int[cid]
                    if uc:
                        dz_list[b_idx] += du * uc
                    w = wts_i[b_idx]
                    if w:
                        down[cid] += du * w
            elif kind == "AND":
                ch = nd.children
                k = len(ch)
                if k == 1:
                    down[ch[0]] += du
                else:
                    prefix = [1] * k
                    acc = 1
                    for i in range(k):
                        prefix[i] = acc
                        acc *= up_int[ch[i]]
                    suffix = 1
                    for i in range(k - 1, -1, -1):
                        prod = prefix[i] * suffix
                        if prod:
                            down[ch[i]] += du * prod
                        suffix *= up_int[ch[i]]
            elif kind == "SCALE":
                down[nd.children[0]] += du * int(nd.value)
        return down, branch_dz_dw

    def _downward_pass_fraction(
        self,
        up: list[Fraction],
        active_weights: dict[str, tuple[Fraction, ...]],
        ev_map: dict[str, Any],
    ) -> tuple[list[Fraction], dict[str, list[Fraction]]]:
        """Darwiche's exact division-free downward differentiation pass in `O(|C|)`.

        Returns ``(down, branch_dz_dw)`` where:
        - ``down[u] = dZ / dup[u]`` for every circuit node ``u``.
        - ``branch_dz_dw[v][b] = dZ / dw_{v, b}`` for every variable ``v`` and branch slot ``b``.
        """
        n = len(self.nodes)
        down: list[Fraction] = [Fraction(0)] * n
        down[self.root_id] = Fraction(1)
        branch_dz_dw: dict[str, list[Fraction]] = {
            v: [Fraction(0)] * len(self.var_domains[v]) for v in self.var_order
        }

        nodes = self.nodes
        for nid in range(n - 1, -1, -1):
            du = down[nid]
            if du == 0:
                continue
            nd = nodes[nid]
            kind = nd.kind
            if kind == "DECISION":
                vname = nd.var_name
                assert vname is not None
                wts = active_weights[vname]
                has_ev = vname in ev_map
                ev_val = ev_map[vname] if has_ev else None
                dz_list = branch_dz_dw[vname]
                for b_idx, val, cid in nd.branches:
                    if has_ev and val != ev_val:
                        continue
                    uc = up[cid]
                    if uc != 0:
                        dz_list[b_idx] += du * uc
                    w = wts[b_idx]
                    if w != 0:
                        down[cid] += du * w
            elif kind == "AND":
                ch = nd.children
                k = len(ch)
                if k == 1:
                    down[ch[0]] += du
                else:
                    # Division-free prefix-suffix products!
                    prefix = [Fraction(1)] * k
                    acc = Fraction(1)
                    for i in range(k):
                        prefix[i] = acc
                        acc *= up[ch[i]]
                    suffix = Fraction(1)
                    for i in range(k - 1, -1, -1):
                        prod = prefix[i] * suffix
                        if prod != 0:
                            down[ch[i]] += du * prod
                        suffix *= up[ch[i]]
            elif kind == "SCALE":
                down[nd.children[0]] += du * _to_fraction(nd.value)

        return down, branch_dz_dw

    # ------------------------------------------------------------------
    # O(|C|) query verbs
    # ------------------------------------------------------------------

    def count(
        self,
        *,
        evidence: Mapping[str, Any] | None = None,
        param_overrides: Mapping[str, Any] | None = None,
        mod: int | None = None,
    ) -> int | Fraction:
        """Exact unnormalized weighted model count in `O(|C|)` time."""
        if mod is not None:
            if type(mod) is not int or mod < 1:
                raise ValueError("mod must be a positive integer")
            if mod == 1:
                return 0

        # Fast exact-int path when all weights are integers and no fractional overrides exist
        if (
            self._all_weights_int
            and not param_overrides
        ):
            ev_map: dict[str, Any] = {}
            if evidence:
                for k, v in evidence.items():
                    if k not in self.var_domains:
                        raise KeyError(f"Unknown variable {k!r} in evidence")
                    ev_map[k] = v
            n = len(self.nodes)
            up_int: list[int] = [0] * n
            if n > 1:
                up_int[1] = 1
            nodes = self.nodes
            var_wts = self.var_weights
            for nid in range(2, n):
                nd = nodes[nid]
                kind = nd.kind
                if kind == "OUTPUT":
                    up_int[nid] = 1
                elif kind == "DECISION":
                    vname = nd.var_name
                    assert vname is not None
                    wts = var_wts[vname]
                    has_ev = vname in ev_map
                    ev_val = ev_map[vname] if has_ev else None
                    acc = 0
                    for b_idx, val, cid in nd.branches:
                        if has_ev and val != ev_val:
                            continue
                        uc = up_int[cid]
                        if uc:
                            w = int(wts[b_idx])
                            if w:
                                acc += w * uc
                    up_int[nid] = acc % mod if mod is not None else acc
                elif kind == "AND":
                    prod = 1
                    for cid in nd.children:
                        uc = up_int[cid]
                        if not uc:
                            prod = 0
                            break
                        prod *= uc
                        if mod is not None:
                            prod %= mod
                    up_int[nid] = prod
                elif kind == "SCALE":
                    val_i = int(nd.value)
                    res = val_i * up_int[nd.children[0]]
                    up_int[nid] = res % mod if mod is not None else res
            ans = up_int[self.root_id]
            return ans % mod if mod is not None else ans

        up, _, _, _, _ = self._upward_pass_fraction(evidence, param_overrides)
        total = up[self.root_id]
        if mod is not None:
            if math.gcd(total.denominator, mod) != 1:
                raise ZeroDivisionError(f"Denominator {total.denominator} is not invertible mod {mod}")
            return (total.numerator * pow(total.denominator, -1, mod)) % mod
        if total.denominator == 1:
            return total.numerator
        return total

    def prob(
        self,
        *,
        evidence: Mapping[str, Any] | None = None,
        param_overrides: Mapping[str, Any] | None = None,
        exact: bool = False,
    ) -> Fraction | float:
        """Exact constraint-satisfaction probability in `O(|C|)` time."""
        if not self._all_weights_nonneg:
            raise ValueError("Probability weights must be nonnegative")
        if self._all_scales_int:
            up_i, _, _, _, prior_i, _, _ = self._upward_pass_int_scaled(evidence, param_overrides)
            z_i = up_i[self.root_id]
            if prior_i == 0:
                return Fraction(0) if exact else 0.0
            return Fraction(z_i, prior_i) if exact else (z_i / prior_i)
        up, _, _, prior, _ = self._upward_pass_fraction(evidence, param_overrides)
        z = up[self.root_id]
        p = z / prior if prior != 0 else Fraction(0)
        return p if exact else float(p)

    def dist(
        self,
        *,
        evidence: Mapping[str, Any] | None = None,
        param_overrides: Mapping[str, Any] | None = None,
        exact: bool = False,
    ) -> dict[Any, Fraction | float]:
        """Exact conditional output distribution in `O(|C|)` time."""
        if not self.has_output:
            raise ValueError(
                "Circuit was compiled without outputs; pass `keep_output=True` to compile_circuit()."
            )
        if self._all_scales_int:
            up_i, int_weights, _, _, _, ev_map, _ = self._upward_pass_int_scaled(
                evidence, param_overrides
            )
            z_i = up_i[self.root_id]
            if z_i == 0:
                return {}
            down_i, _ = self._downward_pass_int_scaled(up_i, int_weights, ev_map)
            out_i: dict[Any, int] = {}
            for nd in self.nodes:
                if nd.kind == "OUTPUT":
                    m = down_i[nd.nid]
                    if m:
                        out_i[nd.value] = out_i.get(nd.value, 0) + m
            if exact:
                return {k: Fraction(v, z_i) for k, v in out_i.items()}
            return {k: v / z_i for k, v in out_i.items()}
        up, active_weights, ev_map, _, _ = self._upward_pass_fraction(evidence, param_overrides)
        z = up[self.root_id]
        if z == 0:
            return {}
        down, _ = self._downward_pass_fraction(up, active_weights, ev_map)
        out: dict[Any, Fraction] = {}
        for nd in self.nodes:
            if nd.kind == "OUTPUT":
                mass = down[nd.nid]
                if mass != 0:
                    out[nd.value] = out.get(nd.value, Fraction(0)) + mass
        if exact:
            return {k: v / z for k, v in out.items()}
        return {k: float(v / z) for k, v in out.items()}

    def marginals(
        self,
        *,
        evidence: Mapping[str, Any] | None = None,
        param_overrides: Mapping[str, Any] | None = None,
        exact: bool = False,
    ) -> dict[str, dict[Any, Fraction | float]]:
        """Exact posterior marginals for ALL variables simultaneously in one `O(|C|)` pass."""
        if self._all_scales_int:
            up_i, int_weights, _, _, _, ev_map, _ = self._upward_pass_int_scaled(
                evidence, param_overrides
            )
            z_i = up_i[self.root_id]
            if z_i == 0:
                return {}
            _, branch_dz_i = self._downward_pass_int_scaled(up_i, int_weights, ev_map)
            out_m: dict[str, dict[Any, Fraction | float]] = {}
            for v in self.var_order:
                dom = self.var_domains[v]
                wts_i = int_weights[v]
                dzs = branch_dz_i[v]
                by_val_i: dict[Any, int] = {}
                for val, w, dz in zip(dom, wts_i, dzs):
                    m = w * dz
                    if m:
                        by_val_i[val] = by_val_i.get(val, 0) + m
                out_m[v] = {
                    val: (Fraction(m, z_i) if exact else (m / z_i))
                    for val, m in by_val_i.items()
                }
            return out_m
        up, active_weights, ev_map, _, _ = self._upward_pass_fraction(evidence, param_overrides)
        z = up[self.root_id]
        if z == 0:
            return {}
        _, branch_dz_dw = self._downward_pass_fraction(up, active_weights, ev_map)
        out: dict[str, dict[Any, Fraction | float]] = {}
        for v in self.var_order:
            dom = self.var_domains[v]
            wts = active_weights[v]
            dzs = branch_dz_dw[v]
            by_val: dict[Any, Fraction] = {}
            for val, w, dz in zip(dom, wts, dzs):
                m = w * dz
                if m != 0:
                    by_val[val] = by_val.get(val, Fraction(0)) + m
            out[v] = {
                val: (m / z if exact else float(m / z))
                for val, m in by_val.items()
            }
        return out

    def sensitivity(
        self,
        *,
        evidence: Mapping[str, Any] | None = None,
        param_overrides: Mapping[str, Any] | None = None,
        exact: bool = False,
    ) -> SensitivityReport:
        """Exact Darwiche differential sensitivity analysis across ALL parameters in one `O(|C|)` pass."""
        t0 = time.perf_counter()
        if self._all_scales_int:
            up_i, int_weights, var_scales, total_scale, prior_i, ev_map, _ = (
                self._upward_pass_int_scaled(evidence, param_overrides)
            )
            z_i = up_i[self.root_id]
            _, branch_dz_i = self._downward_pass_int_scaled(up_i, int_weights, ev_map)

            cond_prob: dict[str, dict[Any, Fraction | float]] = {}
            bin_deriv: dict[str, Fraction | float] = {}
            max_swing: dict[str, Fraction | float] = {}
            out_dz: dict[str, tuple[Fraction | float, ...]] = {}

            for v in self.var_order:
                dom = self.var_domains[v]
                wts_i = int_weights[v]
                dzs = branch_dz_i[v]
                w_sum = sum(wts_i)
                prior_rest = prior_i // w_sum if w_sum != 0 else 1
                scale_rest = total_scale // var_scales[v]

                val_num: dict[Any, int] = {}
                val_den: dict[Any, int] = {}
                for val, w, dz in zip(dom, wts_i, dzs):
                    if w > 0:
                        val_num[val] = val_num.get(val, 0) + w * dz
                        val_den[val] = val_den.get(val, 0) + w
                    elif val not in val_num:
                        val_num[val] = dz
                        val_den[val] = 0

                c_map_f: dict[Any, Fraction | float] = {}
                c_vals_num: list[Fraction | float] = []
                for val in dict.fromkeys(dom):
                    den = val_den[val]
                    if den > 0:
                        pv = Fraction(val_num[val], den * prior_rest) if exact else (val_num[val] / (den * prior_rest))
                    else:
                        pv = Fraction(val_num[val], prior_rest) if exact else (val_num[val] / prior_rest)
                    c_map_f[val] = pv
                    c_vals_num.append(pv)

                if len(dom) == 2 and dom == (0, 1):
                    d_num = dzs[1] - dzs[0]
                    bin_deriv[v] = Fraction(d_num, prior_rest) if exact else (d_num / prior_rest)

                swing = (max(c_vals_num) - min(c_vals_num)) if c_vals_num else (Fraction(0) if exact else 0.0)
                max_swing[v] = swing
                cond_prob[v] = c_map_f
                out_dz[v] = tuple(
                    (Fraction(dz, scale_rest) if exact else (dz / scale_rest))
                    for dz in dzs
                )

            p_base = (
                (Fraction(z_i, prior_i) if exact else (z_i / prior_i))
                if prior_i != 0
                else (Fraction(0) if exact else 0.0)
            )
            z_out = Fraction(z_i, total_scale) if exact else (z_i / total_scale)
            return SensitivityReport(
                prob=p_base,
                total_mass=z_out,
                branch_dz_dw=out_dz,
                conditional_prob=cond_prob,
                binary_derivative=bin_deriv,
                max_swing=max_swing,
                query_time_s=time.perf_counter() - t0,
            )

        up, active_weights, ev_map, prior, _ = self._upward_pass_fraction(evidence, param_overrides)
        z = up[self.root_id]
        p_base = z / prior if prior != 0 else Fraction(0)
        _, branch_dz_dw = self._downward_pass_fraction(up, active_weights, ev_map)

        cond_prob: dict[str, dict[Any, Fraction | float]] = {}
        bin_deriv: dict[str, Fraction | float] = {}
        max_swing: dict[str, Fraction | float] = {}
        out_dz: dict[str, tuple[Fraction | float, ...]] = {}

        for v in self.var_order:
            dom = self.var_domains[v]
            wts = active_weights[v]
            dzs = branch_dz_dw[v]
            w_sum = sum(wts, Fraction(0))
            prior_rest = prior / w_sum if w_sum != 0 else Fraction(1)

            # Group duplicate domain values preserving weight-averaged conditional probability
            val_num: dict[Any, Fraction] = {}
            val_den: dict[Any, Fraction] = {}
            val_cnt: dict[Any, int] = {}
            for val, w, dz in zip(dom, wts, dzs):
                if w > 0:
                    val_num[val] = val_num.get(val, Fraction(0)) + w * dz
                    val_den[val] = val_den.get(val, Fraction(0)) + w
                elif val not in val_num:
                    val_num[val] = dz
                    val_den[val] = Fraction(0)
                val_cnt[val] = val_cnt.get(val, 0) + 1

            c_map: dict[Any, Fraction] = {}
            for val in dict.fromkeys(dom):
                den = val_den[val]
                if den > 0:
                    c_map[val] = (val_num[val] / den) / prior_rest
                else:
                    # Zero-weight slot: still has exact derivative dZ/dw_val / prior_rest!
                    c_map[val] = val_num[val] / prior_rest

            if len(dom) == 2 and dom == (0, 1):
                deriv = (dzs[1] - dzs[0]) / prior_rest
                bin_deriv[v] = deriv if exact else float(deriv)

            vals_p = list(c_map.values())
            swing = (max(vals_p) - min(vals_p)) if vals_p else Fraction(0)
            max_swing[v] = swing if exact else float(swing)
            cond_prob[v] = {val: (pv if exact else float(pv)) for val, pv in c_map.items()}
            out_dz[v] = tuple(dz if exact else float(dz) for dz in dzs)

        return SensitivityReport(
            prob=p_base if exact else float(p_base),
            total_mass=z if exact else float(z),
            branch_dz_dw=out_dz,
            conditional_prob=cond_prob,
            binary_derivative=bin_deriv,
            max_swing=max_swing,
            query_time_s=time.perf_counter() - t0,
        )

    def what_if(
        self,
        var: str,
        new_weights: Sequence[int | float | Fraction] | Mapping[Any, int | float | Fraction] | float | Fraction,
        *,
        evidence: Mapping[str, Any] | None = None,
        exact: bool = False,
    ) -> Fraction | float:
        """Exact `P(E)` under a single-variable parameter change in `O(|C|)` (cached)."""
        return self.prob(evidence=evidence, param_overrides={var: new_weights}, exact=exact)

    def leakage(
        self,
        *,
        evidence: Mapping[str, Any] | None = None,
        param_overrides: Mapping[str, Any] | None = None,
    ) -> Any:
        """Exact Shannon & min-entropy leakage in `O(|C|)` time for `(secret, public)` circuits."""
        from twofoil.queries import LeakageReport, _entropy

        joint = self.dist(evidence=evidence, param_overrides=param_overrides, exact=True)
        if not joint:
            raise ValueError("Cannot compute leakage for a circuit with zero valid paths.")

        p_secret: dict[Any, Fraction] = {}
        p_obs: dict[Any, Fraction] = {}
        max_joint_by_obs: dict[Any, Fraction] = {}
        for key, p in joint.items():
            if not isinstance(key, tuple) or len(key) != 2:
                raise ValueError("leakage() expects the circuit output to be a `(secret, public)` 2-tuple.")
            s, o = key
            p_secret[s] = p_secret.get(s, Fraction(0)) + p
            p_obs[o] = p_obs.get(o, Fraction(0)) + p
            prev = max_joint_by_obs.get(o)
            if prev is None or p > prev:
                max_joint_by_obs[o] = p

        h_s = _entropy(p_secret)
        h_o = _entropy(p_obs)
        h_so = _entropy(joint)
        h_s_given_o = max(0.0, h_so - h_o)
        mi = max(0.0, h_s - h_s_given_o)

        prior_vuln = float(max(p_secret.values()))
        bayes_vuln = float(sum(max_joint_by_obs.values(), Fraction(0)))
        min_leak = math.log2(bayes_vuln / prior_vuln) if prior_vuln > 0 else 0.0
        return LeakageReport(
            prior_entropy=h_s,
            posterior_entropy=h_s_given_o,
            shannon_leakage=mi,
            min_entropy_leakage=max(0.0, min_leak),
            prior_vulnerability=prior_vuln,
            bayes_vulnerability=bayes_vuln,
        )

    def sample(
        self,
        n: int = 1,
        *,
        seed: int | None = None,
        evidence: Mapping[str, Any] | None = None,
        param_overrides: Mapping[str, Any] | None = None,
        as_assignments: bool = False,
    ) -> list[Any]:
        """Draw `n` exact independent posterior samples in `O(|C| + n * |vars|)` time.

        Uses exact rational-to-integer ticket scaling (`math.lcm` + `bisect_right`)
        so samples have zero floating-point rounding bias.
        """
        if type(n) is not int or n < 0:
            raise ValueError("sample() n must be a nonnegative integer")
        if n == 0:
            return []
        if not self._all_weights_nonneg:
            raise ValueError("sample() requires nonnegative weights")

        up, active_weights, ev_map, _, cache_key = self._upward_pass_fraction(
            evidence, param_overrides
        )
        if up[self.root_id] <= 0:
            raise ValueError("Cannot sample from a circuit with zero valid paths.")

        cached_s = self._sample_cache.get(cache_key)
        if cached_s is not None:
            _, tables = cached_s
        else:
            tables = {}
            for nd in self.nodes:
                if nd.kind != "DECISION":
                    continue
                vname = nd.var_name
                assert vname is not None
                wts = active_weights[vname]
                has_ev = vname in ev_map
                ev_val = ev_map[vname] if has_ev else None
                opts: list[tuple[int, Any, int]] = []
                masses: list[Fraction] = []
                for b_idx, val, cid in nd.branches:
                    if has_ev and val != ev_val:
                        continue
                    m = wts[b_idx] * up[cid]
                    if m < 0:
                        raise ValueError("sample() requires nonnegative branch masses")
                    if m > 0:
                        opts.append((b_idx, val, cid))
                        masses.append(m)
                if not opts:
                    continue
                lcm_den = 1
                for m in masses:
                    lcm_den = math.lcm(lcm_den, m.denominator)
                cum: list[int] = []
                running = 0
                for m in masses:
                    running += m.numerator * (lcm_den // m.denominator)
                    cum.append(running)
                tables[nd.nid] = (cum, opts, running)
            self._sample_cache[cache_key] = (up, tables)

        rng = random.Random(seed)
        nodes = self.nodes
        root = self.root_id
        want_output = self.has_output and not as_assignments
        samples: list[Any] = []

        for _ in range(n):
            assign: dict[str, Any] = {}
            raw_out: Any = None
            has_out_val = False
            stack = [root]
            while stack:
                u = stack.pop()
                nd = nodes[u]
                kind = nd.kind
                if kind == "DECISION":
                    cum, opts, tot = tables[u]
                    if len(opts) == 1:
                        _, val, cid = opts[0]
                    else:
                        ticket = rng.randrange(tot)
                        idx = bisect.bisect_right(cum, ticket)
                        _, val, cid = opts[idx]
                    assert nd.var_name is not None
                    assign[nd.var_name] = val
                    stack.append(cid)
                elif kind == "AND":
                    # Push in reverse for deterministic traversal order
                    for cid in reversed(nd.children):
                        stack.append(cid)
                elif kind == "SCALE":
                    stack.append(nd.children[0])
                elif kind == "OUTPUT":
                    raw_out = nd.value
                    has_out_val = True

            if want_output:
                samples.append(
                    _reconstruct_output(self.output_structure, raw_out) if has_out_val else None
                )
            else:
                samples.append({v: assign[v] for v in self.var_order if v in assign})

        return samples

    def condition(self, evidence: Mapping[str, Any]) -> "CompiledCircuit":
        """Specialize and re-compact this circuit on `evidence` in `O(|C|)` time."""
        for k in evidence:
            if k not in self.var_domains:
                raise KeyError(f"Unknown variable {k!r} in evidence")
        if not evidence:
            return self

        t0 = time.perf_counter()
        builder = _CircuitBuilder()
        remap: list[int] = [0] * len(self.nodes)
        remap[0] = builder.false_id
        if len(self.nodes) > 1:
            remap[1] = builder.true_id

        for nid in range(2, len(self.nodes)):
            nd = self.nodes[nid]
            kind = nd.kind
            if kind == "OUTPUT":
                remap[nid] = builder.make_output(nd.value)
            elif kind == "DECISION":
                vname = nd.var_name
                assert vname is not None and nd.var_nid is not None
                if vname in evidence:
                    target = evidence[vname]
                    branches = [
                        (b_idx, val, remap[cid])
                        for b_idx, val, cid in nd.branches
                        if val == target
                    ]
                else:
                    branches = [(b_idx, val, remap[cid]) for b_idx, val, cid in nd.branches]
                remap[nid] = builder.make_decision(vname, nd.var_nid, branches)
            elif kind == "AND":
                remap[nid] = builder.make_and([remap[c] for c in nd.children])
            elif kind == "SCALE":
                remap[nid] = builder.make_scale(nd.value, remap[nd.children[0]])

        new_nodes, new_root = builder.compact_from_root(remap[self.root_id])
        stats = _compute_circuit_stats(
            program_name=self.program_name,
            nodes=new_nodes,
            root_id=new_root,
            var_order=self.var_order,
            var_domains=self.var_domains,
            compilation_time_s=time.perf_counter() - t0,
            peak_compilation_states=self.stats.peak_compilation_states,
            raw_frontier_states=self.stats.raw_frontier_states,
        )
        return CompiledCircuit(
            program_name=self.program_name,
            nodes=new_nodes,
            root_id=new_root,
            var_order=self.var_order,
            var_nids=self.var_nids,
            var_domains=self.var_domains,
            var_weights=self.var_weights,
            has_output=self.has_output,
            output_structure=self.output_structure,
            stats=stats,
            all_weights_int=self._all_weights_int,
            all_weights_nonneg=self._all_weights_nonneg,
        )

    def summary(self) -> str:
        st = self.stats
        kind_tag = "reduced binary BDD / sd-DNNF" if st.is_binary_bdd else "canonical smooth d-DNNF"
        lines = [
            f"Twofoil CompiledCircuit: {self.program_name} ({kind_tag})",
            f"  variables: {st.num_variables}, components (AND): {st.num_components}",
            f"  circuit size: {st.num_nodes:,} nodes ({st.num_decision_nodes:,} decision, "
            f"{st.num_and_nodes:,} AND, {st.num_scale_nodes:,} scale, {st.num_output_terminals:,} output), "
            f"{st.num_edges:,} edges",
            f"  compilation: {st.compilation_time_s * 1000:.2f} ms "
            f"(peak frontier {st.peak_compilation_states:,} states, "
            f"compression {st.compression_ratio:.2f}x)",
        ]
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def _compute_circuit_stats(
    *,
    program_name: str,
    nodes: tuple[CircuitNode, ...],
    root_id: int,
    var_order: tuple[str, ...],
    var_domains: Mapping[str, tuple[Any, ...]],
    compilation_time_s: float,
    peak_compilation_states: int,
    raw_frontier_states: int,
) -> CircuitStats:
    n_dec = 0
    n_and = 0
    n_scale = 0
    n_out = 0
    n_edges = 0
    for nd in nodes:
        if nd.kind == "DECISION":
            n_dec += 1
            n_edges += len(nd.branches)
        elif nd.kind == "AND":
            n_and += 1
            n_edges += len(nd.children)
        elif nd.kind == "SCALE":
            n_scale += 1
            n_edges += 1
        elif nd.kind == "OUTPUT":
            n_out += 1
    root = nodes[root_id]
    if root.kind == "SCALE":
        root = nodes[root.children[0]]
    n_comp = len(root.children) if root.kind == "AND" else (0 if root.kind == "FALSE" else 1)
    is_bdd = (
        n_scale == 0
        and n_out == 0
        and all(len(var_domains[v]) == 2 for v in var_order)
    )
    return CircuitStats(
        program_name=program_name,
        num_variables=len(var_order),
        num_nodes=len(nodes),
        num_edges=n_edges,
        num_decision_nodes=n_dec,
        num_and_nodes=n_and,
        num_scale_nodes=n_scale,
        num_output_terminals=n_out,
        num_components=n_comp,
        is_smooth=True,
        is_deterministic=True,
        is_decomposable=True,
        is_binary_bdd=is_bdd,
        compilation_time_s=compilation_time_s,
        peak_compilation_states=peak_compilation_states,
        raw_frontier_states=raw_frontier_states,
    )


def _ancestor_choices(nodes: Sequence[Node], root_nid: int) -> set[int]:
    seen: set[int] = set()
    choices: set[int] = set()
    stack = [root_nid]
    while stack:
        nid = stack.pop()
        if nid in seen:
            continue
        seen.add(nid)
        nd = nodes[nid]
        if nd.op == "CHOOSE":
            choices.add(nid)
        elif nd.op != "CONST":
            stack.extend(nd.args)
    return choices


def _eval_zero_arity_cone(nodes: Sequence[Node], root_nid: int) -> Any:
    order: list[int] = []
    seen: set[int] = set()
    stack: list[tuple[int, bool]] = [(root_nid, False)]
    while stack:
        nid, done = stack.pop()
        if done:
            order.append(nid)
            continue
        if nid in seen:
            continue
        seen.add(nid)
        stack.append((nid, True))
        nd = nodes[nid]
        if nd.op not in ("CONST", "CHOOSE"):
            for a in nd.args:
                if a not in seen:
                    stack.append((a, False))
    env: dict[int, Any] = {}
    for nid in order:
        nd = nodes[nid]
        if nd.op == "CONST":
            env[nid] = nd.data
        else:
            env[nid] = _eval_op(nd, [env[a] for a in nd.args])
    return env[root_nid]


def _extract_subprogram(
    prog: TracedProgram,
    comp_choices: set[int],
    comp_requires: Sequence[int],
    comp_weights: Sequence[int],
    *,
    output_nid: int | None,
    output_structure: Any,
    name: str,
) -> tuple[TracedProgram, dict[int, int]]:
    """Build a compact `TracedProgram` for one connected component.

    Returns ``(sub_program, new_nid_to_orig_choice_nid)``.
    """
    needed: set[int] = set(comp_choices)
    stack = list(comp_requires) + list(comp_weights)
    if output_nid is not None:
        stack.append(output_nid)
    while stack:
        nid = stack.pop()
        if nid in needed:
            continue
        needed.add(nid)
        nd = prog.nodes[nid]
        if nd.op not in ("CONST", "CHOOSE"):
            stack.extend(nd.args)

    sorted_old = sorted(needed)
    old_to_new = {old: idx for idx, old in enumerate(sorted_old)}
    new_nodes: list[Node] = []
    new_to_orig_choice: dict[int, int] = {}
    for old in sorted_old:
        nd = prog.nodes[old]
        new_id = old_to_new[old]
        if nd.op == "CHOOSE":
            new_to_orig_choice[new_id] = old
        new_nodes.append(
            Node(
                nid=new_id,
                op=nd.op,
                args=tuple(old_to_new[a] for a in nd.args),
                data=nd.data,
                name=nd.name,
                domain_bits=nd.domain_bits,
            )
        )
    sub = TracedProgram(
        nodes=tuple(new_nodes),
        requires=tuple(old_to_new[r] for r in comp_requires),
        weights=tuple(old_to_new[w] for w in comp_weights),
        observations=(),
        output_nid=old_to_new[output_nid] if output_nid is not None else None,
        output_structure=output_structure if output_nid is not None else None,
        name=name,
    )
    return sub, new_to_orig_choice


def _compile_component_to_circuit(
    sub_prog: TracedProgram,
    new_to_orig_choice: Mapping[int, int],
    orig_nid_to_name: Mapping[int, str],
    builder: _CircuitBuilder,
    *,
    keep_output: bool,
    planner: str,
    max_frontier_states: int | None,
    memory_budget_mb: float | None,
    max_cut_bits: float | None,
) -> tuple[int, int, int, bool, bool]:
    """Compile one connected component into canonical hash-consed circuit nodes.

    Returns ``(root_id, peak_states, raw_frontier_states, all_scale_int, all_scale_nonneg)``.
    """
    compiled = compile_program(
        sub_prog,
        keep_output=keep_output,
        use_abelian_pass=False,
        preprocess=False,
        planner=planner,
        backend="frontier",
        keep_assignments=True,
    )
    limit = resolve_frontier_limit(
        compiled,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
    )
    if max_cut_bits is not None and compiled.peak_cut_bits > max_cut_bits + 1e-9:
        raise FrontierTooWideError(
            f"Circuit compilation estimated cut width {compiled.peak_cut_bits:.1f} bits "
            f"exceeds max_cut_bits={max_cut_bits}.",
            query="compile_circuit",
            program_name=compiled.program_name,
            estimated_cut_bits=compiled.peak_cut_bits,
            peak_live_vars=compiled.peak_live_vars,
            bottleneck_vars=compiled.peak_bottleneck_vars(),
            max_frontier_states=limit,
            max_cut_bits=max_cut_bits,
        )

    constants: dict[int, Any] = {n.nid: n.data for n in compiled.nodes if n.op == "CONST"}
    steps = [s for s in compiled.steps if s.kind != "CONST"]
    n_steps = len(steps)

    # Forward reachability pass: record reachable states & transitions per step
    # (zero-weight CHOOSE branches are skipped so dead branches never pollute reachability)
    reach: list[list[tuple[Any, ...]]] = [[()]]
    pos_reach: set[tuple[Any, ...]] = {()}
    # transitions[t] stores per-state transitions from step t to step t+1:
    # - CHOOSE: list[tuple[int, Any, tuple[Any, ...]]] = (branch_idx, val, next_state)
    # - OP / REQUIRE: next_state or None
    # - WEIGHT: (factor, next_state) or None
    trans_choose: dict[int, list[list[tuple[int, Any, tuple[Any, ...]]]]] = {}
    trans_det: dict[int, list[tuple[Any, ...] | None]] = {}
    trans_weight: dict[int, list[tuple[int | Fraction, tuple[Any, ...]] | None]] = {}

    peak_states = 1
    raw_states = 1
    all_scale_int = True
    all_scale_nonneg = True

    for t, step in enumerate(steps):
        cur_states = reach[t]
        if not cur_states:
            return builder.false_id, peak_states, raw_states, all_scale_int, all_scale_nonneg
        nxt_set: dict[tuple[Any, ...], None] = {}
        nxt_pos: set[tuple[Any, ...]] = set()
        kind = step.kind
        keep = step.keep_indices
        in_idx = step.in_index

        if kind == "CHOOSE":
            dom, wts = step.node.data
            step_t: list[list[tuple[int, Any, tuple[Any, ...]]]] = []
            for st in cur_states:
                st_pos = st in pos_reach
                brs: list[tuple[int, Any, tuple[Any, ...]]] = []
                for b_idx, val in enumerate(dom):
                    ext = st + (val,)
                    nk = tuple(ext[i] for i in keep)
                    brs.append((b_idx, val, nk))
                    nxt_set[nk] = None
                    if st_pos and (wts is None or _to_exact_num(wts[b_idx]) != 0):
                        nxt_pos.add(nk)
                step_t.append(brs)
            trans_choose[t] = step_t
        elif kind == "OP":
            node = step.node
            fn = _compile_op_eval(node, in_idx, constants)
            det_t: list[tuple[Any, ...] | None] = []
            for st in cur_states:
                st_pos = st in pos_reach
                try:
                    val = fn(st)
                except (ZeroDivisionError, ValueError):
                    if not st_pos:
                        det_t.append(None)
                        continue
                    raise
                ext = st + (val,)
                nk = tuple(ext[i] for i in keep)
                det_t.append(nk)
                nxt_set[nk] = None
                if st_pos:
                    nxt_pos.add(nk)
            trans_det[t] = det_t
        elif kind == "REQUIRE":
            det_t = []
            if step.nid in constants:
                ok = bool(constants[step.nid])
                for st in cur_states:
                    if ok:
                        nk = tuple(st[i] for i in keep)
                        det_t.append(nk)
                        nxt_set[nk] = None
                        if st in pos_reach:
                            nxt_pos.add(nk)
                    else:
                        det_t.append(None)
            else:
                pos = in_idx[step.nid]
                for st in cur_states:
                    if st[pos]:
                        nk = tuple(st[i] for i in keep)
                        det_t.append(nk)
                        nxt_set[nk] = None
                        if st in pos_reach:
                            nxt_pos.add(nk)
                    else:
                        det_t.append(None)
            trans_det[t] = det_t
        elif kind == "WEIGHT":
            wt_t: list[tuple[int | Fraction, tuple[Any, ...]] | None] = []
            if step.nid in constants:
                w = _to_exact_num(constants[step.nid])
                if isinstance(w, Fraction) and w.denominator != 1:
                    all_scale_int = False
                if w < 0:
                    all_scale_nonneg = False
                for st in cur_states:
                    if w != 0:
                        nk = tuple(st[i] for i in keep)
                        wt_t.append((w, nk))
                        nxt_set[nk] = None
                        if st in pos_reach:
                            nxt_pos.add(nk)
                    else:
                        wt_t.append(None)
            else:
                pos = in_idx[step.nid]
                for st in cur_states:
                    w = _to_exact_num(st[pos])
                    if isinstance(w, Fraction) and w.denominator != 1:
                        all_scale_int = False
                    if w < 0:
                        all_scale_nonneg = False
                    if w != 0:
                        nk = tuple(st[i] for i in keep)
                        wt_t.append((w, nk))
                        nxt_set[nk] = None
                        if st in pos_reach:
                            nxt_pos.add(nk)
                    else:
                        wt_t.append(None)
            trans_weight[t] = wt_t
        else:
            raise TypeError(f"CompiledCircuit does not support step kind {kind!r}")

        pos_reach = nxt_pos

        nxt_list = list(nxt_set)
        if limit is not None and len(nxt_list) > limit:
            raise FrontierTooWideError(
                f"Circuit compilation frontier reached {len(nxt_list):,} states at step {t} "
                f"(limit {limit:,}).",
                query="compile_circuit",
                program_name=compiled.program_name,
                step_index=t,
                actual_frontier_states=len(nxt_list),
                estimated_cut_bits=compiled.peak_cut_bits,
                peak_live_vars=compiled.peak_live_vars,
                bottleneck_vars=compiled.peak_bottleneck_vars(),
                max_frontier_states=limit,
            )
        if len(nxt_list) > peak_states:
            peak_states = len(nxt_list)
        raw_states += len(nxt_list)
        reach.append(nxt_list)

    final_states = reach[n_steps]
    if not final_states:
        return builder.false_id, peak_states, raw_states, all_scale_int, all_scale_nonneg

    # Map terminal states -> TRUE or OUTPUT(val)
    state_to_cid: dict[tuple[Any, ...], int] = {}
    if keep_output and compiled.output_nid is not None:
        out_is_const = compiled.output_nid in constants
        const_out = constants[compiled.output_nid] if out_is_const else None
        for st in final_states:
            val = const_out if out_is_const else st[0]
            state_to_cid[st] = builder.make_output(val)
    else:
        for st in final_states:
            state_to_cid[st] = builder.true_id

    # Backward canonical hash-consing pass
    for t in range(n_steps - 1, -1, -1):
        step = steps[t]
        cur_states = reach[t]
        kind = step.kind
        new_map: dict[tuple[Any, ...], int] = {}
        if kind == "CHOOSE":
            orig_nid = new_to_orig_choice[step.nid]
            vname = orig_nid_to_name[orig_nid]
            step_t = trans_choose[t]
            for st, brs in zip(cur_states, step_t):
                dec_brs = [(b_idx, val, state_to_cid[nk]) for b_idx, val, nk in brs]
                new_map[st] = builder.make_decision(vname, orig_nid, dec_brs)
        elif kind in ("OP", "REQUIRE"):
            det_t = trans_det[t]
            for st, nk in zip(cur_states, det_t):
                new_map[st] = builder.false_id if nk is None else state_to_cid[nk]
        elif kind == "WEIGHT":
            wt_t = trans_weight[t]
            for st, item in zip(cur_states, wt_t):
                if item is None:
                    new_map[st] = builder.false_id
                else:
                    w, nk = item
                    new_map[st] = builder.make_scale(w, state_to_cid[nk])
        state_to_cid = new_map

    return state_to_cid[()], peak_states, raw_states, all_scale_int, all_scale_nonneg


def compile_circuit(
    prog: Program,
    *,
    keep_output: bool = True,
    planner: str = "auto",
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> CompiledCircuit:
    """Compile a Twofoil program into a reusable canonical smooth d-DNNF / BDD circuit.

    Follows the `Dice` / `d4` knowledge-compilation architecture: independent
    connected components decompose into `AND` nodes, and each component compiles
    to a canonical bottom-up hash-consed decision DAG so repeated queries
    (`count`, `prob`, `dist`, `marginals`, `sample`, `leakage`, `sensitivity`,
    `what_if`, `condition`) run in linear time `O(|C|)` in circuit size.
    """
    t0 = time.perf_counter()
    traced = trace(prog)

    # Validate choices and assign canonical variable names (matching _variables)
    var_order_list: list[str] = []
    var_nids: dict[str, int] = {}
    orig_nid_to_name: dict[int, str] = {}
    var_domains: dict[str, tuple[Any, ...]] = {}
    var_weights: dict[str, tuple[int | Fraction, ...]] = {}
    all_weights_int = True
    all_weights_nonneg = True

    for node in traced.nodes:
        if node.op == "DECIDE":
            raise TypeError("compile_circuit() does not support decide().")
        if node.op != "CHOOSE":
            continue
        name = node.name or f"choice_{len(var_order_list)}"
        if name in var_nids:
            raise ValueError(f"Duplicate variable name {name!r}. Give each choice a unique name.")
        dom, wts = node.data
        if not all(_is_hashable(v) for v in dom):
            raise TypeError(f"Choice {name!r} has unhashable domain values.")
        if wts is None:
            exact_wts: tuple[int | Fraction, ...] = (1,) * len(dom)
        else:
            parsed: list[int | Fraction] = []
            for w in wts:
                if isinstance(w, Poly):
                    raise TypeError("compile_circuit() does not support polynomial weights.")
                ew = _to_exact_num(w)
                if isinstance(ew, Fraction) and ew.denominator != 1:
                    all_weights_int = False
                if ew < 0:
                    all_weights_nonneg = False
                parsed.append(ew)
            exact_wts = tuple(parsed)
        var_order_list.append(name)
        var_nids[name] = node.nid
        orig_nid_to_name[node.nid] = name
        var_domains[name] = tuple(dom)
        var_weights[name] = exact_wts

    var_order = tuple(var_order_list)
    choice_nids = [var_nids[v] for v in var_order]

    # Build variable interaction graph for decomposable AND component splitting
    parent: dict[int, int] = {c: c for c in choice_nids}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union_all(group: set[int]) -> None:
        if len(group) < 2:
            return
        it = iter(group)
        r0 = find(next(it))
        for x in it:
            rx = find(x)
            if rx != r0:
                parent[rx] = r0

    req_scopes: list[tuple[int, set[int]]] = []
    wt_scopes: list[tuple[int, set[int]]] = []
    const_unsat = False
    const_scale: int | Fraction = 1

    for r in traced.requires:
        sc = _ancestor_choices(traced.nodes, r)
        if not sc:
            if not bool(_eval_zero_arity_cone(traced.nodes, r)):
                const_unsat = True
        else:
            union_all(sc)
            req_scopes.append((r, sc))

    for w_nid in traced.weights:
        sc = _ancestor_choices(traced.nodes, w_nid)
        if not sc:
            val = _eval_zero_arity_cone(traced.nodes, w_nid)
            if isinstance(val, Poly):
                raise TypeError("compile_circuit() does not support polynomial weights.")
            ew = _to_exact_num(val)
            if isinstance(ew, Fraction) and ew.denominator != 1:
                all_weights_int = False
            if ew < 0:
                all_weights_nonneg = False
            const_scale = const_scale * ew
            if const_scale == 0:
                const_unsat = True
        else:
            union_all(sc)
            wt_scopes.append((w_nid, sc))

    has_output = keep_output and traced.output_nid is not None
    output_choices: set[int] = set()
    const_output_val: Any = None
    has_const_output = False
    if has_output:
        assert traced.output_nid is not None
        output_choices = _ancestor_choices(traced.nodes, traced.output_nid)
        if output_choices:
            union_all(output_choices)
        else:
            has_const_output = True
            const_output_val = _eval_zero_arity_cone(traced.nodes, traced.output_nid)

    builder = _CircuitBuilder()
    peak_states = 1
    raw_states = 1

    if const_unsat:
        root_id = builder.false_id
    else:
        comp_choices_map: dict[int, set[int]] = {}
        for c in choice_nids:
            comp_choices_map.setdefault(find(c), set()).add(c)
        comp_reqs: dict[int, list[int]] = {r: [] for r in comp_choices_map}
        comp_wts: dict[int, list[int]] = {r: [] for r in comp_choices_map}
        for r_nid, sc in req_scopes:
            comp_reqs[find(next(iter(sc)))].append(r_nid)
        for w_nid, sc in wt_scopes:
            comp_wts[find(next(iter(sc)))].append(w_nid)

        output_comp_root = find(next(iter(output_choices))) if output_choices else None

        and_children: list[int] = []
        if has_const_output:
            and_children.append(builder.make_output(const_output_val))

        # Preserve trace order across components
        seen_roots: list[int] = []
        seen_set: set[int] = set()
        for c in choice_nids:
            rc = find(c)
            if rc not in seen_set:
                seen_set.add(rc)
                seen_roots.append(rc)

        for comp_idx, rc in enumerate(seen_roots):
            c_choices = comp_choices_map[rc]
            c_has_out = has_output and rc == output_comp_root
            sub_prog, new_to_orig = _extract_subprogram(
                traced,
                c_choices,
                comp_reqs[rc],
                comp_wts[rc],
                output_nid=traced.output_nid if c_has_out else None,
                output_structure=traced.output_structure if c_has_out else None,
                name=f"{traced.name}#comp{comp_idx}",
            )
            c_root, c_peak, c_raw, c_int, c_nonneg = _compile_component_to_circuit(
                sub_prog,
                new_to_orig,
                orig_nid_to_name,
                builder,
                keep_output=c_has_out,
                planner=planner,
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
            )
            peak_states = max(peak_states, c_peak)
            raw_states += c_raw
            all_weights_int = all_weights_int and c_int
            all_weights_nonneg = all_weights_nonneg and c_nonneg
            if c_root == builder.false_id:
                and_children = [builder.false_id]
                break
            and_children.append(c_root)

        if and_children == [builder.false_id]:
            root_id = builder.false_id
        else:
            root_id = builder.make_and(and_children)
            root_id = builder.make_scale(const_scale, root_id)

    compact_nodes, compact_root = builder.compact_from_root(root_id)
    dt = time.perf_counter() - t0
    stats = _compute_circuit_stats(
        program_name=traced.name,
        nodes=compact_nodes,
        root_id=compact_root,
        var_order=var_order,
        var_domains=var_domains,
        compilation_time_s=dt,
        peak_compilation_states=peak_states,
        raw_frontier_states=raw_states,
    )
    return CompiledCircuit(
        program_name=traced.name,
        nodes=compact_nodes,
        root_id=compact_root,
        var_order=var_order,
        var_nids=var_nids,
        var_domains=var_domains,
        var_weights=var_weights,
        has_output=has_output,
        output_structure=traced.output_structure if has_output else None,
        stats=stats,
        all_weights_int=all_weights_int,
        all_weights_nonneg=all_weights_nonneg,
    )
