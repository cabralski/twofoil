"""First-class, composable, lazily-compiled models and symbolic query algebra."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any, Literal

from twofoil.compiler import CompiledPlan
from twofoil.distribution import Distribution
from twofoil.engine import DEFAULT_MAX_FRONTIER_STATES, BestResult, ExecutionStats
from twofoil.ir import (
    _ACTIVE_BUILDER,
    Expr,
    GraphConstraintSpec,
    Node,
    ProgramBuilder,
    ScanSpec,
    TracedProgram,
    _compute_body_prior_and_paths,
    _extract_output,
    rebuild_symbolic_output,
    require,
    trace,
)
from twofoil.semirings import Poly

_UNSET = object()


def _is_nonzero_weight(val: Any) -> bool:
    if isinstance(val, Poly):
        return bool(val.terms)
    return bool(val)


def unweighted_program(prog: TracedProgram) -> TracedProgram:
    """Strip positive weights while keeping nonzero-weight feasibility for unweighted counting."""
    has_weighted_choice = any(
        n.op == "CHOOSE" and n.data[1] is not None for n in prog.nodes
    )
    has_scans = any(n.op == "SCAN" for n in prog.nodes)
    if not has_weighted_choice and not prog.weights and not has_scans:
        return prog

    nodes = list(prog.nodes)
    requires = list(prog.requires)
    domain_changed = False
    unsat = False

    for i, node in enumerate(nodes):
        if node.op == "CHOOSE" and node.data[1] is not None:
            dom, wts = node.data
            kept = tuple(
                v for v, w in zip(dom, wts) if _is_nonzero_weight(w)
            )
            if not kept:
                unsat = True
                kept = (dom[0],)
            if len(kept) != len(dom):
                domain_changed = True
            nodes[i] = Node(
                nid=node.nid,
                op="CHOOSE",
                args=node.args,
                data=(kept, None),
                name=node.name,
                domain_bits=node.domain_bits,
            )
        elif node.op == "SCAN":
            spec: ScanSpec = node.data
            uw_body = unweighted_program(spec.body_prog)
            if uw_body is not spec.body_prog:
                p_denom, c_paths, m_names = _compute_body_prior_and_paths(uw_body)
                new_spec = ScanSpec(
                    body_prog=uw_body,
                    input_nids=spec.input_nids,
                    steps=spec.steps,
                    state_struct=spec.state_struct,
                    stop_prog=spec.stop_prog,
                    step_prior_denom=p_denom if p_denom is not None else spec.step_prior_denom,
                    step_choice_paths=c_paths,
                    mark_names=m_names,
                )
                nodes[i] = Node(
                    nid=node.nid,
                    op="SCAN",
                    args=node.args,
                    data=new_spec,
                    name=node.name,
                    domain_bits=node.domain_bits,
                )

    has_poly = any(
        (n.op == "CONST" and isinstance(n.data, Poly))
        or (n.op == "CHOOSE" and n.data[1] is not None and any(isinstance(w, Poly) for w in n.data[1]))
        for n in prog.nodes
    )

    extra_req_added = False
    for w_nid in prog.weights:
        wnode = nodes[w_nid]
        if wnode.op == "CONST":
            if not _is_nonzero_weight(wnode.data):
                unsat = True
        elif has_poly:
            chk_nid = len(nodes)
            nodes.append(Node(nid=chk_nid, op="CALL", args=(w_nid,), data=_is_nonzero_weight))
            requires.append(chk_nid)
            extra_req_added = True
        else:
            requires.append(w_nid)
            extra_req_added = True

    if unsat:
        false_nid = len(nodes)
        nodes.append(Node(nid=false_nid, op="CONST", args=(), data=False))
        requires.append(false_nid)
        extra_req_added = True

    graph_constraints = (
        () if (domain_changed or extra_req_added or unsat) else prog.graph_constraints
    )
    return TracedProgram(
        nodes=tuple(nodes),
        requires=tuple(requires),
        weights=(),
        observations=prog.observations,
        output_nid=prog.output_nid,
        output_structure=prog.output_structure,
        name=prog.name,
        graph_constraints=graph_constraints,
        marks=prog.marks,
    )


def extend_given(prog: TracedProgram, pred: Callable[[Any], Any]) -> TracedProgram:
    """Extend a `TracedProgram` with `require(pred(output))` directly on the symbolic IR."""
    if prog.output_nid is None:
        raise ValueError("given() requires the program to return a value.")
    if not callable(pred):
        raise TypeError("given() expects a callable predicate.")
    builder = ProgramBuilder.from_traced(prog)
    token = _ACTIVE_BUILDER.set(builder)
    try:
        sym_out = rebuild_symbolic_output(builder, prog.output_structure)
        cond = pred(sym_out)
        if cond is None:
            raise ValueError("given() predicate must return a condition expression, not None.")
        builder.add_require(cond)
    finally:
        _ACTIVE_BUILDER.reset(token)
    return TracedProgram(
        nodes=tuple(builder.nodes),
        requires=tuple(builder.requires),
        weights=tuple(builder.weights),
        observations=tuple(builder.observations),
        output_nid=prog.output_nid,
        output_structure=prog.output_structure,
        name=prog.name,
        graph_constraints=tuple(builder.graph_constraints),
        marks=tuple(builder.marks),
    )


def extend_select(prog: TracedProgram, fn: Callable[[Any], Any] | str) -> TracedProgram:
    """Extend a `TracedProgram` with a projected return value `fn(output)` on the symbolic IR."""
    if prog.output_nid is None:
        raise ValueError("select() requires the program to return a value.")
    builder = ProgramBuilder.from_traced(prog)
    token = _ACTIVE_BUILDER.set(builder)
    try:
        sym_out = rebuild_symbolic_output(builder, prog.output_structure)
        if callable(fn):
            new_out = fn(sym_out)
        elif isinstance(sym_out, dict):
            if fn not in sym_out:
                raise KeyError(fn)
            new_out = sym_out[fn]
        else:
            raise TypeError("select() expects a callable (or key for dict outputs).")
        out_nid, out_struct = _extract_output(builder, new_out)
    finally:
        _ACTIVE_BUILDER.reset(token)
    return TracedProgram(
        nodes=tuple(builder.nodes),
        requires=tuple(builder.requires),
        weights=tuple(builder.weights),
        observations=tuple(builder.observations),
        output_nid=out_nid,
        output_structure=out_struct,
        name=prog.name,
        graph_constraints=tuple(builder.graph_constraints),
        marks=tuple(builder.marks),
    )


def _inline_traced_into_builder(builder: ProgramBuilder, prog: TracedProgram) -> Any:
    """Inline an existing `TracedProgram` into an active `ProgramBuilder`."""
    nid_map: dict[int, int] = {}
    for node in prog.nodes:
        mapped_args = tuple(nid_map[a] for a in node.args)
        if node.op == "CONST" and node.name is None and node.domain_bits is None:
            nid_map[node.nid] = builder.const(node.data).nid
        else:
            expr = builder.add_node(
                node.op,
                mapped_args,
                data=node.data,
                name=node.name,
                domain_bits=node.domain_bits,
                state_keys=node.state_keys,
            )
            nid_map[node.nid] = expr.nid
    for r in prog.requires:
        builder.add_require(Expr(builder, nid_map[r]))
    for w in prog.weights:
        builder.add_weight(Expr(builder, nid_map[w]))
    for m_name, m_nid in prog.marks:
        builder.add_mark(m_name, Expr(builder, nid_map[m_nid]))
    for obs in prog.observations:
        builder.add_observe(Expr(builder, nid_map[obs]))
    for gc in prog.graph_constraints:
        builder.add_graph_constraint(
            GraphConstraintSpec(
                kind=gc.kind,
                edges=gc.edges,
                edge_nids=tuple(nid_map[i] for i in gc.edge_nids),
                terminals=gc.terminals,
                require_nids=tuple(nid_map[i] for i in gc.require_nids),
            )
        )

    def _remap_struct(st: Any) -> Any:
        if st is None:
            return None
        tag, payload = st
        if tag == "EXPR":
            return ("EXPR", nid_map[payload])
        if tag == "DICT":
            keys, val_structs = payload
            return ("DICT", (keys, tuple(_remap_struct(s) for s in val_structs)))
        return (tag, tuple(_remap_struct(s) for s in payload))

    return rebuild_symbolic_output(builder, _remap_struct(prog.output_structure))


def _format_call_name(base: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
    if not args and not kwargs:
        return base
    parts = [repr(a) for a in args] + [f"{k}={v!r}" for k, v in kwargs.items()]
    sig = ", ".join(parts)
    if len(sig) > 48:
        sig = sig[:45] + "..."
    return f"{base}({sig})"


class Model:
    """First-class, composable, lazily-traced twofoil model with cached compiled plans.

    Query methods on `Model` default to exact rational (`Fraction`) arithmetic
    (pass `exact=False` for floats) and distinguish unweighted satisfying-assignment
    count (`.count()`) from unnormalized weighted path sum (`.mass()`).

    When invoked (`m()`) inside another active trace, `Model` inlines its symbolic
    computation directly so models compose cleanly.
    """

    def __init__(
        self,
        source: Callable[[], Any] | TracedProgram | "Model",
        *,
        name: str | None = None,
        _parent: "Model | None" = None,
        _transform: tuple[str, Any] | None = None,
    ) -> None:
        if _parent is not None:
            self._fn: Callable[[], Any] | None = None
            self._traced: TracedProgram | None = None
            self._parent: Model | None = _parent
            self._transform: tuple[str, Any] | None = _transform
            self._name = name or _parent._name
        elif isinstance(source, Model):
            self._fn = source._fn
            self._traced = source._traced
            self._parent = source._parent
            self._transform = source._transform
            self._name = name or source._name
        elif isinstance(source, TracedProgram):
            self._fn = None
            self._traced = source
            self._parent = None
            self._transform = None
            self._name = name or source.name
        elif callable(source):
            self._fn = source
            self._traced = None
            self._parent = None
            self._transform = None
            self._name = name or getattr(source, "__name__", "<model>")
        else:
            raise TypeError("Model expects a zero-argument callable, TracedProgram, or Model.")
        self._unweighted_traced: TracedProgram | None = None
        self._plan_cache: dict[tuple[Any, ...], CompiledPlan] = {}
        self._unweighted_plan_cache: dict[tuple[Any, ...], CompiledPlan] = {}
        self._sensitivity_cache: Any = None
        self._ranker_cache: Any = None

    @property
    def name(self) -> str:
        """Display name of this model."""
        return self._name

    def __repr__(self) -> str:
        traced_flag = "traced" if self._traced is not None else "lazy"
        return f"Model({self._name!r}, {traced_flag})"

    def _inline(self) -> Any:
        b = _ACTIVE_BUILDER.get()
        if b is None:
            raise RuntimeError("Model._inline() requires an active trace.")
        if self._parent is not None and self._transform is not None:
            val = self._parent._inline()
            kind, arg = self._transform
            if kind == "given":
                if val is None:
                    raise ValueError("given() requires the program to return a value.")
                cond = arg(val)
                if cond is None:
                    raise ValueError("given() predicate must return a condition expression, not None.")
                require(cond)
                return val
            if kind == "select":
                if val is None:
                    raise ValueError("select() requires the program to return a value.")
                if callable(arg):
                    return arg(val)
                if isinstance(val, dict):
                    return val[arg]
                raise TypeError("select() expects a callable (or key for dict outputs).")
            raise ValueError(f"Unknown model transform: {kind!r}")
        if self._fn is not None:
            return self._fn()
        assert self._traced is not None
        return _inline_traced_into_builder(b, self._traced)

    def __call__(self) -> Any:
        """Inline this model's symbolic computation when called inside an active trace."""
        if _ACTIVE_BUILDER.get() is not None:
            return self._inline()
        raise TypeError(
            f"Model {self._name!r} is already instantiated; call query methods such as "
            "`.dist()`, `.count()`, `.mass()`, `.prob()`, `.chance()`, or `.sample()`, "
            "or call it inside another `@tw.model` to compose."
        )

    def trace(self) -> TracedProgram:
        """Lazily trace and cache the symbolic SSA IR (`TracedProgram`)."""
        if self._traced is not None:
            return self._traced
        if self._parent is not None and self._transform is not None:
            parent_traced = self._parent.trace()
            kind, arg = self._transform
            if kind == "given":
                traced = extend_given(parent_traced, arg)
            elif kind == "select":
                traced = extend_select(parent_traced, arg)
            else:
                raise ValueError(f"Unknown model transform: {kind!r}")
            if self._name and traced.name != self._name:
                traced = TracedProgram(
                    nodes=traced.nodes,
                    requires=traced.requires,
                    weights=traced.weights,
                    observations=traced.observations,
                    output_nid=traced.output_nid,
                    output_structure=traced.output_structure,
                    name=self._name,
                    graph_constraints=traced.graph_constraints,
                    marks=traced.marks,
                )
            self._traced = traced
            return traced
        assert self._fn is not None
        traced = trace(self._fn)
        if self._name and traced.name != self._name:
            traced = TracedProgram(
                nodes=traced.nodes,
                requires=traced.requires,
                weights=traced.weights,
                observations=traced.observations,
                output_nid=traced.output_nid,
                output_structure=traced.output_structure,
                name=self._name,
                graph_constraints=traced.graph_constraints,
                marks=traced.marks,
            )
        self._traced = traced
        return traced

    def _trace_model(self) -> TracedProgram:
        return self.trace()

    def _get_unweighted_traced(self) -> tuple[TracedProgram, dict[tuple[Any, ...], CompiledPlan]]:
        traced = self.trace()
        if self._unweighted_traced is None:
            self._unweighted_traced = unweighted_program(traced)
        if self._unweighted_traced is traced:
            return traced, self._plan_cache
        return self._unweighted_traced, self._unweighted_plan_cache

    # ------------------------------------------------------------------
    # Symbolic query algebra
    # ------------------------------------------------------------------

    def given(self, pred: Callable[[Any], Any]) -> "Model":
        """Return a new `Model` conditioned on `pred(output)` directly on the symbolic IR."""
        if not callable(pred):
            raise TypeError("given() expects a callable predicate.")
        return Model(self, name=self._name, _parent=self, _transform=("given", pred))

    def select(self, fn: Callable[[Any], Any] | str) -> "Model":
        """Return a new `Model` projecting its output through `fn` directly on the symbolic IR."""
        return Model(self, name=self._name, _parent=self, _transform=("select", fn))

    # ------------------------------------------------------------------
    # Planning & diagnostics
    # ------------------------------------------------------------------

    def plan(
        self,
        *,
        keep_output: bool = True,
        planner: str = "auto",
    ) -> CompiledPlan:
        """Compile (or reuse cached) frontier-DP plan."""
        from twofoil import queries as _q

        return _q.plan(
            self.trace(),
            keep_output=keep_output,
            planner=planner,
            _plan_cache=self._plan_cache,
        )

    def explain(
        self,
        *,
        query: str | None = None,
        max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
        memory_budget_mb: float | None = None,
        compare_planners: bool = True,
        planner: str = "auto",
    ) -> str:
        """Describe the planned computation without evaluating paths or user tables."""
        from twofoil import queries as _q

        return _q.explain(
            self.trace(),
            query=query,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            compare_planners=compare_planners,
            planner=planner,
            _plan_cache=self._plan_cache,
        )

    # ------------------------------------------------------------------
    # Exact queries (exact=True by default on Model)
    # ------------------------------------------------------------------

    def count(
        self,
        *,
        mod: int | None = None,
        use_crt: bool | Literal["auto"] = "auto",
        max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
        memory_budget_mb: float | None = None,
        max_cut_bits: float | None = None,
        planner: str = "auto",
        return_stats: bool = False,
    ) -> int | tuple[int, ExecutionStats]:
        """Exact unweighted count of feasible (nonzero-weight) satisfying assignments."""
        from twofoil import queries as _q

        unweighted, cache = self._get_unweighted_traced()
        return _q.count(  # type: ignore[return-value]
            unweighted,
            mod=mod,
            use_crt=use_crt,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            planner=planner,
            return_stats=return_stats,
            _plan_cache=cache,
        )

    def mass(
        self,
        *,
        mod: int | None = None,
        use_crt: bool | Literal["auto"] = "auto",
        max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
        memory_budget_mb: float | None = None,
        max_cut_bits: float | None = None,
        planner: str = "auto",
        return_stats: bool = False,
    ) -> int | Fraction | tuple[int | Fraction, ExecutionStats]:
        """Exact unnormalized weighted sum over all valid execution paths."""
        from twofoil import queries as _q

        return _q.count(
            self.trace(),
            mod=mod,
            use_crt=use_crt,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            planner=planner,
            return_stats=return_stats,
            _plan_cache=self._plan_cache,
        )

    def prob(
        self,
        *,
        exact: bool = True,
        max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
        memory_budget_mb: float | None = None,
        max_cut_bits: float | None = None,
        planner: str = "auto",
        return_stats: bool = False,
    ) -> Fraction | float | tuple[Fraction | float, ExecutionStats]:
        """Exact probability that all `require(...)` constraints hold (exact `Fraction` by default)."""
        from twofoil import queries as _q

        return _q.prob(
            self.trace(),
            exact=exact,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            planner=planner,
            return_stats=return_stats,
            _plan_cache=self._plan_cache,
        )

    def chance(
        self,
        pred: Callable[[Any], Any] | None = None,
        *,
        exact: bool = True,
        max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
        memory_budget_mb: float | None = None,
        max_cut_bits: float | None = None,
        planner: str = "auto",
    ) -> Fraction | float:
        """Exact conditional probability P(pred(output) | model constraints) on the symbolic IR."""
        from twofoil import queries as _q

        return _q.chance(
            self.trace(),
            pred,
            exact=exact,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            planner=planner,
            _plan_cache=self._plan_cache,
        )

    def dist(
        self,
        *,
        exact: bool = True,
        max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
        memory_budget_mb: float | None = None,
        max_cut_bits: float | None = None,
        planner: str = "auto",
        return_stats: bool = False,
    ) -> Distribution | tuple[Distribution, ExecutionStats]:
        """Exact conditional output `Distribution` (exact `Fraction` by default)."""
        from twofoil import queries as _q

        return _q.dist(
            self.trace(),
            exact=exact,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            planner=planner,
            return_stats=return_stats,
            _plan_cache=self._plan_cache,
        )

    def joint(
        self,
        names: Sequence[str] | None = None,
        *,
        exact: bool = True,
        max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
        memory_budget_mb: float | None = None,
        max_cut_bits: float | None = None,
        return_stats: bool = False,
    ) -> Distribution | tuple[Distribution, ExecutionStats]:
        """Exact posterior `Distribution` over a tuple of named choices."""
        from twofoil import queries as _q

        return _q.joint(
            self.trace(),
            names=names,
            exact=exact,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            return_stats=return_stats,
        )

    def marginals(
        self,
        *,
        of: Literal["choices", "output"] | Callable[[Any], Any] = "choices",
        value: Any = _UNSET,
        exact: bool = True,
        max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
        memory_budget_mb: float | None = None,
        max_cut_bits: float | None = None,
        planner: str = "auto",
        return_stats: bool = False,
    ) -> Any:
        """Exact marginals over choices (`of='choices'`) or structured model outputs (`of='output'` / `of=fn`)."""
        from twofoil import queries as _q

        kwargs: dict[str, Any] = {
            "of": of,
            "exact": exact,
            "max_frontier_states": max_frontier_states,
            "memory_budget_mb": memory_budget_mb,
            "max_cut_bits": max_cut_bits,
            "planner": planner,
            "return_stats": return_stats,
        }
        if value is not _UNSET:
            kwargs["value"] = value
        return _q.marginals(self.trace(), **kwargs)

    def expect(
        self,
        fn: Callable[[Any], Any] | str | None = None,
        *,
        mark: str | None = None,
        exact: bool = True,
        max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
        memory_budget_mb: float | None = None,
        max_cut_bits: float | None = None,
        planner: str = "auto",
    ) -> Fraction | float:
        """Exact conditional expectation E[X | constraints] in a single pass via dual numbers."""
        from twofoil import queries as _q

        return _q.expect(
            self.trace(),
            fn,
            mark=mark,
            exact=exact,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            planner=planner,
            _plan_cache=self._plan_cache,
        )

    def mean(
        self,
        fn: Callable[[Any], Any] | str | None = None,
        *,
        mark: str | None = None,
        exact: bool = True,
        max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
        memory_budget_mb: float | None = None,
        max_cut_bits: float | None = None,
        planner: str = "auto",
    ) -> Fraction | float:
        """Alias for `.expect(fn=..., mark=..., exact=...)`."""
        return self.expect(
            fn,
            mark=mark,
            exact=exact,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            planner=planner,
        )

    def variance(
        self,
        fn: Callable[[Any], Any] | str | None = None,
        *,
        mark: str | None = None,
        exact: bool = True,
        max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
        memory_budget_mb: float | None = None,
        max_cut_bits: float | None = None,
        planner: str = "auto",
    ) -> Fraction | float:
        """Exact conditional population variance in a single pass via dual numbers."""
        from twofoil import queries as _q

        return _q.variance(
            self.trace(),
            fn,
            mark=mark,
            exact=exact,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            planner=planner,
            _plan_cache=self._plan_cache,
        )

    def std(
        self,
        fn: Callable[[Any], Any] | str | None = None,
        *,
        mark: str | None = None,
        max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
        memory_budget_mb: float | None = None,
        max_cut_bits: float | None = None,
        planner: str = "auto",
    ) -> float:
        """Population standard deviation of the numeric output or named `mark`."""
        v = self.variance(
            fn,
            mark=mark,
            exact=True,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            planner=planner,
        )
        return math.sqrt(max(0.0, float(v)))

    def moments(
        self,
        *,
        order: int = 2,
        mark: str | None = None,
        max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
        memory_budget_mb: float | None = None,
        max_cut_bits: float | None = None,
        planner: str = "auto",
    ) -> Any:
        """Exact moments E[X], Var[X], skewness, kurtosis in a single pass via dual numbers."""
        from twofoil import queries as _q

        return _q.moments(
            self.trace(),
            order=order,
            mark=mark,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            planner=planner,
            _plan_cache=self._plan_cache,
        )

    def covariance(
        self,
        x: Callable[[Any], Any] | str | None = None,
        y: Callable[[Any], Any] | str | None = None,
        *,
        exact: bool = True,
        max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
        memory_budget_mb: float | None = None,
        max_cut_bits: float | None = None,
        planner: str = "auto",
    ) -> Fraction | float:
        """Exact conditional covariance Cov(X, Y | constraints) in a single pass."""
        from twofoil import queries as _q

        return _q.covariance(
            self.trace(),
            x,
            y,
            exact=exact,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            planner=planner,
        )

    def cdf(
        self,
        *,
        exact: bool = True,
        max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
        memory_budget_mb: float | None = None,
        max_cut_bits: float | None = None,
    ) -> dict[Any, Fraction | float]:
        """Cumulative probability P(X <= x) at each output, in ascending order."""
        from twofoil import queries as _q

        return _q.cdf(
            self.trace(),
            exact=exact,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            _plan_cache=self._plan_cache,
        )

    def quantile(
        self,
        q: float | Fraction,
        *,
        max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
        memory_budget_mb: float | None = None,
        max_cut_bits: float | None = None,
    ) -> Any:
        """Smallest supported value whose cumulative probability reaches `q`."""
        from twofoil import queries as _q

        return _q.quantile(
            self.trace(),
            q,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            _plan_cache=self._plan_cache,
        )

    def median(
        self,
        *,
        max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
        memory_budget_mb: float | None = None,
        max_cut_bits: float | None = None,
    ) -> Any:
        """Discrete median (smallest outcome reaching cumulative probability 1/2)."""
        return self.quantile(
            Fraction(1, 2),
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
        )

    def entropy(
        self,
        *,
        max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
        memory_budget_mb: float | None = None,
        max_cut_bits: float | None = None,
    ) -> float:
        """Shannon entropy in bits of the conditional output distribution."""
        from twofoil import queries as _q

        return _q.entropy(
            self.trace(),
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            _plan_cache=self._plan_cache,
        )

    def sample(
        self,
        n: int = 1,
        *,
        replace: bool = True,
        seed: int | None = None,
        max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
        memory_budget_mb: float | None = None,
        max_cut_bits: float | None = None,
        return_stats: bool = False,
    ) -> list[Any] | tuple[list[Any], ExecutionStats]:
        """Draw `n` exact samples (with or without replacement) from valid execution paths."""
        from twofoil import queries as _q

        return _q.sample(
            self.trace(),
            n=n,
            replace=replace,
            seed=seed,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            return_stats=return_stats,
        )

    def unrank(
        self,
        k: int,
        *,
        max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
        memory_budget_mb: float | None = None,
        max_cut_bits: float | None = None,
    ) -> Any:
        """Return the `k`-th valid outcome in canonical trace order (caches backward counts)."""
        from twofoil import queries as _q

        return _q.unrank(
            self,
            k,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
        )

    def nth(
        self,
        k: int,
        *,
        max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
        memory_budget_mb: float | None = None,
        max_cut_bits: float | None = None,
    ) -> Any:
        """Alias for `.unrank(k)`: return the `k`-th valid outcome in canonical trace order."""
        return self.unrank(
            k,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
        )

    def rank(
        self,
        target: Any,
        *,
        max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
        memory_budget_mb: float | None = None,
        max_cut_bits: float | None = None,
    ) -> int:
        """Return the canonical trace-order 0-based index of a valid outcome or choice assignment."""
        from twofoil import queries as _q

        return _q.rank(
            self,
            target,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
        )

    def best(
        self,
        *,
        max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
        memory_budget_mb: float | None = None,
        max_cut_bits: float | None = None,
        return_stats: bool = False,
    ) -> BestResult | tuple[BestResult, ExecutionStats]:
        """Compute exact expectimax optimal value and decisions."""
        from twofoil import queries as _q

        return _q.best(
            self.trace(),
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            return_stats=return_stats,
        )

    def gf(
        self,
        *,
        marks: Sequence[str] | str | None = None,
        exact_rational: bool = False,
        max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
        memory_budget_mb: float | None = None,
        max_cut_bits: float | None = None,
        planner: str = "auto",
        return_stats: bool = False,
    ) -> Poly | tuple[Poly, ExecutionStats]:
        """Compute the exact multivariate generating function."""
        from twofoil import queries as _q

        return _q.gf(
            self.trace(),
            marks=marks,
            exact_rational=exact_rational,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            planner=planner,
            return_stats=return_stats,
            _plan_cache=self._plan_cache,
        )

    def leakage(
        self,
        *,
        max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
        memory_budget_mb: float | None = None,
        max_cut_bits: float | None = None,
    ) -> Any:
        """Compute exact Shannon and min-entropy leakage for a `(secret, public)` model."""
        from twofoil import queries as _q

        return _q.leakage(
            self.trace(),
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
        )

    def sensitivity(
        self,
        *,
        exact: bool = True,
        max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
        memory_budget_mb: float | None = None,
        max_cut_bits: float | None = None,
        planner: str = "auto",
        return_stats: bool = False,
    ) -> Any:
        """Exact single-pass parameter sensitivities `dP(E)/dp_i` for all Bernoulli choices."""
        from twofoil import queries as _q

        res = _q.sensitivity(
            self.trace(),
            exact=exact,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            planner=planner,
            return_stats=return_stats,
        )
        if exact and not return_stats and self._sensitivity_cache is None:
            self._sensitivity_cache = res
        return res

    def what_if(
        self,
        *args: Any,
        exact: bool = True,
        max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
        memory_budget_mb: float | None = None,
        max_cut_bits: float | None = None,
        planner: str = "auto",
        **changes: int | float | Fraction,
    ) -> Fraction | float:
        """Exact P(E) after changing a single Bernoulli parameter via multilinearity."""
        if self._sensitivity_cache is None:
            self._sensitivity_cache = self.sensitivity(
                exact=True,
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                planner=planner,
            )
        return self._sensitivity_cache.what_if(*args, exact=exact, **changes)


class ModelFunction:
    """Callable produced by `@tw.model`: returns a `Model` outside a trace, inlines inside a trace."""

    def __init__(self, fn: Callable[..., Any], *, name: str | None = None) -> None:
        self._fn = fn
        self._name = name or getattr(fn, "__name__", "<model>")
        functools.update_wrapper(self, fn)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if _ACTIVE_BUILDER.get() is not None:
            return self._fn(*args, **kwargs)
        call_name = _format_call_name(self._name, args, kwargs)
        return Model(lambda: self._fn(*args, **kwargs), name=call_name)

    def __get__(self, instance: Any, owner: Any = None) -> Any:
        if instance is None:
            return self
        bound = functools.partial(self._fn, instance)
        return ModelFunction(bound, name=self._name)

    def __repr__(self) -> str:
        return f"ModelFunction({self._name!r})"


def model(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
) -> Any:
    """Decorator defining a first-class, composable, lazily-compiled twofoil model.

    Outside an active trace, calling the decorated function returns a reusable `Model`
    object with fluent exact-by-default query methods (`.dist()`, `.count()`, `.mass()`,
    `.prob()`, `.chance()`, `.expect()`, `.given()`, `.select()`, `.sample()`, ...).

    Inside an active trace, calling the decorated function inlines its symbolic
    computation directly so models compose naturally.
    """

    def _decorate(target: Callable[..., Any]) -> ModelFunction:
        return ModelFunction(target, name=name)

    if fn is not None:
        return _decorate(fn)
    return _decorate
