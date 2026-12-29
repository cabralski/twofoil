"""Symbolic SSA DAG intermediate representation and tracing primitives for twofoil."""

from __future__ import annotations

import builtins as _builtins
import contextvars
import functools
import inspect
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable

from twofoil.semirings import Poly

_UNSET = object()


@dataclass(frozen=True)
class Node:
    """Single SSA instruction in a traced twofoil program."""

    nid: int
    op: str
    args: tuple[int, ...] = ()
    data: Any = None
    name: str | None = None
    domain_bits: float | None = None
    state_keys: tuple[str, ...] | None = None


_PURE_CSE_OPS = frozenset({
    "ADD", "SUB", "MUL", "FLOORDIV", "MOD",
    "XOR", "BAND", "BOR", "LSHIFT", "RSHIFT",
    "NEG", "LNOT", "LAND", "LOR",
    "EQ", "NE", "LT", "LE", "GT", "GE",
    "WHERE", "TUPLE",
})


@dataclass(frozen=True)
class GraphConstraintSpec:
    """Structural annotation for graph connectivity / spanning-tree constraints."""

    kind: str  # "st_connected" or "spanning_tree"
    edges: tuple[tuple[Any, Any], ...]
    edge_nids: tuple[int, ...]
    terminals: tuple[Any, ...] = ()
    require_nids: tuple[int, ...] = ()


@dataclass(frozen=True)
class ScanSpec:
    """Stationary finite-state transition operator emitted by `scan()` / `until()`."""

    body_prog: "TracedProgram"
    input_nids: tuple[int, ...]
    steps: int
    state_struct: Any
    stop_prog: "TracedProgram | None" = None
    step_prior_denom: Any = 1
    step_choice_paths: int = 1
    mark_names: tuple[str, ...] = ()


class _OuterBuilderMixError(ValueError):
    """Raised when an Expr from another ProgramBuilder is referenced."""


class ProgramBuilder:
    """Active tracing context that records `choose`, `decide`, `require`, `weight`, `mark`, `observe`."""

    def __init__(self) -> None:
        self.nodes: list[Node] = []
        self.requires: list[int] = []
        self.weights: list[int] = []
        self.marks: list[tuple[str, int]] = []
        self.observations: list[int] = []
        self.outputs: list[int] = []
        self.graph_constraints: list[GraphConstraintSpec] = []
        self._const_cache: dict[tuple[type, Any], int] = {}
        self._op_cache: dict[tuple[str, tuple[int, ...]], int] = {}
        self._cond_stack: list[int] = []

    def add_node(
        self,
        op: str,
        args: Sequence[int] = (),
        data: Any = None,
        name: str | None = None,
        domain_bits: float | None = None,
        state_keys: tuple[str, ...] | None = None,
    ) -> "Expr":
        args_t = tuple(args)
        if op in _PURE_CSE_OPS and data is None and name is None and domain_bits is None and state_keys is None:
            key = (op, args_t)
            cached = self._op_cache.get(key)
            if cached is not None:
                return Expr(self, cached)
            nid = len(self.nodes)
            self.nodes.append(Node(nid=nid, op=op, args=args_t))
            self._op_cache[key] = nid
            return Expr(self, nid)
        nid = len(self.nodes)
        self.nodes.append(
            Node(
                nid=nid,
                op=op,
                args=args_t,
                data=data,
                name=name,
                domain_bits=domain_bits,
                state_keys=state_keys,
            )
        )
        return Expr(self, nid)

    def const(self, value: Any) -> "Expr":
        if isinstance(value, Expr):
            if value._builder is not self:
                raise _OuterBuilderMixError("Cannot mix Expr objects from different twofoil programs")
            return value
        key = (type(value), value)
        try:
            cached = self._const_cache.get(key)
        except TypeError:
            cached = None
        if cached is not None:
            return Expr(self, cached)
        expr = self.add_node("CONST", (), data=value)
        try:
            self._const_cache[key] = expr.nid
        except TypeError:
            pass
        return expr

    def _current_guard(self) -> int | None:
        if not self._cond_stack:
            return None
        acc = self._cond_stack[0]
        for nxt in self._cond_stack[1:]:
            acc = self.add_node("LAND", (acc, nxt)).nid
        return acc

    def add_require(self, cond: Any) -> None:
        c = self.const(cond)
        guard = self._current_guard()
        if guard is not None:
            # Inside `when(guard)`: require(c) means `not guard or c`
            c = self.add_node("LOR", (self.add_node("LNOT", (guard,)).nid, c.nid))
        self.requires.append(c.nid)

    def add_weight(self, w: Any) -> None:
        we = self.const(w)
        guard = self._current_guard()
        if guard is not None:
            one = self.const(1)
            we = self.add_node("WHERE", (guard, we.nid, one.nid))
        self.weights.append(we.nid)

    def add_mark(self, name: str, val: Any = 1) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("mark() name must be a non-empty string")
        me = self.const(val)
        guard = self._current_guard()
        if guard is not None:
            zero = self.const(0)
            me = self.add_node("WHERE", (guard, me.nid, zero.nid))
        self.marks.append((name, me.nid))

    def add_observe(self, val: Any) -> "Expr":
        e = self.const(val)
        self.observations.append(e.nid)
        return e

    def add_graph_constraint(self, spec: GraphConstraintSpec) -> None:
        if not self._cond_stack:
            self.graph_constraints.append(spec)

    @classmethod
    def from_traced(cls, prog: "TracedProgram") -> "ProgramBuilder":
        """Create a mutable `ProgramBuilder` initialized from an existing `TracedProgram`."""
        builder = cls()
        builder.nodes = list(prog.nodes)
        builder.requires = list(prog.requires)
        builder.weights = list(prog.weights)
        builder.marks = list(prog.marks)
        builder.observations = list(prog.observations)
        builder.graph_constraints = list(prog.graph_constraints)
        for node in prog.nodes:
            if node.op == "CONST" and node.name is None and node.domain_bits is None:
                try:
                    builder._const_cache[(type(node.data), node.data)] = node.nid
                except TypeError:
                    pass
            elif (
                node.op in _PURE_CSE_OPS
                and node.data is None
                and node.name is None
                and node.domain_bits is None
            ):
                builder._op_cache[(node.op, node.args)] = node.nid
        return builder


_ACTIVE_BUILDER: contextvars.ContextVar[ProgramBuilder | None] = contextvars.ContextVar(
    "twofoil_active_builder",
    default=None,
)


def _require_builder() -> ProgramBuilder:
    b = _ACTIVE_BUILDER.get()
    if b is None:
        raise RuntimeError(
            "twofoil primitives (`choose`, `require`, `weight`, etc.) must be called "
            "inside a traced program passed to `count`, `dist`, `sample`, `gf`, "
            "`moments`, `best`, `leakage`, or `plan`."
        )
    return b


def _ensure_expr(builder: ProgramBuilder, value: Any) -> "Expr":
    if isinstance(value, Expr):
        if value._builder is not builder:
            raise _OuterBuilderMixError("Cannot mix Expr objects from different twofoil programs")
        return value
    return builder.const(value)


class Expr:
    """Symbolic expression representing a traced value in a twofoil program."""

    __slots__ = ("_builder", "nid")

    def __init__(self, builder: ProgramBuilder, nid: int) -> None:
        self._builder = builder
        self.nid = nid

    def _bin(self, op: str, other: Any) -> "Expr":
        o = _ensure_expr(self._builder, other)
        return self._builder.add_node(op, (self.nid, o.nid))

    def _rbin(self, op: str, other: Any) -> "Expr":
        o = _ensure_expr(self._builder, other)
        return self._builder.add_node(op, (o.nid, self.nid))

    def __add__(self, other: Any) -> "Expr":
        return self._bin("ADD", other)

    def __radd__(self, other: Any) -> "Expr":
        return self._rbin("ADD", other)

    def __sub__(self, other: Any) -> "Expr":
        return self._bin("SUB", other)

    def __rsub__(self, other: Any) -> "Expr":
        return self._rbin("SUB", other)

    def __mul__(self, other: Any) -> "Expr":
        return self._bin("MUL", other)

    def __rmul__(self, other: Any) -> "Expr":
        return self._rbin("MUL", other)

    def __floordiv__(self, other: Any) -> "Expr":
        return self._bin("FLOORDIV", other)

    def __rfloordiv__(self, other: Any) -> "Expr":
        return self._rbin("FLOORDIV", other)

    def __mod__(self, other: Any) -> "Expr":
        return self._bin("MOD", other)

    def __rmod__(self, other: Any) -> "Expr":
        return self._rbin("MOD", other)

    def __xor__(self, other: Any) -> "Expr":
        return self._bin("XOR", other)

    def __rxor__(self, other: Any) -> "Expr":
        return self._rbin("XOR", other)

    def __and__(self, other: Any) -> "Expr":
        return self._bin("BAND", other)

    def __rand__(self, other: Any) -> "Expr":
        return self._rbin("BAND", other)

    def __or__(self, other: Any) -> "Expr":
        return self._bin("BOR", other)

    def __ror__(self, other: Any) -> "Expr":
        return self._rbin("BOR", other)

    def __lshift__(self, other: Any) -> "Expr":
        return self._bin("LSHIFT", other)

    def __rshift__(self, other: Any) -> "Expr":
        return self._bin("RSHIFT", other)

    def __neg__(self) -> "Expr":
        return self._builder.add_node("NEG", (self.nid,))

    def __pos__(self) -> "Expr":
        return self

    def __abs__(self) -> "Expr":
        return sym_abs(self)

    def __invert__(self) -> "Expr":
        return self._builder.add_node("LNOT", (self.nid,))

    def __eq__(self, other: Any) -> "Expr":  # type: ignore[override]
        return self._bin("EQ", other)

    def __ne__(self, other: Any) -> "Expr":  # type: ignore[override]
        return self._bin("NE", other)

    def __lt__(self, other: Any) -> "Expr":
        return self._bin("LT", other)

    def __le__(self, other: Any) -> "Expr":
        return self._bin("LE", other)

    def __gt__(self, other: Any) -> "Expr":
        return self._bin("GT", other)

    def __ge__(self, other: Any) -> "Expr":
        return self._bin("GE", other)

    def __bool__(self) -> bool:
        raise TypeError(
            "Cannot use a symbolic twofoil `Expr` directly in a Python `if` or `bool()`. "
            "Use `require(cond)`, `where(cond, a, b)`, or `with when(cond): ...` instead."
        )

    def __hash__(self) -> int:
        return hash((id(self._builder), self.nid))

    def __repr__(self) -> str:
        node = self._builder.nodes[self.nid]
        label = f"'{node.name}'" if node.name else f"#{self.nid}"
        return f"Expr({node.op} {label})"

    def minimum(self, *others: Any) -> "Expr":
        """Symbolic minimum of `self` and `others`."""
        return minimum(self, *others)

    def maximum(self, *others: Any) -> "Expr":
        """Symbolic maximum of `self` and `others`."""
        return maximum(self, *others)

    def clip(self, lo: Any = None, hi: Any = None) -> "Expr":
        """Clamp `self` to `[lo, hi]`."""
        return clip(self, lo, hi)

    def isin(self, values: Iterable[Any]) -> "Expr":
        """Symbolic membership test `self in values`."""
        return isin(self, values)

    def between(self, lo: Any, hi: Any, *, inclusive: bool = True) -> "Expr":
        """Symbolic range check `lo <= self <= hi` (or strict when `inclusive=False`)."""
        return between(self, lo, hi, inclusive=inclusive)

    def implies(self, other: Any) -> "Expr":
        """Symbolic logical implication `(~self) | other`."""
        return implies(self, other)

    def switch(
        self,
        mapping: Mapping[Any, Any] | Sequence[tuple[Any, Any]],
        default: Any = _UNSET,
    ) -> Any:
        """Symbolic value-dispatch expression on `self`."""
        return switch(self, mapping, default=default)


class _WhenContext:
    """Context manager for guarded `require(...)` and `weight(...)` statements."""

    def __init__(self, cond: Any) -> None:
        self._builder = _require_builder()
        self._cond = _ensure_expr(self._builder, cond)

    def __enter__(self) -> None:
        self._builder._cond_stack.append(self._cond.nid)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._builder._cond_stack.pop()


# ---------------------------------------------------------------------------
# Public modeling primitives
# ---------------------------------------------------------------------------

def choose(
    domain: Iterable[Any],
    *,
    weights: Sequence[int | float | Fraction | Poly] | None = None,
    name: str | None = None,
) -> Expr:
    """Fork execution over every value in `domain` (optionally weighted)."""
    b = _require_builder()
    dom = tuple(domain)
    if not dom:
        raise ValueError("choose() requires a non-empty domain")
    wts: tuple[Any, ...] | None = None
    if weights is not None:
        wts = tuple(weights)
        if len(wts) != len(dom):
            raise ValueError(f"weights length ({len(wts)}) must match domain length ({len(dom)})")
        for w in wts:
            if isinstance(w, Poly):
                continue
            if not isinstance(w, (int, float, Fraction)):
                raise TypeError("choose() weights must be numeric or polynomial")
            if (isinstance(w, float) and not math.isfinite(w)) or w < 0:
                raise ValueError("choose() weights must be finite and nonnegative")
        if not any(wts):
            raise ValueError("choose() needs at least one positive weight")
    return b.add_node("CHOOSE", (), data=(dom, wts), name=name)


def flip(
    p: int | float | Fraction = Fraction(1, 2),
    q: int | None = None,
    *,
    name: str | None = None,
) -> Expr:
    """Convenience Bernoulli(p) choice returning 0 or 1.

    Supports rational shorthand `flip(1, 3)` for `Fraction(1, 3)`.
    """
    if q is not None:
        if type(p) is not int or type(q) is not int:
            raise TypeError("flip(num, den) requires integer numerator and denominator")
        if q <= 0:
            raise ValueError("flip() probability denominator must be a positive integer")
        prob = Fraction(p, q)
    else:
        if not 0 <= p <= 1:
            raise ValueError("flip() probability must be in [0, 1]")
        prob = Fraction(str(p)) if isinstance(p, float) else Fraction(p)
    if not 0 <= prob <= 1:
        raise ValueError("flip() probability must be in [0, 1]")
    return choose((0, 1), weights=(1 - prob, prob), name=name)


def die(sides: int = 6, *, name: str | None = None) -> Expr:
    """Fair `sides`-sided die uniformly distributed over `1..sides`."""
    if type(sides) is not int or sides < 1:
        raise ValueError("die() sides must be a positive integer")
    return choose(range(1, sides + 1), name=name)


def randint(lo: int, hi: int, *, name: str | None = None) -> Expr:
    """Uniform discrete integer over the inclusive range `[lo, hi]`."""
    if type(lo) is not int or type(hi) is not int or lo > hi:
        raise ValueError("randint() requires integers with lo <= hi")
    return choose(range(lo, hi + 1), name=name)


def categorical(
    mapping: Mapping[Any, int | float | Fraction | Poly],
    *,
    name: str | None = None,
) -> Expr:
    """Exact-by-default weighted categorical choice from a `{value: weight}` mapping."""
    if not isinstance(mapping, Mapping) or not mapping:
        raise ValueError("categorical() requires a non-empty mapping")
    dom = tuple(mapping.keys())
    wts: list[int | Fraction | Poly] = []
    for w in mapping.values():
        if isinstance(w, Poly):
            wts.append(w)
        elif isinstance(w, bool) or not isinstance(w, (int, float, Fraction)):
            raise TypeError("categorical() weights must be numeric or polynomial")
        elif isinstance(w, float):
            if not math.isfinite(w) or w < 0:
                raise ValueError("categorical() weights must be finite and nonnegative")
            wts.append(Fraction(str(w)))
        else:
            if w < 0:
                raise ValueError("categorical() weights must be finite and nonnegative")
            wts.append(w)
    return choose(dom, weights=wts, name=name)


def iid(n: int, fn: Callable[[], Any], *, name: str | None = None) -> list[Any]:
    """Draw `n` independent, identically distributed symbolic values by calling `fn()` `n` times."""
    if type(n) is not int or n < 0:
        raise ValueError("iid() n must be a nonnegative integer")
    b = _require_builder()
    out: list[Any] = []
    for i in range(n):
        before = len(b.nodes)
        val = fn()
        if (
            name is not None
            and isinstance(val, Expr)
            and val._builder is b
            and val.nid >= before
        ):
            nd = b.nodes[val.nid]
            if nd.op in ("CHOOSE", "DECIDE") and nd.name is None:
                b.nodes[val.nid] = Node(
                    nid=nd.nid,
                    op=nd.op,
                    args=nd.args,
                    data=nd.data,
                    name=f"{name}_{i}",
                    domain_bits=nd.domain_bits,
                    state_keys=nd.state_keys,
                )
        out.append(val)
    return out


def _pack_state_value(builder: ProgramBuilder, value: Any) -> Expr:
    if isinstance(value, Expr):
        return _ensure_expr(builder, value)
    if isinstance(value, (tuple, list)):
        if _contains_expr(value):
            nids = tuple(_pack_state_value(builder, v).nid for v in value)
            return builder.add_node("TUPLE", nids)
        return builder.const(tuple(value))
    if isinstance(value, dict):
        if _contains_expr(value):
            nids = tuple(_pack_state_value(builder, v).nid for v in value.values())
            return builder.add_node("TUPLE", nids)
        return builder.const(tuple(value.items()))
    return builder.const(value)


def decide(
    domain: Iterable[Any],
    *,
    mode: str = "max",
    name: str | None = None,
    state: Mapping[str, Any] | None = None,
) -> Expr:
    """Decision variable optimized by `best()` (`mode='max'` or `mode='min'`).

    Optionally pass `state={...}` mapping string state-variable names to symbolic
    `Expr`s or concrete values so `result.policy.action(name, **state)` and
    `result.policy.table(name)` are keyed by human-readable state names.
    """
    b = _require_builder()
    if mode not in ("max", "min"):
        raise ValueError("decide() mode must be 'max' or 'min'")
    dom = tuple(domain)
    if not dom:
        raise ValueError("decide() requires a non-empty domain")
    state_nids: tuple[int, ...] = ()
    state_keys: tuple[str, ...] | None = None
    if state is not None:
        if not isinstance(state, Mapping):
            raise TypeError("decide() state must be a mapping from str names to values")
        keys: list[str] = []
        nids: list[int] = []
        for k, v in state.items():
            if not isinstance(k, str) or not k:
                raise TypeError("decide() state keys must be non-empty strings")
            keys.append(k)
            nids.append(_pack_state_value(b, v).nid)
        state_keys = tuple(keys)
        state_nids = tuple(nids)
    return b.add_node("DECIDE", state_nids, data=(dom, mode), name=name, state_keys=state_keys)


def require(cond: Any) -> None:
    """Prune every execution path where `cond` evaluates to falsy."""
    b = _require_builder()
    b.add_require(cond)


def weight(val: Any) -> None:
    """Multiply the active path weight by `val` (number, formal `symbol`, or `Expr`)."""
    b = _require_builder()
    b.add_weight(val)


def mark(name: str, expr: Any = 1) -> None:
    """Record a query-independent additive statistic `name += expr`.

    Ignored by `count()` and `prob()` (zero frontier overhead), lowered to
    `PolySemiring` for `gf()`, and lowered directly to `DualSemiring` /
    `BivariateDualSemiring` for single-pass `moments()`, `mean()`, `variance()`,
    and `covariance()` without materializing the full output distribution.

    Respects `with when(cond):` guards (adds `expr` when `cond` holds, else `0`).
    """
    b = _require_builder()
    b.add_mark(name, expr)


def symbol(name: str) -> Expr:
    """Create a formal polynomial variable for generating functions (`gf`)."""
    b = _require_builder()
    return b.add_node("CONST", (), data=Poly.var(name), name=name)


def observe(val: Any) -> Expr:
    """Mark an expression as an observed output."""
    b = _require_builder()
    return b.add_observe(val)


def where(cond: Any, if_true: Any, if_false: Any) -> Expr:
    """Symbolic conditional expression (equivalent to `if_true if cond else if_false`)."""
    b = _require_builder()
    c = _ensure_expr(b, cond)
    t = _ensure_expr(b, if_true)
    f = _ensure_expr(b, if_false)
    return b.add_node("WHERE", (c.nid, t.nid, f.nid))


def when(cond: Any) -> _WhenContext:
    """Context manager guarding nested `require(...)` and `weight(...)` calls."""
    return _WhenContext(cond)


def _validate_domain_hint(
    domain_bits: float | None,
    domain_size: int | None,
) -> float | None:
    if domain_bits is not None and domain_size is not None:
        raise ValueError("Pass at most one of domain_bits or domain_size")
    if domain_bits is not None:
        if (
            isinstance(domain_bits, bool)
            or not isinstance(domain_bits, (int, float))
            or not math.isfinite(domain_bits)
            or domain_bits < 0
        ):
            raise ValueError("domain_bits must be a nonnegative finite number or None")
        return float(domain_bits)
    if domain_size is not None:
        if type(domain_size) is not int or domain_size < 1:
            raise ValueError("domain_size must be a positive integer or None")
        return math.log2(domain_size)
    return None


def table(
    lookup_fn: Callable[..., Any],
    *args: Any,
    name: str | None = None,
    domain_bits: float | None = None,
    domain_size: int | None = None,
) -> Expr:
    """Apply an arbitrary pure Python function `lookup_fn` to traced `Expr` arguments.

    Optional `domain_bits` or `domain_size` bounds the output state space so the
    planner and `explain()` can estimate cut width accurately for automata and tables.
    """
    bits_val = _validate_domain_hint(domain_bits, domain_size)
    b = _require_builder()
    expr_args = tuple(_ensure_expr(b, a).nid for a in args)
    return b.add_node("CALL", expr_args, data=lookup_fn, name=name, domain_bits=bits_val)


def _contains_expr(obj: Any) -> bool:
    if isinstance(obj, Expr):
        return True
    if isinstance(obj, (tuple, list)):
        return _builtins.any(_contains_expr(x) for x in obj)
    if isinstance(obj, dict):
        return _builtins.any(_contains_expr(v) for v in obj.values())
    return False


def _pack_for_call(builder: ProgramBuilder, obj: Any) -> tuple[Expr, Callable[[Any], Any] | None]:
    if isinstance(obj, Expr):
        return _ensure_expr(builder, obj), None
    if isinstance(obj, tuple):
        if _contains_expr(obj):
            packed_items = [_pack_for_call(builder, x) for x in obj]
            packed_expr = builder.add_node("TUPLE", tuple(e.nid for e, _ in packed_items))
            decoders = tuple(d for _, d in packed_items)
            if _builtins.any(d is not None for d in decoders):
                def _decode_tuple(val: Any, _dec: tuple[Any, ...] = decoders) -> tuple[Any, ...]:
                    return tuple(d(v) if d is not None else v for d, v in zip(_dec, val))
                return packed_expr, _decode_tuple
            return packed_expr, None
        return builder.const(obj), None
    if isinstance(obj, list):
        if _contains_expr(obj):
            packed_items = [_pack_for_call(builder, x) for x in obj]
            packed_expr = builder.add_node("TUPLE", tuple(e.nid for e, _ in packed_items))
            decoders = tuple(d for _, d in packed_items)
            def _decode_list(val: Any, _dec: tuple[Any, ...] = decoders) -> list[Any]:
                return [d(v) if d is not None else v for d, v in zip(_dec, val)]
            return packed_expr, _decode_list
        return builder.const(tuple(obj)), list
    if isinstance(obj, dict):
        if _contains_expr(obj):
            keys = tuple(obj.keys())
            packed_items = [_pack_for_call(builder, v) for v in obj.values()]
            packed_expr = builder.add_node("TUPLE", tuple(e.nid for e, _ in packed_items))
            decoders = tuple(d for _, d in packed_items)
            def _decode_dict(
                val: Any,
                _keys: tuple[Any, ...] = keys,
                _dec: tuple[Any, ...] = decoders,
            ) -> dict[Any, Any]:
                return {k: (d(v) if d is not None else v) for k, d, v in zip(_keys, _dec, val)}
            return packed_expr, _decode_dict
        return builder.const(tuple(obj.items())), dict
    return builder.const(obj), None


def lift(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    domain_bits: float | None = None,
    domain_size: int | None = None,
) -> Callable[..., Any]:
    """Decorator lifting a pure Python function to work on both concrete values and symbolic `Expr`s.

    When called with concrete arguments (inside or outside a trace), `fn` executes directly.
    When called with any symbolic `Expr` argument, emits a `table()` (`CALL`) node with optional
    `domain_bits` / `domain_size` bounds for the planner.
    """
    _validate_domain_hint(domain_bits, domain_size)

    def _decorate(target: Callable[..., Any]) -> Callable[..., Any]:
        node_name = name if name is not None else getattr(target, "__name__", None)

        @functools.wraps(target)
        def _lifted(*args: Any, **kwargs: Any) -> Any:
            has_sym = _builtins.any(_contains_expr(a) for a in args) or _builtins.any(
                _contains_expr(v) for v in kwargs.values()
            )
            if not has_sym:
                return target(*args, **kwargs)
            b = _require_builder()
            if not kwargs and _builtins.all(
                isinstance(a, Expr) or not _contains_expr(a) for a in args
            ) and not _builtins.any(isinstance(a, (list, dict)) for a in args):
                return table(
                    target,
                    *args,
                    name=node_name,
                    domain_bits=domain_bits,
                    domain_size=domain_size,
                )
            pos_packed = [_pack_for_call(b, a) for a in args]
            kw_keys = tuple(kwargs.keys())
            kw_packed = [_pack_for_call(b, kwargs[k]) for k in kw_keys]
            call_exprs = [e for e, _ in pos_packed] + [e for e, _ in kw_packed]
            pos_dec = tuple(d for _, d in pos_packed)
            kw_dec = tuple(d for _, d in kw_packed)
            n_pos = len(pos_packed)

            def _wrapper(
                *vals: Any,
                _fn: Callable[..., Any] = target,
                _n_pos: int = n_pos,
                _pos_dec: tuple[Any, ...] = pos_dec,
                _kw_keys: tuple[str, ...] = kw_keys,
                _kw_dec: tuple[Any, ...] = kw_dec,
            ) -> Any:
                c_pos = [
                    d(v) if d is not None else v for d, v in zip(_pos_dec, vals[:_n_pos])
                ]
                c_kw = {
                    k: (d(v) if d is not None else v)
                    for k, d, v in zip(_kw_keys, _kw_dec, vals[_n_pos:])
                }
                return _fn(*c_pos, **c_kw)

            return table(
                _wrapper,
                *call_exprs,
                name=node_name,
                domain_bits=domain_bits,
                domain_size=domain_size,
            )

        return _lifted

    if fn is not None:
        return _decorate(fn)
    return _decorate


# ---------------------------------------------------------------------------
# Everyday symbolic operations (work on both concrete values and Exprs)
# ---------------------------------------------------------------------------

_BOOL_RESULT_OPS = frozenset({"EQ", "NE", "LT", "LE", "GT", "GE", "LAND", "LOR", "LNOT"})


def _find_builder(*values: Any) -> ProgramBuilder | None:
    builder: ProgramBuilder | None = None
    for v in values:
        if isinstance(v, Expr):
            if builder is None:
                builder = v._builder
            elif v._builder is not builder:
                raise _OuterBuilderMixError("Cannot mix Expr objects from different twofoil programs")
    return builder


def _where_or_concrete(cond: Any, if_true: Any, if_false: Any) -> Any:
    if not isinstance(cond, Expr):
        return if_true if cond else if_false
    b = _find_builder(cond, if_true, if_false)
    assert b is not None
    c = _ensure_expr(b, cond)
    t = _ensure_expr(b, if_true)
    f = _ensure_expr(b, if_false)
    return b.add_node("WHERE", (c.nid, t.nid, f.nid))


def sym_abs(x: Any) -> Any:
    """Symbolic or concrete absolute value."""
    if not isinstance(x, Expr):
        return _builtins.abs(x)
    return _where_or_concrete(x < 0, -x, x)


def _unpack_variadic(args: tuple[Any, ...], fn_name: str) -> list[Any]:
    if not args:
        raise ValueError(f"{fn_name}() requires at least one argument")
    if (
        len(args) == 1
        and not isinstance(args[0], (Expr, int, float, Fraction, str, bytes))
        and isinstance(args[0], Iterable)
    ):
        items = list(args[0])
        if not items:
            raise ValueError(f"{fn_name}() arg is an empty sequence")
        return items
    return list(args)


def minimum(*args: Any) -> Any:
    """Symbolic or concrete minimum over arguments or a single non-empty iterable."""
    items = _unpack_variadic(args, "minimum")
    acc = items[0]
    for item in items[1:]:
        if isinstance(acc, Expr) or isinstance(item, Expr):
            acc = _where_or_concrete(acc <= item, acc, item)
        else:
            acc = acc if acc <= item else item
    return acc


def maximum(*args: Any) -> Any:
    """Symbolic or concrete maximum over arguments or a single non-empty iterable."""
    items = _unpack_variadic(args, "maximum")
    acc = items[0]
    for item in items[1:]:
        if isinstance(acc, Expr) or isinstance(item, Expr):
            acc = _where_or_concrete(acc >= item, acc, item)
        else:
            acc = acc if acc >= item else item
    return acc


def clip(x: Any, lo: Any = None, hi: Any = None) -> Any:
    """Clamp `x` to `[lo, hi]` (works on concrete values and symbolic `Expr`s)."""
    if lo is not None and hi is not None:
        if not isinstance(lo, Expr) and not isinstance(hi, Expr) and lo > hi:
            raise ValueError("clip() requires lo <= hi")
    res = x
    if lo is not None:
        res = maximum(res, lo)
    if hi is not None:
        res = minimum(res, hi)
    return res


def _as_bool_expr(builder: ProgramBuilder, expr: Expr) -> Expr:
    if builder.nodes[expr.nid].op in _BOOL_RESULT_OPS:
        return expr
    return builder.add_node("LNOT", (builder.add_node("LNOT", (expr.nid,)).nid,))


def _unpack_bool_args(args: tuple[Any, ...]) -> list[Any]:
    if (
        len(args) == 1
        and not isinstance(args[0], (Expr, int, float, Fraction, str, bytes, bool))
        and isinstance(args[0], Iterable)
    ):
        return list(args[0])
    return list(args)


def sym_all(*args: Any) -> Any:
    """Symbolic or concrete logical conjunction over an iterable or variadic conditions."""
    items = _unpack_bool_args(args)
    if not items:
        return True
    sym_items: list[Expr] = []
    for item in items:
        if isinstance(item, Expr):
            sym_items.append(item)
        elif not bool(item):
            return False
    if not sym_items:
        return True
    b = _find_builder(*sym_items)
    assert b is not None
    if len(sym_items) == 1:
        return _as_bool_expr(b, sym_items[0])
    acc = sym_items[0]
    for nxt in sym_items[1:]:
        acc = b.add_node("LAND", (acc.nid, nxt.nid))
    return acc


def sym_any(*args: Any) -> Any:
    """Symbolic or concrete logical disjunction over an iterable or variadic conditions."""
    items = _unpack_bool_args(args)
    if not items:
        return False
    sym_items: list[Expr] = []
    for item in items:
        if isinstance(item, Expr):
            sym_items.append(item)
        elif bool(item):
            return True
    if not sym_items:
        return False
    b = _find_builder(*sym_items)
    assert b is not None
    if len(sym_items) == 1:
        return _as_bool_expr(b, sym_items[0])
    acc = sym_items[0]
    for nxt in sym_items[1:]:
        acc = b.add_node("LOR", (acc.nid, nxt.nid))
    return acc


def isin(x: Any, values: Iterable[Any]) -> Any:
    """Symbolic or concrete membership test `x in values`."""
    vals = list(values)
    if not vals:
        return False
    if not isinstance(x, Expr) and not _builtins.any(isinstance(v, Expr) for v in vals):
        return x in vals
    deduped: list[Any] = []
    seen: set[tuple[type, Any]] = set()
    for v in vals:
        if isinstance(v, Expr):
            deduped.append(v)
            continue
        key = (type(v), v)
        try:
            if key in seen:
                continue
            seen.add(key)
        except TypeError:
            pass
        deduped.append(v)
    return sym_any(*(x == v for v in deduped))


def between(x: Any, lo: Any, hi: Any, *, inclusive: bool = True) -> Any:
    """Symbolic or concrete interval test `lo <= x <= hi` (or strict if `inclusive=False`)."""
    if not (isinstance(x, Expr) or isinstance(lo, Expr) or isinstance(hi, Expr)):
        return (lo <= x <= hi) if inclusive else (lo < x < hi)
    if inclusive:
        return sym_all(x >= lo, x <= hi)
    return sym_all(x > lo, x < hi)


def implies(a: Any, b: Any) -> Any:
    """Symbolic or concrete logical implication `a => b` (equivalent to `not a or b`)."""
    if not isinstance(a, Expr) and not isinstance(b, Expr):
        return (not bool(a)) or bool(b)
    if not isinstance(a, Expr):
        if not bool(a):
            return True
        builder = _find_builder(b)
        assert builder is not None
        return _as_bool_expr(builder, b)
    if not isinstance(b, Expr):
        if bool(b):
            return True
        return a._builder.add_node("LNOT", (a.nid,))
    builder = _find_builder(a, b)
    assert builder is not None
    not_a = builder.add_node("LNOT", (a.nid,))
    return builder.add_node("LOR", (not_a.nid, b.nid))


def case(*branches: Any, default: Any = _UNSET) -> Any:
    """Multi-way symbolic conditional: `case((c1, v1), (c2, v2), ..., default=fallback)`."""
    if default is _UNSET:
        raise ValueError("case() requires a `default=...` value")
    if (
        len(branches) == 1
        and isinstance(branches[0], Iterable)
        and not isinstance(branches[0], (str, bytes, Sequence, Expr))
    ):
        pairs = [tuple(p) for p in branches[0]]
    elif (
        len(branches) == 1
        and isinstance(branches[0], Sequence)
        and not isinstance(branches[0], (str, bytes))
        and (
            len(branches[0]) == 0
            or (
                isinstance(branches[0][0], Sequence)
                and not isinstance(branches[0][0], (str, bytes))
                and len(branches[0][0]) == 2
            )
        )
    ):
        # Disambiguate a single (cond, val) pair vs a sequence of pairs [(c1, v1), ...]
        first = branches[0]
        if len(first) == 2 and not (
            isinstance(first[0], Sequence)
            and not isinstance(first[0], (str, bytes))
            and len(first[0]) == 2
            and isinstance(first[1], Sequence)
            and not isinstance(first[1], (str, bytes))
            and len(first[1]) == 2
        ):
            # If first is [(c1, v1)] (len 1), handled below; if len 2 and first[0] is a 2-pair,
            # check if it's a list of 2 branches vs a single (cond, val) pair.
            pairs: list[tuple[Any, Any]] = [tuple(first)]  # type: ignore[list-item]
        else:
            pairs = [tuple(p) for p in first]  # type: ignore[misc]
    else:
        pairs = []
        for br in branches:
            if not isinstance(br, Sequence) or isinstance(br, (str, bytes)) or len(br) != 2:
                raise TypeError("case() branches must be `(condition, value)` pairs")
            pairs.append((br[0], br[1]))
    for br in pairs:
        if len(br) != 2:
            raise TypeError("case() branches must be `(condition, value)` pairs")
    acc = default
    for cond, val in reversed(pairs):
        acc = _where_or_concrete(cond, val, acc)
    return acc


def switch(
    expr: Any,
    mapping: Mapping[Any, Any] | Sequence[tuple[Any, Any]],
    default: Any = _UNSET,
) -> Any:
    """Value-dispatch conditional matching `expr` against keys in `mapping`."""
    pairs = list(mapping.items()) if isinstance(mapping, Mapping) else list(mapping)
    if not isinstance(expr, Expr) and not _builtins.any(isinstance(k, Expr) for k, _ in pairs):
        for k, v in pairs:
            if expr == k:
                return v
        if default is not _UNSET:
            return default
        raise KeyError(expr)

    if not pairs:
        if default is not _UNSET:
            return default
        raise ValueError("switch() requires a `default=...` value for an empty mapping")

    exhaustive_base = _UNSET
    if default is _UNSET:
        if (
            isinstance(expr, Expr)
            and expr._builder.nodes[expr.nid].op == "CHOOSE"
            and not _builtins.any(isinstance(k, Expr) for k, _ in pairs)
        ):
            dom = expr._builder.nodes[expr.nid].data[0]
            keys = [k for k, _ in pairs]
            if _builtins.all(_builtins.any(d == k for k in keys) for d in dom):
                exhaustive_base = pairs[-1][1]
        if exhaustive_base is _UNSET:
            raise ValueError(
                "switch() requires a `default=...` value unless mapping covers every value of a choose() domain"
            )
        acc = exhaustive_base
        iter_pairs = pairs[:-1]
    else:
        acc = default
        iter_pairs = pairs

    for k, v in reversed(iter_pairs):
        acc = _where_or_concrete(expr == k, v, acc)
    return acc


def pack(*args: Any) -> Expr:
    """Pack multiple expressions into a single tuple-valued `Expr`."""
    b = _require_builder()
    expr_args = tuple(_ensure_expr(b, a).nid for a in args)
    return b.add_node("TUPLE", expr_args)


_MAX_UNROLL_STEPS = 10_000


def _step_arity(fn: Callable[..., Any]) -> int:
    """Return 2 if `fn` requires two positional arguments `(state, t)`, else 1."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return 1
    req_pos = 0
    for param in sig.parameters.values():
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            if param.default is inspect.Parameter.empty:
                req_pos += 1
    return 2 if req_pos >= 2 else 1


def _extract_state(builder: ProgramBuilder, obj: Any) -> tuple[int, Any]:
    """Like `_extract_output`, always producing a non-None root nid (wrapping `None` as CONST)."""
    if obj is None:
        c = builder.const(None)
        return c.nid, ("EXPR", c.nid)
    nid, struct = _extract_output(builder, obj)
    assert nid is not None
    return nid, struct


def _state_shape(struct: Any) -> Any:
    """Strip node IDs from an output structure template to compare container shapes."""
    if struct is None:
        return None
    tag, payload = struct
    if tag == "EXPR":
        return "EXPR"
    if tag in ("TUPLE", "LIST"):
        return (tag, tuple(_state_shape(s) for s in payload))
    if tag == "DICT":
        keys, val_structs = payload
        return ("DICT", keys, tuple(_state_shape(s) for s in val_structs))
    raise ValueError(f"Unknown state structure tag: {tag!r}")


def _make_input_template(builder: ProgramBuilder, struct: Any) -> tuple[Any, tuple[int, ...]]:
    """Create `INPUT` placeholder nodes matching `struct` and return `(python_obj, input_nids)`."""
    nids: list[int] = []

    def _build(st: Any) -> Any:
        tag, payload = st
        if tag == "EXPR":
            expr = builder.add_node("INPUT", (), name=f"state_{len(nids)}")
            nids.append(expr.nid)
            return expr
        if tag == "TUPLE":
            return tuple(_build(s) for s in payload)
        if tag == "LIST":
            return [_build(s) for s in payload]
        if tag == "DICT":
            keys, val_structs = payload
            return {k: _build(s) for k, s in zip(keys, val_structs)}
        raise ValueError(f"Unknown state structure tag: {tag!r}")

    obj = _build(struct)
    return obj, tuple(nids)


def _unpack_scan_output(builder: ProgramBuilder, root_expr: Expr, struct: Any) -> Any:
    """Unpack a `SCAN` node back into the Python scalar/tuple/list/dict state structure."""
    tag, payload = struct
    if tag == "EXPR":
        return root_expr
    if tag == "TUPLE":
        return tuple(
            _unpack_scan_output(builder, builder.add_node("GETITEM", (root_expr.nid,), data=i), s)
            for i, s in enumerate(payload)
        )
    if tag == "LIST":
        return [
            _unpack_scan_output(builder, builder.add_node("GETITEM", (root_expr.nid,), data=i), s)
            for i, s in enumerate(payload)
        ]
    if tag == "DICT":
        keys, val_structs = payload
        return {
            k: _unpack_scan_output(builder, builder.add_node("GETITEM", (root_expr.nid,), data=i), s)
            for i, (k, s) in enumerate(zip(keys, val_structs))
        }
    raise ValueError(f"Unknown state structure tag: {tag!r}")


def _where_struct(cond: Any, if_true: Any, if_false: Any) -> Any:
    """Elementwise symbolic `where(cond, if_true, if_false)` over structured states."""
    if not isinstance(cond, Expr):
        return if_true if cond else if_false
    if isinstance(if_true, tuple) and isinstance(if_false, tuple) and len(if_true) == len(if_false):
        return tuple(_where_struct(cond, a, b) for a, b in zip(if_true, if_false))
    if isinstance(if_true, list) and isinstance(if_false, list) and len(if_true) == len(if_false):
        return [_where_struct(cond, a, b) for a, b in zip(if_true, if_false)]
    if (
        isinstance(if_true, dict)
        and isinstance(if_false, dict)
        and if_true.keys() == if_false.keys()
    ):
        return {k: _where_struct(cond, if_true[k], if_false[k]) for k in if_true}
    return _where_or_concrete(cond, if_true, if_false)


def _compute_body_prior_and_paths(body_prog: "TracedProgram") -> tuple[Any, int, tuple[str, ...]]:
    prior_denom: Any = 1
    choice_paths = 1
    mark_set: list[str] = []
    seen_marks: set[str] = set()
    for m_name, _ in body_prog.marks:
        if m_name not in seen_marks:
            seen_marks.add(m_name)
            mark_set.append(m_name)
    for nd in body_prog.nodes:
        if nd.op == "CHOOSE":
            dom, wts = nd.data
            choice_paths *= len(dom)
            if wts is None:
                prior_denom = prior_denom * len(dom)
            else:
                acc = wts[0]
                if isinstance(acc, float):
                    acc = Fraction(str(acc))
                for w in wts[1:]:
                    acc = acc + (Fraction(str(w)) if isinstance(w, float) else w)
                prior_denom = prior_denom * acc
        elif nd.op == "SCAN":
            sub: ScanSpec = nd.data
            for m_name in sub.mark_names:
                if m_name not in seen_marks:
                    seen_marks.add(m_name)
                    mark_set.append(m_name)
            if sub.steps == 0:
                continue
            if sub.step_choice_paths > 1:
                if sub.steps <= 64:
                    choice_paths *= sub.step_choice_paths ** sub.steps
                else:
                    choice_paths = max(choice_paths, 10**18)
            if sub.step_prior_denom != 1:
                if sub.steps <= 256:
                    prior_denom = prior_denom * (sub.step_prior_denom ** sub.steps)
                else:
                    # Nested huge-step scan with non-unit prior cannot be folded into a single int exponent here
                    return None, choice_paths, tuple(mark_set)
    return prior_denom, choice_paths, tuple(mark_set)


def _probe_stationary_scan(
    step: Callable[..., Any],
    init_struct: Any,
    steps: int,
    *,
    stop: Callable[[Any], Any] | None = None,
) -> tuple[ScanSpec | None, str | None]:
    """Attempt to trace `step` (and optional `stop`) once as a stationary transition operator."""
    init_shape = _state_shape(init_struct)

    stop_prog: TracedProgram | None = None
    if stop is not None:
        stop_builder = ProgramBuilder()
        stop_in, stop_in_nids = _make_input_template(stop_builder, init_struct)
        token = _ACTIVE_BUILDER.set(stop_builder)
        try:
            stop_ret = stop(stop_in)
        except _OuterBuilderMixError:
            return None, "stop predicate captures outer symbolic Expr"
        finally:
            _ACTIVE_BUILDER.reset(token)
        if (
            stop_builder.requires
            or stop_builder.weights
            or stop_builder.marks
            or stop_builder.observations
            or _builtins.any(n.op in ("CHOOSE", "DECIDE", "SCAN") for n in stop_builder.nodes)
        ):
            return None, "stop predicate must be pure (no choose/decide/require/weight/mark)"
        stop_out_nid, stop_out_struct = _extract_state(stop_builder, stop_ret)
        if stop_out_struct[0] != "EXPR":
            return None, "stop predicate must return a scalar boolean expression"
        stop_prog = TracedProgram(
            nodes=tuple(stop_builder.nodes),
            requires=(),
            weights=(),
            observations=(),
            output_nid=stop_out_nid,
            output_structure=stop_out_struct,
            name=getattr(stop, "__name__", "<stop>"),
        )
        assert stop_in_nids is not None

    body_builder = ProgramBuilder()
    body_in, input_nids = _make_input_template(body_builder, init_struct)
    token = _ACTIVE_BUILDER.set(body_builder)
    try:
        next_state = step(body_in)
    except _OuterBuilderMixError:
        return None, "step function captures outer symbolic Expr"
    finally:
        _ACTIVE_BUILDER.reset(token)

    if _builtins.any(n.op == "DECIDE" for n in body_builder.nodes):
        return None, "step function contains decide()"
    if body_builder.observations or body_builder.graph_constraints:
        return None, "step function contains observe() or graph constraints"

    next_nid, next_struct = _extract_state(body_builder, next_state)
    if _state_shape(next_struct) != init_shape:
        return None, "step function changes state container structure"

    body_prog = TracedProgram(
        nodes=tuple(body_builder.nodes),
        requires=tuple(body_builder.requires),
        weights=tuple(body_builder.weights),
        observations=(),
        output_nid=next_nid,
        output_structure=next_struct,
        name=getattr(step, "__name__", "<scan_step>"),
        marks=tuple(body_builder.marks),
    )
    prior_denom, choice_paths, mark_names = _compute_body_prior_and_paths(body_prog)
    if prior_denom is None:
        return None, "nested huge-step scan with non-unit prior cannot be collapsed"

    spec = ScanSpec(
        body_prog=body_prog,
        input_nids=input_nids,
        steps=steps,
        state_struct=init_struct,
        stop_prog=stop_prog,
        step_prior_denom=prior_denom,
        step_choice_paths=choice_paths,
        mark_names=mark_names,
    )
    return spec, None


def fold(fn: Callable[[Any, Any], Any], initial: Any, xs: Iterable[Any]) -> Any:
    """Left fold `state = fn(state, x)` across every item `x` in `xs`."""
    state = initial
    for x in xs:
        state = fn(state, x)
    return state


def scan(
    step: Callable[..., Any],
    initial: Any,
    steps: int,
    *,
    domain_bits: float | None = None,
    domain_size: int | None = None,
    unroll: bool = False,
) -> Any:
    """Evolve `state` for `steps` iterations via `step(state)` (or `step(state, t)`).

    Stationary 1-argument `step(state)` operators are compiled into a compact `SCAN`
    IR node executed via exact transfer-matrix exponentiation (`M^n` repeated squaring),
    supporting horizons like `steps=10**9` without unrolling Python loops. Non-stationary
    steps (`step(state, t)`), steps capturing outer `Expr`s, `when()`-guarded scans, or
    steps using `decide()` automatically fall back to unrolling (up to 10,000 steps).
    """
    if type(steps) is not int or steps < 0:
        raise ValueError("scan() steps must be a nonnegative integer")
    bits_val = _validate_domain_hint(domain_bits, domain_size)
    b = _require_builder()
    if steps == 0:
        return initial

    arity = _step_arity(step)
    reason: str | None = None
    if unroll:
        reason = "unroll=True"
    elif arity == 2:
        reason = "time-varying step(state, t)"
    elif b._cond_stack:
        reason = "called inside when(...) guard"
    else:
        init_nid, init_struct = _extract_state(b, initial)
        spec, reason = _probe_stationary_scan(step, init_struct, steps)
        if spec is not None:
            scan_expr = b.add_node(
                "SCAN",
                (init_nid,),
                data=spec,
                name=getattr(step, "__name__", None),
                domain_bits=bits_val,
            )
            return _unpack_scan_output(b, scan_expr, init_struct)

    if steps > _MAX_UNROLL_STEPS:
        raise ValueError(
            f"scan() cannot compile to a stationary transfer matrix ({reason}) "
            f"and steps={steps:,} exceeds the unroll limit ({_MAX_UNROLL_STEPS:,})."
        )
    state = initial
    for t in range(steps):
        state = step(state, t) if arity == 2 else step(state)
    return state


def until(
    step: Callable[..., Any],
    initial: Any,
    stop: Callable[[Any], Any],
    max_steps: int,
    *,
    require_stop: bool = False,
    domain_bits: float | None = None,
    domain_size: int | None = None,
    unroll: bool = False,
) -> Any:
    """Evolve `state` via `step` up to `max_steps`, absorbing once `stop(state)` holds.

    Once `stop(state)` becomes truthy, the state stays frozen with absorbing probability 1
    (and `step` does not apply further `require`/`weight`/`mark` effects on stopped states).
    Stationary `(step, stop)` pairs compile into exact transfer-matrix exponentiation (`M^n`).
    Set `require_stop=True` to additionally prune paths that have not stopped by `max_steps`.
    """
    if type(max_steps) is not int or max_steps < 0:
        raise ValueError("until() max_steps must be a nonnegative integer")
    bits_val = _validate_domain_hint(domain_bits, domain_size)
    b = _require_builder()
    if max_steps == 0:
        if require_stop:
            require(stop(initial))
        return initial

    arity = _step_arity(step)
    reason: str | None = None
    final_state: Any = _UNSET
    if unroll:
        reason = "unroll=True"
    elif arity == 2:
        reason = "time-varying step(state, t)"
    elif b._cond_stack:
        reason = "called inside when(...) guard"
    else:
        init_nid, init_struct = _extract_state(b, initial)
        spec, reason = _probe_stationary_scan(step, init_struct, max_steps, stop=stop)
        if spec is not None:
            scan_expr = b.add_node(
                "SCAN",
                (init_nid,),
                data=spec,
                name=getattr(step, "__name__", None),
                domain_bits=bits_val,
            )
            final_state = _unpack_scan_output(b, scan_expr, init_struct)

    if final_state is _UNSET:
        if max_steps > _MAX_UNROLL_STEPS:
            raise ValueError(
                f"until() cannot compile to a stationary transfer matrix ({reason}) "
                f"and max_steps={max_steps:,} exceeds the unroll limit ({_MAX_UNROLL_STEPS:,})."
            )
        state = initial
        for t in range(max_steps):
            done = stop(state)
            if not isinstance(done, Expr):
                if done:
                    break
                state = step(state, t) if arity == 2 else step(state)
            else:
                with when(~done):
                    nxt = step(state, t) if arity == 2 else step(state)
                state = _where_struct(done, state, nxt)
        final_state = state

    if require_stop:
        require(stop(final_state))
    return final_state


@dataclass(frozen=True)
class TracedProgram:
    """Immutable traced SSA program ready for ATG compilation."""

    nodes: tuple[Node, ...]
    requires: tuple[int, ...]
    weights: tuple[int, ...]
    observations: tuple[int, ...]
    output_nid: int | None
    output_structure: Any  # preserves nested tuple/list structure of return value
    name: str = "<program>"
    graph_constraints: tuple[GraphConstraintSpec, ...] = ()
    marks: tuple[tuple[str, int], ...] = ()


def _extract_output(builder: ProgramBuilder, obj: Any) -> tuple[int | None, Any]:
    if obj is None:
        return None, None
    if isinstance(obj, Expr):
        return obj.nid, ("EXPR", obj.nid)
    if isinstance(obj, tuple):
        items = [_extract_output(builder, x) for x in obj]
        nids = tuple(n if n is not None else builder.const(None).nid for n, _ in items)
        packed = builder.add_node("TUPLE", nids)
        return packed.nid, ("TUPLE", tuple(s for _, s in items))
    if isinstance(obj, list):
        items = [_extract_output(builder, x) for x in obj]
        nids = tuple(n if n is not None else builder.const(None).nid for n, _ in items)
        packed = builder.add_node("TUPLE", nids)
        return packed.nid, ("LIST", tuple(s for _, s in items))
    if isinstance(obj, dict):
        keys: list[Any] = []
        items = []
        for k, v in obj.items():
            if isinstance(k, Expr):
                raise TypeError("Structured dict output keys must be concrete hashable values, not Expr")
            keys.append(k)
            items.append(_extract_output(builder, v))
        nids = tuple(n if n is not None else builder.const(None).nid for n, _ in items)
        packed = builder.add_node("TUPLE", nids)
        return packed.nid, ("DICT", (tuple(keys), tuple(s for _, s in items)))
    c = builder.const(obj)
    return c.nid, ("EXPR", c.nid)


def rebuild_symbolic_output(builder: ProgramBuilder, struct: Any) -> Any:
    """Reconstruct symbolic Python output (`Expr`, `tuple`, `list`, `dict`) inside `builder`."""
    if struct is None:
        return None
    tag, payload = struct
    if tag == "EXPR":
        return Expr(builder, payload)
    if tag == "TUPLE":
        return tuple(rebuild_symbolic_output(builder, s) for s in payload)
    if tag == "LIST":
        return [rebuild_symbolic_output(builder, s) for s in payload]
    if tag == "DICT":
        keys, val_structs = payload
        return {k: rebuild_symbolic_output(builder, s) for k, s in zip(keys, val_structs)}
    raise ValueError(f"Unknown output structure tag: {tag!r}")


def trace(fn: Callable[[], Any] | TracedProgram) -> TracedProgram:
    """Trace a zero-argument Python callable, `Model`, or `TracedProgram` into a `TracedProgram`."""
    if isinstance(fn, TracedProgram):
        return fn
    trace_hook = getattr(fn, "_trace_model", None)
    if callable(trace_hook):
        return trace_hook()
    builder = ProgramBuilder()
    token = _ACTIVE_BUILDER.set(builder)
    try:
        ret = fn()
    finally:
        _ACTIVE_BUILDER.reset(token)

    out_nid, out_struct = _extract_output(builder, ret)
    return TracedProgram(
        nodes=tuple(builder.nodes),
        requires=tuple(builder.requires),
        weights=tuple(builder.weights),
        observations=tuple(builder.observations),
        output_nid=out_nid,
        output_structure=out_struct,
        name=getattr(fn, "__name__", "<program>"),
        graph_constraints=tuple(builder.graph_constraints),
        marks=tuple(builder.marks),
    )
