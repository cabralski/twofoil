"""Symbolic SSA DAG intermediate representation and tracing primitives for twofoil."""

from __future__ import annotations

import contextvars
import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Iterable, Sequence

from twofoil.semirings import Poly


@dataclass(frozen=True)
class Node:
    """Single SSA instruction in a traced twofoil program."""

    nid: int
    op: str
    args: tuple[int, ...] = ()
    data: Any = None
    name: str | None = None
    domain_bits: float | None = None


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


class ProgramBuilder:
    """Active tracing context that records `choose`, `decide`, `require`, `weight`, `observe`."""

    def __init__(self) -> None:
        self.nodes: list[Node] = []
        self.requires: list[int] = []
        self.weights: list[int] = []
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
    ) -> "Expr":
        args_t = tuple(args)
        if op in _PURE_CSE_OPS and data is None and name is None and domain_bits is None:
            key = (op, args_t)
            cached = self._op_cache.get(key)
            if cached is not None:
                return Expr(self, cached)
            nid = len(self.nodes)
            self.nodes.append(Node(nid=nid, op=op, args=args_t))
            self._op_cache[key] = nid
            return Expr(self, nid)
        nid = len(self.nodes)
        self.nodes.append(Node(nid=nid, op=op, args=args_t, data=data, name=name, domain_bits=domain_bits))
        return Expr(self, nid)

    def const(self, value: Any) -> "Expr":
        if isinstance(value, Expr):
            if value._builder is not self:
                raise ValueError("Cannot mix Expr objects from different twofoil programs")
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

    def add_observe(self, val: Any) -> "Expr":
        e = self.const(val)
        self.observations.append(e.nid)
        return e

    def add_graph_constraint(self, spec: GraphConstraintSpec) -> None:
        if not self._cond_stack:
            self.graph_constraints.append(spec)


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
            raise ValueError("Cannot mix Expr objects from different twofoil programs")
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


def flip(p: float | Fraction = Fraction(1, 2), *, name: str | None = None) -> Expr:
    """Convenience Bernoulli(p) choice returning 0 or 1."""
    if not 0 <= p <= 1:
        raise ValueError("flip() probability must be in [0, 1]")
    p = Fraction(str(p)) if isinstance(p, float) else Fraction(p)
    return choose((0, 1), weights=(1 - p, p), name=name)


def decide(
    domain: Iterable[Any],
    *,
    mode: str = "max",
    name: str | None = None,
) -> Expr:
    """Decision variable optimized by `best()` (`mode='max'` or `mode='min'`)."""
    b = _require_builder()
    if mode not in ("max", "min"):
        raise ValueError("decide() mode must be 'max' or 'min'")
    dom = tuple(domain)
    if not dom:
        raise ValueError("decide() requires a non-empty domain")
    return b.add_node("DECIDE", (), data=(dom, mode), name=name)


def require(cond: Any) -> None:
    """Prune every execution path where `cond` evaluates to falsy."""
    b = _require_builder()
    b.add_require(cond)


def weight(val: Any) -> None:
    """Multiply the active path weight by `val` (number, formal `symbol`, or `Expr`)."""
    b = _require_builder()
    b.add_weight(val)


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
    if domain_bits is not None and domain_size is not None:
        raise ValueError("Pass at most one of domain_bits or domain_size")
    bits_val: float | None = None
    if domain_bits is not None:
        if (
            isinstance(domain_bits, bool)
            or not isinstance(domain_bits, (int, float))
            or not math.isfinite(domain_bits)
            or domain_bits < 0
        ):
            raise ValueError("domain_bits must be a nonnegative finite number or None")
        bits_val = float(domain_bits)
    elif domain_size is not None:
        if type(domain_size) is not int or domain_size < 1:
            raise ValueError("domain_size must be a positive integer or None")
        bits_val = math.log2(domain_size)
    b = _require_builder()
    expr_args = tuple(_ensure_expr(b, a).nid for a in args)
    return b.add_node("CALL", expr_args, data=lookup_fn, name=name, domain_bits=bits_val)


def pack(*args: Any) -> Expr:
    """Pack multiple expressions into a single tuple-valued `Expr`."""
    b = _require_builder()
    expr_args = tuple(_ensure_expr(b, a).nid for a in args)
    return b.add_node("TUPLE", expr_args)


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
    c = builder.const(obj)
    return c.nid, ("EXPR", c.nid)


def trace(fn: Callable[[], Any] | TracedProgram) -> TracedProgram:
    """Trace a zero-argument Python callable into a `TracedProgram`."""
    if isinstance(fn, TracedProgram):
        return fn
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
    )
