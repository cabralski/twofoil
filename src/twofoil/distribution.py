"""First-class mapping-compatible Distribution and hashable FrozenDict for twofoil."""

from __future__ import annotations

import html
import math
from collections.abc import Callable, Iterable, Iterator, Mapping
from fractions import Fraction
from typing import Any

_UNSET = object()


class FrozenDict(Mapping[Any, Any]):
    """Immutable, hashable dict used for structured dict outputs in `Distribution`."""

    __slots__ = ("_data", "_hash")

    def __init__(self, mapping: Mapping[Any, Any] | Iterable[tuple[Any, Any]] = ()) -> None:
        self._data: dict[Any, Any] = dict(mapping)
        self._hash: int | None = None

    def __getitem__(self, key: Any) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[Any]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __hash__(self) -> int:
        if self._hash is None:
            self._hash = hash(frozenset(self._data.items()))
        return self._hash

    def __eq__(self, other: object) -> bool:
        if isinstance(other, FrozenDict):
            return self._data == other._data
        if isinstance(other, Mapping):
            return self._data == dict(other)
        return NotImplemented

    def __repr__(self) -> str:
        return repr(self._data)

    def to_dict(self) -> dict[Any, Any]:
        """Recursively convert this `FrozenDict` back to plain mutable `dict`s."""
        return {k: _unfreeze_value(v) for k, v in self._data.items()}


def _unfreeze_value(value: Any) -> Any:
    if isinstance(value, FrozenDict):
        return value.to_dict()
    if isinstance(value, tuple):
        return tuple(_unfreeze_value(v) for v in value)
    return value


def freeze_key(value: Any) -> Any:
    """Recursively freeze unhashable dicts/lists into hashable FrozenDict/tuples."""
    if isinstance(value, FrozenDict):
        return value
    if isinstance(value, dict):
        return FrozenDict((k, freeze_key(v)) for k, v in value.items())
    if isinstance(value, list):
        return tuple(freeze_key(v) for v in value)
    if isinstance(value, tuple):
        return tuple(freeze_key(v) for v in value)
    return value


def has_dict_structure(struct: Any) -> bool:
    """Return True if `output_structure` contains any `DICT` node."""
    if struct is None:
        return False
    tag, payload = struct
    if tag == "EXPR":
        return False
    if tag == "DICT":
        return True
    if tag in ("TUPLE", "LIST"):
        return any(has_dict_structure(s) for s in payload)
    return False


def reconstruct_hashable_output(struct: Any, value: Any) -> Any:
    """Reconstruct structured outputs into hashable keys (`FrozenDict` for dicts, `tuple` for lists)."""
    if struct is None:
        return None
    tag, payload = struct
    if tag == "EXPR":
        return value
    if tag in ("TUPLE", "LIST"):
        return tuple(reconstruct_hashable_output(s, v) for s, v in zip(payload, value))
    if tag == "DICT":
        keys, val_structs = payload
        return FrozenDict(
            (k, reconstruct_hashable_output(s, v))
            for k, s, v in zip(keys, val_structs, value)
        )
    return value


def _is_numeric_outcome(x: Any) -> bool:
    return isinstance(x, (int, float, Fraction))


def _format_outcome(x: Any, max_len: int = 32) -> str:
    s = repr(x)
    if len(s) > max_len:
        return s[: max_len - 1] + "…"
    return s


def _format_prob(p: Fraction | float, exact: bool) -> str:
    if exact and isinstance(p, Fraction):
        if p.denominator == 1:
            return str(p.numerator)
        frac_str = f"{p.numerator}/{p.denominator}"
        if len(frac_str) <= 24:
            return frac_str
        return f"{float(p):.6g}"
    return f"{float(p):.6g}"


def _safe_sorted_items(
    probs: Mapping[Any, Fraction | float],
) -> list[tuple[Any, Fraction | float]]:
    items = list(probs.items())
    try:
        items.sort(key=lambda kv: kv[0])
    except TypeError:
        items.sort(key=lambda kv: (-float(kv[1]), repr(kv[0])))
    return items


class Distribution(Mapping[Any, Fraction | float]):
    """Exact or floating-point discrete probability distribution compatible with `Mapping`.

    Supports standard mapping operations (`d[x]`, `x in d`, `d.items()`, `dict(d)`,
    equality with plain `dict`s), summary statistics, event/tail queries, transforms,
    and zero-dependency ASCII / HTML notebook rendering.
    """

    __slots__ = ("_probs", "_exact")

    def __init__(
        self,
        probs: Mapping[Any, Fraction | float] | Iterable[tuple[Any, Fraction | float]] = (),
        *,
        exact: bool | None = None,
    ) -> None:
        raw: dict[Any, Fraction | float] = {}
        inferred_exact: bool | None = None
        items = probs.items() if isinstance(probs, Mapping) else probs
        for k, p in items:
            fk = freeze_key(k) if isinstance(k, (dict, list)) else k
            if exact is True:
                pv: Fraction | float = (
                    p if isinstance(p, Fraction)
                    else (Fraction(str(p)) if isinstance(p, float) else Fraction(p))
                )
            elif exact is False:
                pv = float(p)
            else:
                if isinstance(p, (Fraction, int)) and not isinstance(p, bool):
                    pv = Fraction(p)
                    if inferred_exact is None:
                        inferred_exact = True
                else:
                    pv = float(p)
                    inferred_exact = False
            raw[fk] = pv
        if exact is not None:
            self._exact = bool(exact)
        else:
            self._exact = True if inferred_exact is True else False
        if self._exact:
            self._probs = {
                k: (v if isinstance(v, Fraction) else Fraction(str(v)) if isinstance(v, float) else Fraction(v))
                for k, v in raw.items()
            }
        else:
            self._probs = {k: float(v) for k, v in raw.items()}

    @property
    def is_exact(self) -> bool:
        """True if probabilities are stored as exact `Fraction` values."""
        return self._exact

    def _zero(self) -> Fraction | float:
        return Fraction(0) if self._exact else 0.0

    def _lookup_key(self, key: Any) -> Any:
        try:
            if key in self._probs:
                return key
        except TypeError:
            return freeze_key(key)
        return key

    def __getitem__(self, key: Any) -> Fraction | float:
        return self._probs[self._lookup_key(key)]

    def __contains__(self, key: object) -> bool:
        try:
            if key in self._probs:
                return True
        except TypeError:
            return freeze_key(key) in self._probs
        return False

    def __iter__(self) -> Iterator[Any]:
        return iter(self._probs)

    def __len__(self) -> int:
        return len(self._probs)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Distribution):
            return self._probs == other._probs
        if isinstance(other, Mapping):
            if len(self._probs) != len(other):
                return False
            for k, v in other.items():
                fk = self._lookup_key(k)
                if fk not in self._probs or self._probs[fk] != v:
                    return False
            return True
        return NotImplemented

    def _require_nonempty(self, method: str) -> None:
        if not self._probs:
            raise ValueError(f"Cannot compute {method}() on an empty Distribution.")

    # ------------------------------------------------------------------
    # Summaries
    # ------------------------------------------------------------------

    def support(self) -> tuple[Any, ...]:
        """Return outcomes with positive probability (sorted when mutually comparable)."""
        pos = [k for k, p in self._probs.items() if p > 0]
        try:
            return tuple(sorted(pos))
        except TypeError:
            return tuple(pos)

    def mean(self) -> Fraction | float:
        """Expected value E[X] for numeric outcomes."""
        self._require_nonempty("mean")
        if self._exact:
            if all(isinstance(k, (int, Fraction)) for k in self._probs):
                return sum((k * p for k, p in self._probs.items()), Fraction(0))
            return math.fsum(float(k) * float(p) for k, p in self._probs.items())
        return math.fsum(float(k) * float(p) for k, p in self._probs.items())

    def variance(self) -> Fraction | float:
        """Population variance Var[X] for numeric outcomes."""
        self._require_nonempty("variance")
        mu = self.mean()
        if self._exact and isinstance(mu, Fraction) and all(
            isinstance(k, (int, Fraction)) for k in self._probs
        ):
            return sum(((k - mu) ** 2 * p for k, p in self._probs.items()), Fraction(0))
        mu_f = float(mu)
        return math.fsum(((float(k) - mu_f) ** 2) * float(p) for k, p in self._probs.items())

    def std(self) -> float:
        """Population standard deviation sqrt(Var[X])."""
        return math.sqrt(max(0.0, float(self.variance())))

    def quantile(self, q: float | Fraction) -> Any:
        """Smallest supported value whose cumulative probability reaches `q`."""
        self._require_nonempty("quantile")
        if not (0 <= q <= 1):
            raise ValueError("quantile() q must be in [0, 1]")
        items = sorted(self._probs.items(), key=lambda kv: kv[0])
        if q == 1:
            for x, p in reversed(items):
                if p > 0:
                    return x
            return items[-1][0]
        if self._exact:
            target = Fraction(str(q)) if isinstance(q, float) else Fraction(q)
            total = Fraction(0)
            for x, p in items:
                total += p  # type: ignore[operator]
                if total >= target:
                    return x
            return items[-1][0]
        target_f = float(q)
        acc: list[float] = []
        for x, p in items:
            acc.append(float(p))
            if math.fsum(acc) >= target_f - 1e-15:
                return x
        return items[-1][0]

    def median(self) -> Any:
        """Discrete median (smallest outcome reaching cumulative probability 1/2)."""
        return self.quantile(Fraction(1, 2))

    def mode(self) -> Any:
        """Most probable outcome (breaking ties by smallest outcome when comparable)."""
        self._require_nonempty("mode")
        max_p = max(self._probs.values())
        tied = [k for k, p in self._probs.items() if p == max_p]
        if len(tied) == 1:
            return tied[0]
        try:
            return min(tied)
        except TypeError:
            return tied[0]

    def entropy(self) -> float:
        """Shannon entropy H(X) in bits."""
        self._require_nonempty("entropy")
        return math.fsum(
            -float(p) * math.log2(float(p))
            for p in self._probs.values()
            if float(p) > 0.0
        )

    # ------------------------------------------------------------------
    # Event & tail queries
    # ------------------------------------------------------------------

    def _sum_probs(self, values: Iterable[Fraction | float]) -> Fraction | float:
        if self._exact:
            return sum(values, Fraction(0))
        return math.fsum(float(v) for v in values)

    def at_least(self, x: Any) -> Fraction | float:
        """Tail probability P(X >= x)."""
        return self._sum_probs(p for k, p in self._probs.items() if k >= x)

    def at_most(self, x: Any) -> Fraction | float:
        """Cumulative tail probability P(X <= x)."""
        return self._sum_probs(p for k, p in self._probs.items() if k <= x)

    def between(self, lo: Any, hi: Any, *, inclusive: bool = True) -> Fraction | float:
        """Interval probability P(lo <= X <= hi) (or strict `<` when `inclusive=False`)."""
        if inclusive:
            return self._sum_probs(p for k, p in self._probs.items() if lo <= k <= hi)
        return self._sum_probs(p for k, p in self._probs.items() if lo < k < hi)

    def cdf(self, x: Any = _UNSET) -> Fraction | float | dict[Any, Fraction | float]:
        """Return P(X <= x) if `x` is given, or the full cumulative mapping `{v: P(X <= v)}`."""
        if x is not _UNSET:
            return self.at_most(x)
        result: dict[Any, Fraction | float] = {}
        if self._exact:
            total = Fraction(0)
            for k, p in sorted(self._probs.items(), key=lambda kv: kv[0]):
                total += p  # type: ignore[operator]
                result[k] = total
        else:
            acc: list[float] = []
            for k, p in sorted(self._probs.items(), key=lambda kv: kv[0]):
                acc.append(float(p))
                result[k] = math.fsum(acc)
        return result

    def chance(self, pred: Callable[[Any], Any]) -> Fraction | float:
        """Probability P(pred(X)) that an outcome satisfies `pred`."""
        return self._sum_probs(p for k, p in self._probs.items() if pred(k))

    def expect(self, fn: Callable[[Any], Any] | None = None) -> Fraction | float:
        """Expected value E[fn(X)] (or E[X] when `fn` is None)."""
        if fn is None:
            return self.mean()
        self._require_nonempty("expect")
        if self._exact:
            vals = [(fn(k), p) for k, p in self._probs.items()]
            if all(isinstance(v, (int, Fraction)) for v, _ in vals):
                return sum((v * p for v, p in vals), Fraction(0))
            return math.fsum(float(v) * float(p) for v, p in vals)
        return math.fsum(float(fn(k)) * float(p) for k, p in self._probs.items())

    def top(self, k: int = 10) -> list[tuple[Any, Fraction | float]]:
        """Return the `k` most probable `(outcome, probability)` pairs."""
        if type(k) is not int or k < 0:
            raise ValueError("top() k must be a nonnegative integer")
        if k == 0 or not self._probs:
            return []
        items = list(self._probs.items())
        try:
            items.sort(key=lambda kv: (-float(kv[1]), kv[0]))
        except TypeError:
            items.sort(key=lambda kv: (-float(kv[1]), repr(kv[0])))
        return items[:k]

    # ------------------------------------------------------------------
    # Transforms
    # ------------------------------------------------------------------

    def map(self, fn: Callable[[Any], Any]) -> "Distribution":
        """Pushforward distribution of `fn(X)`, merging duplicate mapped outcomes."""
        if not self._probs:
            return Distribution({}, exact=self._exact)
        acc: dict[Any, Any] = {}
        zero = self._zero()
        for k, p in self._probs.items():
            mk = fn(k)
            fmk = freeze_key(mk) if isinstance(mk, (dict, list)) else mk
            acc[fmk] = acc.get(fmk, zero) + p
        return Distribution(acc, exact=self._exact)

    def given(self, pred: Callable[[Any], Any]) -> "Distribution":
        """Renormalized conditional distribution keeping outcomes where `pred(x)` is truthy."""
        kept = [(k, p) for k, p in self._probs.items() if pred(k) and p > 0]
        if not kept:
            return Distribution({}, exact=self._exact)
        total = self._sum_probs(p for _, p in kept)
        if total == 0:
            return Distribution({}, exact=self._exact)
        if self._exact:
            return Distribution({k: p / total for k, p in kept}, exact=True)
        total_f = float(total)
        return Distribution({k: float(p) / total_f for k, p in kept}, exact=False)

    # ------------------------------------------------------------------
    # Presentation
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        if len(self._probs) <= 12:
            return f"Distribution({self._probs!r})"
        preview = dict(list(self._probs.items())[:8])
        return f"Distribution({preview!r}, ... <{len(self._probs)} outcomes>)"

    def __str__(self) -> str:
        if not self._probs:
            return "Distribution (empty)"
        items = _safe_sorted_items(self._probs)
        max_rows = 24
        truncated = len(items) > max_rows
        shown = items[:max_rows]
        max_p = max((float(p) for _, p in shown), default=1.0)
        bar_width = 24

        labels = [_format_outcome(k) for k, _ in shown]
        prob_strs = [_format_prob(p, self._exact) for _, p in shown]
        label_w = max(len(s) for s in labels)
        prob_w = max(len(s) for s in prob_strs)

        lines: list[str] = []
        for label, p_str, (_, p) in zip(labels, prob_strs, shown):
            pf = float(p)
            filled = int(round((pf / max_p) * bar_width)) if max_p > 0 else 0
            filled = max(1 if pf > 0 and bar_width > 0 else 0, min(bar_width, filled))
            bar = "█" * filled
            pct = f"{pf * 100:6.2f}%"
            if self._exact:
                lines.append(f"  {label:>{label_w}} │ {bar:<{bar_width}} {pct} ({p_str:>{prob_w}})")
            else:
                lines.append(f"  {label:>{label_w}} │ {bar:<{bar_width}} {pct} ({p_str})")

        if truncated:
            lines.append(f"  … ({len(items) - max_rows} more outcomes)")

        footer_parts = [f"support={len(self._probs)}"]
        if all(_is_numeric_outcome(k) for k in self._probs):
            mu = self.mean()
            sd = self.std()
            mu_str = _format_prob(mu, self._exact) if isinstance(mu, Fraction) else f"{float(mu):.6g}"
            footer_parts.append(f"mean={mu_str}")
            footer_parts.append(f"std={sd:.6g}")
        footer_parts.append(f"H={self.entropy():.4g} bits")
        lines.append("  " + " · ".join(footer_parts))
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        """Inline HTML/SVG representation for Jupyter and notebook frontends."""
        if not self._probs:
            return '<div style="font-family:monospace;color:#666;">Distribution (empty)</div>'
        items = _safe_sorted_items(self._probs)
        max_rows = 30
        truncated = len(items) > max_rows
        shown = items[:max_rows]
        max_p = max((float(p) for _, p in shown), default=1.0)

        header_parts = [f"<b>Distribution</b>", f"support: {len(self._probs)}"]
        if all(_is_numeric_outcome(k) for k in self._probs):
            mu = self.mean()
            mu_str = _format_prob(mu, self._exact) if isinstance(mu, Fraction) else f"{float(mu):.6g}"
            header_parts.append(f"mean: {html.escape(mu_str)}")
            header_parts.append(f"std: {self.std():.6g}")
        header_parts.append(f"entropy: {self.entropy():.4g} bits")
        header = " &middot; ".join(header_parts)

        rows: list[str] = []
        bar_max_px = 180
        for k, p in shown:
            pf = float(p)
            w_px = int(round((pf / max_p) * bar_max_px)) if max_p > 0 else 0
            if pf > 0 and w_px < 2:
                w_px = 2
            lbl = html.escape(_format_outcome(k, max_len=40))
            p_str = html.escape(_format_prob(p, self._exact))
            pct = f"{pf * 100:.2f}%"
            svg = (
                f'<svg width="{bar_max_px}" height="14" style="vertical-align:middle;">'
                f'<rect x="0" y="2" width="{w_px}" height="10" rx="2" fill="#3b82f6"/></svg>'
            )
            rows.append(
                "<tr>"
                f'<td style="text-align:right;padding:2px 8px 2px 0;white-space:nowrap;"><code>{lbl}</code></td>'
                f'<td style="padding:2px 8px;">{svg}</td>'
                f'<td style="text-align:right;padding:2px 6px;white-space:nowrap;">{pct}</td>'
                f'<td style="text-align:right;padding:2px 0;color:#666;white-space:nowrap;"><code>{p_str}</code></td>'
                "</tr>"
            )
        if truncated:
            rows.append(
                f'<tr><td colspan="4" style="padding-top:4px;color:#666;">'
                f"&hellip; ({len(items) - max_rows} more outcomes)</td></tr>"
            )
        return (
            '<div style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;">'
            f'<div style="margin-bottom:6px;">{header}</div>'
            '<table style="border-collapse:collapse;">'
            + "".join(rows)
            + "</table></div>"
        )
