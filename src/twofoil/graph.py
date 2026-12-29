"""Graph reliability, connectivity, and coloring helpers using streaming frontier partitions."""

from __future__ import annotations

from fractions import Fraction
from typing import Any, Hashable, Mapping, Sequence

from twofoil.ir import Expr, flip, require, table


def edge_choices(
    edges: Sequence[tuple[Hashable, Hashable]],
    probs: Mapping[tuple[Hashable, Hashable], float | Fraction] | float | Fraction = Fraction(1, 2),
) -> dict[tuple[Hashable, Hashable], Expr]:
    """Create independent Bernoulli `flip(p)` choices for each edge in a graph."""
    out: dict[tuple[Hashable, Hashable], Expr] = {}
    for idx, e in enumerate(edges):
        p = probs[e] if isinstance(probs, Mapping) else probs
        out[e] = flip(p, name=f"edge_{idx}_{e[0]}_{e[1]}")
    return out


def _bell_number(n: int) -> int:
    """Exact number of set partitions of `n` elements."""
    if n <= 1:
        return 1
    row = [1]
    for _ in range(1, n):
        nxt = [row[-1]]
        for val in row:
            nxt.append(nxt[-1] + val)
        row = nxt
    return row[-1]


def _canonical_partition(
    parent: dict[Hashable, Hashable],
    active_nodes: Sequence[Hashable],
) -> tuple[int, ...]:
    """Canonicalize connected components on `active_nodes` into a compact integer tuple."""
    def find(x: Hashable) -> Hashable:
        while parent[x] != x:
            x = parent[x]
        return x

    root_to_label: dict[Hashable, int] = {}
    labels: list[int] = []
    for v in active_nodes:
        r = find(v)
        lbl = root_to_label.get(r)
        if lbl is None:
            lbl = len(root_to_label)
            root_to_label[r] = lbl
        labels.append(lbl)
    return tuple(labels)


def require_connected(
    edges: Sequence[tuple[Hashable, Hashable]],
    active_edges: Mapping[tuple[Hashable, Hashable], Expr],
    src: Hashable,
    dst: Hashable,
) -> None:
    """Require that `src` and `dst` are connected in the random subgraph `active_edges`.

    Streams edges in order while maintaining only the canonical connected-component
    partition of *frontier vertices* (vertices still touched by future edges, plus
    `src` and `dst`). This keeps the DP state exponentially smaller than storing
    the full edge bitmask!
    """
    # Compute last edge index touching each vertex
    last_touch: dict[Hashable, int] = {}
    for idx, (u, v) in enumerate(edges):
        last_touch[u] = idx
        last_touch[v] = idx

    # Frontier vertex sequence after each step
    frontier_verts: list[tuple[Hashable, ...]] = []
    seen: set[Hashable] = {src, dst}
    for idx, (u, v) in enumerate(edges):
        seen.add(u)
        seen.add(v)
        active = tuple(sorted(
            (x for x in seen if x in (src, dst) or last_touch.get(x, -1) > idx),
            key=str,
        ))
        frontier_verts.append(active)

    cur_verts: tuple[Hashable, ...] = tuple(sorted({src, dst}, key=str))
    # Initial partition: src and dst in distinct components (or same if src == dst)
    init_state = (0,) if src == dst else (0, 1)
    st: Any = init_state

    for idx, (u, v) in enumerate(edges):
        prev_verts = cur_verts
        next_verts = frontier_verts[idx]
        e_expr = active_edges[(u, v)]

        def make_step(pv: tuple[Hashable, ...], nv: tuple[Hashable, ...], eu: Hashable, ev: Hashable):
            def _step(part: tuple[int, ...], edge_on: int) -> tuple[int, ...]:
                # Build disjoint-set on union(pv, {eu, ev})
                parent: dict[Hashable, Hashable] = {}
                comp_rep: dict[int, Hashable] = {}
                for vert, cid in zip(pv, part):
                    rep = comp_rep.get(cid)
                    if rep is None:
                        comp_rep[cid] = vert
                        parent[vert] = vert
                    else:
                        parent[vert] = rep
                if eu not in parent:
                    parent[eu] = eu
                if ev not in parent:
                    parent[ev] = ev

                if edge_on:
                    ru = eu
                    while parent[ru] != ru:
                        ru = parent[ru]
                    rv = ev
                    while parent[rv] != rv:
                        rv = parent[rv]
                    if ru != rv:
                        parent[rv] = ru

                return _canonical_partition(parent, nv)
            return _step

        st = table(
            make_step(prev_verts, next_verts, u, v),
            st,
            e_expr,
            name=f"conn_step_{idx}",
            domain_size=_bell_number(len(next_verts)),
        )
        cur_verts = next_verts

    src_i = cur_verts.index(src)
    dst_i = cur_verts.index(dst)
    require(table(lambda part, si=src_i, di=dst_i: part[si] == part[di], st, domain_size=2))
