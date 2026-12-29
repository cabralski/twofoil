"""Graph reliability, connectivity, and pre-trace edge ordering using streaming frontier partitions."""

from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Hashable, Mapping, Sequence

from twofoil.gaussian import gaussian_sweep_orders
from twofoil.geometry import (
    embed_hypergraph_2d,
    graphic_matroid_capacity,
    log2_sum_exp2,
)
from twofoil.ir import (
    Expr,
    GraphConstraintSpec,
    Node,
    TracedProgram,
    _require_builder,
    flip,
    require,
    table,
)
from twofoil.semirings import Poly


_BELL_CACHE: list[int] = [1, 1]
_BELL_LOG2_CACHE: list[float] = [0.0, 0.0]


def _bell_number(n: int) -> int:
    """Exact number of set partitions of `n` elements (cached)."""
    if n < 0:
        raise ValueError("n must be nonnegative")
    if n < len(_BELL_CACHE):
        return _BELL_CACHE[n]
    # Build Bell triangle from scratch up to n to populate cache cleanly.
    row = [1]
    for k in range(1, n + 1):
        nxt = [row[-1]]
        for val in row:
            nxt.append(nxt[-1] + val)
        row = nxt
        if k >= len(_BELL_CACHE):
            b = row[0]
            _BELL_CACHE.append(b)
            _BELL_LOG2_CACHE.append(math.log2(b))
    return _BELL_CACHE[n]


def _bell_log2(n: int) -> float:
    """Return log2(Bell(n)) using the cached Bell table."""
    if n >= len(_BELL_LOG2_CACHE):
        _bell_number(n)
    return _BELL_LOG2_CACHE[n]


@dataclass(frozen=True)
class EdgeOrderScore:
    """Exact active-vertex frontier metrics for a streaming edge order."""

    peak_active_vertices: int
    peak_bell_states: int
    peak_bell_bits: float
    total_work_bits: float
    total_bit_rent: float
    frontier_widths: tuple[int, ...]

    @property
    def cost_key(self) -> tuple[int, float, float]:
        """Lexicographic minimization key: (peak_active_vertices, total_work_bits, total_bit_rent)."""
        return (self.peak_active_vertices, round(self.total_work_bits, 9), round(self.total_bit_rent, 9))

    def summary(self) -> str:
        return (
            f"EdgeOrderScore(peak_active={self.peak_active_vertices}, "
            f"peak_bell={self.peak_bell_states:,} [{self.peak_bell_bits:.2f} bits], "
            f"total_work={self.total_work_bits:.2f} bits, "
            f"bit_rent={self.total_bit_rent:.2f} bits)"
        )

    def __str__(self) -> str:
        return self.summary()


def _index_graph(
    edges: Sequence[tuple[Hashable, Hashable]],
    terminals: Sequence[Hashable] | None,
) -> tuple[list[int], list[int], list[bool], int]:
    """Map arbitrary hashable vertices in `edges` to dense integer indices `0..n-1`."""
    v2i: dict[Hashable, int] = {}
    edge_u: list[int] = []
    edge_v: list[int] = []
    for u, v in edges:
        iu = v2i.get(u)
        if iu is None:
            iu = len(v2i)
            v2i[u] = iu
        iv = v2i.get(v)
        if iv is None:
            iv = len(v2i)
            v2i[v] = iv
        edge_u.append(iu)
        edge_v.append(iv)
    n_verts = len(v2i)
    is_term = [False] * n_verts
    if terminals is not None:
        for t in terminals:
            idx = v2i.get(t)
            if idx is not None:
                is_term[idx] = True
    return edge_u, edge_v, is_term, n_verts


def _score_order_fast(
    order: Sequence[int],
    edge_u: Sequence[int],
    edge_v: Sequence[int],
    is_term: Sequence[bool],
    n_verts: int,
) -> tuple[tuple[int, float, float], list[int]]:
    """Exact O(m) active-vertex frontier scorer matching `require_connected()`."""
    m = len(order)
    if m == 0:
        return (0, 0.0, 0.0), []

    last_touch = [-1] * n_verts
    for idx, eid in enumerate(order):
        last_touch[edge_u[eid]] = idx
        last_touch[edge_v[eid]] = idx

    touched = [False] * n_verts
    cur = 0
    peak = 0
    widths = [0] * m
    for idx, eid in enumerate(order):
        u = edge_u[eid]
        if not touched[u]:
            touched[u] = True
            if is_term[u] or last_touch[u] > idx:
                cur += 1
        elif not is_term[u] and last_touch[u] == idx:
            cur -= 1

        v = edge_v[eid]
        if v != u:
            if not touched[v]:
                touched[v] = True
                if is_term[v] or last_touch[v] > idx:
                    cur += 1
            elif not is_term[v] and last_touch[v] == idx:
                cur -= 1

        widths[idx] = cur
        if cur > peak:
            peak = cur

    _bell_number(peak)
    bell_log2 = _BELL_LOG2_CACHE
    step_bits = [bell_log2[k] for k in widths]
    work_bits = log2_sum_exp2(step_bits)
    rent_bits = math.fsum(step_bits)
    return (peak, round(work_bits, 9), round(rent_bits, 9)), widths


def score_edge_order(
    edges: Sequence[tuple[Hashable, Hashable]],
    terminals: Sequence[Hashable] | None = (),
) -> EdgeOrderScore:
    """Compute exact active-vertex frontier metrics for a streaming edge order.

    A vertex is active after edge `t` if it has been touched by `edges[:t+1]`
    and either still has incident edges in `edges[t+1:]` or is a pinned terminal.
    Each step's DP state space is bounded by the Bell number `B_k` of its `k`
    active vertices, and total work is measured by `log2(sum_t B_{k_t})`.
    """
    if not edges:
        return EdgeOrderScore(0, 1, 0.0, 0.0, 0.0, ())
    edge_u, edge_v, is_term, n_verts = _index_graph(edges, terminals)
    (peak, work_bits, rent_bits), widths = _score_order_fast(
        range(len(edges)), edge_u, edge_v, is_term, n_verts
    )
    return EdgeOrderScore(
        peak_active_vertices=peak,
        peak_bell_states=_bell_number(peak),
        peak_bell_bits=_bell_log2(peak),
        total_work_bits=work_bits,
        total_bit_rent=rent_bits,
        frontier_widths=tuple(widths),
    )


def _edges_from_vertex_order(
    vertex_order: Sequence[int],
    comp_eids: Sequence[int],
    edge_u: Sequence[int],
    edge_v: Sequence[int],
    n_verts: int,
) -> list[int]:
    """Induce a low-frontier edge order from a vertex order by closing old vertices first."""
    rank = [0] * n_verts
    for r, v in enumerate(vertex_order):
        rank[v] = r

    def _key(eid: int) -> tuple[int, int, int]:
        ru = rank[edge_u[eid]]
        rv = rank[edge_v[eid]]
        if ru <= rv:
            return (rv, ru, eid)
        return (ru, rv, eid)

    return sorted(comp_eids, key=_key)


def _pseudo_peripheral_vertex(
    comp_verts: Sequence[int],
    adj: Sequence[Sequence[int]],
) -> tuple[int, int]:
    """Return a pair of approximately antipodal peripheral vertices via 2-step BFS."""
    seed = min(comp_verts, key=lambda u: (len(adj[u]), u))
    prev_seed = seed
    for _ in range(3):
        dist: dict[int, int] = {seed: 0}
        queue = deque([seed])
        farthest = seed
        max_d = 0
        while queue:
            u = queue.popleft()
            du = dist[u]
            if du > max_d or (du == max_d and (len(adj[u]), u) < (len(adj[farthest]), farthest)):
                max_d = du
                farthest = u
            for v in adj[u]:
                if v not in dist:
                    dist[v] = du + 1
                    queue.append(v)
        prev_seed = seed
        if farthest == seed:
            break
        seed = farthest
    return prev_seed, seed


def _greedy_edge_order_component(
    comp_verts: Sequence[int],
    comp_eids: Sequence[int],
    edge_u: Sequence[int],
    edge_v: Sequence[int],
    is_term: Sequence[bool],
    inc_edges: Sequence[Sequence[int]],
    n_verts: int,
    start_vertex: int,
) -> list[int]:
    """O(m log m) greedy minimum-active-vertex-increase edge ordering on one component."""
    m = len(comp_eids)
    if m <= 1:
        return list(comp_eids)

    rem_deg = [0] * n_verts
    for eid in comp_eids:
        u = edge_u[eid]
        v = edge_v[eid]
        rem_deg[u] += 1
        if v != u:
            rem_deg[v] += 1

    touched = [False] * n_verts
    placed: set[int] = set()
    order: list[int] = []
    # Lazy heap keyed by (net_delta_active, touches_new_term, -active_endpoints, rem_deg_sum, eid)
    heap: list[tuple[int, int, int, int, int]] = []

    def _edge_priority(eid: int) -> tuple[int, int, int, int, int]:
        u = edge_u[eid]
        v = edge_v[eid]
        delta = 0
        new_term = 0
        act_ends = 0
        deg_sum = 0
        for x in (u,) if u == v else (u, v):
            was_act = touched[x]
            if was_act:
                act_ends += 1
            elif is_term[x]:
                new_term += 1
            will_act = is_term[x] or (rem_deg[x] - 1 > 0)
            delta += int(will_act) - int(was_act)
            deg_sum += rem_deg[x]
        return (delta, new_term, -act_ends, deg_sum, eid)

    for eid in inc_edges[start_vertex]:
        heapq.heappush(heap, _edge_priority(eid))

    fallback_idx = 0
    while len(order) < m:
        chosen = -1
        while heap:
            entry = heapq.heappop(heap)
            cand = entry[4]
            if cand in placed:
                continue
            fresh = _edge_priority(cand)
            if entry != fresh:
                heapq.heappush(heap, fresh)
                continue
            chosen = cand
            break

        if chosen == -1:
            while fallback_idx < m and comp_eids[fallback_idx] in placed:
                fallback_idx += 1
            chosen = comp_eids[fallback_idx]

        placed.add(chosen)
        order.append(chosen)

        u = edge_u[chosen]
        v = edge_v[chosen]
        endpoints = (u,) if u == v else (u, v)
        for x in endpoints:
            touched[x] = True
            rem_deg[x] -= 1

        pushed: set[int] = set()
        for x in endpoints:
            for nb_eid in inc_edges[x]:
                if nb_eid not in placed and nb_eid not in pushed:
                    pushed.add(nb_eid)
                    heapq.heappush(heap, _edge_priority(nb_eid))

    return order


def _adjacent_swap_polish(
    order: list[int],
    edge_u: Sequence[int],
    edge_v: Sequence[int],
    is_term: Sequence[bool],
    n_verts: int,
    *,
    max_passes: int = 8,
) -> list[int]:
    """Exact O(m)-per-pass adjacent edge swap hill-climber.

    Swapping order[i] and order[i+1] changes ONLY the frontier width at step i,
    so each swap delta is computed exactly in O(1) time.
    """
    m = len(order)
    if m <= 1:
        return order

    order = list(order)
    first_touch = [m] * n_verts
    last_touch = [-1] * n_verts
    for idx, eid in enumerate(order):
        u, v = edge_u[eid], edge_v[eid]
        if idx < first_touch[u]:
            first_touch[u] = idx
        if idx < first_touch[v]:
            first_touch[v] = idx
        last_touch[u] = idx
        last_touch[v] = idx

    # Compute exact widths array once
    _, widths = _score_order_fast(order, edge_u, edge_v, is_term, n_verts)

    for _ in range(max_passes):
        improved = False
        for i in range(m - 1):
            e1 = order[i]
            e2 = order[i + 1]
            u1, v1 = edge_u[e1], edge_v[e1]
            u2, v2 = edge_u[e2], edge_v[e2]
            prev_w = widths[i - 1] if i > 0 else 0
            cur_w = widths[i]

            # Exact width at position i if e2 precedes e1:
            new_w = prev_w
            for x in (u2,) if u2 == v2 else (u2, v2):
                in_e1 = (x == u1) or (x == v1)
                seen_before = first_touch[x] < i
                used_after = in_e1 or (last_touch[x] > i + 1)
                if not seen_before:
                    if is_term[x] or used_after:
                        new_w += 1
                else:
                    if not is_term[x] and not used_after:
                        new_w -= 1

            if new_w < cur_w:
                order[i], order[i + 1] = e2, e1
                widths[i] = new_w
                # Update first_touch and last_touch in O(1)
                for x in (u1,) if u1 == v1 else (u1, v1):
                    if x != u2 and x != v2:
                        if first_touch[x] == i:
                            first_touch[x] = i + 1
                        if last_touch[x] == i:
                            last_touch[x] = i + 1
                for x in (u2,) if u2 == v2 else (u2, v2):
                    if x != u1 and x != v1:
                        if first_touch[x] == i + 1:
                            first_touch[x] = i
                        if last_touch[x] == i + 1:
                            last_touch[x] = i
                improved = True
        if not improved:
            break
    return order


def _refine_edge_order(
    order: Sequence[int],
    edge_u: Sequence[int],
    edge_v: Sequence[int],
    is_term: Sequence[bool],
    n_verts: int,
    *,
    max_evals: int = 240,
) -> list[int]:
    """Bounded local refinement: O(m) adjacent swaps, bottleneck relocation, and block reversal."""
    m = len(order)
    if m <= 2:
        return list(order)

    best = _adjacent_swap_polish(list(order), edge_u, edge_v, is_term, n_verts)
    best_score, widths = _score_order_fast(best, edge_u, edge_v, is_term, n_verts)

    # Check full reversal + polish
    rev = _adjacent_swap_polish(list(reversed(best)), edge_u, edge_v, is_term, n_verts)
    rev_score, rev_widths = _score_order_fast(rev, edge_u, edge_v, is_term, n_verts)
    if rev_score < best_score:
        best, best_score, widths = rev, rev_score, rev_widths

    evals = 0
    for _round in range(4):
        if evals >= max_evals:
            break
        improved_round = False
        peak_k = best_score[0]

        first_touch = [m] * n_verts
        last_touch = [-1] * n_verts
        for idx, eid in enumerate(best):
            u, v = edge_u[eid], edge_v[eid]
            if idx < first_touch[u]:
                first_touch[u] = idx
            if idx < first_touch[v]:
                first_touch[v] = idx
            last_touch[u] = idx
            last_touch[v] = idx

        # Collect positions at or near peak frontier width
        peak_positions = [i for i, w in enumerate(widths) if w >= peak_k]
        if not peak_positions:
            break

        # 1. Bottleneck edge relocation: try moving edges near peak steps toward their endpoints
        candidate_positions: list[int] = []
        seen_pos: set[int] = set()
        for p in peak_positions:
            for q in (p, max(0, p - 1), min(m - 1, p + 1)):
                if q not in seen_pos:
                    seen_pos.add(q)
                    candidate_positions.append(q)
            if len(candidate_positions) >= 24:
                break

        for pos in candidate_positions:
            if evals >= max_evals:
                break
            eid = best[pos]
            u, v = edge_u[eid], edge_v[eid]
            targets = {
                first_touch[u],
                last_touch[u],
                first_touch[v],
                last_touch[v],
                max(0, pos - 3),
                min(m - 1, pos + 3),
            }
            targets.discard(pos)
            for tgt in sorted(targets):
                if evals >= max_evals:
                    break
                cand = list(best)
                item = cand.pop(pos)
                cand.insert(tgt, item)
                evals += 1
                cand_score, cand_widths = _score_order_fast(cand, edge_u, edge_v, is_term, n_verts)
                if cand_score < best_score:
                    cand = _adjacent_swap_polish(cand, edge_u, edge_v, is_term, n_verts, max_passes=4)
                    cand_score, cand_widths = _score_order_fast(cand, edge_u, edge_v, is_term, n_verts)
                    if cand_score < best_score:
                        best, best_score, widths = cand, cand_score, cand_widths
                        improved_round = True
                        break
            if improved_round:
                break

        if improved_round or evals >= max_evals:
            continue

        # 2. Local block reversals around peak frontier windows
        p_first = peak_positions[0]
        p_last = peak_positions[-1]
        windows = [
            (max(0, p_first - span), min(m, p_first + span + 1))
            for span in (2, 4, 8)
        ]
        if p_last != p_first:
            windows.append((p_first, min(m, p_last + 1)))
        for lo, hi in windows:
            if hi - lo < 3 or evals >= max_evals:
                continue
            cand = best[:lo] + best[lo:hi][::-1] + best[hi:]
            evals += 1
            cand_score, cand_widths = _score_order_fast(cand, edge_u, edge_v, is_term, n_verts)
            if cand_score < best_score:
                cand = _adjacent_swap_polish(cand, edge_u, edge_v, is_term, n_verts, max_passes=4)
                cand_score, cand_widths = _score_order_fast(cand, edge_u, edge_v, is_term, n_verts)
                if cand_score < best_score:
                    best, best_score, widths = cand, cand_score, cand_widths
                    improved_round = True
                    break

        if not improved_round:
            break

    return best


def _order_component_edges(
    comp_verts: list[int],
    comp_eids: list[int],
    edge_u: Sequence[int],
    edge_v: Sequence[int],
    is_term: Sequence[bool],
    inc_edges: Sequence[Sequence[int]],
    n_verts: int,
    *,
    planner: str,
    trials: int,
    radius: int,
    seed: int,
) -> list[int]:
    """Optimize streaming edge order for one connected component."""
    if len(comp_eids) <= 2 or planner in ("input", "none"):
        return list(comp_eids)

    candidates: list[list[int]] = []
    seen_orders: set[tuple[int, ...]] = set()

    def _add_candidate(seq: Sequence[int]) -> None:
        key = tuple(seq)
        if key not in seen_orders:
            seen_orders.add(key)
            candidates.append(list(seq))

    _add_candidate(comp_eids)

    # Build vertex adjacency and hyperedge list on this component
    adj: list[list[int]] = [[] for _ in range(n_verts)]
    vertex_hyperedges: list[tuple[tuple[int, int], float]] = []
    for eid in comp_eids:
        u, v = edge_u[eid], edge_v[eid]
        if u != v:
            adj[u].append(v)
            adj[v].append(u)
            vertex_hyperedges.append(((u, v), 1.0))

    if planner in ("greedy", "auto"):
        starts: list[int] = []
        term_verts = [v for v in comp_verts if is_term[v]]
        starts.extend(term_verts[:4])
        p1, p2 = _pseudo_peripheral_vertex(comp_verts, adj)
        for s in (p1, p2):
            if s not in starts:
                starts.append(s)
        for s in starts:
            g_ord = _greedy_edge_order_component(
                comp_verts, comp_eids, edge_u, edge_v, is_term, inc_edges, n_verts, s
            )
            _add_candidate(g_ord)
            _add_candidate(list(reversed(g_ord)))

    if planner in ("geometric", "auto") and vertex_hyperedges:
        pos = embed_hypergraph_2d(comp_verts, vertex_hyperedges)
        px = [pos[v][0] for v in comp_verts]
        py = [pos[v][1] for v in comp_verts]
        num_angles = 36 if len(comp_verts) <= 1000 else 12
        local_idxs = list(range(len(comp_verts)))
        seen_vorders: set[tuple[int, ...]] = set()
        for k in range(num_angles):
            theta = math.pi * k / num_angles
            gx, gy = math.cos(theta), math.sin(theta)
            proj = [gx * px[i] + gy * py[i] for i in local_idxs]
            ordered = tuple(comp_verts[i] for i in sorted(local_idxs, key=lambda i: (proj[i], comp_verts[i])))
            for v_ord in (ordered, tuple(reversed(ordered))):
                if v_ord not in seen_vorders:
                    seen_vorders.add(v_ord)
                    _add_candidate(_edges_from_vertex_order(v_ord, comp_eids, edge_u, edge_v, n_verts))

    if planner in ("gaussian", "auto") and vertex_hyperedges:
        g_vorders = gaussian_sweep_orders(
            comp_verts,
            vertex_hyperedges,
            trials=trials,
            radius=radius,
            seed=seed,
        )
        for v_ord in g_vorders:
            _add_candidate(_edges_from_vertex_order(v_ord, comp_eids, edge_u, edge_v, n_verts))

    # Score every candidate using the exact active-vertex frontier scorer
    scored: list[tuple[tuple[int, float, float], list[int]]] = []
    for cand in candidates:
        sc, _ = _score_order_fast(cand, edge_u, edge_v, is_term, n_verts)
        scored.append((sc, cand))
    scored.sort(key=lambda item: item[0])

    best_score, best_order = scored[0]

    if planner in ("refine", "local"):
        return _refine_edge_order(comp_eids, edge_u, edge_v, is_term, n_verts)

    if planner == "auto":
        # Polish the best 2 distinct candidates with bounded local refinement
        for _, cand in scored[:2]:
            refined = _refine_edge_order(cand, edge_u, edge_v, is_term, n_verts)
            r_score, _ = _score_order_fast(refined, edge_u, edge_v, is_term, n_verts)
            if r_score < best_score:
                best_score = r_score
                best_order = refined

    return best_order


def order_edges(
    edges: Sequence[tuple[Hashable, Hashable]],
    terminals: Sequence[Hashable] | None = (),
    *,
    planner: str = "auto",
    trials: int = 64,
    radius: int = 3,
    seed: int = 0,
) -> list[tuple[Hashable, Hashable]]:
    """Optimize streaming edge order before tracing `edge_choices()` / `require_connected()`.

    Preserves the exact edge tuples and multiset from `edges` while reordering
    them to minimize the exact active-vertex frontier width (including pinned
    `terminals`), Bell-number state-space bound `B_k`, and log-sum-exp total
    work `log2(sum_t B_{k_t})`.

    Supported `planner` values:
    - `"auto"`: combines greedy active-frontier, 2D spectral geometric sweeps,
      correlated Gaussian sweeps (`trials`, `seed`), and local refinement.
    - `"greedy"`: multi-start greedy minimum-active-frontier ordering.
    - `"geometric"`: 2D spectral vertex embedding with multi-angle directional sweeps.
    - `"gaussian"`: correlated neighborhood Gaussian sweeps (`trials`, `seed`).
    - `"refine"` / `"local"`: local refinement (O(m) adjacent swaps, bottleneck
      relocation, and block reversals) starting from input order.
    - `"input"` / `"none"`: preserve input order unchanged.
    """
    valid_planners = ("auto", "greedy", "geometric", "gaussian", "refine", "local", "input", "none")
    if planner not in valid_planners:
        raise ValueError(f"Unknown planner {planner!r}. Choose from {', '.join(valid_planners)}")
    if type(trials) is not int or trials < 1:
        raise ValueError("trials must be a positive integer")
    if type(radius) is not int or radius < 1:
        raise ValueError("radius must be a positive integer")

    m = len(edges)
    if m <= 1 or planner in ("input", "none"):
        return list(edges)

    edge_u, edge_v, is_term, n_verts = _index_graph(edges, terminals)
    inc_edges: list[list[int]] = [[] for _ in range(n_verts)]
    for eid in range(m):
        u, v = edge_u[eid], edge_v[eid]
        inc_edges[u].append(eid)
        if v != u:
            inc_edges[v].append(eid)

    # Decompose into connected components so independent subgraphs never overlap on the frontier.
    seen_v = [False] * n_verts
    seen_e = [False] * m
    components: list[tuple[list[int], list[int], int]] = []
    for start in range(n_verts):
        if seen_v[start]:
            continue
        c_verts: list[int] = []
        c_eids: list[int] = []
        queue = deque([start])
        seen_v[start] = True
        while queue:
            u = queue.popleft()
            c_verts.append(u)
            for eid in inc_edges[u]:
                if not seen_e[eid]:
                    seen_e[eid] = True
                    c_eids.append(eid)
                    w = edge_v[eid] if edge_u[eid] == u else edge_u[eid]
                    if not seen_v[w]:
                        seen_v[w] = True
                        queue.append(w)
        if c_eids:
            n_terms = sum(1 for v in c_verts if is_term[v])
            components.append((c_verts, c_eids, n_terms))

    # Process terminal-free components first so no pinned terminal inflates their frontier.
    components.sort(key=lambda item: (item[2] > 0, item[2], len(item[1])))

    final_eids: list[int] = []
    for comp_idx, (c_verts, c_eids, _) in enumerate(components):
        ordered_c = _order_component_edges(
            c_verts,
            c_eids,
            edge_u,
            edge_v,
            is_term,
            inc_edges,
            n_verts,
            planner=planner,
            trials=trials,
            radius=radius,
            seed=seed + comp_idx * 9973,
        )
        final_eids.extend(ordered_c)

    return [edges[eid] for eid in final_eids]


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
    partition of *frontier vertices* (vertices already touched that are still
    touched by future edges, plus touched terminals `src` and `dst`). This keeps
    the DP state exponentially smaller than storing the full edge bitmask.
    Tip: call `tw.graph.order_edges(edges, terminals=(src, dst))` before tracing
    to automatically minimize the active vertex frontier.
    """
    if src == dst:
        return

    # Compute last edge index touching each vertex
    last_touch: dict[Hashable, int] = {}
    for idx, (u, v) in enumerate(edges):
        last_touch[u] = idx
        last_touch[v] = idx

    if src not in last_touch or dst not in last_touch:
        require(False)
        return

    # Frontier vertex sequence after each step (terminals pinned once touched)
    frontier_verts: list[tuple[Hashable, ...]] = []
    seen: set[Hashable] = set()
    for idx, (u, v) in enumerate(edges):
        seen.add(u)
        seen.add(v)
        active = tuple(sorted(
            (x for x in seen if x in (src, dst) or last_touch.get(x, -1) > idx),
            key=str,
        ))
        frontier_verts.append(active)

    cur_verts: tuple[Hashable, ...] = ()
    st: Any = ()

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
    builder = _require_builder()
    req_start = len(builder.requires)
    require(table(lambda part, si=src_i, di=dst_i: part[si] == part[di], st, domain_size=2))
    req_nids = tuple(builder.requires[req_start:])
    builder.add_graph_constraint(
        GraphConstraintSpec(
            kind="st_connected",
            edges=tuple(edges),
            edge_nids=tuple(active_edges[e].nid for e in edges),
            terminals=(src, dst),
            require_nids=req_nids,
        )
    )


def require_spanning_tree(
    edges: Sequence[tuple[Hashable, Hashable]],
    active_edges: Mapping[tuple[Hashable, Hashable], Expr] | Sequence[Expr],
) -> None:
    """Require that the selected edges form a spanning tree on the graph's vertices.

    Streams edges in order while maintaining the canonical connected-component
    partition of active frontier vertices, rejecting cycles and disconnected
    dying components immediately. When the model is a pure spanning-tree query
    (`count`, `prob`, `marginals`), Twofoil automatically detects this structure
    and dispatches to an exact O(|V|^3) Kirchhoff Matrix-Tree determinant fastpath
    instead of exponential frontier DP.
    """
    builder = _require_builder()
    if isinstance(active_edges, Mapping):
        edge_exprs = [active_edges[e] for e in edges]
    else:
        if len(active_edges) != len(edges):
            raise ValueError("active_edges sequence length must match edges length")
        edge_exprs = list(active_edges)

    if not edges:
        return

    req_start = len(builder.requires)
    verts_seen: dict[Hashable, int] = {}
    last_touch: dict[Hashable, int] = {}
    for idx, (u, v) in enumerate(edges):
        if u not in verts_seen:
            verts_seen[u] = len(verts_seen)
        if v not in verts_seen:
            verts_seen[v] = len(verts_seen)
        last_touch[u] = idx
        last_touch[v] = idx

    n_verts = len(verts_seen)
    if n_verts == 1:
        for e_expr in edge_exprs:
            require(e_expr == 0)
        builder.add_graph_constraint(
            GraphConstraintSpec(
                kind="spanning_tree",
                edges=tuple(edges),
                edge_nids=tuple(e.nid for e in edge_exprs),
                terminals=(),
                require_nids=tuple(builder.requires[req_start:]),
            )
        )
        return

    if len(edges) < n_verts - 1:
        require(False)
        builder.add_graph_constraint(
            GraphConstraintSpec(
                kind="spanning_tree",
                edges=tuple(edges),
                edge_nids=tuple(e.nid for e in edge_exprs),
                terminals=(),
                require_nids=tuple(builder.requires[req_start:]),
            )
        )
        return

    anchor = next(iter(verts_seen))
    frontier_verts: list[tuple[Hashable, ...]] = []
    seen: set[Hashable] = {anchor}
    for idx, (u, v) in enumerate(edges):
        seen.add(u)
        seen.add(v)
        active = tuple(sorted(
            (x for x in seen if x == anchor or last_touch.get(x, -1) > idx),
            key=str,
        ))
        frontier_verts.append(active)

    cur_verts: tuple[Hashable, ...] = (anchor,)
    st: Any = (0,)

    for idx, ((u, v), e_expr) in enumerate(zip(edges, edge_exprs)):
        prev_verts = cur_verts
        next_verts = frontier_verts[idx]

        def make_step(
            pv: tuple[Hashable, ...],
            nv: tuple[Hashable, ...],
            eu: Hashable,
            ev: Hashable,
        ):
            nv_set = set(nv)

            def _step(part: tuple[int, ...] | None, edge_on: int) -> tuple[int, ...] | None:
                if part is None:
                    return None
                if edge_on and eu == ev:
                    return None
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

                def find(x: Hashable) -> Hashable:
                    while parent[x] != x:
                        x = parent[x]
                    return x

                if edge_on:
                    ru = find(eu)
                    rv = find(ev)
                    if ru == rv:
                        return None
                    parent[rv] = ru

                surviving_roots = {find(x) for x in nv}
                for vert in parent:
                    if vert not in nv_set and find(vert) not in surviving_roots:
                        return None

                return _canonical_partition(parent, nv)

            return _step

        st = table(
            make_step(prev_verts, next_verts, u, v),
            st,
            e_expr,
            name=f"tree_step_{idx}",
            domain_size=_bell_number(len(next_verts)) + 1,
        )
        cur_verts = next_verts

    require(table(lambda part: part is not None, st, domain_size=2))
    builder.add_graph_constraint(
        GraphConstraintSpec(
            kind="spanning_tree",
            edges=tuple(edges),
            edge_nids=tuple(e.nid for e in edge_exprs),
            terminals=(),
            require_nids=tuple(builder.requires[req_start:]),
        )
    )


# ---------------------------------------------------------------------------
# ATG Appendix B matroid capacity diagnostics & Kirchhoff Matrix-Tree fastpath
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GraphDiagnostic:
    """ATG Appendix B (Theorem B.1) matroid-capacity & frontier diagnostic for a graph constraint."""

    kind: str
    num_vertices: int
    num_edges: int
    matroid_capacity_bits: float
    edge_order_score: EdgeOrderScore
    matrix_tree_eligible: bool = False


def _extract_binary_edge_weights(node: Node) -> tuple[int | Fraction, int | Fraction, int | Fraction] | None:
    """Return `(w0, w1, prior_sum)` for a binary `{0, 1}` numeric CHOOSE node, or None."""
    if node.op != "CHOOSE":
        return None
    dom, wts = node.data
    if not dom or not all(type(v) in (int, bool) and int(v) in (0, 1) for v in dom):
        return None
    if wts is not None and any(isinstance(w, Poly) for w in wts):
        return None
    w0: int | Fraction = 0
    w1: int | Fraction = 0
    for idx, v in enumerate(dom):
        raw_w = 1 if wts is None else wts[idx]
        if isinstance(raw_w, float):
            w_val: int | Fraction = Fraction(str(raw_w))
        elif isinstance(raw_w, Fraction):
            w_val = raw_w
        elif type(raw_w) is int:
            w_val = raw_w
        else:
            return None
        if int(v) == 0:
            w0 += w_val
        else:
            w1 += w_val
    return w0, w1, w0 + w1


def diagnose_graph_constraint(
    spec: GraphConstraintSpec,
    nodes: Sequence[Node],
    *,
    matrix_tree_eligible: bool = False,
    trials: int = 250,
    seed: int = 0,
) -> GraphDiagnostic:
    """Estimate ATG Appendix B graphic matroid capacity & active-vertex frontier metrics."""
    _, _, _, n_verts = _index_graph(spec.edges, spec.terminals)
    e_score = score_edge_order(spec.edges, terminals=spec.terminals)
    scores: list[float] | None = None
    if len(spec.edge_nids) == len(spec.edges):
        log_odds: list[float] = []
        valid_scores = True
        for nid in spec.edge_nids:
            if not (0 <= nid < len(nodes)):
                valid_scores = False
                break
            bw = _extract_binary_edge_weights(nodes[nid])
            if bw is None:
                valid_scores = False
                break
            w0, w1, _ = bw
            f0, f1 = float(w0), float(w1)
            if f0 > 0.0 and f1 > 0.0:
                log_odds.append(math.log2(f1 / f0))
            else:
                log_odds.append(0.0)
        if valid_scores and any(abs(s) > 1e-12 for s in log_odds):
            scores = log_odds
    cap_bits = graphic_matroid_capacity(
        spec.edges,
        scores=scores,
        trials=trials,
        seed=seed,
        base2=True,
    )
    return GraphDiagnostic(
        kind=spec.kind,
        num_vertices=n_verts,
        num_edges=len(spec.edges),
        matroid_capacity_bits=cap_bits,
        edge_order_score=e_score,
        matrix_tree_eligible=matrix_tree_eligible,
    )


@dataclass(frozen=True)
class MatrixTreePlan:
    """Compiled exact Kirchhoff Matrix-Tree determinant plan for pure spanning-tree models."""

    program_name: str
    num_vertices: int
    edges: tuple[tuple[int, int], ...]
    edge_nids: tuple[int, ...]
    edge_weights: tuple[tuple[int | Fraction, int | Fraction], ...]
    extra_choice_nids: tuple[int, ...]
    extra_choice_mass: int | Fraction
    extra_choice_prior: int | Fraction
    prior_total: int | Fraction
    spec: GraphConstraintSpec


def plan_matrix_tree(prog: TracedProgram) -> MatrixTreePlan | None:
    """Detect pure spanning-tree models eligible for the exact Kirchhoff Matrix-Tree fastpath."""
    if len(prog.graph_constraints) != 1:
        return None
    spec = prog.graph_constraints[0]
    if spec.kind != "spanning_tree":
        return None
    if prog.weights:
        return None
    if any(n.op == "DECIDE" for n in prog.nodes):
        return None
    # Ensure no extra constraints exist outside the spanning-tree constraint itself.
    spec_reqs = set(spec.require_nids)
    if any(r not in spec_reqs for r in prog.requires):
        return None
    # Every edge choice must be a distinct binary numeric CHOOSE node.
    if len(spec.edge_nids) != len(spec.edges) or len(set(spec.edge_nids)) != len(spec.edge_nids):
        return None

    edge_weights: list[tuple[int | Fraction, int | Fraction]] = []
    prior_total: int | Fraction = 1
    for nid in spec.edge_nids:
        bw = _extract_binary_edge_weights(prog.nodes[nid])
        if bw is None:
            return None
        w0, w1, psum = bw
        edge_weights.append((w0, w1))
        prior_total *= psum

    edge_nid_set = set(spec.edge_nids)
    extra_nids: list[int] = []
    extra_mass: int | Fraction = 1
    for node in prog.nodes:
        if node.op == "CHOOSE" and node.nid not in edge_nid_set:
            dom, wts = node.data
            if wts is not None and any(isinstance(w, Poly) for w in wts):
                return None
            if wts is None:
                c_mass: int | Fraction = len(dom)
            else:
                c_mass = 0
                for w in wts:
                    c_mass += Fraction(str(w)) if isinstance(w, float) else w
            extra_nids.append(node.nid)
            extra_mass *= c_mass
            prior_total *= c_mass

    edge_u, edge_v, _, n_verts = _index_graph(spec.edges, ())
    return MatrixTreePlan(
        program_name=prog.name,
        num_vertices=n_verts,
        edges=tuple(zip(edge_u, edge_v)),
        edge_nids=spec.edge_nids,
        edge_weights=tuple(edge_weights),
        extra_choice_nids=tuple(extra_nids),
        extra_choice_mass=extra_mass,
        extra_choice_prior=extra_mass,
        prior_total=prior_total,
        spec=spec,
    )


def _bareiss_det_int(mat: Sequence[Sequence[int]]) -> int:
    """Exact fraction-free integer determinant via Bareiss elimination in O(n^3)."""
    n = len(mat)
    if n == 0:
        return 1
    a = [list(row) for row in mat]
    sign = 1
    prev_pivot = 1
    for k in range(n):
        if a[k][k] == 0:
            swap = None
            for i in range(k + 1, n):
                if a[i][k] != 0:
                    swap = i
                    break
            if swap is None:
                return 0
            a[k], a[swap] = a[swap], a[k]
            sign = -sign
        pivot = a[k][k]
        row_k = a[k]
        for i in range(k + 1, n):
            row_i = a[i]
            aik = row_i[k]
            if aik == 0:
                for j in range(k + 1, n):
                    row_i[j] = (row_i[j] * pivot) // prev_pivot
            else:
                for j in range(k + 1, n):
                    row_i[j] = (row_i[j] * pivot - aik * row_k[j]) // prev_pivot
        prev_pivot = pivot
    return sign * a[n - 1][n - 1]


def _invert_fraction_matrix(mat: Sequence[Sequence[Fraction]]) -> list[list[Fraction]] | None:
    """Exact Gauss-Jordan inverse over Q for a nonsingular square matrix."""
    n = len(mat)
    if n == 0:
        return []
    aug = [
        [Fraction(x) for x in row] + [Fraction(1 if i == j else 0) for j in range(n)]
        for i, row in enumerate(mat)
    ]
    for col in range(n):
        pivot_row = None
        for r in range(col, n):
            if aug[r][col] != 0:
                pivot_row = r
                break
        if pivot_row is None:
            return None
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        piv = aug[col][col]
        inv_piv = Fraction(1, 1) / piv
        row_c = aug[col]
        for j in range(col, 2 * n):
            row_c[j] *= inv_piv
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                row_r = aug[r]
                for j in range(col, 2 * n):
                    row_r[j] -= factor * row_c[j]
    return [row[n:] for row in aug]


def _contract_forced_edges(
    plan: MatrixTreePlan,
) -> tuple[int, list[int], list[tuple[int, int, int, Fraction]], int | Fraction, dict[int, str]] | None:
    """Contract forced-ON edges (w0 == 0, w1 != 0) and build residual weighted multigraph.

    Returns `(n_comp, comp_of, active_edges, scalar_factor, edge_status)` or `None`
    if forced-ON edges contain a cycle/self-loop or an edge has w0 == w1 == 0.
    """
    n = plan.num_vertices
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    scalar: int | Fraction = 1
    edge_status: dict[int, str] = {}
    deferred: list[tuple[int, int, int, int | Fraction, int | Fraction]] = []

    for idx, ((u, v), (w0, w1)) in enumerate(zip(plan.edges, plan.edge_weights)):
        if w0 == 0 and w1 == 0:
            return None
        if w0 == 0:
            # Forced ON: must be in every spanning tree
            if u == v:
                return None
            ru, rv = find(u), find(v)
            if ru == rv:
                return None
            parent[rv] = ru
            scalar *= w1
            edge_status[idx] = "forced_on"
        else:
            deferred.append((idx, u, v, w0, w1))

    # Map surviving Union-Find roots to dense indices 0..n_comp-1
    root_to_comp: dict[int, int] = {}
    comp_of = [0] * n
    for v in range(n):
        r = find(v)
        cid = root_to_comp.get(r)
        if cid is None:
            cid = len(root_to_comp)
            root_to_comp[r] = cid
        comp_of[v] = cid
    n_comp = len(root_to_comp)

    active: list[tuple[int, int, int, Fraction]] = []
    for idx, u, v, w0, w1 in deferred:
        scalar *= w0
        cu, cv = comp_of[u], comp_of[v]
        if cu == cv or w1 == 0:
            edge_status[idx] = "forced_off"
        else:
            edge_status[idx] = "free"
            ratio = Fraction(w1, w0) if (type(w0) is int and type(w1) is int) else Fraction(w1) / Fraction(w0)
            active.append((idx, cu, cv, ratio))

    return n_comp, comp_of, active, scalar, edge_status


def _kirchhoff_weighted_sum(plan: MatrixTreePlan) -> int | Fraction:
    """Exact sum of weights over all spanning trees via Kirchhoff's Matrix-Tree Theorem."""
    if plan.num_vertices == 0:
        return plan.extra_choice_mass
    if plan.num_vertices == 1:
        res: int | Fraction = plan.extra_choice_mass
        for w0, _ in plan.edge_weights:
            res *= w0
        return res

    contracted = _contract_forced_edges(plan)
    if contracted is None:
        return 0
    n_comp, _, active, scalar, _ = contracted
    if scalar == 0:
        return 0
    if n_comp <= 1:
        return scalar * plan.extra_choice_mass

    # Build (n_comp - 1) x (n_comp - 1) reduced Laplacian cofactor (deleting vertex n_comp - 1)
    k = n_comp - 1
    lap_frac: list[list[Fraction]] = [[Fraction(0)] * k for _ in range(k)]
    all_int = True
    for _, cu, cv, r in active:
        if r.denominator != 1:
            all_int = False
        if cu < k:
            lap_frac[cu][cu] += r
        if cv < k:
            lap_frac[cv][cv] += r
        if cu < k and cv < k:
            lap_frac[cu][cv] -= r
            lap_frac[cv][cu] -= r

    if all_int:
        lap_int = [[x.numerator for x in row] for row in lap_frac]
        det_val: int | Fraction = _bareiss_det_int(lap_int)
    else:
        # Scale each row by its denominator LCM so Bareiss runs purely in exact integers!
        row_lcms: list[int] = []
        lap_int = []
        denom_prod = 1
        for row in lap_frac:
            lcm_d = 1
            for x in row:
                if x.denominator != 1:
                    lcm_d = math.lcm(lcm_d, x.denominator)
            row_lcms.append(lcm_d)
            denom_prod *= lcm_d
            lap_int.append([(x * lcm_d).numerator for x in row])
        det_int = _bareiss_det_int(lap_int)
        det_val = Fraction(det_int, denom_prod)

    total = scalar * det_val * plan.extra_choice_mass
    if isinstance(total, Fraction) and total.denominator == 1:
        return total.numerator
    return total


def matrix_tree_count(
    plan: MatrixTreePlan,
    mod: int | None = None,
) -> int | Fraction:
    """Exact spanning-tree weighted count (optionally modulo `mod`) via Matrix-Tree Theorem."""
    total = _kirchhoff_weighted_sum(plan)
    if mod is not None:
        if isinstance(total, Fraction):
            if total.denominator != 1:
                raise TypeError("count(mod=...) requires integer weights")
            total = total.numerator
        return total % mod
    return total


def matrix_tree_prob(plan: MatrixTreePlan) -> Fraction:
    """Exact spanning-tree probability via Kirchhoff's Matrix-Tree Theorem."""
    if plan.prior_total == 0:
        return Fraction(0)
    total = _kirchhoff_weighted_sum(plan)
    return Fraction(total) / Fraction(plan.prior_total)


def matrix_tree_marginals(
    prog: TracedProgram,
    plan: MatrixTreePlan,
) -> dict[int, dict[Any, Fraction]]:
    """Exact edge marginals via Kirchhoff effective resistances (Foster's theorem)."""
    total = _kirchhoff_weighted_sum(plan)
    if total == 0:
        return {}

    result: dict[int, dict[Any, Fraction]] = {}
    if plan.num_vertices <= 1:
        for nid in plan.edge_nids:
            result[nid] = {0: Fraction(1)}
    else:
        contracted = _contract_forced_edges(plan)
        assert contracted is not None
        n_comp, _, active, _, edge_status = contracted
        k = n_comp - 1

        inv_lap: list[list[Fraction]] = []
        if k > 0:
            lap_frac: list[list[Fraction]] = [[Fraction(0)] * k for _ in range(k)]
            for _, cu, cv, r in active:
                if cu < k:
                    lap_frac[cu][cu] += r
                if cv < k:
                    lap_frac[cv][cv] += r
                if cu < k and cv < k:
                    lap_frac[cu][cv] -= r
                    lap_frac[cv][cu] -= r
            inv_opt = _invert_fraction_matrix(lap_frac)
            if inv_opt is None:
                return {}
            inv_lap = inv_opt

        free_by_idx = {idx: (cu, cv, r) for idx, cu, cv, r in active}
        for idx, nid in enumerate(plan.edge_nids):
            status = edge_status[idx]
            if status == "forced_on":
                result[nid] = {1: Fraction(1)}
            elif status == "forced_off":
                result[nid] = {0: Fraction(1)}
            else:
                cu, cv, r = free_by_idx[idx]
                guu = inv_lap[cu][cu] if cu < k else Fraction(0)
                gvv = inv_lap[cv][cv] if cv < k else Fraction(0)
                guv = inv_lap[cu][cv] if (cu < k and cv < k) else Fraction(0)
                r_eff = guu + gvv - 2 * guv
                p1 = r * r_eff
                p0 = Fraction(1) - p1
                entry: dict[Any, Fraction] = {}
                if p0 != 0:
                    entry[0] = p0
                if p1 != 0:
                    entry[1] = p1
                result[nid] = entry

    # Exact prior marginals for any independent unused CHOOSE nodes
    for nid in plan.extra_choice_nids:
        dom, wts = prog.nodes[nid].data
        masses: dict[Any, Fraction] = {}
        total_w = Fraction(0)
        for i, val in enumerate(dom):
            w_raw = 1 if wts is None else wts[i]
            w_f = Fraction(str(w_raw)) if isinstance(w_raw, float) else Fraction(w_raw)
            if w_f == 0:
                continue
            masses[val] = masses.get(val, Fraction(0)) + w_f
            total_w += w_f
        result[nid] = {v: w / total_w for v, w in masses.items()}

    return result
