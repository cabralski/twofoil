"""Correlated neighborhood Gaussian sweep linear-order planner.

Implements the Gaussian sweep vertex-labeling constructions from Serge Gaspers,
*Path Decompositions of Sparse Graphs via Gaussian Sweeps and Faster Exponential
Algorithms* (arXiv:2611.05146, Definition 5.2 & Remark 5.3), together with
weighted hypergraph diffusion for general symbolic DAG hypergraphs:

- **Padded critical-decay labels** (Definition 5.2(a)): for maximum primal
  degree ``p >= 3`` and hop radius ``R >= 1``,
      X_v = sum_{w in B_R(v)} (p - 1)^{-dist(v, w) / 2} Z_w,   Y_v = X_v / sigma_v.
  At the critical rate ``(p - 1)^{-d/2}``, every shell of a ``p``-regular tree
  carries equal squared variance, bounding adjacent edge correlation below by
  ``(2 * sqrt(p - 1) / p) * (1 - 1 / R)`` (e.g., ``2*sqrt(2)/3`` for ``p = 3``
  and ``sqrt(3)/2`` for ``p = 4``).
- **Mixed path-product labels** (Definition 5.2(b) & Remark 5.3): for
  irregular graphs, each directed arc ``x -> y`` has tail-dependent length
  ``0.5 * ln(max(2, d(x) - 1))`` (equivalently minimum path product
  ``P(v, w) = min prod max(2, d(x_i) - 1)``), assigning unit-normalized weights
  ``P(v, w)^{-1/2} / sigma_v`` over ``{w : P(v, w) <= P_max}`` so every vertex
  maintains critical decay regardless of degree.
- **Weighted hypergraph diffusion**: star-expansion lazy smoothing across local
  and global radii to capture weighted multi-arity hyperedges and long-range
  planar/grid corridors.
"""

from __future__ import annotations

import heapq
import math
import random
from collections import deque
from dataclasses import dataclass
from typing import Literal, Sequence


GaussianMode = Literal["auto", "padded", "mixed", "diffusion"]
VALID_GAUSSIAN_MODES = ("auto", "padded", "mixed", "diffusion")


@dataclass(frozen=True)
class GaussianSweepResult:
    """Result of multi-trial correlated Gaussian sweep ordering."""

    order: tuple[int, ...]
    peak_cut_bits: float
    total_work_bits: float
    total_bit_rent: float
    candidates: tuple[tuple[int, ...], ...]
    trials: int
    radius: int
    seed: int


def critical_decay_shell_weights(max_degree: int, radius: int) -> tuple[float, ...]:
    """Return Gaspers' exact Definition 5.2(a) critical-decay shell weights.

    For maximum degree ``p >= 3`` (clamped to ``p = max(3, max_degree)``) and
    hop radius ``R = radius >= 1``, returns:
        c_d = (p - 1)^{-d / 2}   for d = 0, 1, ..., R.
    For ``p = 3`` this is ``2^{-d/2}``; for ``p = 4``, ``3^{-d/2}``;
    for ``p = 5``, ``2^{-d}``.
    """
    if type(max_degree) is not int or max_degree < 0:
        raise ValueError("max_degree must be a nonnegative integer")
    if type(radius) is not int or radius < 1:
        raise ValueError("radius must be a positive integer")
    base = max(2, max_degree - 1)
    return tuple(base ** (-0.5 * d) for d in range(radius + 1))


def _log2_sum_exp2(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    peak = max(values)
    total = math.fsum(1.0 if v == peak else 2.0 ** (v - peak) for v in values)
    return peak + math.log2(total)


def _cut_profile_indexed(
    order_idx: Sequence[int],
    edges_idx: Sequence[tuple[Sequence[int], float]],
    n: int,
) -> tuple[float, float, float]:
    """O(n + sum |e|) exact cut profile (peak_bits, log2_work_bits, bit_rent)."""
    if n <= 1 or not edges_idx:
        return 0.0, 0.0, 0.0
    pos = [0] * n
    for rank, u in enumerate(order_idx):
        pos[u] = rank
    diff = [0.0] * n
    for e_idx, w in edges_idx:
        lo = n
        hi = -1
        for u in e_idx:
            p = pos[u]
            if p < lo:
                lo = p
            if p > hi:
                hi = p
        if lo < hi:
            diff[lo] += w
            diff[hi] -= w
    cur = 0.0
    peak = 0.0
    rent = 0.0
    cuts: list[float] = []
    for t in range(n - 1):
        cur += diff[t]
        b = cur if cur > 0.0 else 0.0
        cuts.append(b)
        if b > peak:
            peak = b
        rent += b
    work = _log2_sum_exp2(cuts)
    return round(peak, 9), round(work, 9), round(rent, 9)


def _connected_components_indexed(
    n: int,
    edges_idx: Sequence[tuple[Sequence[int], float]],
) -> list[list[int]]:
    """Decompose vertices 0..n-1 into connected components in O(n + sum |e|) time."""
    inc: list[list[int]] = [[] for _ in range(n)]
    for eid, (e_idx, _) in enumerate(edges_idx):
        for u in e_idx:
            inc[u].append(eid)
    seen_v = [False] * n
    seen_e = [False] * len(edges_idx)
    components: list[list[int]] = []
    for start in range(n):
        if seen_v[start]:
            continue
        if not inc[start]:
            seen_v[start] = True
            components.append([start])
            continue
        comp: list[int] = []
        queue = deque([start])
        seen_v[start] = True
        while queue:
            u = queue.popleft()
            comp.append(u)
            for eid in inc[u]:
                if seen_e[eid]:
                    continue
                seen_e[eid] = True
                for v in edges_idx[eid][0]:
                    if not seen_v[v]:
                        seen_v[v] = True
                        queue.append(v)
        components.append(comp)
    return components


def build_primal_adjacency(
    n: int,
    edges_idx: Sequence[tuple[Sequence[int], float]],
    *,
    max_clique_size: int = 16,
) -> list[list[tuple[int, float]]]:
    """Build weighted primal adjacency lists for an indexed hypergraph.

    Hyperedges with ``2 <= |e| <= max_clique_size`` expand to weighted cliques
    with per-pair weight ``w / (|e| - 1)``; wider hyperedges expand along a
    chain to preserve O(n + sum |e|) scaling.
    """
    adj_maps: list[dict[int, float]] = [{} for _ in range(n)]
    for e_idx, fw in edges_idx:
        k = len(e_idx)
        if k < 2 or fw <= 0.0:
            continue
        if k <= max_clique_size:
            pair_w = fw / (k - 1)
            for i in range(k):
                ui = e_idx[i]
                am_u = adj_maps[ui]
                for j in range(i + 1, k):
                    vj = e_idx[j]
                    am_u[vj] = am_u.get(vj, 0.0) + pair_w
                    am_v = adj_maps[vj]
                    am_v[ui] = am_v.get(ui, 0.0) + pair_w
        else:
            for i in range(k - 1):
                ui = e_idx[i]
                vj = e_idx[i + 1]
                adj_maps[ui][vj] = adj_maps[ui].get(vj, 0.0) + fw
                adj_maps[vj][ui] = adj_maps[vj].get(ui, 0.0) + fw
    return [sorted(m.items()) for m in adj_maps]


def _precompute_bfs_shells(
    m: int,
    adj: Sequence[Sequence[tuple[int, float]]],
    radius: int,
    *,
    max_entries: int = 40_000,
) -> list[tuple[tuple[int, ...], ...]] | None:
    """Precompute exact unweighted BFS distance shells S_1(v)..S_radius(v).

    Returns ``None`` if the graph is large or dense enough that total shell
    entries would exceed ``max_entries``, allowing callers to fall back to
    O(radius * (m + |E|)) sparse diffusion.
    """
    if m > 400 or radius < 1:
        return None
    shells: list[tuple[tuple[int, ...], ...]] = []
    total_entries = 0
    for start in range(m):
        visited = {start}
        frontier = [start]
        v_shells: list[tuple[int, ...]] = []
        for _ in range(radius):
            nxt: list[int] = []
            for u in frontier:
                for nb, _ in adj[u]:
                    if nb not in visited:
                        visited.add(nb)
                        nxt.append(nb)
            if not nxt:
                break
            total_entries += len(nxt)
            if total_entries > max_entries:
                return None
            v_shells.append(tuple(nxt))
            frontier = nxt
        shells.append(tuple(v_shells))
    return shells


def _precompute_mixed_unit_rows(
    m: int,
    adj: Sequence[Sequence[tuple[int, float]]],
    radius: int,
    *,
    max_entries: int = 40_000,
) -> list[tuple[tuple[int, float], ...]] | None:
    """Precompute Gaspers Definition 5.2(b) / Remark 5.3 mixed unit kernel rows.

    Each directed arc ``x -> y`` has tail multiplier ``q(x) = max(2, d(x) - 1)``
    (matching ``ell(x -> y) = 0.5 * ln(q(x))`` so every vertex satisfies the
    critical-decay invariant ``sum_{y != y_0} e^{-2 ell(x->y)} <= 1``).
    Computes shortest path products ``P(v, w) <= prod_limit`` via bounded
    Dijkstra and returns unit-normalized sparse kernel rows
    ``((w, P(v, w)^{-1/2} / sigma_v), ...)`` per vertex ``v``.
    """
    if m > 400 or radius < 1:
        return None

    q_node = [max(2, len(adj[u]) - 1) for u in range(m)]
    # Match Remark 5.3's cutoff P(v, w) <= q_eff^radius, using median/typical q
    sorted_q = sorted(q_node)
    med_q = sorted_q[m // 2]
    prod_limit = float(med_q) ** radius
    if prod_limit > 1e6:
        prod_limit = 1e6

    rows: list[tuple[tuple[int, float], ...]] = []
    total_entries = 0
    for start in range(m):
        best_p: dict[int, float] = {start: 1.0}
        heap: list[tuple[float, int]] = [(1.0, start)]
        while heap:
            p_u, u = heapq.heappop(heap)
            if p_u > best_p[u]:
                continue
            nxt_p = p_u * q_node[u]
            if nxt_p > prod_limit:
                continue
            for v, _ in adj[u]:
                prev = best_p.get(v)
                if prev is None or nxt_p < prev:
                    best_p[v] = nxt_p
                    heapq.heappush(heap, (nxt_p, v))
        total_entries += len(best_p)
        if total_entries > max_entries:
            return None
        sigma_sq = math.fsum(1.0 / p_val for p_val in best_p.values())
        inv_sigma = 1.0 / math.sqrt(sigma_sq) if sigma_sq > 1e-18 else 1.0
        rows.append(tuple((w, inv_sigma / math.sqrt(p_val)) for w, p_val in best_p.items()))
    return rows


def _unit_row_labels(
    z: Sequence[float],
    unit_rows: Sequence[tuple[tuple[int, float], ...]],
) -> list[float]:
    """Evaluate exact normalized Gaussian labels Y_v = <unitKernelRow(v), Z>."""
    return [math.fsum(wt * z[w] for w, wt in row) for row in unit_rows]


def _primal_shell_labels(
    m: int,
    z: Sequence[float],
    shells: Sequence[tuple[tuple[int, ...], ...]],
    coeffs: Sequence[float],
) -> list[float]:
    """Compute variance-normalized BFS-shell correlated Gaussian labels.

    For each vertex v:
        X_v = (c_0 * Z_v + sum_{d=1..r} c_d * sum_{u in S_d(v)} Z_u) / sigma_v
    where sigma_v = sqrt(c_0^2 + sum_{d=1..r} c_d^2 * |S_d(v)|).
    Every vertex has exact marginal N(0, 1) while preserving neighborhood
    Gaussian correlation; with ``coeffs = critical_decay_shell_weights(p, R)``
    this reproduces Gaspers Definition 5.2(a) padded labels identically.
    """
    c0 = coeffs[0]
    c0_sq = c0 * c0
    n_c = len(coeffs) - 1
    labels = [0.0] * m
    for v in range(m):
        val = c0 * z[v]
        var = c0_sq
        v_shells = shells[v]
        limit = min(n_c, len(v_shells))
        for d in range(limit):
            cd = coeffs[d + 1]
            if cd == 0.0:
                continue
            s_d = v_shells[d]
            s_sum = 0.0
            for u in s_d:
                s_sum += z[u]
            val += cd * s_sum
            var += cd * cd * len(s_d)
        labels[v] = val / math.sqrt(var) if var > 1e-18 else val
    return labels


def _primal_diffusion_labels(
    m: int,
    z: Sequence[float],
    adj: Sequence[Sequence[tuple[int, float]]],
    adj_deg: Sequence[float],
    coeffs: Sequence[float],
) -> list[float]:
    """Sparse O(radius * |E|) primal-graph neighborhood Gaussian smoothing fallback."""
    cur = list(z)
    accum = [coeffs[0] * zi for zi in z]
    for d in range(1, len(coeffs)):
        cd = coeffs[d]
        nxt = [0.0] * m
        for u in range(m):
            du = adj_deg[u]
            if du > 0.0:
                s = 0.0
                for v, w in adj[u]:
                    s += w * cur[v]
                nxt[u] = s / du
            else:
                nxt[u] = cur[u]
        if cd != 0.0:
            for u in range(m):
                accum[u] += cd * nxt[u]
        cur = nxt
    return accum


def _hypergraph_diffusion_labels(
    m: int,
    z: Sequence[float],
    l_edges: Sequence[tuple[list[int], float]],
    l_deg: Sequence[float],
    steps: int,
    decay: float,
    use_shell_sum: bool,
) -> list[float]:
    """Weighted star-expansion hypergraph Gaussian diffusion (local or global Fiedler-like)."""
    cur = list(z)
    accum = list(z) if use_shell_sum else [0.0] * m
    shell_w = 1.0
    inv_m = 1.0 / m

    for _ in range(steps):
        acc = [0.0] * m
        for le, fw in l_edges:
            inv_k = 1.0 / len(le)
            mean_v = 0.0
            for i in le:
                mean_v += cur[i]
            mean_v *= inv_k * fw
            for i in le:
                acc[i] += mean_v
        nxt = [0.0] * m
        for i in range(m):
            di = l_deg[i]
            if di > 0.0:
                nxt[i] = (1.0 - decay) * cur[i] + decay * (acc[i] / di)
            else:
                nxt[i] = cur[i]

        if use_shell_sum:
            shell_w *= decay
            for i in range(m):
                accum[i] += shell_w * nxt[i]
            cur = nxt
        else:
            mu = sum(nxt) * inv_m
            sq = 0.0
            for i in range(m):
                v = nxt[i] - mu
                nxt[i] = v
                sq += v * v
            rms = math.sqrt(sq * inv_m)
            if rms > 1e-12:
                inv_rms = 1.0 / rms
                for i in range(m):
                    nxt[i] *= inv_rms
            cur = nxt

    return accum if use_shell_sum else cur


def _validate_shell_weights(
    shell_weights: Sequence[float] | None,
) -> tuple[float, ...] | None:
    if shell_weights is None:
        return None
    coeffs = tuple(float(c) for c in shell_weights)
    if not coeffs or any(not math.isfinite(c) for c in coeffs):
        raise ValueError("shell_weights must be a non-empty sequence of finite numbers")
    return coeffs


def _prepare_component_data(
    n: int,
    edges_idx: Sequence[tuple[list[int], float]],
    deg: Sequence[float],
    radius: int,
    *,
    mode: GaussianMode,
    has_custom_coeffs: bool,
) -> list[dict[str, object]]:
    components = _connected_components_indexed(n, edges_idx)
    comp_edges: list[list[tuple[list[int], float]]] = [[] for _ in range(len(components))]
    comp_of = [0] * n
    for cid, comp in enumerate(components):
        for u in comp:
            comp_of[u] = cid
    for e_idx, fw in edges_idx:
        comp_edges[comp_of[e_idx[0]]].append((e_idx, fw))

    prepared: list[dict[str, object]] = []
    for cid, comp in enumerate(components):
        m = len(comp)
        if m <= 1:
            prepared.append({"comp": comp, "m": m})
            continue
        local_map = {u: i for i, u in enumerate(comp)}
        l_edges = [([local_map[u] for u in e_idx], fw) for e_idx, fw in comp_edges[cid]]
        l_deg = [deg[u] for u in comp]
        adj = build_primal_adjacency(m, l_edges)
        adj_deg = [math.fsum(w for _, w in nbrs) for nbrs in adj]
        primal_degs = [len(nbrs) for nbrs in adj]
        max_deg = max(primal_degs, default=0)
        has_distinct_q = len({max(2, d - 1) for d in primal_degs}) > 1

        # On sparse low-degree graphs, Gaspers' correlation error is O(1/R), so
        # precompute deeper shells when they comfortably fit within the entry cap.
        shell_r = radius
        if not has_custom_coeffs and mode == "auto" and m <= 250 and max_deg <= 5:
            shell_r = max(radius, 6)

        shells = None
        if mode in ("auto", "padded") or has_custom_coeffs:
            shells = _precompute_bfs_shells(m, adj, shell_r)
            if shells is None and shell_r > radius:
                shell_r = radius
                shells = _precompute_bfs_shells(m, adj, radius)

        mixed_rows = None
        if not has_custom_coeffs and (mode == "mixed" or (mode == "auto" and has_distinct_q)):
            mixed_r = max(radius, 5) if (mode == "auto" and m <= 200 and max_deg <= 6) else radius
            mixed_rows = _precompute_mixed_unit_rows(m, adj, mixed_r)
            if mixed_rows is None and mixed_r > radius:
                mixed_rows = _precompute_mixed_unit_rows(m, adj, radius)

        crit_coeffs = critical_decay_shell_weights(max_deg, shell_r)
        # Also prepare a slightly slower-than-critical local profile for graphs with small cycles/girth
        local_coeffs = critical_decay_shell_weights(max(3, min(max_deg, 4)), shell_r)

        prepared.append({
            "comp": comp,
            "m": m,
            "l_edges": l_edges,
            "l_deg": l_deg,
            "adj": adj,
            "adj_deg": adj_deg,
            "max_deg": max_deg,
            "shells": shells,
            "mixed_rows": mixed_rows,
            "crit_coeffs": crit_coeffs,
            "local_coeffs": local_coeffs,
            "shell_r": shell_r,
        })
    return prepared


def gaussian_sweep_orders(
    nodes: Sequence[int],
    hyperedges: Sequence[tuple[Sequence[int], float]],
    *,
    trials: int = 64,
    radius: int = 3,
    seed: int = 0,
    shell_weights: Sequence[float] | None = None,
    mode: GaussianMode = "auto",
) -> list[tuple[int, ...]]:
    """Generate correlated neighborhood Gaussian-sweep vertex orders.

    Decomposes disconnected components so independent subgraphs never
    interleave. Across ``trials`` random draws (seeded by ``seed``):

    - ``mode="padded"``: Gaspers Definition 5.2(a) exact critical-decay padded
      labels ``(max(2, max_deg - 1))^{-d/2}`` over BFS balls of ``radius``
      (or custom ``shell_weights`` if provided).
    - ``mode="mixed"``: Gaspers Definition 5.2(b) / Remark 5.3 mixed
      path-product labels ``P(v, w)^{-1/2} / sigma_v`` with tail factor
      ``q(x) = max(2, d(x) - 1)`` for irregular graphs.
    - ``mode="diffusion"``: Weighted star-expansion hypergraph diffusion across
      local and global radii.
    - ``mode="auto"`` (default): combines Gaspers' padded critical-decay
      labels, mixed path-product labels (on irregular graphs), and weighted
      hypergraph diffusion.

    Returns deduplicated candidate linear vertex orders (both forward and
    reverse orientations).
    """
    if type(trials) is not int or trials < 1:
        raise ValueError("trials must be a positive integer")
    if type(radius) is not int or radius < 1:
        raise ValueError("radius must be a positive integer")
    if mode not in VALID_GAUSSIAN_MODES:
        raise ValueError(f"Unknown mode {mode!r}. Choose from {', '.join(VALID_GAUSSIAN_MODES)}")
    custom_coeffs = _validate_shell_weights(shell_weights)
    eff_radius = max(radius, len(custom_coeffs) - 1) if custom_coeffs is not None else radius

    n = len(nodes)
    if n <= 1:
        return [tuple(nodes)]

    idx_of = {u: i for i, u in enumerate(nodes)}
    edges_idx: list[tuple[list[int], float]] = []
    deg = [0.0] * n
    for e, w in hyperedges:
        fw = float(w)
        if fw <= 0.0:
            continue
        e_idx = list(dict.fromkeys(idx_of[u] for u in e if u in idx_of))
        if len(e_idx) >= 2:
            edges_idx.append((e_idx, fw))
            for u in e_idx:
                deg[u] += fw

    if not edges_idx:
        return [tuple(nodes)]

    prepared = _prepare_component_data(
        n,
        edges_idx,
        deg,
        eff_radius,
        mode=mode,
        has_custom_coeffs=(custom_coeffs is not None),
    )
    rng = random.Random(seed)

    diffusion_schedule = (
        max(1, radius - 1),
        radius,
        max(radius + 2, 6),
        max(radius * 4, 12),
        max(radius * 8, 24),
    )

    seen: set[tuple[int, ...]] = set()
    results: list[tuple[int, ...]] = []

    for trial in range(trials):
        order_idx: list[int] = []
        for cdata in prepared:
            comp: list[int] = cdata["comp"]  # type: ignore[assignment]
            m: int = cdata["m"]  # type: ignore[assignment]
            if m <= 1:
                order_idx.extend(comp)
                continue

            z = [rng.gauss(0.0, 1.0) for _ in range(m)]
            shells = cdata["shells"]
            mixed_rows = cdata["mixed_rows"]
            adj = cdata["adj"]
            adj_deg = cdata["adj_deg"]
            crit_coeffs: tuple[float, ...] = cdata["crit_coeffs"]  # type: ignore[assignment]
            local_coeffs: tuple[float, ...] = cdata["local_coeffs"]  # type: ignore[assignment]

            if custom_coeffs is not None:
                if shells is not None:
                    labels = _primal_shell_labels(m, z, shells, custom_coeffs)  # type: ignore[arg-type]
                else:
                    labels = _primal_diffusion_labels(m, z, adj, adj_deg, custom_coeffs)  # type: ignore[arg-type]
            elif mode == "padded":
                if shells is not None:
                    labels = _primal_shell_labels(m, z, shells, crit_coeffs)  # type: ignore[arg-type]
                else:
                    labels = _primal_diffusion_labels(m, z, adj, adj_deg, crit_coeffs)  # type: ignore[arg-type]
            elif mode == "mixed":
                if mixed_rows is not None:
                    labels = _unit_row_labels(z, mixed_rows)  # type: ignore[arg-type]
                elif shells is not None:
                    labels = _primal_shell_labels(m, z, shells, crit_coeffs)  # type: ignore[arg-type]
                else:
                    labels = _primal_diffusion_labels(m, z, adj, adj_deg, crit_coeffs)  # type: ignore[arg-type]
            elif mode == "diffusion":
                steps = diffusion_schedule[trial % len(diffusion_schedule)]
                decay = 0.55 if trial % 2 == 0 else 0.72
                use_shell_sum = steps <= radius + 2
                labels = _hypergraph_diffusion_labels(
                    m,
                    z,
                    cdata["l_edges"],  # type: ignore[arg-type]
                    cdata["l_deg"],  # type: ignore[arg-type]
                    steps,
                    decay,
                    use_shell_sum,
                )
            else:
                # mode == "auto": cycle across Gaspers' critical-decay padded,
                # mixed path-product (when q(x) = max(2, d(x) - 1) varies), and
                # weighted hypergraph diffusion
                if mixed_rows is not None:
                    slot = trial % 3
                    use_padded = slot == 0
                    use_mixed = slot == 1
                    d_idx = trial // 3
                else:
                    use_padded = (trial % 2) == 0
                    use_mixed = False
                    d_idx = trial // 2

                if use_padded:
                    # Gaspers Definition 5.2(a) critical-decay padded labels
                    coeffs = crit_coeffs if (d_idx % 2 == 0) else local_coeffs
                    if shells is not None:
                        labels = _primal_shell_labels(m, z, shells, coeffs)  # type: ignore[arg-type]
                    else:
                        labels = _primal_diffusion_labels(m, z, adj, adj_deg, coeffs)  # type: ignore[arg-type]
                elif use_mixed:
                    # Gaspers Definition 5.2(b) mixed path-product critical-decay labels
                    labels = _unit_row_labels(z, mixed_rows)  # type: ignore[arg-type]
                else:
                    # Weighted star-expansion hypergraph diffusion (local + global Fiedler-like)
                    steps = diffusion_schedule[d_idx % len(diffusion_schedule)]
                    decay = 0.55 if d_idx % 2 == 0 else 0.72
                    use_shell_sum = steps <= radius + 2
                    labels = _hypergraph_diffusion_labels(
                        m,
                        z,
                        cdata["l_edges"],  # type: ignore[arg-type]
                        cdata["l_deg"],  # type: ignore[arg-type]
                        steps,
                        decay,
                        use_shell_sum,
                    )

            ranked = sorted(range(m), key=lambda i: (labels[i], comp[i]))
            order_idx.extend(comp[i] for i in ranked)

        fwd = tuple(nodes[i] for i in order_idx)
        if fwd not in seen:
            seen.add(fwd)
            results.append(fwd)
        rev = tuple(reversed(fwd))
        if rev not in seen:
            seen.add(rev)
            results.append(rev)

    return results


def gaussian_sweep_order(
    nodes: Sequence[int],
    hyperedges: Sequence[tuple[Sequence[int], float]],
    *,
    trials: int = 64,
    radius: int = 3,
    seed: int = 0,
    shell_weights: Sequence[float] | None = None,
    mode: GaussianMode = "auto",
    top_k: int = 4,
) -> GaussianSweepResult:
    """Run multi-trial Gaussian sweeps and select the lowest-cut-cost linear order.

    Scores all generated orders in O(n + sum |e|) using the work-aware cut
    profile ``(peak_cut_bits, total_work_bits, total_bit_rent)`` and returns
    the winning order along with up to ``top_k`` distinct undirected candidate
    orders for downstream full-schedule verification.
    """
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")

    n = len(nodes)
    if n <= 1:
        ord0 = tuple(nodes)
        return GaussianSweepResult(
            order=ord0,
            peak_cut_bits=0.0,
            total_work_bits=0.0,
            total_bit_rent=0.0,
            candidates=(ord0,),
            trials=trials,
            radius=radius,
            seed=seed,
        )

    orders = gaussian_sweep_orders(
        nodes,
        hyperedges,
        trials=trials,
        radius=radius,
        seed=seed,
        shell_weights=shell_weights,
        mode=mode,
    )

    idx_of = {u: i for i, u in enumerate(nodes)}
    edges_idx: list[tuple[list[int], float]] = []
    for e, w in hyperedges:
        fw = float(w)
        if fw <= 0.0:
            continue
        e_idx = list(dict.fromkeys(idx_of[u] for u in e if u in idx_of))
        if len(e_idx) >= 2:
            edges_idx.append((e_idx, fw))

    if not edges_idx:
        ord0 = tuple(nodes)
        return GaussianSweepResult(
            order=ord0,
            peak_cut_bits=0.0,
            total_work_bits=0.0,
            total_bit_rent=0.0,
            candidates=(ord0,),
            trials=trials,
            radius=radius,
            seed=seed,
        )

    scored: list[tuple[tuple[float, float, float], tuple[int, ...]]] = []
    for cand in orders:
        cand_idx = [idx_of[u] for u in cand]
        cost = _cut_profile_indexed(cand_idx, edges_idx, n)
        scored.append((cost, cand))

    scored.sort(key=lambda item: (item[0], item[1]))
    best_cost, best_order = scored[0]

    # Select up to `top_k` distinct undirected candidate orders for downstream verification
    top_candidates: list[tuple[int, ...]] = []
    seen_undir: set[tuple[int, ...]] = set()
    for _, cand in scored:
        rev = tuple(reversed(cand))
        canon = cand if cand <= rev else rev
        if canon not in seen_undir:
            seen_undir.add(canon)
            top_candidates.append(cand)
            if len(top_candidates) >= top_k:
                break

    return GaussianSweepResult(
        order=best_order,
        peak_cut_bits=best_cost[0],
        total_work_bits=best_cost[1],
        total_bit_rent=best_cost[2],
        candidates=tuple(top_candidates),
        trials=trials,
        radius=radius,
        seed=seed,
    )
