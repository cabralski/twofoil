"""Planar tensor geometry, sweep planners, and ATG bounds.

Implements:
- Exact 2D convex hull half-perimeter Delta(I) (ATG Section 1.1).
- Shared-index wire cost w(Y) and Gaussian cut integral (ATG Section 2).
- 2D geometric embedding & directional sweep planner for low-cut-width ordering.
- Two-error rank lower bound (ATG Section 2, Theorem 2.1).
- Logistic-matroid Monte Carlo capacity estimator for determinantal / exterior-
  power tensors (ATG Appendix B, Theorem B.1).
"""

from __future__ import annotations

import heapq
import math
import random
from collections import deque
from dataclasses import dataclass
from typing import Mapping, Sequence


Point2D = tuple[float, float]


def _dist2d(a: Point2D, b: Point2D) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def convex_hull_2d(points: Sequence[Point2D]) -> list[Point2D]:
    """Andrew's monotone chain 2D convex hull (counter-clockwise vertices)."""
    pts = sorted(set((float(x), float(y)) for x, y in points))
    if len(pts) <= 1:
        return pts

    def cross(o: Point2D, a: Point2D, b: Point2D) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[Point2D] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)

    upper: list[Point2D] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)

    return lower[:-1] + upper[:-1]


def half_perimeter(points: Sequence[Point2D]) -> float:
    """Exact half-perimeter Delta(I) of the convex hull of points in R^2.

    Matches ATG Section 1.1:
    - 0 for a single point
    - segment length for 2 points
    - 0.5 * perimeter(conv(I)) for >= 3 points
    """
    hull = convex_hull_2d(points)
    if len(hull) <= 1:
        return 0.0
    if len(hull) == 2:
        return _dist2d(hull[0], hull[1])
    perim = 0.0
    n = len(hull)
    for i in range(n):
        perim += _dist2d(hull[i], hull[(i + 1) % n])
    return 0.5 * perim


def shared_index_cost(
    supports: Sequence[Sequence[int]],
    sizes: Sequence[int],
    positions: Mapping[int, Point2D],
) -> float:
    """Compute w(Y) = sum_nu Delta(I_nu) * log2(d_nu) for shared indices in R^2."""
    total = 0.0
    for supp, d in zip(supports, sizes):
        if d <= 1 or len(supp) <= 1:
            continue
        pts = [positions[i] for i in supp if i in positions]
        if len(pts) >= 2:
            total += half_perimeter(pts) * math.log2(d)
    return total


def gaussian_cut_integral(
    supports: Sequence[Sequence[int]],
    sizes: Sequence[int],
    positions: Mapping[int, Point2D],
    *,
    trials: int = 2000,
    seed: int = 0,
) -> float:
    """Monte Carlo check of the ATG Section 2 Gaussian cut integral.

    Draws standard 2D Gaussian vectors g and averages
        sqrt(2*pi) / 2 * sum_nu (max_{x in I_nu} g.x - min_{x in I_nu} g.x) * log2(d_nu)
    which converges to `shared_index_cost`.
    """
    rng = random.Random(seed)
    acc = 0.0
    factor = math.sqrt(2.0 * math.pi) * 0.5
    active = [
        ([positions[i] for i in supp if i in positions], math.log2(d))
        for supp, d in zip(supports, sizes)
        if d > 1 and len(supp) > 1
    ]
    if not active:
        return 0.0
    for _ in range(trials):
        gx = rng.gauss(0.0, 1.0)
        gy = rng.gauss(0.0, 1.0)
        trial_sum = 0.0
        for pts, bits in active:
            projs = [gx * x + gy * y for x, y in pts]
            trial_sum += (max(projs) - min(projs)) * bits
        acc += factor * trial_sum
    return acc / trials


@dataclass(frozen=True)
class SweepLayout:
    """Result of 2D planar embedding and sweep-line ordering."""

    positions: dict[int, Point2D]
    sweep_angle: float
    order: tuple[int, ...]
    perimeter_cost: float
    peak_cut_bits: float


def embed_hypergraph_2d(
    nodes: Sequence[int],
    hyperedges: Sequence[tuple[Sequence[int], float]],
    *,
    steps: int = 60,
) -> dict[int, Point2D]:
    """Deterministic linear-time 2D spectral/centroid embedding for hypergraphs.

    Uses lazy star-expansion centroid relaxation with Gram-Schmidt
    orthogonalization against the constant vector and between axes, replacing
    O(n^2) pairwise repulsion with an O(n + sum |e|) spectral layout that
    scales to 10^4+ variables.
    """
    n = len(nodes)
    if n == 0:
        return {}
    if n == 1:
        return {nodes[0]: (0.0, 0.0)}

    idx_of = {u: i for i, u in enumerate(nodes)}
    # Deterministic circle initialization with mild higher-harmonic symmetry break
    xs: list[float] = []
    ys: list[float] = []
    two_pi_over_n = 2.0 * math.pi / n
    for i in range(n):
        theta = two_pi_over_n * i
        xs.append(math.cos(theta) + 0.1 * math.cos(2.0 * theta + 0.3))
        ys.append(math.sin(theta) + 0.1 * math.sin(3.0 * theta + 0.7))

    filtered_edges: list[tuple[list[int], float]] = []
    deg = [0.0] * n
    for edge, w in hyperedges:
        fw = float(w)
        if fw <= 0.0:
            continue
        e_idx = list(dict.fromkeys(idx_of[u] for u in edge if u in idx_of))
        if len(e_idx) >= 2:
            filtered_edges.append((e_idx, fw))
            for i in e_idx:
                deg[i] += fw

    if not filtered_edges:
        return {nodes[i]: (math.cos(two_pi_over_n * i), math.sin(two_pi_over_n * i)) for i in range(n)}

    # Adapt iteration cap for large hypergraphs to keep embedding in milliseconds
    if n > 2000:
        max_steps = min(steps, 20)
    elif n > 250:
        max_steps = min(steps, 35)
    else:
        max_steps = steps

    inv_n = 1.0 / n
    for step in range(max_steps):
        acc_x = [0.0] * n
        acc_y = [0.0] * n
        for e_idx, fw in filtered_edges:
            inv_k = 1.0 / len(e_idx)
            cx = 0.0
            cy = 0.0
            for i in e_idx:
                cx += xs[i]
                cy += ys[i]
            cx *= inv_k * fw
            cy *= inv_k * fw
            for i in e_idx:
                acc_x[i] += cx
                acc_y[i] += cy

        # Lazy random-walk smoothing: x_new = 0.5 * x + 0.5 * weighted_centroid
        new_x = [0.0] * n
        new_y = [0.0] * n
        for i in range(n):
            di = deg[i]
            if di > 0.0:
                new_x[i] = 0.5 * xs[i] + 0.5 * (acc_x[i] / di)
                new_y[i] = 0.5 * ys[i] + 0.5 * (acc_y[i] / di)
            else:
                new_x[i] = xs[i]
                new_y[i] = ys[i]

        # Gram-Schmidt orthogonalize new_x against 1, normalize RMS = 1
        mx = sum(new_x) * inv_n
        sq_x = 0.0
        for i in range(n):
            v = new_x[i] - mx
            new_x[i] = v
            sq_x += v * v
        rms_x = math.sqrt(sq_x * inv_n)
        if rms_x > 1e-12:
            inv_rx = 1.0 / rms_x
            for i in range(n):
                new_x[i] *= inv_rx

        # Gram-Schmidt orthogonalize new_y against 1 and new_x, normalize RMS = 1
        my = sum(new_y) * inv_n
        dot_xy = 0.0
        for i in range(n):
            v = new_y[i] - my
            new_y[i] = v
            dot_xy += v * new_x[i]
        proj = dot_xy * inv_n
        sq_y = 0.0
        for i in range(n):
            v = new_y[i] - proj * new_x[i]
            new_y[i] = v
            sq_y += v * v
        rms_y = math.sqrt(sq_y * inv_n)
        if rms_y > 1e-12:
            inv_ry = 1.0 / rms_y
            for i in range(n):
                new_y[i] *= inv_ry

        if step >= 8:
            max_delta = 0.0
            for i in range(n):
                dx = abs(new_x[i] - xs[i])
                dy = abs(new_y[i] - ys[i])
                if dx > max_delta:
                    max_delta = dx
                if dy > max_delta:
                    max_delta = dy
            xs, ys = new_x, new_y
            if max_delta < 1e-4:
                break
        else:
            xs, ys = new_x, new_y

    return {nodes[i]: (xs[i], ys[i]) for i in range(n)}


def _cut_profile_indexed(
    order_idx: Sequence[int],
    edges_idx: Sequence[tuple[Sequence[int], float]],
    n: int,
) -> tuple[float, float]:
    """O(n + sum |e|) exact cut profile along a dense-indexed linear order."""
    if n <= 1 or not edges_idx:
        return 0.0, 0.0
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
    for t in range(n - 1):
        cur += diff[t]
        if cur > peak:
            peak = cur
        rent += cur
    return peak, rent


def geometric_sweep_order(
    nodes: Sequence[int],
    hyperedges: Sequence[tuple[Sequence[int], float]],
    *,
    num_angles: int = 36,
) -> SweepLayout:
    """Embed hypergraph in R^2 and choose the sweep direction minimizing peak cut width."""
    positions = embed_hypergraph_2d(nodes, hyperedges)
    n = len(nodes)
    if n <= 1:
        return SweepLayout(positions, 0.0, tuple(nodes), 0.0, 0.0)

    idx_of = {u: i for i, u in enumerate(nodes)}
    px = [positions[u][0] for u in nodes]
    py = [positions[u][1] for u in nodes]

    edges_idx: list[tuple[list[int], float]] = []
    perim_cost = 0.0
    for e, w in hyperedges:
        fw = float(w)
        if fw <= 0.0:
            continue
        e_idx = list(dict.fromkeys(idx_of[u] for u in e if u in idx_of))
        if len(e_idx) >= 2:
            edges_idx.append((e_idx, fw))
            pts = [(px[i], py[i]) for i in e_idx]
            perim_cost += half_perimeter(pts) * fw

    if not edges_idx:
        return SweepLayout(positions, 0.0, tuple(nodes), 0.0, 0.0)

    eff_angles = num_angles if (num_angles != 36 or n <= 1500) else 12
    idxs = list(range(n))
    best_peak = float("inf")
    best_rent = float("inf")
    best_angle = 0.0
    best_order_idx: list[int] = idxs

    for k in range(eff_angles):
        theta = math.pi * k / eff_angles
        gx, gy = math.cos(theta), math.sin(theta)
        proj = [gx * px[i] + gy * py[i] for i in range(n)]
        ordered_idx = sorted(idxs, key=lambda i: (proj[i], nodes[i]))
        peak, rent = _cut_profile_indexed(ordered_idx, edges_idx, n)
        if (peak, rent) < (best_peak, best_rent):
            best_peak = peak
            best_rent = rent
            best_angle = theta
            best_order_idx = ordered_idx

    return SweepLayout(
        positions=positions,
        sweep_angle=best_angle,
        order=tuple(nodes[i] for i in best_order_idx),
        perimeter_cost=perim_cost,
        peak_cut_bits=best_peak,
    )


def _cut_profile(
    order: Sequence[int],
    edges: Sequence[tuple[Sequence[int] | set[int], float]],
) -> tuple[float, float]:
    """Compute (peak_cut_bits, total_memory_rent_bits) in O(n + sum |e|) time."""
    n = len(order)
    if n <= 1 or not edges:
        return 0.0, 0.0
    pos_idx = {u: i for i, u in enumerate(order)}
    diff = [0.0] * n
    for e, w in edges:
        lo = n
        hi = -1
        for u in e:
            p = pos_idx.get(u)
            if p is not None:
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
    for t in range(n - 1):
        cur += diff[t]
        if cur > peak:
            peak = cur
        rent += cur
    return peak, rent


def _connected_components(
    n: int,
    edges_idx: Sequence[tuple[list[int], float]],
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


def _pseudo_peripheral_node(
    comp: Sequence[int],
    inc: Sequence[Sequence[int]],
    edges_idx: Sequence[tuple[list[int], float]],
    init_cost: Sequence[float],
) -> int:
    """Find a peripheral low-degree vertex in a connected component via 2-step BFS."""
    seed = min(comp, key=lambda u: (init_cost[u], len(inc[u]), u))
    for _ in range(2):
        dist: dict[int, int] = {seed: 0}
        seen_e: set[int] = set()
        queue = deque([seed])
        farthest = seed
        max_d = 0
        while queue:
            u = queue.popleft()
            du = dist[u]
            if du > max_d or (du == max_d and (init_cost[u], u) < (init_cost[farthest], farthest)):
                max_d = du
                farthest = u
            for eid in inc[u]:
                if eid in seen_e:
                    continue
                seen_e.add(eid)
                for v in edges_idx[eid][0]:
                    if v not in dist:
                        dist[v] = du + 1
                        queue.append(v)
        if farthest == seed:
            break
        seed = farthest
    return seed


def greedy_frontier_order(
    nodes: Sequence[int],
    hyperedges: Sequence[tuple[Sequence[int], float]],
    *,
    node_weights: Mapping[int, float] | None = None,
    start: int | None = None,
) -> tuple[int, ...]:
    """Scalable O((n + sum |e|) log n) greedy minimum-frontier-increase ordering.

    Decomposes into connected components so independent subgraphs never overlap
    on the frontier, and at each step picks the frontier-adjacent vertex that
    minimizes net cut-width increase (newly opened edge weight minus closed).
    """
    n = len(nodes)
    if n <= 1:
        return tuple(nodes)

    idx_of = {u: i for i, u in enumerate(nodes)}
    w_node = [float(node_weights.get(u, 1.0)) if node_weights is not None else 1.0 for u in nodes]
    edges_idx: list[tuple[list[int], float]] = []
    inc: list[list[int]] = [[] for _ in range(n)]
    open_cost = [0.0] * n
    for e, w in hyperedges:
        fw = float(w)
        if fw <= 0.0:
            continue
        e_idx = list(dict.fromkeys(idx_of[u] for u in e if u in idx_of))
        if len(e_idx) >= 2:
            eid = len(edges_idx)
            edges_idx.append((e_idx, fw))
            for u in e_idx:
                inc[u].append(eid)
                open_cost[u] += fw

    if not edges_idx:
        return tuple(nodes)

    rem = [len(e_idx) for e_idx, _ in edges_idx]
    edge_active = [False] * len(edges_idx)
    xor_rem = [0] * len(edges_idx)
    for eid, (e_idx, _) in enumerate(edges_idx):
        x = 0
        for u in e_idx:
            x ^= u
        xor_rem[eid] = x

    close_gain = [0.0] * n
    active_deg = [0.0] * n
    placed = [False] * n
    start_idx = idx_of.get(start) if start is not None else None

    components = _connected_components(n, edges_idx)
    order_idx: list[int] = []

    for comp in components:
        if len(comp) == 1:
            u = comp[0]
            placed[u] = True
            order_idx.append(u)
            continue

        comp_set = set(comp)
        if start_idx is not None and start_idx in comp_set:
            seed = start_idx
        else:
            seed = _pseudo_peripheral_node(comp, inc, edges_idx, open_cost)

        heap: list[tuple[bool, float, float, float, int]] = []
        heapq.heappush(heap, (False, open_cost[seed], 0.0, w_node[seed], seed))
        comp_placed = 0
        comp_size = len(comp)

        while comp_placed < comp_size:
            chosen = -1
            while heap:
                is_detached, net_d, neg_act, _, cand = heapq.heappop(heap)
                if placed[cand]:
                    continue
                # Verify heap entry is still fresh (lazy deletion)
                cur_detached = active_deg[cand] <= 0.0 and comp_placed > 0
                cur_net = round(open_cost[cand] - close_gain[cand], 9)
                cur_neg_act = -round(active_deg[cand], 9)
                if (is_detached, net_d, neg_act) != (cur_detached, cur_net, cur_neg_act):
                    heapq.heappush(heap, (cur_detached, cur_net, cur_neg_act, w_node[cand], cand))
                    continue
                chosen = cand
                break

            if chosen == -1:
                # Fallback if floating-point drift left any unpushed vertex
                for u in comp:
                    if not placed[u]:
                        chosen = u
                        break

            placed[chosen] = True
            order_idx.append(chosen)
            comp_placed += 1

            touched: set[int] = set()
            for eid in inc[chosen]:
                e_idx, fw = edges_idx[eid]
                xor_rem[eid] ^= chosen
                rem[eid] -= 1
                r = rem[eid]
                if not edge_active[eid]:
                    edge_active[eid] = True
                    if r == 1:
                        last_v = xor_rem[eid]
                        open_cost[last_v] -= fw
                        active_deg[last_v] += fw
                        close_gain[last_v] += fw
                        touched.add(last_v)
                    elif r > 1:
                        for v in e_idx:
                            if not placed[v]:
                                open_cost[v] -= fw
                                active_deg[v] += fw
                                touched.add(v)
                elif r == 1:
                    last_v = xor_rem[eid]
                    close_gain[last_v] += fw
                    touched.add(last_v)

            for v in touched:
                if not placed[v]:
                    heapq.heappush(
                        heap,
                        (
                            active_deg[v] <= 0.0,
                            round(open_cost[v] - close_gain[v], 9),
                            -round(active_deg[v], 9),
                            w_node[v],
                            v,
                        ),
                    )

    return tuple(nodes[i] for i in order_idx)


def min_fill_order(
    nodes: Sequence[int],
    hyperedges: Sequence[tuple[Sequence[int], float]],
    *,
    node_weights: Mapping[int, float] | None = None,
    fill_node_limit: int = 400,
    fill_deg_cap: int = 24,
) -> tuple[int, ...]:
    """Min-Fill (small/medium n) / Min-Degree (large n) elimination ordering.

    Builds the primal interaction graph (connecting hyperedges with |e| <= 16
    as cliques and wider hyperedges as paths to avoid quadratic blowup) and
    eliminates vertices using a lazy priority queue.
    """
    n = len(nodes)
    if n <= 1:
        return tuple(nodes)

    idx_of = {u: i for i, u in enumerate(nodes)}
    w_node = [float(node_weights.get(u, 1.0)) if node_weights is not None else 1.0 for u in nodes]
    adj: list[set[int]] = [set() for _ in range(n)]

    for e, w in hyperedges:
        if float(w) <= 0.0:
            continue
        e_idx = list(dict.fromkeys(idx_of[u] for u in e if u in idx_of))
        k = len(e_idx)
        if k < 2:
            continue
        if k <= 16:
            for i in range(k):
                ui = e_idx[i]
                aui = adj[ui]
                for j in range(i + 1, k):
                    vj = e_idx[j]
                    aui.add(vj)
                    adj[vj].add(ui)
        else:
            for i in range(k - 1):
                ui = e_idx[i]
                vj = e_idx[i + 1]
                adj[ui].add(vj)
                adj[vj].add(ui)

    use_fill = n <= fill_node_limit
    deg_w = [sum(w_node[v] for v in adj[u]) for u in range(n)]
    eliminated = [False] * n
    version = [0] * n

    def _fill_score(u: int) -> int:
        nbrs = adj[u]
        d = len(nbrs)
        if d <= 1:
            return 0
        if d > fill_deg_cap:
            return d * (d - 1) // 2
        nbr_list = list(nbrs)
        fill = 0
        for i in range(d):
            a = nbr_list[i]
            adj_a = adj[a]
            for j in range(i + 1, d):
                if nbr_list[j] not in adj_a:
                    fill += 1
        return fill

    heap: list[tuple[int, float, int, int]] = []
    if use_fill:
        for u in range(n):
            heapq.heappush(heap, (_fill_score(u), round(deg_w[u], 9), u, 0))
    else:
        for u in range(n):
            heapq.heappush(heap, (len(adj[u]), round(deg_w[u], 9), u, 0))

    order_idx: list[int] = []
    max_clique_fill = fill_deg_cap if use_fill else 12

    while len(order_idx) < n:
        _, _, u, ver = heapq.heappop(heap)
        if eliminated[u] or ver != version[u]:
            continue
        eliminated[u] = True
        order_idx.append(u)

        nbrs = list(adj[u])
        adj[u].clear()
        wu = w_node[u]
        for v in nbrs:
            adj[v].discard(u)
            deg_w[v] -= wu

        # Add fill-in edges among neighbors (bounded to stay fast on dense graphs)
        d = len(nbrs)
        added_pairs: list[tuple[int, int]] = []
        if 2 <= d <= max_clique_fill:
            for i in range(d):
                a = nbrs[i]
                adj_a = adj[a]
                wa = w_node[a]
                for j in range(i + 1, d):
                    b = nbrs[j]
                    if b not in adj_a:
                        adj_a.add(b)
                        adj[b].add(a)
                        deg_w[a] += w_node[b]
                        deg_w[b] += wa
                        added_pairs.append((a, b))

        to_update = set(nbrs)
        if use_fill and added_pairs and d <= 12:
            for a, b in added_pairs:
                # Common neighbors of (a, b) see their fill count decrease by 1
                small, big = (adj[a], adj[b]) if len(adj[a]) <= len(adj[b]) else (adj[b], adj[a])
                for c in small:
                    if c in big:
                        to_update.add(c)

        for v in to_update:
            if not eliminated[v]:
                version[v] += 1
                score = _fill_score(v) if use_fill else len(adj[v])
                heapq.heappush(heap, (score, round(deg_w[v], 9), v, version[v]))

    return tuple(nodes[i] for i in order_idx)


def rank_lower_bound(
    cut_rank: float,
    eps: float,
    *,
    frac_bits: int = 0,
    mod_bits: int = 64,
) -> float:
    """Exact two-error flattening rank lower bound (ATG Section 2, Theorem 2.1).

    For a shared-index product Y with cut rank `r`, and any approximation
        Y = Z + G + E
    where:
      - Z has entries in 2^(-frac_bits) * Z (fixed-point precision b),
      - G has entries in 2^(mod_bits) * Z (modular / wrap-around error q),
      - ||E||_F <= eps * ||Y||_F (relative Frobenius error, 0 <= eps < 1),

    returns the guaranteed lower bound on rank(Z) across the cut:
        R >= (1 - eps^2) * r * (q - log2(1 + eps / sqrt(1 - eps^2))) / (q + b)
    """
    if not (0.0 <= eps < 1.0):
        raise ValueError(f"eps must satisfy 0 <= eps < 1, got {eps}")
    if frac_bits < 0 or mod_bits < 1:
        raise ValueError("frac_bits must be >= 0 and mod_bits >= 1")
    penalty = math.log2(1.0 + eps / math.sqrt(1.0 - eps * eps))
    numer = mod_bits - penalty
    if numer <= 0.0:
        return 0.0
    return (1.0 - eps * eps) * cut_rank * (numer / (mod_bits + frac_bits))


def _sample_isotropic_logistic(dim: int, rng: random.Random, terms: int = 40) -> list[float]:
    """Sample a rotationally invariant vector Z in R^dim with logistic 1D marginals.

    Uses the exact normal scale-mixture identity for the standard logistic law:
        phi(t) = pi*t / sinh(pi*t) = prod_{k>=1} 1 / (1 + t^2 / k^2)
    so Z = sqrt(W) * G where G ~ N(0, I_dim) and W = sum_{k>=1} 2 * Exp(1) / k^2.
    For every unit vector v, Pr(Z . v > u) = (1 + exp(u))^(-1).
    """
    if dim == 0:
        return []
    if dim == 1:
        u = rng.random()
        u = min(max(u, 1e-15), 1.0 - 1e-15)
        return [math.log(u / (1.0 - u))]
    # Sum first `terms` exact exponential components + tail mean 2 / terms
    w = 2.0 / terms
    for k in range(1, terms + 1):
        w += 2.0 * rng.expovariate(1.0) / (k * k)
    s = math.sqrt(w)
    return [s * rng.gauss(0.0, 1.0) for _ in range(dim)]


def _is_linearly_independent(basis: list[list[float]], cand: Sequence[float], tol: float = 1e-9) -> list[float] | None:
    """Modified Gram-Schmidt check; returns normalized residual vector if independent."""
    v = [float(x) for x in cand]
    for b in basis:
        dot = sum(vi * bi for vi, bi in zip(v, b))
        v = [vi - dot * bi for vi, bi in zip(v, b)]
    norm = math.sqrt(sum(vi * vi for vi in v))
    if norm <= tol:
        return None
    return [vi / norm for vi in v]


def matroid_capacity(
    vectors: Sequence[Sequence[float]],
    points: Sequence[Sequence[float]],
    *,
    scores: Sequence[float] | None = None,
    trials: int = 2000,
    seed: int = 0,
    base2: bool = True,
) -> float:
    """Monte Carlo estimator for scored exterior-power capacity (ATG Appendix B, Theorem B.1).

    Computes
        F = E_Z [ max_{B a column basis} sum_{i in B} (t_i + x_i . Z) ]
    where Z is isotropic with logistic 1D marginals Pr(Z . v > u) = (1 + e^u)^(-1).
    Uses greedy max-weight matroid basis selection at each trial.

    If `base2=True`, returns the value in bits (dividing by ln 2, matching H).
    """
    if len(vectors) != len(points) or not vectors:
        raise ValueError("vectors and points must be non-empty and have equal length")
    s = len(vectors)
    dim = len(points[0])
    sc = [0.0] * s if scores is None else [float(t) for t in scores]
    if base2:
        ln2 = math.log(2.0)
        sc = [t * ln2 for t in sc]

    rng = random.Random(seed)
    acc = 0.0
    for _ in range(trials):
        z = _sample_isotropic_logistic(dim, rng)
        weights = [
            (sc[i] + sum(points[i][d] * z[d] for d in range(dim)), i)
            for i in range(s)
        ]
        weights.sort(key=lambda pair: pair[0], reverse=True)
        basis: list[list[float]] = []
        total = 0.0
        for w_val, idx in weights:
            ortho = _is_linearly_independent(basis, vectors[idx])
            if ortho is not None:
                basis.append(ortho)
                total += w_val
        acc += total
    est = acc / trials
    return est / math.log(2.0) if base2 else est
