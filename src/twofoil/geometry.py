"""Fast variable-ordering heuristics and cut-profile scoring for frontier DP."""

from __future__ import annotations

import heapq
import math
from collections import deque
from collections.abc import Mapping, Sequence


def log2_sum_exp2(values: Sequence[float]) -> float:
    """Numerically stable log2(sum_t 2^{values[t]})."""
    if not values:
        return 0.0
    m = max(values)
    total = sum(2.0 ** (v - m) for v in values)
    return m + math.log2(total)


def _cut_profile(
    order: Sequence[int],
    edges: Sequence[tuple[Sequence[int] | set[int], float]],
) -> tuple[float, float, float]:
    """Compute (peak_cut_bits, total_work_bits, total_bit_rent) in O(n + sum |e|) time."""
    n = len(order)
    if n <= 1 or not edges:
        return 0.0, 0.0, 0.0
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
    cuts: list[float] = []
    for t in range(n - 1):
        cur += diff[t]
        b = cur if cur > 0.0 else 0.0
        cuts.append(b)
        if b > peak:
            peak = b
        rent += b
    work = log2_sum_exp2(cuts)
    return round(peak, 9), round(work, 9), round(rent, 9)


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
                cur_detached = active_deg[cand] <= 0.0 and comp_placed > 0
                cur_net = round(open_cost[cand] - close_gain[cand], 9)
                cur_neg_act = -round(active_deg[cand], 9)
                if (is_detached, net_d, neg_act) != (cur_detached, cur_net, cur_neg_act):
                    heapq.heappush(heap, (cur_detached, cur_net, cur_neg_act, w_node[cand], cand))
                    continue
                chosen = cand
                break

            if chosen == -1:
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


def cuthill_mckee_order(
    nodes: Sequence[int],
    hyperedges: Sequence[tuple[Sequence[int], float]],
    *,
    node_weights: Mapping[int, float] | None = None,
) -> tuple[int, ...]:
    """O((n + sum |e|) log n) Reverse Cuthill-McKee BFS-level bandwidth ordering.

    Sweeps each connected component by BFS distance layers from a pseudo-peripheral
    vertex, naturally cutting across the narrow dimension of rectangular grids and
    banded graphs without matrix factorizations.
    """
    n = len(nodes)
    if n <= 1:
        return tuple(nodes)

    idx_of = {u: i for i, u in enumerate(nodes)}
    w_node = [float(node_weights.get(u, 1.0)) if node_weights is not None else 1.0 for u in nodes]
    edges_idx: list[tuple[list[int], float]] = []
    inc: list[list[int]] = [[] for _ in range(n)]
    adj: list[set[int]] = [set() for _ in range(n)]
    open_cost = [0.0] * n
    for e, w in hyperedges:
        fw = float(w)
        if fw <= 0.0:
            continue
        e_idx = list(dict.fromkeys(idx_of[u] for u in e if u in idx_of))
        k = len(e_idx)
        if k < 2:
            continue
        eid = len(edges_idx)
        edges_idx.append((e_idx, fw))
        for u in e_idx:
            inc[u].append(eid)
            open_cost[u] += fw
        if k <= 16:
            for i in range(k):
                ui = e_idx[i]
                for j in range(i + 1, k):
                    vj = e_idx[j]
                    adj[ui].add(vj)
                    adj[vj].add(ui)
        else:
            for i in range(k - 1):
                ui, vj = e_idx[i], e_idx[i + 1]
                adj[ui].add(vj)
                adj[vj].add(ui)

    if not edges_idx:
        return tuple(nodes)

    deg = [len(adj[u]) for u in range(n)]
    components = _connected_components(n, edges_idx)
    order_idx: list[int] = []
    for comp in components:
        if len(comp) == 1:
            order_idx.append(comp[0])
            continue
        seed = _pseudo_peripheral_node(comp, inc, edges_idx, open_cost)
        visited = {seed}
        q = deque([seed])
        comp_ord: list[int] = []
        while q:
            u = q.popleft()
            comp_ord.append(u)
            nbrs = [v for v in adj[u] if v not in visited]
            nbrs.sort(key=lambda v: (deg[v], w_node[v], v))
            for v in nbrs:
                visited.add(v)
                q.append(v)
        order_idx.extend(reversed(comp_ord))
    return tuple(nodes[i] for i in order_idx)


def min_fill_order(
    nodes: Sequence[int],
    hyperedges: Sequence[tuple[Sequence[int], float]],
    *,
    node_weights: Mapping[int, float] | None = None,
    fill_node_limit: int = 400,
    fill_deg_cap: int = 24,
) -> tuple[int, ...]:
    """Min-Fill (small/medium n) / Min-Degree (large n) elimination ordering."""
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
