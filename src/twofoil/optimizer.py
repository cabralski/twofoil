"""ArcTN-inspired time-budgeted linear-order optimizer.

Inspired by ArcTN (arXiv:2610.31554), optimizes linear variable/contraction
orders over bit-weighted hypergraphs using the O(L + n) difference-array
cut/work scorer ``(peak_cut_bits, total_work_bits, total_bit_rent)``:

- Randomized greedy frontier-increase construction (diverse starting orders)
- O(deg)-incremental adjacent swaps, bottleneck vertex relocation, and block
  reversals (local refinement)
- Exact small-window permutation optimization via two-pass Held-Karp subset DP
- Simulated annealing and parallel tempering with adaptive stopping
- Time-budgeted ``"light"`` and ``"heavy"`` tiers (``planning_budget_ms``)
"""

from __future__ import annotations

import heapq
import math
import random
import time
from dataclasses import dataclass
from typing import Literal, Mapping, Sequence

from twofoil.gaussian import (
    _connected_components_indexed,
    _log2_sum_exp2,
    gaussian_sweep_orders,
)


CostTuple = tuple[float, float, float]


@dataclass(frozen=True)
class OptimizationResult:
    """Result of time-budgeted linear-order optimization."""

    order: tuple[int, ...]
    peak_cut_bits: float
    total_work_bits: float
    total_bit_rent: float
    candidates: tuple[tuple[int, ...], ...]
    evaluations: int
    elapsed_s: float
    tier: str
    stopped_early: bool


def _prepare_indexed(
    nodes: Sequence[int],
    hyperedges: Sequence[tuple[Sequence[int], float]],
) -> tuple[dict[int, int], list[tuple[tuple[int, ...], float]], list[list[int]]]:
    n = len(nodes)
    idx_of = {u: i for i, u in enumerate(nodes)}
    edges_idx: list[tuple[tuple[int, ...], float]] = []
    inc: list[list[int]] = [[] for _ in range(n)]
    for e, w in hyperedges:
        fw = float(w)
        if fw <= 0.0:
            continue
        e_idx = tuple(dict.fromkeys(idx_of[u] for u in e if u in idx_of))
        if len(e_idx) >= 2:
            eid = len(edges_idx)
            edges_idx.append((e_idx, fw))
            for u in e_idx:
                inc[u].append(eid)
    return idx_of, edges_idx, inc


def _score_and_cuts(
    order_idx: Sequence[int],
    edges_idx: Sequence[tuple[Sequence[int], float]],
    n: int,
) -> tuple[CostTuple, list[float]]:
    """O(L + n) exact difference-array cut/work scorer returning (cost, cuts)."""
    if n <= 1 or not edges_idx:
        return (0.0, 0.0, 0.0), [0.0] * max(0, n - 1)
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
    cuts = [0.0] * (n - 1)
    for t in range(n - 1):
        cur += diff[t]
        b = cur if cur > 0.0 else 0.0
        cuts[t] = b
        if b > peak:
            peak = b
        rent += b
    work = _log2_sum_exp2(cuts)
    return (round(peak, 9), round(work, 9), round(rent, 9)), cuts


def _cost_from_cuts(cuts: Sequence[float]) -> CostTuple:
    if not cuts:
        return (0.0, 0.0, 0.0)
    peak = max(cuts)
    work = _log2_sum_exp2(cuts)
    rent = math.fsum(cuts)
    return (round(peak, 9), round(work, 9), round(rent, 9))


def _score_vertex_and_cuts(
    order_idx: Sequence[int],
    edges_idx: Sequence[tuple[Sequence[int], float]],
    w_node: Sequence[float],
    n: int,
) -> tuple[CostTuple, list[float]]:
    """O(L + n) exact live-variable (vertex-frontier) cut/work scorer.

    Vertex ``u`` enters the frontier at ``pos[u]`` and stays live until the
    last position among all hyperedges incident to ``u`` closes. Unlike the
    symmetric hyperedge cut, vertex-frontier width is direction-sensitive and
    directly models choice-variable pathwidth on irregular factor graphs (e.g.
    random 3-SAT).
    """
    if n <= 1 or not edges_idx:
        return (0.0, 0.0, 0.0), [0.0] * max(0, n)
    pos = [0] * n
    for rank, u in enumerate(order_idx):
        pos[u] = rank
    last_pos = list(pos)
    for e_idx, _ in edges_idx:
        hi = -1
        for u in e_idx:
            p = pos[u]
            if p > hi:
                hi = p
        for u in e_idx:
            if hi > last_pos[u]:
                last_pos[u] = hi
    diff = [0.0] * (n + 1)
    for u in range(n):
        b = w_node[u]
        diff[pos[u]] += b
        diff[last_pos[u] + 1] -= b
    cur = 0.0
    peak = 0.0
    rent = 0.0
    cuts = [0.0] * n
    for t in range(n):
        cur += diff[t]
        b = cur if cur > 0.0 else 0.0
        cuts[t] = b
        if b > peak:
            peak = b
        rent += b
    work = _log2_sum_exp2(cuts)
    return (round(peak, 9), round(work, 9), round(rent, 9)), cuts


def _scalar_energy(cost: CostTuple, n: int) -> float:
    """Smooth scalar energy aligned with lexicographic (peak, work, rent)."""
    scale_rent = 0.05 / max(1, n - 1)
    return 4.0 * cost[0] + cost[1] + scale_rent * cost[2]


def _adjacent_swap_delta(
    i: int,
    u: int,
    v: int,
    pos: Sequence[int],
    edges_idx: Sequence[tuple[Sequence[int], float]],
    inc: Sequence[Sequence[int]],
) -> float:
    """Exact change in cuts[i] when swapping order[i]=u with order[i+1]=v.

    Swapping adjacent vertices only affects cut ``i``; every other cut is
    invariant, so delta < 0 strictly improves work and rent without ever
    increasing peak cut width.
    """
    ip1 = i + 1
    delta = 0.0
    for eid in inc[u]:
        e_idx, fw = edges_idx[eid]
        has_left = False
        has_right = False
        has_v = False
        for x in e_idx:
            px = pos[x]
            if px == i:
                continue
            if px == ip1:
                has_v = True
                break
            if px < i:
                has_left = True
            else:
                has_right = True
        if not has_v:
            if not has_left:
                delta -= fw
            elif not has_right:
                delta += fw

    for eid in inc[v]:
        e_idx, fw = edges_idx[eid]
        has_left = False
        has_right = False
        has_u = False
        for x in e_idx:
            px = pos[x]
            if px == ip1:
                continue
            if px == i:
                has_u = True
                break
            if px < i:
                has_left = True
            else:
                has_right = True
        if not has_u:
            if not has_right:
                delta -= fw
            elif not has_left:
                delta += fw
    return delta


def _adjacent_swap_polish_indexed(
    order_idx: list[int],
    edges_idx: Sequence[tuple[Sequence[int], float]],
    inc: Sequence[Sequence[int]],
    n: int,
    *,
    max_passes: int = 8,
    deadline: float | None = None,
) -> tuple[list[int], CostTuple, list[float], int]:
    """O(L)-per-pass exact adjacent-swap hill climber."""
    cur = list(order_idx)
    cost, cuts = _score_and_cuts(cur, edges_idx, n)
    if n <= 2 or not edges_idx:
        return cur, cost, cuts, 1

    pos = [0] * n
    for r, u in enumerate(cur):
        pos[u] = r

    evals = 1
    for p_idx in range(max_passes):
        if deadline is not None and time.perf_counter() >= deadline:
            break
        improved = False
        indices = range(n - 1) if (p_idx % 2 == 0) else range(n - 2, -1, -1)
        for i in indices:
            u = cur[i]
            v = cur[i + 1]
            delta = _adjacent_swap_delta(i, u, v, pos, edges_idx, inc)
            evals += 1
            if delta < -1e-9:
                cur[i], cur[i + 1] = v, u
                pos[u] = i + 1
                pos[v] = i
                nv = cuts[i] + delta
                cuts[i] = nv if nv > 0.0 else 0.0
                improved = True
        if not improved:
            break

    cost = _cost_from_cuts(cuts)
    return cur, cost, cuts, evals


def _optimize_window_held_karp(
    cur: list[int],
    pos: list[int],
    cuts: list[float],
    edges_idx: Sequence[tuple[Sequence[int], float]],
    inc: Sequence[Sequence[int]],
    start: int,
    k: int,
) -> bool:
    """Two-pass Held-Karp exact permutation optimizer on cur[start : start + k].

    Permuting vertices inside ``[start, start + k - 1]`` leaves every cut
    outside ``[start, start + k - 2]`` invariant.
    - Pass 1 finds the exact minimum achievable peak cut over all ``k!``
      permutations in O(k * 2^k) time.
    - Pass 2 minimizes the exact additive ``(sum 2^{c - shift}, sum c)``
      objective among all permutations achieving that optimal peak.

    Returns ``True`` iff the window was strictly improved and updated in place.
    """
    end = start + k  # exclusive
    window_verts = cur[start:end]
    win_bit = {u: (1 << j) for j, u in enumerate(window_verts)}

    # External peak across cuts outside [start, start + k - 2]
    ext_peak = 0.0
    for t in range(start):
        if cuts[t] > ext_peak:
            ext_peak = cuts[t]
    for t in range(end - 1, len(cuts)):
        if cuts[t] > ext_peak:
            ext_peak = cuts[t]

    # Collect hyperedges incident to any vertex in the window
    touched_eids: set[int] = set()
    for u in window_verts:
        touched_eids.update(inc[u])

    # Classify touched edges into left-anchored, right-anchored, internal, or spanning.
    # Base cut (spanning edges crossing the entire window) is derived in O(|touched|)
    # from cuts[start - 1] so we never scan the whole graph.
    base_cross = cuts[start - 1] if start > 0 else 0.0
    left_edges: list[tuple[int, float]] = []
    right_edges: list[tuple[int, float]] = []
    int_edges: list[tuple[int, float]] = []

    for eid in touched_eids:
        e_idx, fw = edges_idx[eid]
        has_left = False
        has_right = False
        mask = 0
        for x in e_idx:
            px = pos[x]
            if px < start:
                has_left = True
            elif px >= end:
                has_right = True
            else:
                mask |= win_bit[x]
        if has_left and has_right:
            # Already counted in cuts[start - 1] and crosses every internal cut.
            continue
        if has_left:
            base_cross -= fw
            left_edges.append((mask, fw))
        elif has_right:
            right_edges.append((mask, fw))
        elif mask & (mask - 1):
            # Strictly internal edge with >= 2 vertices in the window
            int_edges.append((mask, fw))

    if base_cross < 0.0:
        base_cross = 0.0

    # Current window score for strict-improvement comparison
    cur_win_cuts = cuts[start : end - 1]
    cur_peak = max(ext_peak, max(cur_win_cuts)) if cur_win_cuts else ext_peak

    num_states = 1 << k
    full_mask = num_states - 1
    cut_of = [0.0] * num_states

    # Compute exact cut width C(S) for each proper non-empty subset S of the window
    for s in range(1, full_mask):
        comp = full_mask ^ s
        c = base_cross
        for m, fw in left_edges:
            if m & comp:
                c += fw
        for m, fw in right_edges:
            if m & s:
                c += fw
        for m, fw in int_edges:
            if (m & s) and (m & comp):
                c += fw
        cut_of[s] = c if c > 0.0 else 0.0

    # Pass 1: Exact minimum peak cut via Held-Karp subset DP
    inf = float("inf")
    dp_peak = [inf] * num_states
    dp_peak[0] = ext_peak
    for s in range(1, full_mask):
        cs = cut_of[s]
        best_prev = inf
        bits = s
        while bits:
            lsb = bits & -bits
            prev_p = dp_peak[s ^ lsb]
            if prev_p < best_prev:
                best_prev = prev_p
            bits ^= lsb
        dp_peak[s] = cs if cs > best_prev else best_prev

    opt_peak = inf
    for j in range(k):
        prev_p = dp_peak[full_mask ^ (1 << j)]
        if prev_p < opt_peak:
            opt_peak = prev_p

    if opt_peak > cur_peak + 1e-9:
        return False

    # Pass 2: Exact minimum (exp_work, rent) among all permutations with cut <= opt_peak
    peak_cap = opt_peak + 1e-9
    shift = opt_peak
    dp_work = [inf] * num_states
    dp_rent = [inf] * num_states
    parent = [-1] * num_states
    dp_work[0] = 0.0
    dp_rent[0] = 0.0

    for s in range(1, full_mask):
        cs = cut_of[s]
        if cs > peak_cap:
            continue
        best_w = inf
        best_r = inf
        best_j = -1
        bits = s
        while bits:
            lsb = bits & -bits
            prev = s ^ lsb
            pw = dp_work[prev]
            if pw < best_w - 1e-12 or (abs(pw - best_w) <= 1e-12 and dp_rent[prev] < best_r - 1e-12):
                best_w = pw
                best_r = dp_rent[prev]
                best_j = lsb.bit_length() - 1
            bits ^= lsb
        if best_j != -1:
            dp_work[s] = best_w + (2.0 ** (cs - shift))
            dp_rent[s] = best_r + cs
            parent[s] = best_j

    best_w = inf
    best_r = inf
    last_j = -1
    for j in range(k):
        prev = full_mask ^ (1 << j)
        pw = dp_work[prev]
        if pw < best_w - 1e-12 or (abs(pw - best_w) <= 1e-12 and dp_rent[prev] < best_r - 1e-12):
            best_w = pw
            best_r = dp_rent[prev]
            last_j = j

    if last_j == -1:
        return False

    # Compare against current window's exact (peak, exp_work, rent)
    cur_work = math.fsum(2.0 ** (c - shift) for c in cur_win_cuts)
    cur_rent = math.fsum(cur_win_cuts)
    improved = False
    if opt_peak < cur_peak - 1e-9:
        improved = True
    elif abs(opt_peak - cur_peak) <= 1e-9:
        if best_w < cur_work - 1e-9:
            improved = True
        elif abs(best_w - cur_work) <= 1e-9 and best_r < cur_rent - 1e-9:
            improved = True

    if not improved:
        return False

    # Reconstruct optimal window permutation
    new_seq = [0] * k
    mask = full_mask
    j = last_j
    for slot in range(k - 1, -1, -1):
        new_seq[slot] = window_verts[j]
        mask ^= 1 << j
        if slot > 0:
            j = parent[mask]

    # Apply in place and update pos + internal cuts in O(k)
    prefix_mask = 0
    for slot in range(k):
        u = new_seq[slot]
        cur[start + slot] = u
        pos[u] = start + slot
        if slot < k - 1:
            prefix_mask |= win_bit[u]
            cuts[start + slot] = cut_of[prefix_mask]
    return True


def exact_window_optimize(
    order: Sequence[int],
    hyperedges: Sequence[tuple[Sequence[int], float]],
    *,
    window_size: int = 6,
    stride: int = 2,
    max_passes: int = 3,
    focus_peaks_only: bool = False,
    deadline: float | None = None,
) -> tuple[int, ...]:
    """Optimize contiguous subsequences exactly via two-pass Held-Karp subset DP.

    Every window of length ``window_size`` (clamped to ``2..10``) is replaced
    by its provably optimal permutation under ``(peak, work, rent)``.
    """
    if type(window_size) is not int or not (2 <= window_size <= 10):
        raise ValueError("window_size must be an integer between 2 and 10")
    if type(stride) is not int or stride < 1:
        raise ValueError("stride must be a positive integer")
    n = len(order)
    if n <= 2 or not hyperedges:
        return tuple(order)

    _, edges_idx, inc = _prepare_indexed(order, hyperedges)
    if not edges_idx:
        return tuple(order)

    k = min(window_size, n)
    cur = list(range(n))
    _, cuts = _score_and_cuts(cur, edges_idx, n)
    pos = list(range(n))

    for _ in range(max_passes):
        if deadline is not None and time.perf_counter() >= deadline:
            break
        improved = False
        if focus_peaks_only and n > k:
            peak = max(cuts) if cuts else 0.0
            starts_set: set[int] = set()
            for t, c in enumerate(cuts):
                if c >= peak - 1e-9:
                    s0 = max(0, min(n - k, t - k // 2))
                    starts_set.add(s0)
                    if s0 + 1 <= n - k:
                        starts_set.add(s0 + 1)
                    if s0 - 1 >= 0:
                        starts_set.add(s0 - 1)
            starts = sorted(starts_set)[:24]
        else:
            starts = list(range(0, n - k + 1, stride))
            if starts[-1] != n - k:
                starts.append(n - k)

        for st in starts:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            if _optimize_window_held_karp(cur, pos, cuts, edges_idx, inc, st, k):
                improved = True
        if not improved:
            break

    return tuple(order[i] for i in cur)


def _randomized_greedy_component(
    comp: Sequence[int],
    comp_edges: Sequence[tuple[tuple[int, ...], float]],
    w_node: Sequence[float],
    n: int,
    rng: random.Random,
    *,
    pool_size: int = 4,
    temperature: float = 0.75,
) -> list[int]:
    """Randomized minimum-frontier-increase greedy construction on one component."""
    m = len(comp)
    if m <= 1:
        return list(comp)

    local_map = {u: i for i, u in enumerate(comp)}
    l_edges: list[tuple[tuple[int, ...], float]] = []
    inc: list[list[int]] = [[] for _ in range(m)]
    open_cost = [0.0] * m
    for e_idx, fw in comp_edges:
        le = tuple(local_map[u] for u in e_idx)
        eid = len(l_edges)
        l_edges.append((le, fw))
        for u in le:
            inc[u].append(eid)
            open_cost[u] += fw

    rem = [len(le) for le, _ in l_edges]
    edge_active = [False] * len(l_edges)
    xor_rem = [0] * len(l_edges)
    for eid, (le, _) in enumerate(l_edges):
        x = 0
        for u in le:
            x ^= u
        xor_rem[eid] = x

    close_gain = [0.0] * m
    active_deg = [0.0] * m
    placed = [False] * m

    # Pick a diverse low-open-cost or random starting vertex
    ranked_starts = sorted(range(m), key=lambda i: (open_cost[i], len(inc[i]), i))
    k_start = min(m, max(4, m // 4))
    seed = rng.choice(ranked_starts[:k_start])

    heap: list[tuple[bool, float, float, float, int]] = []
    heapq.heappush(heap, (False, open_cost[seed], 0.0, w_node[comp[seed]], seed))
    order_local: list[int] = []
    inv_temp = 1.0 / max(temperature, 1e-6)

    while len(order_local) < m:
        fresh_pool: list[tuple[bool, float, float, float, int]] = []
        while heap and len(fresh_pool) < pool_size:
            entry = heapq.heappop(heap)
            is_det, net_d, neg_act, _, cand = entry
            if placed[cand]:
                continue
            cur_det = active_deg[cand] <= 0.0 and bool(order_local)
            cur_net = round(open_cost[cand] - close_gain[cand], 9)
            cur_neg_act = -round(active_deg[cand], 9)
            if (is_det, net_d, neg_act) != (cur_det, cur_net, cur_neg_act):
                heapq.heappush(heap, (cur_det, cur_net, cur_neg_act, w_node[comp[cand]], cand))
                continue
            fresh_pool.append(entry)

        if not fresh_pool:
            for u in range(m):
                if not placed[u]:
                    chosen = u
                    break
        elif len(fresh_pool) == 1:
            chosen = fresh_pool[0][4]
        else:
            # Prefer frontier-attached vertices; sample softly by net cut delta
            best_det = fresh_pool[0][0]
            eligible = [e for e in fresh_pool if e[0] == best_det]
            if len(eligible) == 1:
                chosen_idx = 0
            else:
                min_net = eligible[0][1]
                weights = [math.exp(max(-30.0, -(e[1] - min_net) * inv_temp)) for e in eligible]
                total_w = math.fsum(weights)
                r = rng.random() * total_w
                acc = 0.0
                chosen_idx = len(eligible) - 1
                for idx_e, wt in enumerate(weights):
                    acc += wt
                    if r <= acc:
                        chosen_idx = idx_e
                        break
            chosen_entry = eligible[chosen_idx]
            chosen = chosen_entry[4]
            for e in fresh_pool:
                if e is not chosen_entry:
                    heapq.heappush(heap, e)

        placed[chosen] = True
        order_local.append(chosen)

        touched: set[int] = set()
        for eid in inc[chosen]:
            le, fw = l_edges[eid]
            xor_rem[eid] ^= chosen
            rem[eid] -= 1
            r_left = rem[eid]
            if not edge_active[eid]:
                edge_active[eid] = True
                if r_left == 1:
                    last_v = xor_rem[eid]
                    open_cost[last_v] -= fw
                    active_deg[last_v] += fw
                    close_gain[last_v] += fw
                    touched.add(last_v)
                elif r_left > 1:
                    for v in le:
                        if not placed[v]:
                            open_cost[v] -= fw
                            active_deg[v] += fw
                            touched.add(v)
            elif r_left == 1:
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
                        w_node[comp[v]],
                        v,
                    ),
                )

    return [comp[i] for i in order_local]


def randomized_greedy_order(
    nodes: Sequence[int],
    hyperedges: Sequence[tuple[Sequence[int], float]],
    *,
    node_weights: Mapping[int, float] | None = None,
    seed: int = 0,
    pool_size: int = 4,
    temperature: float = 0.75,
) -> tuple[int, ...]:
    """Build a diverse low-cut vertex order via randomized frontier-increase greedy."""
    if type(pool_size) is not int or pool_size < 1:
        raise ValueError("pool_size must be a positive integer")
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError("temperature must be a positive finite number")
    n = len(nodes)
    if n <= 1:
        return tuple(nodes)

    _, edges_idx, _ = _prepare_indexed(nodes, hyperedges)
    if not edges_idx:
        return tuple(nodes)

    w_node = [float(node_weights.get(u, 1.0)) if node_weights is not None else 1.0 for u in nodes]
    components = _connected_components_indexed(n, edges_idx)
    comp_edges: list[list[tuple[tuple[int, ...], float]]] = [[] for _ in range(len(components))]
    comp_of = [0] * n
    for cid, comp in enumerate(components):
        for u in comp:
            comp_of[u] = cid
    for e_idx, fw in edges_idx:
        comp_edges[comp_of[e_idx[0]]].append((e_idx, fw))

    rng = random.Random(seed)
    order_idx: list[int] = []
    for cid, comp in enumerate(components):
        order_idx.extend(
            _randomized_greedy_component(
                comp,
                comp_edges[cid],
                w_node,
                n,
                rng,
                pool_size=pool_size,
                temperature=temperature,
            )
        )
    return tuple(nodes[i] for i in order_idx)


def _local_refine_indexed(
    order_idx: list[int],
    edges_idx: Sequence[tuple[tuple[int, ...], float]],
    inc: Sequence[Sequence[int]],
    n: int,
    *,
    max_passes: int = 4,
    max_evals: int = 300,
    window_size: int = 6,
    window_stride: int = 2,
    focus_peaks_window: bool = True,
    deadline: float | None = None,
) -> tuple[list[int], CostTuple, int]:
    """Combined local refinement: adjacent swaps, vertex relocation, block reversal, exact window DP."""
    if n <= 2 or not edges_idx:
        cost, _ = _score_and_cuts(order_idx, edges_idx, n)
        return list(order_idx), cost, 1

    best, best_cost, cuts, evals = _adjacent_swap_polish_indexed(
        order_idx, edges_idx, inc, n, max_passes=8, deadline=deadline
    )

    # Also test full reversal + polish
    if deadline is None or time.perf_counter() < deadline:
        rev, rev_cost, rev_cuts, rev_evals = _adjacent_swap_polish_indexed(
            list(reversed(best)), edges_idx, inc, n, max_passes=8, deadline=deadline
        )
        evals += rev_evals
        if rev_cost < best_cost:
            best, best_cost, cuts = rev, rev_cost, rev_cuts

    for _ in range(max_passes):
        if evals >= max_evals or (deadline is not None and time.perf_counter() >= deadline):
            break
        improved_round = False
        peak = best_cost[0]
        if peak <= 0.0:
            break

        pos = [0] * n
        for r, u in enumerate(best):
            pos[u] = r

        peak_positions = [t for t, c in enumerate(cuts) if c >= peak - 1e-9]
        if not peak_positions:
            break
        p_first = peak_positions[0]
        p_last = peak_positions[-1]

        # 1. Bottleneck vertex relocation (move vertices in edges crossing peak cuts)
        crossing_verts: list[int] = []
        seen_cv: set[int] = set()
        for e_idx, _ in sorted(edges_idx, key=lambda item: item[1], reverse=True):
            lo = min(pos[u] for u in e_idx)
            hi = max(pos[u] for u in e_idx)
            if lo <= p_first < hi or lo <= p_last < hi:
                for u in (best[lo], best[hi]):
                    if u not in seen_cv:
                        seen_cv.add(u)
                        crossing_verts.append(u)
            if len(crossing_verts) >= 12:
                break
        # Also include vertices directly adjacent to peak cuts
        for p in peak_positions[:4]:
            for u in (best[p], best[p + 1]):
                if u not in seen_cv:
                    seen_cv.add(u)
                    crossing_verts.append(u)

        for u in crossing_verts:
            if evals >= max_evals or (deadline is not None and time.perf_counter() >= deadline):
                break
            cur_p = pos[u]
            # Candidate targets: neighbor median, edge-endpoint neighborhood, and peak boundaries
            nbr_positions: list[int] = []
            for eid in inc[u]:
                for x in edges_idx[eid][0]:
                    if x != u:
                        nbr_positions.append(pos[x])
            targets: set[int] = {
                max(0, p_first - 1),
                p_first,
                min(n - 1, p_first + 1),
                p_last,
                min(n - 1, p_last + 1),
            }
            if nbr_positions:
                nbr_positions.sort()
                med = nbr_positions[len(nbr_positions) // 2]
                targets.add(med)
                targets.add(nbr_positions[0])
                targets.add(nbr_positions[-1])
            targets.discard(cur_p)

            relocated = False
            for tgt in sorted(targets):
                if evals >= max_evals or (deadline is not None and time.perf_counter() >= deadline):
                    break
                cand = list(best)
                item = cand.pop(cur_p)
                cand.insert(tgt, item)
                cand_cost, cand_cuts = _score_and_cuts(cand, edges_idx, n)
                evals += 1
                if cand_cost < best_cost:
                    cand, cand_cost, cand_cuts, sub_ev = _adjacent_swap_polish_indexed(
                        cand, edges_idx, inc, n, max_passes=4, deadline=deadline
                    )
                    evals += sub_ev
                    if cand_cost < best_cost:
                        best, best_cost, cuts = cand, cand_cost, cand_cuts
                        improved_round = True
                        relocated = True
                        break
            if relocated:
                break

        if improved_round:
            continue

        # 2. Local block reversals around peak windows
        windows: list[tuple[int, int]] = []
        for span in (2, 4, 8, 14):
            lo = max(0, p_first - span)
            hi = min(n, p_first + span + 1)
            if hi - lo >= 3:
                windows.append((lo, hi))
        if p_last > p_first + 1:
            windows.append((p_first, min(n, p_last + 2)))
            windows.append((max(0, p_first - 2), min(n, p_last + 2)))
        seen_w: set[tuple[int, int]] = set()
        for lo, hi in windows:
            if (lo, hi) in seen_w:
                continue
            seen_w.add((lo, hi))
            if evals >= max_evals or (deadline is not None and time.perf_counter() >= deadline):
                break
            cand = best[:lo] + best[lo:hi][::-1] + best[hi:]
            cand_cost, cand_cuts = _score_and_cuts(cand, edges_idx, n)
            evals += 1
            if cand_cost < best_cost:
                cand, cand_cost, cand_cuts, sub_ev = _adjacent_swap_polish_indexed(
                    cand, edges_idx, inc, n, max_passes=4, deadline=deadline
                )
                evals += sub_ev
                if cand_cost < best_cost:
                    best, best_cost, cuts = cand, cand_cost, cand_cuts
                    improved_round = True
                    break

        if improved_round:
            continue

        # 3. Exact small-window Held-Karp permutation optimization
        if window_size >= 3 and n >= 3 and (deadline is None or time.perf_counter() < deadline):
            k = min(window_size, n)
            pos = [0] * n
            for r, u in enumerate(best):
                pos[u] = r
            if focus_peaks_window and n > k:
                starts_set: set[int] = set()
                for t in peak_positions[:8]:
                    s0 = max(0, min(n - k, t - k // 2))
                    starts_set.add(s0)
                    if s0 + 1 <= n - k:
                        starts_set.add(s0 + 1)
                    if s0 - 1 >= 0:
                        starts_set.add(s0 - 1)
                starts = sorted(starts_set)[:16]
            else:
                starts = list(range(0, n - k + 1, window_stride))
                if starts[-1] != n - k:
                    starts.append(n - k)

            win_improved = False
            for st in starts:
                if deadline is not None and time.perf_counter() >= deadline:
                    break
                evals += 1
                if _optimize_window_held_karp(best, pos, cuts, edges_idx, inc, st, k):
                    win_improved = True
            if win_improved:
                best_cost = _cost_from_cuts(cuts)
                improved_round = True

        if not improved_round:
            break

    return best, best_cost, evals


def local_refine_order(
    order: Sequence[int],
    hyperedges: Sequence[tuple[Sequence[int], float]],
    *,
    max_passes: int = 4,
    max_evals: int = 300,
    window_size: int = 6,
    planning_budget_ms: float | None = None,
) -> tuple[int, ...]:
    """Refine a linear vertex order using adjacent swaps, relocation, block reversal & exact windows."""
    n = len(order)
    if n <= 2 or not hyperedges:
        return tuple(order)
    _, edges_idx, inc = _prepare_indexed(order, hyperedges)
    if not edges_idx:
        return tuple(order)
    deadline = (time.perf_counter() + planning_budget_ms / 1000.0) if planning_budget_ms is not None else None
    best, _, _ = _local_refine_indexed(
        list(range(n)),
        edges_idx,
        inc,
        n,
        max_passes=max_passes,
        max_evals=max_evals,
        window_size=window_size,
        deadline=deadline,
    )
    return tuple(order[i] for i in best)


def _propose_neighbor(
    cur: list[int],
    cuts: Sequence[float],
    peak: float,
    n: int,
    rng: random.Random,
) -> list[int]:
    """Propose a randomized local move (adjacent swap, relocation, block reversal, or local swap)."""
    r = rng.random()
    if r < 0.25:
        # Adjacent swap (biased toward high-cut positions)
        if cuts and rng.random() < 0.5:
            i = _pick_biased_cut(cuts, peak, rng)
        else:
            i = rng.randrange(n - 1)
        cand = list(cur)
        cand[i], cand[i + 1] = cand[i + 1], cand[i]
        return cand

    if r < 0.62:
        # Vertex relocation (biased toward peak-region vertices)
        if cuts and rng.random() < 0.55:
            c_idx = _pick_biased_cut(cuts, peak, rng)
            src = c_idx + (1 if rng.random() < 0.5 else 0)
        else:
            src = rng.randrange(n)
        span = max(2, min(n - 1, max(6, n // 3)))
        lo = max(0, src - span)
        hi = min(n - 1, src + span)
        tgt = rng.randint(lo, hi)
        if tgt == src:
            tgt = (src + 1) % n
        cand = list(cur)
        item = cand.pop(src)
        cand.insert(tgt, item)
        return cand

    if r < 0.88:
        # Block reversal
        max_len = max(3, min(n, max(8, n // 2)))
        blk_len = rng.randint(3, max_len)
        if cuts and rng.random() < 0.5:
            center = _pick_biased_cut(cuts, peak, rng)
            lo = max(0, min(n - blk_len, center - blk_len // 2))
        else:
            lo = rng.randint(0, n - blk_len)
        hi = lo + blk_len
        return cur[:lo] + cur[lo:hi][::-1] + cur[hi:]

    # Local / medium non-adjacent swap
    i = rng.randrange(n)
    span = max(2, min(n - 1, max(5, n // 4)))
    lo = max(0, i - span)
    hi = min(n - 1, i + span)
    j = rng.randint(lo, hi)
    if j == i:
        j = (i + 1) % n
    cand = list(cur)
    cand[i], cand[j] = cand[j], cand[i]
    return cand


def _pick_biased_cut(cuts: Sequence[float], peak: float, rng: random.Random) -> int:
    """Pick a cut index biased toward peak/high cuts in O(1) expected time via tournament sampling."""
    m = len(cuts)
    if m <= 1:
        return 0
    best_i = rng.randrange(m)
    best_c = cuts[best_i]
    for _ in range(3):
        j = rng.randrange(m)
        cj = cuts[j]
        if cj > best_c:
            best_i = j
            best_c = cj
    return best_i


def _simulated_annealing_indexed(
    init_order: Sequence[int],
    edges_idx: Sequence[tuple[tuple[int, ...], float]],
    inc: Sequence[Sequence[int]],
    n: int,
    *,
    max_steps: int = 800,
    stagnation_limit: int = 240,
    t_start: float | None = None,
    t_end: float | None = None,
    seed: int = 0,
    deadline: float | None = None,
) -> tuple[list[int], CostTuple, int, bool]:
    """Simulated annealing with geometric cooling and adaptive stagnation stopping."""
    cur = list(init_order)
    cur_cost, cur_cuts = _score_and_cuts(cur, edges_idx, n)
    if n <= 2 or not edges_idx:
        return cur, cur_cost, 1, True

    cur_e = _scalar_energy(cur_cost, n)
    best = list(cur)
    best_cost = cur_cost

    avg_w = math.fsum(fw for _, fw in edges_idx) / len(edges_idx)
    t0 = t_start if t_start is not None else max(0.8, 3.0 * avg_w)
    t1 = t_end if t_end is not None else max(0.02, 0.03 * avg_w)
    ratio = t1 / max(t0, 1e-9)

    rng = random.Random(seed)
    evals = 1
    no_improve = 0
    stopped_early = False

    for step in range(max_steps):
        if deadline is not None and (step & 7) == 0 and time.perf_counter() >= deadline:
            break
        if no_improve >= stagnation_limit:
            stopped_early = True
            break

        frac = step / max(1, max_steps - 1)
        temp = t0 * (ratio ** frac)

        cand = _propose_neighbor(cur, cur_cuts, cur_cost[0], n, rng)
        cand_cost, cand_cuts = _score_and_cuts(cand, edges_idx, n)
        evals += 1
        cand_e = _scalar_energy(cand_cost, n)
        de = cand_e - cur_e

        if de <= 0.0 or (temp > 1e-12 and rng.random() < math.exp(max(-40.0, -de / temp))):
            cur = cand
            cur_cost = cand_cost
            cur_cuts = cand_cuts
            cur_e = cand_e

        if cand_cost < best_cost:
            best = list(cand)
            best_cost = cand_cost
            no_improve = 0
        else:
            no_improve += 1

    # Final fast adjacent-swap polish on the best SA order
    if deadline is None or time.perf_counter() < deadline:
        pol, pol_cost, _, pol_ev = _adjacent_swap_polish_indexed(
            best, edges_idx, inc, n, max_passes=6, deadline=deadline
        )
        evals += pol_ev
        if pol_cost < best_cost:
            best, best_cost = pol, pol_cost

    return best, best_cost, evals, stopped_early


def simulated_annealing_order(
    order: Sequence[int],
    hyperedges: Sequence[tuple[Sequence[int], float]],
    *,
    max_steps: int = 800,
    stagnation_limit: int = 240,
    seed: int = 0,
    planning_budget_ms: float | None = None,
) -> tuple[int, ...]:
    """Optimize a linear vertex order via simulated annealing with adaptive stopping."""
    n = len(order)
    if n <= 2 or not hyperedges:
        return tuple(order)
    _, edges_idx, inc = _prepare_indexed(order, hyperedges)
    if not edges_idx:
        return tuple(order)
    deadline = (time.perf_counter() + planning_budget_ms / 1000.0) if planning_budget_ms is not None else None
    best, _, _, _ = _simulated_annealing_indexed(
        list(range(n)),
        edges_idx,
        inc,
        n,
        max_steps=max_steps,
        stagnation_limit=stagnation_limit,
        seed=seed,
        deadline=deadline,
    )
    return tuple(order[i] for i in best)


def _parallel_tempering_indexed(
    seed_orders: Sequence[Sequence[int]],
    edges_idx: Sequence[tuple[tuple[int, ...], float]],
    inc: Sequence[Sequence[int]],
    n: int,
    *,
    num_replicas: int = 4,
    sweeps: int = 80,
    steps_per_sweep: int = 12,
    stagnation_sweeps: int = 24,
    seed: int = 0,
    deadline: float | None = None,
) -> tuple[list[int], CostTuple, list[list[int]], int, bool]:
    """Parallel tempering (replica exchange MCMC) with adaptive stopping."""
    if n <= 2 or not edges_idx:
        ord0 = list(seed_orders[0]) if seed_orders else list(range(n))
        cost0, _ = _score_and_cuts(ord0, edges_idx, n)
        return ord0, cost0, [ord0], 1, True

    r_count = max(2, num_replicas)
    avg_w = math.fsum(fw for _, fw in edges_idx) / len(edges_idx)
    t_min = max(0.04, 0.06 * avg_w)
    t_max = max(1.5, 4.5 * avg_w)
    temps = [
        t_min * ((t_max / t_min) ** (i / (r_count - 1)))
        for i in range(r_count)
    ]
    betas = [1.0 / t for t in temps]

    replicas: list[list[int]] = []
    rep_costs: list[CostTuple] = []
    rep_cuts: list[list[float]] = []
    rep_e: list[float] = []
    evals = 0

    for i in range(r_count):
        base = list(seed_orders[i % len(seed_orders)])
        c, ct = _score_and_cuts(base, edges_idx, n)
        evals += 1
        replicas.append(base)
        rep_costs.append(c)
        rep_cuts.append(ct)
        rep_e.append(_scalar_energy(c, n))

    best_idx = min(range(r_count), key=lambda i: rep_costs[i])
    best = list(replicas[best_idx])
    best_cost = rep_costs[best_idx]
    elite: dict[tuple[int, ...], tuple[CostTuple, list[int]]] = {
        tuple(best): (best_cost, list(best))
    }

    rng = random.Random(seed)
    no_improve_sweeps = 0
    stopped_early = False

    for sw in range(sweeps):
        if deadline is not None and time.perf_counter() >= deadline:
            break
        if no_improve_sweeps >= stagnation_sweeps:
            stopped_early = True
            break

        sweep_improved = False
        for r in range(r_count):
            beta = betas[r]
            cur = replicas[r]
            cur_cost = rep_costs[r]
            cur_cuts = rep_cuts[r]
            cur_e = rep_e[r]

            for st in range(steps_per_sweep):
                if deadline is not None and (st & 3) == 0 and time.perf_counter() >= deadline:
                    break
                cand = _propose_neighbor(cur, cur_cuts, cur_cost[0], n, rng)
                cand_cost, cand_cuts = _score_and_cuts(cand, edges_idx, n)
                evals += 1
                cand_e = _scalar_energy(cand_cost, n)
                de = cand_e - cur_e
                if de <= 0.0 or rng.random() < math.exp(max(-40.0, -de * beta)):
                    cur = cand
                    cur_cost = cand_cost
                    cur_cuts = cand_cuts
                    cur_e = cand_e
                if cand_cost < best_cost:
                    best = list(cand)
                    best_cost = cand_cost
                    sweep_improved = True
                    elite[tuple(best)] = (best_cost, list(best))

            replicas[r] = cur
            rep_costs[r] = cur_cost
            rep_cuts[r] = cur_cuts
            rep_e[r] = cur_e

        # Replica exchange (alternate even/odd pairs each sweep)
        parity = sw & 1
        for r in range(parity, r_count - 1, 2):
            delta_swap = (rep_e[r] - rep_e[r + 1]) * (betas[r] - betas[r + 1])
            if delta_swap >= 0.0 or rng.random() < math.exp(max(-40.0, delta_swap)):
                replicas[r], replicas[r + 1] = replicas[r + 1], replicas[r]
                rep_costs[r], rep_costs[r + 1] = rep_costs[r + 1], rep_costs[r]
                rep_cuts[r], rep_cuts[r + 1] = rep_cuts[r + 1], rep_cuts[r]
                rep_e[r], rep_e[r + 1] = rep_e[r + 1], rep_e[r]

        if sweep_improved:
            no_improve_sweeps = 0
        else:
            no_improve_sweeps += 1

    # Gather top distinct elites + final coldest replicas
    for r in range(r_count):
        k_rep = tuple(replicas[r])
        if k_rep not in elite:
            elite[k_rep] = (rep_costs[r], list(replicas[r]))
    top_orders = [
        ord_l for _, (_, ord_l) in sorted(elite.items(), key=lambda kv: kv[1][0])[:4]
    ]
    return best, best_cost, top_orders, evals, stopped_early


def parallel_tempering_order(
    order: Sequence[int],
    hyperedges: Sequence[tuple[Sequence[int], float]],
    *,
    num_replicas: int = 4,
    sweeps: int = 80,
    steps_per_sweep: int = 12,
    stagnation_sweeps: int = 24,
    seed: int = 0,
    planning_budget_ms: float | None = None,
) -> tuple[int, ...]:
    """Optimize a linear vertex order via parallel tempering with replica exchange."""
    if type(num_replicas) is not int or num_replicas < 2:
        raise ValueError("num_replicas must be an integer >= 2")
    n = len(order)
    if n <= 2 or not hyperedges:
        return tuple(order)
    _, edges_idx, inc = _prepare_indexed(order, hyperedges)
    if not edges_idx:
        return tuple(order)
    deadline = (time.perf_counter() + planning_budget_ms / 1000.0) if planning_budget_ms is not None else None
    best, _, _, _, _ = _parallel_tempering_indexed(
        [list(range(n))],
        edges_idx,
        inc,
        n,
        num_replicas=num_replicas,
        sweeps=sweeps,
        steps_per_sweep=steps_per_sweep,
        stagnation_sweeps=stagnation_sweeps,
        seed=seed,
        deadline=deadline,
    )
    if deadline is None or time.perf_counter() < deadline:
        best, _, _, _ = _adjacent_swap_polish_indexed(best, edges_idx, inc, n, max_passes=6, deadline=deadline)
    return tuple(order[i] for i in best)


def _optimize_component(
    comp: list[int],
    comp_edges: list[tuple[tuple[int, ...], float]],
    initial_local_orders: list[list[int]],
    w_node: Sequence[float],
    *,
    tier: Literal["light", "heavy"],
    budget_s: float,
    seed: int,
) -> tuple[list[int], list[list[int]], int, bool]:
    """Run light or heavy time-budgeted optimization on a single connected component."""
    m = len(comp)
    if m <= 2 or not comp_edges:
        ord0 = list(range(m))
        return ord0, [ord0], 0, True

    t0 = time.perf_counter()
    deadline = t0 + max(0.001, budget_s)
    local_map = {u: i for i, u in enumerate(comp)}
    l_edges: list[tuple[tuple[int, ...], float]] = []
    inc: list[list[int]] = [[] for _ in range(m)]
    for e_idx, fw in comp_edges:
        le = tuple(local_map[u] for u in e_idx)
        eid = len(l_edges)
        l_edges.append((le, fw))
        for u in le:
            inc[u].append(eid)

    rng = random.Random(seed)
    evals = 0
    stopped_early = False

    pool: dict[tuple[int, ...], tuple[CostTuple, list[int]]] = {}

    def _register(cand: list[int]) -> CostTuple:
        nonlocal evals
        key = tuple(cand)
        rev_key = tuple(reversed(cand))
        canon = key if key <= rev_key else rev_key
        if canon in pool:
            return pool[canon][0]
        c_fwd, _ = _score_and_cuts(cand, l_edges, m)
        evals += 1
        # Keep the better orientation of each undirected order
        pool[canon] = (c_fwd, list(cand))
        return c_fwd

    for init_ord in initial_local_orders:
        if len(init_ord) == m:
            _register(init_ord)
    if not pool:
        _register(list(range(m)))

    # 1. Diverse randomized greedy starts
    n_greedy = 3 if tier == "light" else 8
    greedy_deadline = t0 + budget_s * (0.25 if tier == "light" else 0.20)
    comp_local_nodes = list(range(m))
    local_w = [w_node[u] for u in comp]
    for g_idx in range(n_greedy):
        if time.perf_counter() >= greedy_deadline:
            break
        temp = 0.35 + 0.35 * (g_idx % 4)
        g_ord = _randomized_greedy_component(
            comp_local_nodes,
            l_edges,
            local_w,
            m,
            rng,
            pool_size=1 if g_idx == 0 else (4 + (g_idx % 3)),
            temperature=temp,
        )
        _register(g_ord)

    # In heavy mode, also mix in a quick burst of Gaussian sweep seeds on this component
    if tier == "heavy" and time.perf_counter() < t0 + budget_s * 0.30:
        g_trials = 24 if m <= 250 else 12
        g_cands = gaussian_sweep_orders(comp_local_nodes, l_edges, trials=g_trials, radius=3, seed=seed + 17)
        for gc in g_cands:
            if time.perf_counter() >= t0 + budget_s * 0.32:
                break
            _register(list(gc))

    ranked = sorted(pool.values(), key=lambda item: item[0])

    # 2. Local refinement (adjacent swaps, relocation, block reversals, exact window DP)
    if tier == "light":
        refine_targets = [ord_l for _, ord_l in ranked[:2]]
        win_k = 6 if m <= 300 else 5
        for idx_t, seed_ord in enumerate(refine_targets):
            if time.perf_counter() >= deadline:
                break
            sub_dead = deadline if idx_t == len(refine_targets) - 1 else min(
                deadline, time.perf_counter() + max(0.002, (deadline - time.perf_counter()) * 0.6)
            )
            ref_ord, _, ref_ev = _local_refine_indexed(
                seed_ord,
                l_edges,
                inc,
                m,
                max_passes=3,
                max_evals=180,
                window_size=win_k,
                focus_peaks_window=True,
                deadline=sub_dead,
            )
            evals += ref_ev
            _register(ref_ord)
        stopped_early = time.perf_counter() < deadline
    else:
        # Heavy tier: local refine top seeds -> parallel tempering -> deep local + strided exact window
        refine_deadline = t0 + budget_s * 0.45
        pt_seeds: list[list[int]] = []
        for seed_ord in [ord_l for _, ord_l in ranked[:3]]:
            if time.perf_counter() >= refine_deadline:
                pt_seeds.append(seed_ord)
                continue
            ref_ord, _, ref_ev = _local_refine_indexed(
                seed_ord,
                l_edges,
                inc,
                m,
                max_passes=4,
                max_evals=280,
                window_size=6,
                focus_peaks_window=True,
                deadline=refine_deadline,
            )
            evals += ref_ev
            _register(ref_ord)
            pt_seeds.append(ref_ord)

        # Parallel tempering phase
        pt_deadline = t0 + budget_s * 0.82
        if time.perf_counter() < pt_deadline and m >= 4:
            ranked_mid = sorted(pool.values(), key=lambda item: item[0])
            seeds_for_pt = [ord_l for _, ord_l in ranked_mid[:4]] or pt_seeds
            pt_best, _, pt_top, pt_ev, pt_early = _parallel_tempering_indexed(
                seeds_for_pt,
                l_edges,
                inc,
                m,
                num_replicas=4,
                sweeps=120,
                steps_per_sweep=14,
                stagnation_sweeps=28,
                seed=seed + 101,
                deadline=pt_deadline,
            )
            evals += pt_ev
            stopped_early = pt_early
            _register(pt_best)
            for t_ord in pt_top:
                _register(t_ord)

        # Final thorough polish + strided exact window Held-Karp (k=7 when m <= 200)
        final_ranked = sorted(pool.values(), key=lambda item: item[0])
        win_k = 7 if m <= 200 else 6
        for idx_f, seed_ord in enumerate([ord_l for _, ord_l in final_ranked[:2]]):
            if time.perf_counter() >= deadline:
                break
            ref_ord, _, ref_ev = _local_refine_indexed(
                seed_ord,
                l_edges,
                inc,
                m,
                max_passes=4,
                max_evals=320,
                window_size=win_k,
                window_stride=2,
                focus_peaks_window=(idx_f > 0 or m > 120),
                deadline=deadline,
            )
            evals += ref_ev
            _register(ref_ord)

    final_ranked = sorted(pool.values(), key=lambda item: item[0])
    top_local = [ord_l for _, ord_l in final_ranked[:4]]
    return top_local[0], top_local, evals, stopped_early


def _optimize_component_vertex(
    comp: list[int],
    comp_edges: list[tuple[tuple[int, ...], float]],
    initial_local_orders: list[list[int]],
    w_node: Sequence[float],
    *,
    tier: Literal["light", "heavy"],
    budget_s: float,
    seed: int,
) -> tuple[list[int], list[list[int]], int, bool]:
    """Optimize direction-sensitive live-variable (vertex-frontier) width on one component."""
    m = len(comp)
    if m <= 2 or not comp_edges:
        ord0 = list(range(m))
        return ord0, [ord0], 0, True

    t0 = time.perf_counter()
    deadline = t0 + max(0.001, budget_s)
    local_map = {u: i for i, u in enumerate(comp)}
    l_edges = [
        (tuple(local_map[u] for u in e_idx), fw)
        for e_idx, fw in comp_edges
    ]
    local_w = [w_node[u] for u in comp]
    rng = random.Random(seed)
    evals = 0
    stopped_early = False

    pool: dict[tuple[int, ...], tuple[CostTuple, list[int]]] = {}

    def _register(cand: list[int]) -> CostTuple:
        nonlocal evals
        key = tuple(cand)
        if key in pool:
            return pool[key][0]
        cost, _ = _score_vertex_and_cuts(cand, l_edges, local_w, m)
        evals += 1
        pool[key] = (cost, list(cand))
        return cost

    for init_ord in initial_local_orders:
        if len(init_ord) == m:
            _register(init_ord)
            _register(list(reversed(init_ord)))
    if not pool:
        _register(list(range(m)))

    # 1. Randomized greedy starts (both directions since vertex frontier is asymmetric)
    n_greedy = 3 if tier == "light" else 6
    greedy_deadline = t0 + budget_s * 0.20
    comp_local_nodes = list(range(m))
    for g_idx in range(n_greedy):
        if time.perf_counter() >= greedy_deadline:
            break
        g_ord = _randomized_greedy_component(
            comp_local_nodes,
            l_edges,
            local_w,
            m,
            rng,
            pool_size=4 + (g_idx % 3),
            temperature=0.35 + 0.35 * (g_idx % 4),
        )
        _register(g_ord)
        _register(list(reversed(g_ord)))

    def _v_polish(ord_in: list[int], sub_dead: float) -> tuple[list[int], CostTuple, list[float]]:
        nonlocal evals
        cur = list(ord_in)
        cur_c, cur_cuts = _score_vertex_and_cuts(cur, l_edges, local_w, m)
        evals += 1
        for _ in range(3):
            if time.perf_counter() >= sub_dead:
                break
            improved = False
            peak = cur_c[0]
            # 1. Try adjacent swaps near peak cuts first
            peak_pos = [t for t in range(m - 1) if cur_cuts[t] >= peak - 1e-9]
            cands_i = peak_pos[:18] if len(peak_pos) > 18 else peak_pos
            if len(cands_i) < min(18, m - 1):
                extra = sorted(range(m - 1), key=lambda t: cur_cuts[t], reverse=True)
                seen_i = set(cands_i)
                for t in extra:
                    if t not in seen_i:
                        seen_i.add(t)
                        cands_i.append(t)
                    if len(cands_i) >= min(18, m - 1):
                        break
            for i in cands_i:
                if time.perf_counter() >= sub_dead:
                    break
                cur[i], cur[i + 1] = cur[i + 1], cur[i]
                cc, ccuts = _score_vertex_and_cuts(cur, l_edges, local_w, m)
                evals += 1
                if cc < cur_c:
                    cur_c, cur_cuts = cc, ccuts
                    improved = True
                else:
                    cur[i], cur[i + 1] = cur[i + 1], cur[i]

            # 2. Try relocating vertices live across the first peak cut toward their last neighbor
            if not improved and peak_pos and time.perf_counter() < sub_dead:
                p0 = peak_pos[0]
                pos_l = [0] * m
                for r, u in enumerate(cur):
                    pos_l[u] = r
                last_p = list(pos_l)
                for e_idx, _ in l_edges:
                    hi = max(pos_l[u] for u in e_idx)
                    for u in e_idx:
                        if hi > last_p[u]:
                            last_p[u] = hi
                live_at_p0 = [u for u in range(m) if pos_l[u] <= p0 < last_p[u]]
                live_at_p0.sort(key=lambda u: last_p[u] - pos_l[u], reverse=True)
                for u in live_at_p0[:8]:
                    if time.perf_counter() >= sub_dead or improved:
                        break
                    src = pos_l[u]
                    for tgt in sorted({min(m - 1, p0 + 1), last_p[u]}):
                        if tgt == src or time.perf_counter() >= sub_dead:
                            continue
                        cand = list(cur)
                        item = cand.pop(src)
                        cand.insert(tgt, item)
                        cc, ccuts = _score_vertex_and_cuts(cand, l_edges, local_w, m)
                        evals += 1
                        if cc < cur_c:
                            cur, cur_c, cur_cuts = cand, cc, ccuts
                            improved = True
                            break
            if not improved:
                break
        return cur, cur_c, cur_cuts

    ranked = sorted(pool.values(), key=lambda item: item[0])
    seed_orders = [ord_l for _, ord_l in ranked[:4]]

    # 2. Parallel tempering / SA driven directly by exact O(L + n) vertex-frontier scorer
    r_count = 2 if tier == "light" else 4
    avg_w = math.fsum(local_w) / max(1, m)
    t_min = max(0.05, 0.08 * avg_w)
    t_max = max(1.2, 3.5 * avg_w)
    temps = [
        t_min * ((t_max / t_min) ** (i / max(1, r_count - 1)))
        for i in range(r_count)
    ]
    betas = [1.0 / t for t in temps]

    replicas: list[list[int]] = []
    rep_costs: list[CostTuple] = []
    rep_cuts: list[list[float]] = []
    rep_e: list[float] = []
    for i in range(r_count):
        base = list(seed_orders[i % len(seed_orders)])
        c, ct = _score_vertex_and_cuts(base, l_edges, local_w, m)
        evals += 1
        replicas.append(base)
        rep_costs.append(c)
        rep_cuts.append(ct)
        rep_e.append(_scalar_energy(c, m))

    best_idx = min(range(r_count), key=lambda i: rep_costs[i])
    best = list(replicas[best_idx])
    best_cost = rep_costs[best_idx]

    pt_deadline = t0 + budget_s * 0.86
    max_sweeps = 40 if tier == "light" else 140
    steps_per_sweep = 10 if tier == "light" else 14
    stagnation_sweeps = 14 if tier == "light" else 30
    no_improve = 0

    for sw in range(max_sweeps):
        if time.perf_counter() >= pt_deadline:
            break
        if no_improve >= stagnation_sweeps:
            stopped_early = True
            break
        sweep_improved = False
        for r in range(r_count):
            beta = betas[r]
            cur = replicas[r]
            cur_cost = rep_costs[r]
            cur_cuts = rep_cuts[r]
            cur_e = rep_e[r]
            for st in range(steps_per_sweep):
                if (st & 3) == 0 and time.perf_counter() >= pt_deadline:
                    break
                cand = _propose_neighbor(cur, cur_cuts[:-1], cur_cost[0], m, rng)
                cand_cost, cand_cuts = _score_vertex_and_cuts(cand, l_edges, local_w, m)
                evals += 1
                cand_e = _scalar_energy(cand_cost, m)
                de = cand_e - cur_e
                if de <= 0.0 or rng.random() < math.exp(max(-40.0, -de * beta)):
                    cur, cur_cost, cur_cuts, cur_e = cand, cand_cost, cand_cuts, cand_e
                if cand_cost < best_cost:
                    best = list(cand)
                    best_cost = cand_cost
                    sweep_improved = True
                    pool[tuple(best)] = (best_cost, list(best))
            replicas[r] = cur
            rep_costs[r] = cur_cost
            rep_cuts[r] = cur_cuts
            rep_e[r] = cur_e

        parity = sw & 1
        for r in range(parity, r_count - 1, 2):
            delta_swap = (rep_e[r] - rep_e[r + 1]) * (betas[r] - betas[r + 1])
            if delta_swap >= 0.0 or rng.random() < math.exp(max(-40.0, delta_swap)):
                replicas[r], replicas[r + 1] = replicas[r + 1], replicas[r]
                rep_costs[r], rep_costs[r + 1] = rep_costs[r + 1], rep_costs[r]
                rep_cuts[r], rep_cuts[r + 1] = rep_cuts[r + 1], rep_cuts[r]
                rep_e[r], rep_e[r + 1] = rep_e[r + 1], rep_e[r]

        if sweep_improved:
            no_improve = 0
        else:
            no_improve += 1

    # 3. Final local polish on top vertex-frontier candidates
    pol, pol_c, _ = _v_polish(best, deadline)
    pool[tuple(pol)] = (pol_c, pol)

    final_ranked = sorted(pool.values(), key=lambda item: item[0])
    top_local = [ord_l for _, ord_l in final_ranked[:4]]
    return top_local[0], top_local, evals, stopped_early


def optimize_linear_order(
    nodes: Sequence[int],
    hyperedges: Sequence[tuple[Sequence[int], float]],
    *,
    initial_orders: Sequence[Sequence[int]] = (),
    node_weights: Mapping[int, float] | None = None,
    tier: Literal["light", "heavy"] = "light",
    objective: Literal["hyperedge", "vertex"] = "hyperedge",
    planning_budget_ms: float | None = None,
    seed: int = 0,
    top_k: int = 4,
) -> OptimizationResult:
    """Run ArcTN-inspired time-budgeted linear-order optimization.

    Decomposes disconnected components so independent subgraphs never
    interleave, optimizes each component within its share of
    ``planning_budget_ms``, and returns the best full vertex order along with
    up to ``top_k`` distinct candidates for full DAG schedule verification.

    ``objective`` selects between:
    - ``"hyperedge"`` (default): symmetric hyperedge cut width (exact bond /
      automaton-state width, with O(deg) adjacent swaps and exact two-pass
      Held-Karp window DP).
    - ``"vertex"``: direction-sensitive live-variable frontier width
      (pathwidth over branch variables, ideal for irregular factor graphs such
      as random 3-SAT).
    """
    if tier not in ("light", "heavy"):
        raise ValueError("tier must be 'light' or 'heavy'")
    if objective not in ("hyperedge", "vertex"):
        raise ValueError("objective must be 'hyperedge' or 'vertex'")
    if planning_budget_ms is not None and (
        isinstance(planning_budget_ms, bool)
        or not isinstance(planning_budget_ms, (int, float))
        or not math.isfinite(planning_budget_ms)
        or planning_budget_ms <= 0.0
    ):
        raise ValueError("planning_budget_ms must be a positive finite number or None")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")

    t_start = time.perf_counter()
    budget_ms = planning_budget_ms if planning_budget_ms is not None else (40.0 if tier == "light" else 500.0)
    budget_s = budget_ms / 1000.0

    n = len(nodes)
    if n <= 1:
        ord0 = tuple(nodes)
        return OptimizationResult(
            order=ord0,
            peak_cut_bits=0.0,
            total_work_bits=0.0,
            total_bit_rent=0.0,
            candidates=(ord0,),
            evaluations=0,
            elapsed_s=time.perf_counter() - t_start,
            tier=tier,
            stopped_early=True,
        )

    idx_of, edges_idx, _ = _prepare_indexed(nodes, hyperedges)
    if not edges_idx:
        ord0 = tuple(nodes)
        return OptimizationResult(
            order=ord0,
            peak_cut_bits=0.0,
            total_work_bits=0.0,
            total_bit_rent=0.0,
            candidates=(ord0,),
            evaluations=0,
            elapsed_s=time.perf_counter() - t_start,
            tier=tier,
            stopped_early=True,
        )

    w_node = [float(node_weights.get(u, 1.0)) if node_weights is not None else 1.0 for u in nodes]
    components = _connected_components_indexed(n, edges_idx)
    comp_edges: list[list[tuple[tuple[int, ...], float]]] = [[] for _ in range(len(components))]
    comp_of = [0] * n
    for cid, comp in enumerate(components):
        for u in comp:
            comp_of[u] = cid
    for e_idx, fw in edges_idx:
        comp_edges[comp_of[e_idx[0]]].append((e_idx, fw))

    # Project valid initial_orders onto each component
    valid_inits_idx: list[list[int]] = []
    for init in initial_orders:
        if len(init) == n and all(u in idx_of for u in init):
            mapped = [idx_of[u] for u in init]
            if len(set(mapped)) == n:
                valid_inits_idx.append(mapped)
    if not valid_inits_idx:
        valid_inits_idx.append(list(range(n)))

    # Allocate time budget across non-trivial components proportional to size + edge count
    work_weights = [
        (len(comp) + len(comp_edges[cid])) if len(comp) >= 3 and comp_edges[cid] else 0
        for cid, comp in enumerate(components)
    ]
    total_work_w = sum(work_weights)

    comp_top_orders: list[list[list[int]]] = []
    total_evals = 0
    all_stopped_early = True

    for cid, comp in enumerate(components):
        m = len(comp)
        if m <= 2 or not comp_edges[cid]:
            comp_top_orders.append([list(comp)])
            continue

        local_map = {u: i for i, u in enumerate(comp)}
        comp_set = set(comp)
        init_local: list[list[int]] = []
        seen_init: set[tuple[int, ...]] = set()
        for full_ord in valid_inits_idx:
            sub = [local_map[u] for u in full_ord if u in comp_set]
            k_sub = tuple(sub)
            if k_sub not in seen_init:
                seen_init.add(k_sub)
                init_local.append(sub)

        elapsed = time.perf_counter() - t_start
        rem_s = max(0.001, budget_s - elapsed)
        share = rem_s * (work_weights[cid] / max(1, total_work_w))
        comp_opt_fn = _optimize_component if objective == "hyperedge" else _optimize_component_vertex
        best_l, top_l, c_evals, c_early = comp_opt_fn(
            comp,
            comp_edges[cid],
            init_local,
            w_node,
            tier=tier,
            budget_s=max(0.002, min(rem_s, share)),
            seed=seed + cid * 7919,
        )
        total_evals += c_evals
        all_stopped_early = all_stopped_early and c_early
        comp_top_orders.append([[comp[i] for i in ord_l] for ord_l in top_l])

    # Assemble up to `top_k` distinct full orders by combining top component candidates
    full_candidates_idx: list[list[int]] = []
    seen_keys: set[tuple[int, ...]] = set()

    max_variants = max(len(c_list) for c_list in comp_top_orders)
    for v_idx in range(max_variants):
        combined: list[int] = []
        for c_list in comp_top_orders:
            combined.extend(c_list[min(v_idx, len(c_list) - 1)])
        k_fwd = tuple(combined)
        if objective == "hyperedge":
            k_rev = tuple(reversed(combined))
            canon = k_fwd if k_fwd <= k_rev else k_rev
        else:
            canon = k_fwd
        if canon not in seen_keys:
            seen_keys.add(canon)
            full_candidates_idx.append(combined)
        if len(full_candidates_idx) >= top_k:
            break

    if objective == "hyperedge":
        scored_full = [
            (_score_and_cuts(c_idx, edges_idx, n)[0], tuple(nodes[i] for i in c_idx))
            for c_idx in full_candidates_idx
        ]
    else:
        scored_full = [
            (_score_vertex_and_cuts(c_idx, edges_idx, w_node, n)[0], tuple(nodes[i] for i in c_idx))
            for c_idx in full_candidates_idx
        ]
    scored_full.sort(key=lambda item: (item[0], item[1]))
    best_cost, best_order = scored_full[0]

    return OptimizationResult(
        order=best_order,
        peak_cut_bits=best_cost[0],
        total_work_bits=best_cost[1],
        total_bit_rent=best_cost[2],
        candidates=tuple(ord_t for _, ord_t in scored_full[:top_k]),
        evaluations=total_evals,
        elapsed_s=time.perf_counter() - t_start,
        tier=tier,
        stopped_early=all_stopped_early,
    )
