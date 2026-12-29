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
from typing import Iterable, Mapping, Sequence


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


def log2_sum_exp2(values: Sequence[float]) -> float:
    """Compute log2(sum_t 2^{values[t]}) without overflow or underflow."""
    if not values:
        return 0.0
    peak = max(values)
    total = math.fsum(1.0 if v == peak else 2.0 ** (v - peak) for v in values)
    return peak + math.log2(total)


@dataclass(frozen=True)
class SweepLayout:
    """Result of 2D planar embedding and sweep-line ordering."""

    positions: dict[int, Point2D]
    sweep_angle: float
    order: tuple[int, ...]
    perimeter_cost: float
    peak_cut_bits: float
    total_work_bits: float = 0.0
    total_bit_rent: float = 0.0
    geometric_cut_bits: float = 0.0


@dataclass(frozen=True)
class SlicingCandidate:
    """Branch variable ranked by ATG `half_perimeter * log2(d)` drop when sliced."""

    nid: int
    name: str | None
    perimeter_drop: float
    domain_bits: float
    drop_per_bit: float
    in_peak_cut: bool = False


@dataclass(frozen=True)
class CompressionAssessment:
    """ATG Theorem 2.1 pre-SVD compressibility check (`rank_lower_bound`)."""

    cut_rank: float
    min_rank: float
    retention_ratio: float
    compressible: bool
    eps: float
    frac_bits: int
    mod_bits: int
    max_rank: int | None = None
    recommendation: str = "exact"


@dataclass(frozen=True)
class PrecisionBudget:
    """ATG Theorem 2.1 modular/fixed-point precision budget preventing rank collapse."""

    frac_bits: int
    mod_bits: int
    eps: float
    min_retention: float
    achieved_retention: float
    guaranteed_rank: float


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
    work = log2_sum_exp2(cuts)
    return round(peak, 9), round(work, 9), round(rent, 9)


def _embedding_diameter(positions: Mapping[int, Point2D]) -> float:
    """Exact 2D Euclidean diameter of an embedded point set via its convex hull."""
    if len(positions) <= 1:
        return 0.0
    hull = convex_hull_2d(list(positions.values()))
    h = len(hull)
    if h <= 1:
        return 0.0
    if h == 2:
        return _dist2d(hull[0], hull[1])
    best_sq = 0.0
    for i in range(h):
        xi, yi = hull[i]
        for j in range(i + 1, h):
            dx = xi - hull[j][0]
            dy = yi - hull[j][1]
            d2 = dx * dx + dy * dy
            if d2 > best_sq:
                best_sq = d2
    return math.sqrt(best_sq)


def geometric_cut_lower_bound(
    positions: Mapping[int, Point2D],
    perimeter_cost: float,
) -> float:
    """Scale-invariant Cauchy-Crofton geometric cut width estimate in bits.

    By the Cauchy-Crofton / Gaussian cut integral identity (ATG Section 2), the
    average projected wire cost over all sweep directions equals
    `(2 / pi) * shared_index_cost`. Dividing by the 2D hull diameter yields a
    scale-invariant lower bound on average sweep cut width.
    """
    if perimeter_cost <= 0.0 or len(positions) <= 1:
        return 0.0
    diam = _embedding_diameter(positions)
    if diam <= 1e-12:
        return 0.0
    return (2.0 / math.pi) * perimeter_cost / diam


def refine_embedding_perimeter(
    nodes: Sequence[int],
    hyperedges: Sequence[tuple[Sequence[int], float]],
    positions: Mapping[int, Point2D],
    *,
    max_passes: int = 4,
    max_evals: int = 160,
) -> tuple[dict[int, Point2D], float]:
    """Refine 2D vertex placements by local swaps minimizing `shared_index_cost`.

    Swapping two vertices' 2D positions preserves the exact point-set geometry
    (preventing coordinate collapse) while directly reducing exact
    `sum_nu half_perimeter(I_nu) * w_nu`.
    """
    n = len(nodes)
    pos = {u: positions[u] for u in nodes if u in positions}
    if n <= 2 or not hyperedges:
        return pos, 0.0

    idx_of = {u: i for i, u in enumerate(nodes)}
    px = [pos[u][0] for u in nodes]
    py = [pos[u][1] for u in nodes]

    edges_idx: list[tuple[list[int], float]] = []
    inc: list[list[int]] = [[] for _ in range(n)]
    edge_costs: list[float] = []
    for e, w in hyperedges:
        fw = float(w)
        if fw <= 0.0:
            continue
        e_idx = list(dict.fromkeys(idx_of[u] for u in e if u in idx_of))
        if len(e_idx) >= 2:
            eid = len(edges_idx)
            edges_idx.append((e_idx, fw))
            c = half_perimeter([(px[i], py[i]) for i in e_idx]) * fw
            edge_costs.append(c)
            for i in e_idx:
                inc[i].append(eid)

    if not edges_idx:
        return pos, 0.0

    total_cost = math.fsum(edge_costs)
    evals = 0

    for _ in range(max_passes):
        if evals >= max_evals:
            break
        improved = False
        # Focus swaps on vertices participating in the highest-perimeter hyperedges.
        ranked_edges = sorted(range(len(edges_idx)), key=lambda eid: edge_costs[eid], reverse=True)
        cand_verts: list[int] = []
        seen_v: set[int] = set()
        for eid in ranked_edges:
            for u in edges_idx[eid][0]:
                if u not in seen_v:
                    seen_v.add(u)
                    cand_verts.append(u)
            if len(cand_verts) >= 28:
                break

        for u in cand_verts:
            if evals >= max_evals:
                break
            # Compute target centroid of u's incident hyperedges
            if not inc[u]:
                continue
            cx = 0.0
            cy = 0.0
            w_sum = 0.0
            for eid in inc[u]:
                e_idx, fw = edges_idx[eid]
                inv_k = 1.0 / len(e_idx)
                ex = sum(px[i] for i in e_idx) * inv_k
                ey = sum(py[i] for i in e_idx) * inv_k
                cx += ex * fw
                cy += ey * fw
                w_sum += fw
            if w_sum <= 0.0:
                continue
            cx /= w_sum
            cy /= w_sum

            # Try swapping u with up to 3 vertices whose current coordinates lie closest to (cx, cy)
            partners = sorted(
                (i for i in range(n) if i != u),
                key=lambda i: (px[i] - cx) ** 2 + (py[i] - cy) ** 2,
            )[:3]

            for v in partners:
                if evals >= max_evals:
                    break
                evals += 1
                affected = set(inc[u])
                affected.update(inc[v])
                old_sub = math.fsum(edge_costs[eid] for eid in affected)
                # Tentatively swap coordinates
                px[u], px[v] = px[v], px[u]
                py[u], py[v] = py[v], py[u]
                new_costs: dict[int, float] = {}
                new_sub = 0.0
                for eid in affected:
                    e_idx, fw = edges_idx[eid]
                    nc = half_perimeter([(px[i], py[i]) for i in e_idx]) * fw
                    new_costs[eid] = nc
                    new_sub += nc
                if new_sub < old_sub - 1e-9:
                    for eid, nc in new_costs.items():
                        edge_costs[eid] = nc
                    total_cost += new_sub - old_sub
                    improved = True
                    break
                # Revert swap
                px[u], px[v] = px[v], px[u]
                py[u], py[v] = py[v], py[u]
        if not improved:
            break

    refined = {nodes[i]: (px[i], py[i]) for i in range(n)}
    return refined, max(0.0, total_cost)


def refine_order_local(
    order: Sequence[int],
    hyperedges: Sequence[tuple[Sequence[int], float]],
    *,
    max_passes: int = 4,
    max_evals: int = 120,
) -> tuple[int, ...]:
    """Local refinement of a linear vertex order minimizing `(peak, work, bit_rent)`.

    Note that in 1D, `total_bit_rent = sum_e span(e) * w_e` equals the exact 1D
    `shared_index_cost` (`half_perimeter` of each hyperedge's interval).
    """
    n = len(order)
    if n <= 2 or not hyperedges:
        return tuple(order)
    idx_of = {u: i for i, u in enumerate(order)}
    edges_idx: list[tuple[list[int], float]] = []
    for e, w in hyperedges:
        fw = float(w)
        if fw <= 0.0:
            continue
        e_idx = list(dict.fromkeys(idx_of[u] for u in e if u in idx_of))
        if len(e_idx) >= 2:
            edges_idx.append((e_idx, fw))
    if not edges_idx:
        return tuple(order)

    cur = list(range(n))
    best_cost = _cut_profile_indexed(cur, edges_idx, n)
    evals = 0

    for _ in range(max_passes):
        if evals >= max_evals:
            break
        improved = False
        # Compute exact per-cut widths to target bottleneck positions first
        pos = [0] * n
        for r, u in enumerate(cur):
            pos[u] = r
        diff = [0.0] * n
        e_bounds: list[tuple[int, int, float]] = []
        for e_idx, fw in edges_idx:
            lo = min(pos[u] for u in e_idx)
            hi = max(pos[u] for u in e_idx)
            if lo < hi:
                diff[lo] += fw
                diff[hi] -= fw
                e_bounds.append((lo, hi, fw))
        cuts: list[float] = []
        acc = 0.0
        peak_cut = 0.0
        for t in range(n - 1):
            acc += diff[t]
            b = acc if acc > 0.0 else 0.0
            cuts.append(b)
            if b > peak_cut:
                peak_cut = b

        # 1. Adjacent swaps near peak cuts and high-rent transitions
        swap_positions = [i for i in range(n - 1) if cuts[i] >= peak_cut - 1e-9]
        if len(swap_positions) < min(24, n - 1):
            extra = sorted(range(n - 1), key=lambda i: cuts[i], reverse=True)
            seen_sp = set(swap_positions)
            for i in extra:
                if i not in seen_sp:
                    seen_sp.add(i)
                    swap_positions.append(i)
                if len(swap_positions) >= min(24, n - 1):
                    break

        for i in swap_positions:
            if evals >= max_evals:
                break
            cur[i], cur[i + 1] = cur[i + 1], cur[i]
            evals += 1
            cand_cost = _cut_profile_indexed(cur, edges_idx, n)
            if cand_cost < best_cost:
                best_cost = cand_cost
                improved = True
            else:
                cur[i], cur[i + 1] = cur[i + 1], cur[i]

        # 2. Relocate endpoints of hyperedges crossing the peak cut
        if not improved and evals < max_evals and peak_cut > 0.0:
            peak_pos = cuts.index(peak_cut)
            crossing_verts: list[int] = []
            seen_cv: set[int] = set()
            for e_idx, fw in sorted(edges_idx, key=lambda item: item[1], reverse=True):
                lo = min(pos[u] for u in e_idx)
                hi = max(pos[u] for u in e_idx)
                if lo <= peak_pos < hi:
                    for u in (cur[lo], cur[hi]):
                        if u not in seen_cv:
                            seen_cv.add(u)
                            crossing_verts.append(u)
                if len(crossing_verts) >= 8:
                    break

            for u in crossing_verts:
                if evals >= max_evals or improved:
                    break
                cur_p = cur.index(u)
                targets = sorted({max(0, peak_pos - 1), peak_pos, min(n - 1, peak_pos + 1)})
                for tgt in targets:
                    if tgt == cur_p or evals >= max_evals:
                        continue
                    cand = list(cur)
                    item = cand.pop(cur_p)
                    cand.insert(tgt, item)
                    evals += 1
                    cand_cost = _cut_profile_indexed(cand, edges_idx, n)
                    if cand_cost < best_cost:
                        cur = cand
                        best_cost = cand_cost
                        improved = True
                        break

        if not improved:
            break

    return tuple(order[i] for i in cur)


def select_slicing_variables(
    nodes: Sequence[int],
    hyperedges: Sequence[tuple[Sequence[int], float]],
    positions: Mapping[int, Point2D],
    *,
    node_bits: Mapping[int, float] | None = None,
    node_names: Mapping[int, str | None] | None = None,
    peak_vars: Iterable[int] | None = None,
    limit: int | None = 5,
) -> tuple[SlicingCandidate, ...]:
    """Rank variables for exact index slicing by ATG `half_perimeter * log2(d)` drop.

    Conditioning/slicing a variable `v` removes it from every incident hyperedge `I_nu`,
    shrinking the planar shared-index cost by:
        Delta_perim(v) = sum_{nu ni v} w_nu * (half_perimeter(I_nu) - half_perimeter(I_nu \\ {v}))
    Variables with the largest `Delta_perim(v) / log2(|D_v|)` (prioritizing peak-cut
    variables when supplied) give the strongest frontier reduction per branching slice.
    """
    if not nodes or not hyperedges or not positions:
        return ()

    node_set = set(nodes)
    peak_set = set(peak_vars) if peak_vars is not None else set()
    perim_drop: dict[int, float] = {u: 0.0 for u in nodes}

    for edge, w in hyperedges:
        fw = float(w)
        if fw <= 0.0:
            continue
        verts = list(dict.fromkeys(u for u in edge if u in node_set and u in positions))
        k = len(verts)
        if k < 2:
            continue
        pts = [positions[u] for u in verts]
        base_hp = half_perimeter(pts)
        if base_hp <= 0.0:
            continue
        if k == 2:
            # Removing either endpoint eliminates the segment completely.
            delta = base_hp * fw
            perim_drop[verts[0]] += delta
            perim_drop[verts[1]] += delta
        else:
            # Only vertices on the convex hull can change half_perimeter when removed!
            hull_pts = set(convex_hull_2d(pts))
            for idx, u in enumerate(verts):
                if pts[idx] not in hull_pts:
                    continue
                rem_pts = pts[:idx] + pts[idx + 1:]
                rem_hp = half_perimeter(rem_pts)
                diff = (base_hp - rem_hp) * fw
                if diff > 0.0:
                    perim_drop[u] += diff

    cands: list[SlicingCandidate] = []
    for u in nodes:
        drop = perim_drop[u]
        if drop <= 1e-12:
            continue
        dbits = float(node_bits.get(u, 1.0)) if node_bits is not None else 1.0
        eff_bits = max(dbits, 1e-9)
        cands.append(
            SlicingCandidate(
                nid=u,
                name=node_names.get(u) if node_names is not None else None,
                perimeter_drop=drop,
                domain_bits=dbits,
                drop_per_bit=drop / eff_bits,
                in_peak_cut=(u in peak_set),
            )
        )

    cands.sort(
        key=lambda c: (
            round(c.drop_per_bit * (1.25 if c.in_peak_cut else 1.0), 9),
            round(c.perimeter_drop, 9),
            c.in_peak_cut,
            -c.domain_bits,
            -c.nid,
        ),
        reverse=True,
    )
    if limit is not None:
        cands = cands[:limit]
    return tuple(cands)


def geometric_sweep_order(
    nodes: Sequence[int],
    hyperedges: Sequence[tuple[Sequence[int], float]],
    *,
    num_angles: int = 36,
    refine_perimeter: bool = True,
) -> SweepLayout:
    """Embed hypergraph in R^2, refine placements via `half_perimeter`, and sweep."""
    positions = embed_hypergraph_2d(nodes, hyperedges)
    n = len(nodes)
    if n <= 1:
        return SweepLayout(positions, 0.0, tuple(nodes), 0.0, 0.0, 0.0, 0.0, 0.0)

    if refine_perimeter and n <= 400 and hyperedges:
        positions, _ = refine_embedding_perimeter(nodes, hyperedges, positions)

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
        return SweepLayout(positions, 0.0, tuple(nodes), 0.0, 0.0, 0.0, 0.0, 0.0)

    eff_angles = num_angles if (num_angles != 36 or n <= 1500) else 12
    idxs = list(range(n))
    best_cost = (float("inf"), float("inf"), float("inf"))
    best_angle = 0.0
    best_order_idx: list[int] = idxs

    for k in range(eff_angles):
        theta = math.pi * k / eff_angles
        gx, gy = math.cos(theta), math.sin(theta)
        proj = [gx * px[i] + gy * py[i] for i in range(n)]
        ordered_idx = sorted(idxs, key=lambda i: (proj[i], nodes[i]))
        cost = _cut_profile_indexed(ordered_idx, edges_idx, n)
        if cost < best_cost:
            best_cost = cost
            best_angle = theta
            best_order_idx = ordered_idx

    geom_cut = geometric_cut_lower_bound(positions, perim_cost)
    return SweepLayout(
        positions=positions,
        sweep_angle=best_angle,
        order=tuple(nodes[i] for i in best_order_idx),
        perimeter_cost=perim_cost,
        peak_cut_bits=best_cost[0],
        total_work_bits=best_cost[1],
        total_bit_rent=best_cost[2],
        geometric_cut_bits=geom_cut,
    )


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


from twofoil.gaussian import (
    GaussianSweepResult,
    gaussian_sweep_order,
    gaussian_sweep_orders,
)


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


def assess_cut_compression(
    cut_rank: float,
    eps: float,
    *,
    frac_bits: int = 0,
    mod_bits: int = 64,
    max_rank: int | None = None,
    min_compression_ratio: float = 0.85,
) -> CompressionAssessment:
    """Gate approximate SVD truncation using ATG Theorem 2.1 (`rank_lower_bound`).

    Tests whether tolerance `eps` with fixed-point precision `frac_bits` and
    modular wraparound `mod_bits` can compress a cut of rank `cut_rank`:
    - If `max_rank` is set and `min_rank > max_rank`, low-rank compression to
      `max_rank` is provably impossible (`recommendation="slice_or_mc"`).
    - If `min_rank / cut_rank >= min_compression_ratio`, SVD cannot achieve
      meaningful savings (`recommendation="keep_exact"` — skip SVD).
    - Otherwise returns `compressible=True` (`recommendation="svd_truncate"`).
    """
    if cut_rank <= 0.0:
        raise ValueError("cut_rank must be positive")
    if not (0.0 < min_compression_ratio <= 1.0):
        raise ValueError("min_compression_ratio must be in (0, 1]")
    if max_rank is not None and (type(max_rank) is not int or max_rank < 1):
        raise ValueError("max_rank must be a positive integer or None")

    min_rk = rank_lower_bound(cut_rank, eps, frac_bits=frac_bits, mod_bits=mod_bits)
    ratio = min(1.0, min_rk / cut_rank) if cut_rank > 0.0 else 0.0
    if max_rank is not None and min_rk > max_rank + 1e-9:
        return CompressionAssessment(
            cut_rank=float(cut_rank),
            min_rank=min_rk,
            retention_ratio=ratio,
            compressible=False,
            eps=float(eps),
            frac_bits=frac_bits,
            mod_bits=mod_bits,
            max_rank=max_rank,
            recommendation="slice_or_mc",
        )
    if ratio >= min_compression_ratio - 1e-12:
        return CompressionAssessment(
            cut_rank=float(cut_rank),
            min_rank=min_rk,
            retention_ratio=ratio,
            compressible=False,
            eps=float(eps),
            frac_bits=frac_bits,
            mod_bits=mod_bits,
            max_rank=max_rank,
            recommendation="keep_exact",
        )
    return CompressionAssessment(
        cut_rank=float(cut_rank),
        min_rank=min_rk,
        retention_ratio=ratio,
        compressible=True,
        eps=float(eps),
        frac_bits=frac_bits,
        mod_bits=mod_bits,
        max_rank=max_rank,
        recommendation="svd_truncate",
    )


def budget_precision(
    cut_rank: float,
    eps: float,
    *,
    frac_bits: int = 0,
    min_retention: float = 0.9,
) -> PrecisionBudget:
    """Choose minimum `mod_bits` via ATG Theorem 2.1 to prevent silent rank collapse.

    Solves `rank_lower_bound(cut_rank, eps, frac_bits=frac_bits, mod_bits=q) >= min_retention * cut_rank`
    for the smallest integer `q >= 1`.
    """
    if cut_rank <= 0.0:
        raise ValueError("cut_rank must be positive")
    if not (0.0 <= eps < 1.0):
        raise ValueError(f"eps must satisfy 0 <= eps < 1, got {eps}")
    if type(frac_bits) is not int or frac_bits < 0:
        raise ValueError("frac_bits must be a nonnegative integer")
    if not (0.0 < min_retention <= 1.0):
        raise ValueError("min_retention must be in (0, 1]")

    ceiling = 1.0 - eps * eps
    if min_retention >= ceiling:
        if eps == 0.0 and frac_bits == 0 and min_retention == 1.0:
            q = 1
        else:
            raise ValueError(
                f"min_retention={min_retention} is unattainable at eps={eps} "
                f"(Theorem 2.1 ceiling is 1 - eps^2 = {ceiling:.6f})"
            )
    else:
        penalty = math.log2(1.0 + eps / math.sqrt(ceiling))
        q_float = (min_retention * frac_bits + ceiling * penalty) / (ceiling - min_retention)
        q = max(1, math.ceil(q_float))
        while rank_lower_bound(cut_rank, eps, frac_bits=frac_bits, mod_bits=q) < min_retention * cut_rank - 1e-12:
            q += 1

    guaranteed = rank_lower_bound(cut_rank, eps, frac_bits=frac_bits, mod_bits=q)
    return PrecisionBudget(
        frac_bits=frac_bits,
        mod_bits=q,
        eps=float(eps),
        min_retention=float(min_retention),
        achieved_retention=guaranteed / cut_rank,
        guaranteed_rank=guaranteed,
    )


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


def graphic_matroid_capacity(
    edges: Sequence[tuple[object, object]],
    positions: Mapping[object, Sequence[float]] | None = None,
    *,
    scores: Sequence[float] | None = None,
    trials: int = 400,
    seed: int = 0,
    base2: bool = True,
) -> float:
    """ATG Appendix B (Theorem B.1) capacity for the graphic matroid of `edges`.

    Each edge `e = (u, v)` corresponds to the oriented incidence vector `e_u - e_v`
    placed at the 2D midpoint `(pos[u] + pos[v]) / 2` (using a 2D spectral embedding
    of the graph when `positions` is omitted).

    For small graphs (`|V| <= 16` and `|E| <= 32`), invokes `matroid_capacity()`
    directly on the explicit incidence vectors. For larger graphs (e.g. a 15x15
    grid), uses exact Union-Find (Kruskal's algorithm) with the identical isotropic
    logistic law, producing the mathematically identical estimator in O(E log E) per trial.
    """
    if not edges:
        return 0.0
    if scores is not None and len(scores) != len(edges):
        raise ValueError("scores length must match edges length")

    # Map vertices to dense indices 0..n-1
    v2i: dict[object, int] = {}
    edge_uv: list[tuple[int, int]] = []
    for u, v in edges:
        iu = v2i.get(u)
        if iu is None:
            iu = len(v2i)
            v2i[u] = iu
        iv = v2i.get(v)
        if iv is None:
            iv = len(v2i)
            v2i[v] = iv
        edge_uv.append((iu, iv))

    n_verts = len(v2i)
    if positions is None:
        v_hyperedges = [((iu, iv), 1.0) for iu, iv in edge_uv if iu != iv]
        pos_idx = embed_hypergraph_2d(list(range(n_verts)), v_hyperedges)
        dim = 2
        points: list[tuple[float, ...]] = [
            (
                0.5 * (pos_idx[iu][0] + pos_idx[iv][0]),
                0.5 * (pos_idx[iu][1] + pos_idx[iv][1]),
            )
            for iu, iv in edge_uv
        ]
    else:
        sample_pt = next(iter(positions.values()))
        dim = len(sample_pt)
        points = [
            tuple(0.5 * (float(positions[u][d]) + float(positions[v][d])) for d in range(dim))
            for u, v in edges
        ]

    if n_verts <= 16 and len(edges) <= 32:
        vectors: list[list[float]] = []
        for iu, iv in edge_uv:
            vec = [0.0] * n_verts
            if iu != iv:
                vec[iu] = 1.0
                vec[iv] = -1.0
            vectors.append(vec)
        return matroid_capacity(
            vectors,
            points,
            scores=scores,
            trials=trials,
            seed=seed,
            base2=base2,
        )

    s = len(edges)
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
        parent = list(range(n_verts))
        rank = [0] * n_verts
        total = 0.0
        for w_val, idx in weights:
            iu, iv = edge_uv[idx]
            if iu == iv:
                continue
            ru = iu
            while parent[ru] != ru:
                parent[ru] = parent[parent[ru]]
                ru = parent[ru]
            rv = iv
            while parent[rv] != rv:
                parent[rv] = parent[parent[rv]]
                rv = parent[rv]
            if ru != rv:
                if rank[ru] < rank[rv]:
                    ru, rv = rv, ru
                parent[rv] = ru
                if rank[ru] == rank[rv]:
                    rank[ru] += 1
                total += w_val
        acc += total
    est = acc / trials
    return est / math.log(2.0) if base2 else est
