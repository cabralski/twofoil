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

import math
import random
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
    """Deterministic 2D planar layout minimizing weighted hyperedge perimeter stretch.

    Nodes connected by heavy hyperedges pull toward their hyperedge centroids,
    while gentle repulsion prevents collapse onto a single point.
    """
    n = len(nodes)
    if n == 0:
        return {}
    if n == 1:
        return {nodes[0]: (0.0, 0.0)}

    # Deterministic circle initialization (preserves natural index locality)
    pos: dict[int, list[float]] = {}
    for idx, node in enumerate(nodes):
        theta = 2.0 * math.pi * idx / n
        pos[node] = [math.cos(theta), math.sin(theta)]

    filtered_edges = [
        ([u for u in edge if u in pos], float(w))
        for edge, w in hyperedges
        if w > 0
    ]
    filtered_edges = [(e, w) for e, w in filtered_edges if len(e) >= 2]
    if not filtered_edges:
        return {k: (v[0], v[1]) for k, v in pos.items()}

    # Coordinate relaxation toward hyperedge centroids + unit-variance normalization
    lr = 0.25
    repulse = 0.02 / max(1, n)
    for step in range(steps):
        forces: dict[int, list[float]] = {u: [0.0, 0.0] for u in nodes}
        # Attraction to hyperedge centroid (approximates perimeter gradient)
        for edge, w in filtered_edges:
            cx = sum(pos[u][0] for u in edge) / len(edge)
            cy = sum(pos[u][1] for u in edge) / len(edge)
            scale = w / len(edge)
            for u in edge:
                dx = cx - pos[u][0]
                dy = cy - pos[u][1]
                dist = math.hypot(dx, dy) + 1e-6
                forces[u][0] += scale * dx / dist
                forces[u][1] += scale * dy / dist
        # Pairwise repulsion (capped to O(n) neighbors for large n)
        if n <= 80:
            for i in range(n):
                u = nodes[i]
                ux, uy = pos[u]
                for j in range(i + 1, n):
                    v = nodes[j]
                    dx = ux - pos[v][0]
                    dy = uy - pos[v][1]
                    d2 = dx * dx + dy * dy + 1e-3
                    f = repulse / d2
                    forces[u][0] += f * dx
                    forces[u][1] += f * dy
                    forces[v][0] -= f * dx
                    forces[v][1] -= f * dy

        decay = lr / (1.0 + 0.05 * step)
        for u in nodes:
            pos[u][0] += decay * forces[u][0]
            pos[u][1] += decay * forces[u][1]

        # Re-center and normalize RMS radius to 1 so coordinates stay well-conditioned
        mx = sum(p[0] for p in pos.values()) / n
        my = sum(p[1] for p in pos.values()) / n
        rms = math.sqrt(
            sum((p[0] - mx) ** 2 + (p[1] - my) ** 2 for p in pos.values()) / n
        )
        if rms > 1e-9:
            for u in nodes:
                pos[u][0] = (pos[u][0] - mx) / rms
                pos[u][1] = (pos[u][1] - my) / rms

    return {u: (p[0], p[1]) for u, p in pos.items()}


def geometric_sweep_order(
    nodes: Sequence[int],
    hyperedges: Sequence[tuple[Sequence[int], float]],
    *,
    num_angles: int = 36,
) -> SweepLayout:
    """Embed hypergraph in R^2 and choose the sweep direction minimizing peak cut width."""
    positions = embed_hypergraph_2d(nodes, hyperedges)
    if len(nodes) <= 1:
        return SweepLayout(positions, 0.0, tuple(nodes), 0.0, 0.0)

    active_edges = [
        (set(e), float(w)) for e, w in hyperedges if len(e) >= 2 and w > 0
    ]
    # Perimeter cost w(Y) = sum Delta(e) * w
    perim_cost = 0.0
    for e_set, w in active_edges:
        pts = [positions[u] for u in e_set if u in positions]
        if len(pts) >= 2:
            perim_cost += half_perimeter(pts) * w

    best_peak = float("inf")
    best_rent = float("inf")
    best_angle = 0.0
    best_order = tuple(nodes)

    for k in range(num_angles):
        theta = math.pi * k / num_angles
        gx, gy = math.cos(theta), math.sin(theta)
        ordered = tuple(
            sorted(nodes, key=lambda u: (gx * positions[u][0] + gy * positions[u][1], u))
        )
        peak, rent = _cut_profile(ordered, active_edges)
        if (peak, rent) < (best_peak, best_rent):
            best_peak = peak
            best_rent = rent
            best_angle = theta
            best_order = ordered

    return SweepLayout(
        positions=positions,
        sweep_angle=best_angle,
        order=best_order,
        perimeter_cost=perim_cost,
        peak_cut_bits=best_peak,
    )


def _cut_profile(
    order: Sequence[int],
    edges: Sequence[tuple[set[int], float]],
) -> tuple[float, float]:
    """Compute (peak_cut_bits, total_memory_rent_bits) along a linear sweep order."""
    if not order or not edges:
        return 0.0, 0.0
    pos_idx = {u: i for i, u in enumerate(order)}
    spans: list[tuple[int, int, float]] = []
    for e, w in edges:
        idxs = [pos_idx[u] for u in e if u in pos_idx]
        if len(idxs) >= 2:
            spans.append((min(idxs), max(idxs), w))
    if not spans:
        return 0.0, 0.0

    peak = 0.0
    rent = 0.0
    for t in range(len(order) - 1):
        cut = 0.0
        for lo, hi, w in spans:
            if lo <= t < hi:
                cut += w
        if cut > peak:
            peak = cut
        rent += cut
    return peak, rent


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
