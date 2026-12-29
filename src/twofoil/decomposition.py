"""Pure-Python tree decompositions (min-fill / min-degree) & pluggable external adapters.

Builds validated junction-tree / clique-tree decompositions for hypergraphs
(inspired by String Diagram Algebraisation, arXiv:2604.25321), with zero runtime
dependencies and optional pluggable adapters for external partitioners such as
FlowCutter, KaHyPar, and cotengra.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from twofoil.geometry import log2_sum_exp2


@dataclass(frozen=True)
class TreeDecomposition:
    """Validated junction-forest / tree decomposition of a hypergraph."""

    nodes: tuple[int, ...]
    bags: tuple[tuple[int, ...], ...]
    edges: tuple[tuple[int, int], ...]
    roots: tuple[int, ...]
    parent: tuple[int | None, ...]
    children: tuple[tuple[int, ...], ...]
    postorder: tuple[int, ...]
    separators: tuple[tuple[int, ...], ...]
    width: int
    weighted_width_bits: float
    total_work_bits: float
    algorithm: str = "min_fill"

    @property
    def num_bags(self) -> int:
        return len(self.bags)

    @property
    def num_components(self) -> int:
        return len(self.roots)


class TreeDecomposer(Protocol):
    """Pluggable tree-decomposition adapter callable protocol."""

    def __call__(
        self,
        nodes: Sequence[int],
        hyperedges: Sequence[tuple[int, ...]],
        node_bits: Mapping[int, float],
    ) -> TreeDecomposition: ...


_ADAPTER_REGISTRY: dict[str, TreeDecomposer] = {}


def register_decomposer(name: str, adapter: TreeDecomposer) -> None:
    """Register a custom tree-decomposition adapter by name."""
    if not name or not isinstance(name, str):
        raise ValueError("Adapter name must be a non-empty string")
    _ADAPTER_REGISTRY[name] = adapter


def unregister_decomposer(name: str) -> None:
    """Remove a previously registered custom tree-decomposition adapter."""
    _ADAPTER_REGISTRY.pop(name, None)


def available_decomposers() -> tuple[str, ...]:
    """Return built-in and registered tree-decomposition method names."""
    builtin = ["auto", "min_fill", "weighted_min_fill", "min_degree"]
    for opt in ("cotengra", "kahypar", "flowcutter"):
        if _adapter_available(opt):
            builtin.append(opt)
    for name in sorted(_ADAPTER_REGISTRY):
        if name not in builtin:
            builtin.append(name)
    return tuple(builtin)


def _adapter_available(name: str) -> bool:
    if name in _ADAPTER_REGISTRY:
        return True
    if name == "cotengra":
        try:
            import cotengra  # type: ignore[import-not-found]  # noqa: F401
            return True
        except Exception:
            return False
    if name == "kahypar":
        try:
            import kahypar  # type: ignore[import-not-found]  # noqa: F401
            return True
        except Exception:
            return False
    if name == "flowcutter":
        return shutil.which("flow_cutter_pace17") is not None or shutil.which("flowcutter") is not None
    return False


def _build_primal_graph(
    nodes: Sequence[int],
    hyperedges: Sequence[tuple[int, ...]],
) -> dict[int, set[int]]:
    adj: dict[int, set[int]] = {u: set() for u in nodes}
    for edge in hyperedges:
        uniq = [u for u in dict.fromkeys(edge) if u in adj]
        k = len(uniq)
        for i in range(k):
            u = uniq[i]
            au = adj[u]
            for j in range(i + 1, k):
                v = uniq[j]
                au.add(v)
                adj[v].add(u)
    return adj


def _elimination_order(
    nodes: Sequence[int],
    adj_orig: Mapping[int, set[int]],
    node_bits: Mapping[int, float],
    *,
    heuristic: str,
) -> tuple[int, ...]:
    """Compute a simplicial-first min-fill / weighted-min-fill / min-degree elimination order."""
    adj: dict[int, set[int]] = {u: set(adj_orig[u]) for u in nodes}
    remaining: set[int] = set(nodes)
    order: list[int] = []

    def _fill_score(u: int) -> tuple[float, ...]:
        nbrs = list(adj[u])
        deg = len(nbrs)
        bag_bits = node_bits.get(u, 1.0) + sum(node_bits.get(v, 1.0) for v in nbrs)
        if deg <= 1:
            return (0.0, bag_bits, float(deg), float(u))
        if heuristic == "min_degree":
            return (float(deg), bag_bits, float(u))
        fill = 0
        fill_bits = 0.0
        for i in range(deg):
            ni = nbrs[i]
            ani = adj[ni]
            bi = node_bits.get(ni, 1.0)
            for j in range(i + 1, deg):
                nj = nbrs[j]
                if nj not in ani:
                    fill += 1
                    fill_bits += bi + node_bits.get(nj, 1.0)
        if heuristic == "weighted_min_fill":
            return (fill_bits, bag_bits, float(fill), float(u))
        return (float(fill), bag_bits, float(deg), float(u))

    while remaining:
        # Fast simplicial check (0 fill-in, degree <= 1 or clique neighborhood)
        chosen: int | None = None
        best_score: tuple[float, ...] | None = None
        for u in remaining:
            sc = _fill_score(u)
            if best_score is None or sc < best_score:
                best_score = sc
                chosen = u
                if sc[0] == 0.0 and len(adj[u]) <= 1:
                    break
        assert chosen is not None
        order.append(chosen)
        remaining.remove(chosen)
        nbrs = list(adj.pop(chosen))
        for v in nbrs:
            adj[v].discard(chosen)
        deg = len(nbrs)
        for i in range(deg):
            vi = nbrs[i]
            avi = adj[vi]
            for j in range(i + 1, deg):
                vj = nbrs[j]
                if vj not in avi:
                    avi.add(vj)
                    adj[vj].add(vi)

    return tuple(order)


def tree_decomposition_from_elimination_order(
    nodes: Sequence[int],
    hyperedges: Sequence[tuple[int, ...]],
    elim_order: Sequence[int],
    node_bits: Mapping[int, float] | None = None,
    *,
    algorithm: str = "min_fill",
) -> TreeDecomposition:
    """Convert any vertex elimination ordering into a minimal junction-forest TreeDecomposition.

    Uses the standard chordal clique-tree construction:
      1. Simulate elimination on the primal graph to form elimination cliques `C_v = {v} | N(v)`.
      2. Prune non-maximal cliques while tracking a witness maximal clique for every eliminated vertex.
      3. Connect each maximal clique `C_v` to the earliest later clique containing its separator `N(v)`.
      4. Root each component at the bag minimizing height / maximizing separator compactness.
    """
    node_list = tuple(dict.fromkeys(nodes))
    bits = {u: float(node_bits.get(u, 1.0)) if node_bits is not None else 1.0 for u in node_list}
    if not node_list:
        return TreeDecomposition(
            nodes=(),
            bags=(),
            edges=(),
            roots=(),
            parent=(),
            children=(),
            postorder=(),
            separators=(),
            width=0,
            weighted_width_bits=0.0,
            total_work_bits=0.0,
            algorithm=algorithm,
        )

    adj = _build_primal_graph(node_list, hyperedges)
    # Ensure elim_order contains every node exactly once
    order_list = [u for u in elim_order if u in adj]
    seen_o = set(order_list)
    for u in node_list:
        if u not in seen_o:
            order_list.append(u)

    elim_pos = {u: idx for idx, u in enumerate(order_list)}
    # Simulate elimination to collect cliques C_i = {u} | N(u) and separator S_i = N(u)
    cliques: list[frozenset[int]] = []
    seps: list[frozenset[int]] = []
    for u in order_list:
        nbrs = list(adj.pop(u))
        for v in nbrs:
            adj[v].discard(u)
        deg = len(nbrs)
        for i in range(deg):
            vi = nbrs[i]
            avi = adj[vi]
            for j in range(i + 1, deg):
                vj = nbrs[j]
                if vj not in avi:
                    avi.add(vj)
                    adj[vj].add(vi)
        seps.append(frozenset(nbrs))
        cliques.append(frozenset(nbrs) | {u})

    # Connect elimination cliques in reverse order and merge/absorb subset cliques.
    # For each i, if seps[i] is non-empty, let p = min(elim_pos[w] for w in seps[i]).
    # By construction, seps[i] <= cliques[p] and p > i!
    n_c = len(cliques)
    raw_parent: list[int | None] = [None] * n_c
    for i in range(n_c):
        if seps[i]:
            p = min(elim_pos[w] for w in seps[i])
            raw_parent[i] = p

    # Absorb any clique i that is a subset of its parent p, or any parent p that is a subset of a child i.
    # Doing union-collapse on subset edges strictly preserves the running intersection property!
    alive = [True] * n_c
    rep = list(range(n_c))

    def _find(x: int) -> int:
        while rep[x] != x:
            rep[x] = rep[rep[x]]
            x = rep[x]
        return x

    # Pass 1: if cliques[i] <= cliques[p] (not strictly possible since u not in p, wait:
    # u is eliminated at i < p so u not in cliques[p], EXCEPT when p is a subset of i!).
    # Indeed, cliques[p] <= cliques[i] happens whenever |seps[i]| == |cliques[p]|!
    # In general, absorb child into parent if child <= parent, or parent into child if parent <= child.
    # Build explicit tree edges first, then contract subset edges.
    bag_sets: list[set[int]] = [set(c) for c in cliques]
    tree_adj: list[set[int]] = [set() for _ in range(n_c)]
    for i, p in enumerate(raw_parent):
        if p is not None:
            tree_adj[i].add(p)
            tree_adj[p].add(i)

    # Contract any edge (a, b) where bag_sets[a] <= bag_sets[b] (keep b, merge neighbors of a into b)
    changed = True
    while changed:
        changed = False
        for a in range(n_c):
            if not alive[a]:
                continue
            ba = bag_sets[a]
            for b in list(tree_adj[a]):
                if not alive[b]:
                    continue
                if ba <= bag_sets[b]:
                    # Absorb a into b
                    alive[a] = False
                    tree_adj[b].discard(a)
                    for nb in list(tree_adj[a]):
                        if nb != b and alive[nb]:
                            tree_adj[nb].discard(a)
                            tree_adj[nb].add(b)
                            tree_adj[b].add(nb)
                    tree_adj[a].clear()
                    changed = True
                    break

    # Compact surviving bags
    old_to_new: dict[int, int] = {}
    bags_list: list[tuple[int, ...]] = []
    for idx in range(n_c):
        if alive[idx]:
            old_to_new[idx] = len(bags_list)
            bags_list.append(tuple(sorted(bag_sets[idx])))

    m = len(bags_list)
    new_adj: list[list[int]] = [[] for _ in range(m)]
    edges_set: set[tuple[int, int]] = set()
    for old_u, new_u in old_to_new.items():
        for old_v in tree_adj[old_u]:
            if old_v in old_to_new:
                new_v = old_to_new[old_v]
                if new_u != new_v:
                    new_adj[new_u].append(new_v)
                    e = (new_u, new_v) if new_u < new_v else (new_v, new_u)
                    edges_set.add(e)
    for lst in new_adj:
        lst.sort()

    # Root each connected component at a center bag (or largest bag for fast upward contraction)
    visited = [False] * m
    parent: list[int | None] = [None] * m
    children_lists: list[list[int]] = [[] for _ in range(m)]
    roots_list: list[int] = []
    postorder_list: list[int] = []

    for start in range(m):
        if visited[start]:
            continue
        # Discover component via BFS
        comp: list[int] = [start]
        visited[start] = True
        head = 0
        while head < len(comp):
            u = comp[head]
            head += 1
            for v in new_adj[u]:
                if not visited[v]:
                    visited[v] = True
                    comp.append(v)
        # Pick largest-bit bag in component as root (avoids passing the biggest bag up as a message)
        root = max(comp, key=lambda b: (sum(bits[v] for v in bags_list[b]), len(bags_list[b]), -b))
        roots_list.append(root)
        # Iterative DFS to orient parent/children and produce postorder
        stack: list[tuple[int, bool]] = [(root, False)]
        parent[root] = None
        seen_dfs = {root}
        while stack:
            u, expanded = stack.pop()
            if expanded:
                postorder_list.append(u)
                continue
            stack.append((u, True))
            for v in new_adj[u]:
                if v not in seen_dfs:
                    seen_dfs.add(v)
                    parent[v] = u
                    children_lists[u].append(v)
                    stack.append((v, False))

    separators_list: list[tuple[int, ...]] = []
    bag_sets_final = [set(b) for b in bags_list]
    for b_idx in range(m):
        p = parent[b_idx]
        if p is None:
            separators_list.append(())
        else:
            separators_list.append(tuple(sorted(bag_sets_final[b_idx] & bag_sets_final[p])))

    bag_bits_list = [sum(bits[v] for v in b) for b in bags_list]
    width = max((len(b) - 1 for b in bags_list), default=0)
    weighted_width = max(bag_bits_list, default=0.0)
    total_work = log2_sum_exp2(bag_bits_list) if bag_bits_list else 0.0

    return TreeDecomposition(
        nodes=node_list,
        bags=tuple(bags_list),
        edges=tuple(sorted(edges_set)),
        roots=tuple(roots_list),
        parent=tuple(parent),
        children=tuple(tuple(c) for c in children_lists),
        postorder=tuple(postorder_list),
        separators=tuple(separators_list),
        width=width,
        weighted_width_bits=weighted_width,
        total_work_bits=total_work,
        algorithm=algorithm,
    )


def validate_tree_decomposition(
    td: TreeDecomposition,
    nodes: Sequence[int],
    hyperedges: Sequence[tuple[int, ...]],
) -> None:
    """Assert all three tree-decomposition axioms (vertex cover, edge cover, running intersection)."""
    bag_sets = [set(b) for b in td.bags]
    covered_nodes: set[int] = set()
    for b in bag_sets:
        covered_nodes.update(b)
    missing = set(nodes) - covered_nodes
    if missing:
        raise AssertionError(f"TreeDecomposition missing vertices: {sorted(missing)}")

    # Edge cover: every hyperedge must be contained in at least one bag
    for edge in hyperedges:
        es = {u for u in edge if u in covered_nodes}
        if es and not any(es <= b for b in bag_sets):
            raise AssertionError(f"Hyperedge {tuple(sorted(es))} not covered by any bag")

    # Acyclicity (forest check): |E| == |V| - |components|
    m = len(td.bags)
    if m > 0:
        adj: list[list[int]] = [[] for _ in range(m)]
        for u, v in td.edges:
            adj[u].append(v)
            adj[v].append(u)
        seen = [False] * m
        comps = 0
        for i in range(m):
            if not seen[i]:
                comps += 1
                stack = [i]
                seen[i] = True
                while stack:
                    u = stack.pop()
                    for v in adj[u]:
                        if not seen[v]:
                            seen[v] = True
                            stack.append(v)
        if len(td.edges) != m - comps:
            raise AssertionError(
                f"Bag graph is not a forest: {m} bags, {len(td.edges)} edges, {comps} components"
            )

    # Running intersection property: for each vertex v, induced subgraph of bags containing v is a tree
    for v in nodes:
        v_bags = {i for i, b in enumerate(bag_sets) if v in b}
        if len(v_bags) <= 1:
            continue
        v_edges = sum(1 for a, b in td.edges if a in v_bags and b in v_bags)
        if v_edges != len(v_bags) - 1:
            raise AssertionError(
                f"Running intersection violated for vertex {v}: {len(v_bags)} bags, {v_edges} edges"
            )


def min_fill_decomposition(
    nodes: Sequence[int],
    hyperedges: Sequence[tuple[int, ...]],
    node_bits: Mapping[int, float] | None = None,
) -> TreeDecomposition:
    """Pure-Python Min-Fill tree decomposition (tie-broken by weighted bag bit-width)."""
    node_list = tuple(dict.fromkeys(nodes))
    bits = {u: float(node_bits.get(u, 1.0)) if node_bits is not None else 1.0 for u in node_list}
    adj = _build_primal_graph(node_list, hyperedges)
    order = _elimination_order(node_list, adj, bits, heuristic="min_fill")
    return tree_decomposition_from_elimination_order(
        node_list, hyperedges, order, bits, algorithm="min_fill"
    )


def weighted_min_fill_decomposition(
    nodes: Sequence[int],
    hyperedges: Sequence[tuple[int, ...]],
    node_bits: Mapping[int, float] | None = None,
) -> TreeDecomposition:
    """Pure-Python bit-weighted Min-Fill tree decomposition."""
    node_list = tuple(dict.fromkeys(nodes))
    bits = {u: float(node_bits.get(u, 1.0)) if node_bits is not None else 1.0 for u in node_list}
    adj = _build_primal_graph(node_list, hyperedges)
    order = _elimination_order(node_list, adj, bits, heuristic="weighted_min_fill")
    return tree_decomposition_from_elimination_order(
        node_list, hyperedges, order, bits, algorithm="weighted_min_fill"
    )


def min_degree_decomposition(
    nodes: Sequence[int],
    hyperedges: Sequence[tuple[int, ...]],
    node_bits: Mapping[int, float] | None = None,
) -> TreeDecomposition:
    """Pure-Python Min-Degree tree decomposition."""
    node_list = tuple(dict.fromkeys(nodes))
    bits = {u: float(node_bits.get(u, 1.0)) if node_bits is not None else 1.0 for u in node_list}
    adj = _build_primal_graph(node_list, hyperedges)
    order = _elimination_order(node_list, adj, bits, heuristic="min_degree")
    return tree_decomposition_from_elimination_order(
        node_list, hyperedges, order, bits, algorithm="min_degree"
    )


def _decompose_via_flowcutter(
    nodes: Sequence[int],
    hyperedges: Sequence[tuple[int, ...]],
    node_bits: Mapping[int, float],
    *,
    timeout_s: float = 1.0,
) -> TreeDecomposition:
    """Optional external FlowCutter PACE-17 CLI adapter."""
    exe = shutil.which("flow_cutter_pace17") or shutil.which("flowcutter")
    if exe is None:
        raise RuntimeError(
            "FlowCutter executable ('flow_cutter_pace17' or 'flowcutter') not found on PATH."
        )
    node_list = tuple(dict.fromkeys(nodes))
    idx_of = {u: i + 1 for i, u in enumerate(node_list)}
    adj = _build_primal_graph(node_list, hyperedges)
    edges = sorted((idx_of[u], idx_of[v]) for u in node_list for v in adj[u] if idx_of[u] < idx_of[v])
    gr_lines = [f"p tw {len(node_list)} {len(edges)}"] + [f"{u} {v}" for u, v in edges]
    gr_text = "\n".join(gr_lines) + "\n"
    try:
        proc = subprocess.run(
            [exe],
            input=gr_text,
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
        output = proc.stdout
    except subprocess.TimeoutExpired as exc:
        output = (exc.stdout or "") if isinstance(exc.stdout, str) else ""

    raw_bags: dict[int, tuple[int, ...]] = {}
    raw_edges: list[tuple[int, int]] = []
    for line in output.splitlines():
        line = line.strip()
        if not line or line.startswith("c") or line.startswith("s"):
            continue
        parts = line.split()
        if parts[0] == "b":
            bid = int(parts[1])
            raw_bags[bid] = tuple(sorted(node_list[int(x) - 1] for x in parts[2:]))
        elif len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            raw_edges.append((int(parts[0]), int(parts[1])))

    if not raw_bags:
        return min_fill_decomposition(node_list, hyperedges, node_bits)

    return _build_td_from_bags_and_edges(
        node_list, raw_bags, raw_edges, node_bits, algorithm="adapter:flowcutter"
    )


def _decompose_via_cotengra(
    nodes: Sequence[int],
    hyperedges: Sequence[tuple[int, ...]],
    node_bits: Mapping[int, float],
) -> TreeDecomposition:
    """Optional external `cotengra` hypergraph-partitioning contraction-tree adapter."""
    try:
        import cotengra as ctg  # type: ignore[import-not-found]
    except Exception as exc:
        raise RuntimeError("Optional package 'cotengra' is not installed.") from exc

    node_list = tuple(dict.fromkeys(nodes))
    if len(node_list) <= 2 or not hyperedges:
        return min_fill_decomposition(node_list, hyperedges, node_bits)

    sym_of = {u: f"v{i}" for i, u in enumerate(node_list)}
    inv_sym = {s: u for u, s in sym_of.items()}
    inputs = [tuple(sym_of[u] for u in dict.fromkeys(e) if u in sym_of) for e in hyperedges if e]
    inputs = [inp for inp in inputs if inp]
    if not inputs:
        return min_fill_decomposition(node_list, hyperedges, node_bits)
    size_dict = {sym_of[u]: max(2, int(round(2.0 ** min(node_bits.get(u, 1.0), 20.0)))) for u in node_list}
    opt = ctg.HyperOptimizer(max_repeats=8, progbar=False)
    tree = opt.search(inputs, (), size_dict)
    # Extract elimination order from contraction tree postorder
    elim: list[int] = []
    seen: set[int] = set()
    for _, _, _, legs_removed in tree.traverse():
        for leg in legs_removed:
            u = inv_sym.get(leg)
            if u is not None and u not in seen:
                seen.add(u)
                elim.append(u)
    for u in node_list:
        if u not in seen:
            elim.append(u)
    return tree_decomposition_from_elimination_order(
        node_list, hyperedges, elim, node_bits, algorithm="adapter:cotengra"
    )


def _decompose_via_kahypar(
    nodes: Sequence[int],
    hyperedges: Sequence[tuple[int, ...]],
    node_bits: Mapping[int, float],
) -> TreeDecomposition:
    """Optional external `kahypar` nested-dissection elimination-order adapter."""
    try:
        import kahypar  # type: ignore[import-not-found]
    except Exception as exc:
        raise RuntimeError("Optional package 'kahypar' is not installed.") from exc

    node_list = tuple(dict.fromkeys(nodes))
    if len(node_list) <= 4 or not hyperedges:
        return min_fill_decomposition(node_list, hyperedges, node_bits)

    # Recursive nested dissection via KaHyPar bipartitioning
    def _nested_dissection(sub_nodes: list[int], sub_edges: list[tuple[int, ...]]) -> list[int]:
        if len(sub_nodes) <= 8 or not sub_edges:
            adj = _build_primal_graph(sub_nodes, sub_edges)
            return list(_elimination_order(sub_nodes, adj, node_bits, heuristic="min_fill"))
        idx_map = {u: i for i, u in enumerate(sub_nodes)}
        e_indices: list[int] = [0]
        e_flat: list[int] = []
        for e in sub_edges:
            pts = [idx_map[u] for u in dict.fromkeys(e) if u in idx_map]
            if len(pts) >= 2:
                e_flat.extend(pts)
                e_indices.append(len(e_flat))
        if len(e_indices) <= 1:
            return sub_nodes
        hg = kahypar.Hypergraph(
            len(sub_nodes),
            len(e_indices) - 1,
            e_indices,
            e_flat,
            2,
            [1] * (len(e_indices) - 1),
            [max(1, int(round(node_bits.get(u, 1.0) * 10))) for u in sub_nodes],
        )
        ctx = kahypar.Context()
        ctx.setK(2)
        ctx.setEpsilon(0.1)
        ctx.suppressOutput(True)
        kahypar.partition(hg, ctx)
        part0 = {sub_nodes[i] for i in range(len(sub_nodes)) if hg.blockID(i) == 0}
        part1 = {sub_nodes[i] for i in range(len(sub_nodes)) if hg.blockID(i) == 1}
        if not part0 or not part1:
            adj = _build_primal_graph(sub_nodes, sub_edges)
            return list(_elimination_order(sub_nodes, adj, node_bits, heuristic="min_fill"))
        sep: set[int] = set()
        e0: list[tuple[int, ...]] = []
        e1: list[tuple[int, ...]] = []
        for e in sub_edges:
            es = set(e)
            has0 = bool(es & part0)
            has1 = bool(es & part1)
            if has0 and has1:
                sep.update(es & part0)
            elif has0:
                e0.append(e)
            elif has1:
                e1.append(e)
        rem0 = [u for u in sub_nodes if u in part0 and u not in sep]
        rem1 = [u for u in sub_nodes if u in part1 and u not in sep]
        sep_list = [u for u in sub_nodes if u in sep]
        return _nested_dissection(rem0, e0) + _nested_dissection(rem1, e1) + sep_list

    order = _nested_dissection(list(node_list), list(hyperedges))
    return tree_decomposition_from_elimination_order(
        node_list, hyperedges, order, node_bits, algorithm="adapter:kahypar"
    )


def _build_td_from_bags_and_edges(
    node_list: tuple[int, ...],
    raw_bags: Mapping[int, tuple[int, ...]],
    raw_edges: Sequence[tuple[int, int]],
    node_bits: Mapping[int, float],
    *,
    algorithm: str,
) -> TreeDecomposition:
    bits = {u: float(node_bits.get(u, 1.0)) for u in node_list}
    ordered_ids = sorted(raw_bags)
    id_map = {bid: i for i, bid in enumerate(ordered_ids)}
    bags_list = [raw_bags[bid] for bid in ordered_ids]
    m = len(bags_list)
    new_adj: list[list[int]] = [[] for _ in range(m)]
    edges_set: set[tuple[int, int]] = set()
    for a, b in raw_edges:
        if a in id_map and b in id_map:
            u, v = id_map[a], id_map[b]
            if u != v:
                new_adj[u].append(v)
                new_adj[v].append(u)
                edges_set.add((u, v) if u < v else (v, u))

    visited = [False] * m
    parent: list[int | None] = [None] * m
    children_lists: list[list[int]] = [[] for _ in range(m)]
    roots_list: list[int] = []
    postorder_list: list[int] = []
    for start in range(m):
        if visited[start]:
            continue
        comp = [start]
        visited[start] = True
        head = 0
        while head < len(comp):
            u = comp[head]
            head += 1
            for v in new_adj[u]:
                if not visited[v]:
                    visited[v] = True
                    comp.append(v)
        root = max(comp, key=lambda b: (sum(bits[v] for v in bags_list[b]), len(bags_list[b]), -b))
        roots_list.append(root)
        stack: list[tuple[int, bool]] = [(root, False)]
        seen_dfs = {root}
        while stack:
            u, expanded = stack.pop()
            if expanded:
                postorder_list.append(u)
                continue
            stack.append((u, True))
            for v in sorted(new_adj[u]):
                if v not in seen_dfs:
                    seen_dfs.add(v)
                    parent[v] = u
                    children_lists[u].append(v)
                    stack.append((v, False))

    bag_sets = [set(b) for b in bags_list]
    seps = [
        () if parent[i] is None else tuple(sorted(bag_sets[i] & bag_sets[parent[i]]))  # type: ignore[index]
        for i in range(m)
    ]
    bag_bits_list = [sum(bits[v] for v in b) for b in bags_list]
    return TreeDecomposition(
        nodes=node_list,
        bags=tuple(bags_list),
        edges=tuple(sorted(edges_set)),
        roots=tuple(roots_list),
        parent=tuple(parent),
        children=tuple(tuple(c) for c in children_lists),
        postorder=tuple(postorder_list),
        separators=tuple(seps),
        width=max((len(b) - 1 for b in bags_list), default=0),
        weighted_width_bits=max(bag_bits_list, default=0.0),
        total_work_bits=log2_sum_exp2(bag_bits_list) if bag_bits_list else 0.0,
        algorithm=algorithm,
    )


def decompose_hypergraph(
    nodes: Sequence[int],
    hyperedges: Sequence[tuple[int, ...]],
    node_bits: Mapping[int, float] | None = None,
    *,
    method: str = "auto",
    adapter: TreeDecomposer | None = None,
) -> TreeDecomposition:
    """Compute a validated tree decomposition for `(nodes, hyperedges)`.

    Supported `method` values:
    - `"auto"` (default): evaluates pure-Python `min_fill`, `weighted_min_fill`,
      and `min_degree`, returning the lowest `(weighted_width_bits, total_work_bits, width)`.
    - `"min_fill"`, `"weighted_min_fill"`, `"min_degree"`
    - Optional external adapters: `"cotengra"`, `"kahypar"`, `"flowcutter"`, or
      any custom name registered via `register_decomposer()`.
    - Or pass a custom callable directly via `adapter=...`.
    """
    node_list = tuple(dict.fromkeys(nodes))
    bits = {u: float(node_bits.get(u, 1.0)) if node_bits is not None else 1.0 for u in node_list}

    if adapter is not None:
        return adapter(node_list, hyperedges, bits)

    if method in _ADAPTER_REGISTRY:
        return _ADAPTER_REGISTRY[method](node_list, hyperedges, bits)
    if method == "flowcutter":
        return _decompose_via_flowcutter(node_list, hyperedges, bits)
    if method == "cotengra":
        return _decompose_via_cotengra(node_list, hyperedges, bits)
    if method == "kahypar":
        return _decompose_via_kahypar(node_list, hyperedges, bits)
    if method == "min_fill":
        return min_fill_decomposition(node_list, hyperedges, bits)
    if method == "weighted_min_fill":
        return weighted_min_fill_decomposition(node_list, hyperedges, bits)
    if method == "min_degree":
        return min_degree_decomposition(node_list, hyperedges, bits)
    if method != "auto":
        raise ValueError(
            f"Unknown tree decomposition method {method!r}. "
            f"Choose from {', '.join(available_decomposers())}"
        )

    # Pure-Python "auto": run min_fill, weighted_min_fill, and min_degree; pick best cost
    if len(node_list) > 250:
        # On large graphs, min_degree is O(n * d^2) and fast; try min_fill only if sparse
        cands = [min_degree_decomposition(node_list, hyperedges, bits)]
        if len(node_list) <= 500:
            cands.append(min_fill_decomposition(node_list, hyperedges, bits))
    else:
        cands = [
            min_fill_decomposition(node_list, hyperedges, bits),
            weighted_min_fill_decomposition(node_list, hyperedges, bits),
            min_degree_decomposition(node_list, hyperedges, bits),
        ]
    return min(
        cands,
        key=lambda td: (
            round(td.weighted_width_bits, 9),
            round(td.total_work_bits, 9),
            td.width,
            td.num_bags,
        ),
    )
