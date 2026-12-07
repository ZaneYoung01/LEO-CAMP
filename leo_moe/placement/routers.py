from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import Config
from ..cost import CostModel
from ..topology import Topology
from .capacity import Capacity

INF = float("inf")


@dataclass
class Ring:
    """One complete router cycle produced by the beam search."""

    routers: np.ndarray                 # (L,) satellite id of each layer's router
    pools: tuple[tuple[int, ...], ...]  # (L,) expert slot pools P_l (sat ids, |I_l| slots)
    cost: float                         # sum_l B_l (Phase-1 cost, ms)
    start: int                          # r_1 of the cycle


@dataclass
class _State:
    routers: list[int]
    residual: np.ndarray                # (N,) remaining memory (GB) per satellite
    cost: float = 0.0                   # accumulated phase-1 cost sum_l B_l (ms)
    pools: list[tuple[int, ...]] = field(default_factory=list)


def _ring_fill(
    ebar: np.ndarray, residual_gb: np.ndarray, n_experts: int, c_e: float,
    pool_mode: str = "latency",
) -> tuple[np.ndarray | None, float, np.ndarray]:
    """``ReserveExperts`` on a ``(N,)`` residual-capacity vector.

    Candidates are the satellites with ``residual >= c_e``.  With
    ``pool_mode="latency"`` they are ordered by ``(ē(u), u)`` (the LGEP latency groups);
    with ``pool_mode="capacity"`` the latency grouping is removed: the order is the
    satellite id and ``theta`` is 0, i.e. slots are reserved by capacity only.  Each
    satellite contributes ``floor(residual/c_e)`` slots until all ``n_experts`` slots are
    reserved.  Returns
    ``(slots or None, theta, new_residual)`` where ``slots`` is the flat tuple of satellite
    ids (``len == n_experts``) and ``theta`` the ``ē`` of the last (worst) slot.
    """
    ok = np.isfinite(ebar) & (residual_gb >= c_e - 1e-12)
    if not ok.any():
        return None, INF, residual_gb
    cand = np.nonzero(ok)[0]
    if pool_mode == "latency":
        order = cand[np.lexsort((cand, ebar[cand]))]  # (ē(u), u) ascending (LGEP)
    elif pool_mode == "capacity":
        order = cand                                   # no latency grouping
    else:
        raise ValueError(f"pool_mode must be 'latency' or 'capacity', got {pool_mode!r}")
    avail = np.floor(residual_gb[order] / c_e + 1e-9).astype(np.int64)
    if int(avail.sum()) < n_experts:
        return None, INF, residual_gb
    remaining = int(n_experts)
    take = np.zeros(order.size, dtype=np.int64)
    for i in range(order.size):
        if remaining <= 0:
            break
        t = min(remaining, int(avail[i]))
        if t > 0:
            take[i] = t
            remaining -= t
    last = int(np.nonzero(take)[0][-1])
    theta = float(ebar[order[last]]) if pool_mode == "latency" else 0.0
    slots = np.repeat(order, take)                    # (n_experts,) satellite ids
    new_residual = residual_gb.copy()
    new_residual[order] -= take * c_e
    return slots, theta, new_residual


def _candidates(
    topo: Topology, hops: int, compute_idx: np.ndarray, r: int, mode: str = "power"
) -> list[int]:
    """``{r} ∪ N_{G^power}(r)``, the caller orders it by ``D̄(r, .)``.

    ``mode="all"`` removes the "grid/ring acceleration": every
    compute satellite is a candidate (the caller still sorts by ``D̄``, prunes by
    ``pair_reachable`` and by capacity, and the backward-reachability prune is unchanged).
    """
    if mode == "all":
        return [int(u) for u in compute_idx]
    if mode != "power":
        raise ValueError(f"candidate_mode must be 'power' or 'all', got {mode!r}")
    nbrs = topo.power_neighbors(hops, compute_idx, r)
    out = {int(r)}
    out.update(int(s) for s in nbrs)
    return sorted(out)


def _reachable_back(
    topo: Topology, hops: int, compute_idx: np.ndarray, r1: int, remaining_layers: int
):
    """``d_{G^power}(s, r_1) <= L - l - 1`` lookup table."""
    dist = topo.power_hop_dist(hops, compute_idx, r1)
    ok = np.isfinite(dist) & (dist <= remaining_layers)
    return ok


def _greedy_ring(
    topo: Topology,
    cost: CostModel,
    cap: Capacity,
    cfg: Config,
    start: int,
    hops: int,
    compute_idx: np.ndarray,
    budget: np.ndarray,
):
    """Greedy cycle variant: build one cycle without beam/backtracking.

    At each layer take the first feasible candidate in ``D̄(r, .)`` order; capacity,
    ``pair_reachable`` and the RGEP/LGEP pool reservation are still enforced, and the last
    layer still closes onto ``start`` (the return condition).  This removes the cycle
    *search* (beam + backward-reachability lookahead), not the cycle constraint.
    """
    L, I = int(cfg.L), int(cfg.I)
    first_need = cap.router_gb_for(0)
    if budget[start] < first_need - 1e-12:
        return None
    residual = budget.copy()
    residual[start] -= first_need
    routers = [int(start)]
    pools = []
    total = 0.0
    for l in range(L):
        r = int(routers[-1])
        if l == L - 1:
            s = int(start)
            if not (r == s or s in set(topo.power_neighbors(hops, compute_idx, r))):
                return None
            slots, theta, new_residual = _ring_fill(
                cost.ebar(r, s), residual, I, cap.m_e_GB, pool_mode=cfg.pool_mode)
            if slots is None:
                return None
            residual = new_residual
            pools.append(slots)
            total += float(cost.dbar(r, s)) + float(theta)
            continue
        cands = _candidates(topo, hops, compute_idx, r, mode=cfg.candidate_mode)
        cands.sort(key=lambda s: (float(cost.dbar(r, s)), s))
        chosen = None
        for cand in cands:
            s = int(cand)
            if not cost.pair_reachable(r, s):
                continue
            need = cap.router_gb_for(l + 1)
            if residual[s] < need - 1e-12:
                continue
            trial = residual.copy()
            trial[s] -= need
            slots, theta, new_residual = _ring_fill(
                cost.ebar(r, s), trial, I, cap.m_e_GB, pool_mode=cfg.pool_mode)
            if slots is None:
                continue
            chosen = (s, slots, theta, new_residual)
            break
        if chosen is None:
            return None
        s, slots, theta, new_residual = chosen
        residual = new_residual
        routers.append(s)
        pools.append(slots)
        total += float(cost.dbar(r, s)) + float(theta)
    return Ring(
        routers=np.asarray(routers, dtype=np.int32),
        pools=tuple(pools),
        cost=float(total),
        start=int(start),
    )


def _round_robin_ring(
    topo: Topology,
    cost: CostModel,
    cap: Capacity,
    cfg: Config,
    compute_idx: np.ndarray,
    budget: np.ndarray,
):
    """Fixed round-robin router cycle, without any search.

    ``r_l = compute_idx[l % N_c]``; all router instances are booked first, then the same
    LGEP/capacity expert pools are reserved.  The closing edge is still ``r_L -> r_1``, but
    there is no beam, backtracking, power-graph lookahead or return-reachability pruning.
    """
    L, I = int(cfg.L), int(cfg.I)
    routers = np.asarray(
        [int(compute_idx[l % compute_idx.size]) for l in range(L)], dtype=np.int32)
    residual = budget.copy()
    for l in range(L):
        u = int(routers[l])
        need = cap.router_gb_for(l)
        if residual[u] < need - 1e-12:
            return None
        residual[u] -= need
    pools = []
    total = 0.0
    for l in range(L):
        r = int(routers[l])
        s = int(routers[(l + 1) % L])
        slots, theta, new_residual = _ring_fill(
            cost.ebar(r, s), residual, I, cap.m_e_GB, pool_mode=cfg.pool_mode)
        if slots is None:
            return None
        residual = new_residual
        pools.append(slots)
        total += float(cost.dbar(r, s)) + float(theta)
    return Ring(routers=routers, pools=tuple(pools), cost=float(total), start=int(routers[0]))


def place_routers(
    topo: Topology,
    cost: CostModel,
    cap: Capacity,
    cfg: Config,
) -> tuple[list[Ring], dict]:
    """``RouterPlacement``: all complete rings, best-first, for every starting satellite."""
    L, I = int(cfg.L), int(cfg.I)
    compute_idx = np.asarray(cap.compute_idx, dtype=np.int64)
    if compute_idx.size == 0:
        raise ValueError("compute constellation is empty")
    first_need = cap.router_gb_for(0)          # layer 0's router (attention layers also pay KV)
    eligible = compute_idx[
        cap.limits[compute_idx] - cap.used_gb[compute_idx] >= first_need - 1e-12]
    if cfg.starts < 1 or cfg.beam < 1:
        raise ValueError("starts and beam must be positive")
    if cfg.candidate_mode not in ("power", "all"):
        raise ValueError(f"candidate_mode must be 'power' or 'all', got {cfg.candidate_mode!r}")
    if cfg.router_mode not in ("beam", "greedy", "round_robin"):
        raise ValueError(
            f"router_mode must be 'beam', 'greedy' or 'round_robin', got {cfg.router_mode!r}")
    if cfg.pool_mode not in ("latency", "capacity"):
        raise ValueError(f"pool_mode must be 'latency' or 'capacity', got {cfg.pool_mode!r}")
    n_starts = int(min(cfg.starts, eligible.size))
    starts = eligible[np.arange(n_starts) * eligible.size // max(n_starts, 1)]

    evaluated_edges = 0
    pruned_back = 0
    beam_cap = max(1, int(cfg.beam))
    rings: list[Ring] = []
    hops_used = 0
    # residual memory (GB) per satellite: B_w on the compute constellation, 0 elsewhere
    budget = np.zeros(topo.n, dtype=np.float64)
    budget[compute_idx] = cap.limits[compute_idx] - cap.used_gb[compute_idx]

    if cfg.router_mode == "round_robin":
        ring = _round_robin_ring(topo, cost, cap, cfg, compute_idx, budget)
        if ring is None:
            raise RuntimeError(
                "Round-robin no-RCS ring cannot reserve routers/experts at this N_c/B_w")
        diag = {
            "n_starts": int(n_starts), "evaluated_edges": 0, "pruned_back": 0,
            "power_hops_used": 0, "n_candidate_rings": 1,
            "candidate_mode": str(cfg.candidate_mode),
            "ring_costs_ms": [float(ring.cost)],
        }
        return [ring], diag

    hop_list = (int(cfg.power_hops),) if int(cfg.power_hops) > 0 else (2, 3)
    for hops in hop_list:
        if rings:
            break
        hops_used = hops
        for a in starts:
            a = int(a)
            if budget[a] < first_need - 1e-12:
                continue
            if cfg.router_mode == "greedy":
                ring = _greedy_ring(topo, cost, cap, cfg, a, hops, compute_idx, budget)
                if ring is not None:
                    rings.append(ring)
                continue
            residual = budget.copy()
            residual[a] -= first_need      # layer-0 router weights (+ its KV if attention)
            beam = [_State(routers=[a], residual=residual, pools=[])]
            for l in range(L):
                closing = l == L - 1
                remaining = L - l - 1
                if not closing:
                    back_ok = _reachable_back(topo, hops, compute_idx, a, remaining) \
                        if remaining >= 0 else None
                children: list[_State] = []
                for state in beam:
                    r = int(state.routers[-1])
                    if closing:
                        # the last layer can only close onto r_1, and
                        # r_1 must be r itself or a G^power neighbour of r.
                        if not (r == a or a in set(topo.power_neighbors(hops, compute_idx, r))):
                            pruned_back += 1
                            continue
                        cands = [a]
                    else:
                        cands = _candidates(topo, hops, compute_idx, r, mode=cfg.candidate_mode)
                        cands.sort(key=lambda s: (float(cost.dbar(r, s)), s))
                    for s in cands:
                        if not cost.pair_reachable(r, s):
                            continue
                        trial = state.residual.copy()
                        if not closing:
                            need = cap.router_gb_for(l + 1)   # child's layer = l + 1
                            if trial[s] < need - 1e-12:
                                continue
                            trial[s] -= need   # new router instance (+ its layer's KV)
                            if not bool(back_ok[s]):
                                pruned_back += 1
                                continue
                        slots, theta, new_residual = _ring_fill(
                            cost.ebar(r, s), trial, I, cap.m_e_GB,
                            pool_mode=cfg.pool_mode,
                        )
                        if slots is None:
                            continue
                        evaluated_edges += 1
                        edge_cost = float(cost.dbar(r, s)) + theta
                        routers = state.routers + ([s] if not closing else [])
                        children.append(
                            _State(
                                routers=routers,
                                residual=new_residual,
                                cost=state.cost + edge_cost,
                                pools=state.pools + [tuple(int(u) for u in slots)],
                            )
                        )
                if not children:
                    beam = []
                    break
                children.sort(key=lambda st: st.cost)
                beam = children[:beam_cap]
            for state in beam:
                if len(state.pools) != L:
                    continue
                routers = np.asarray(state.routers, dtype=np.int32)
                rings.append(
                    Ring(
                        routers=routers,
                        pools=tuple(state.pools),
                        cost=float(state.cost),
                        start=a,
                    )
                )

    if not rings:
        raise RuntimeError(
            "Phase 1 found no feasible router cycle — increase N_c, B_w, or the power graph "
            "hop limit"
        )
    rings.sort(key=lambda ring: (ring.cost, ring.start))
    diag = {
        "n_starts": int(len(starts)),
        "evaluated_edges": int(evaluated_edges),
        "pruned_back": int(pruned_back),
        "power_hops_used": int(hops_used),
        "n_candidate_rings": int(len(rings)),
        "candidate_mode": str(cfg.candidate_mode),
        "ring_costs_ms": [float(r.cost) for r in rings],
    }
    return rings, diag
