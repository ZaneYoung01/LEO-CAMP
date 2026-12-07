from __future__ import annotations

import multiprocessing as mp
from collections import Counter

import numpy as np

from ..config import Config
from ..cost import CostModel
from ..demand import Demand
from ..topology import Topology
from .capacity import Capacity


# --------------------------------------------------------------------------- one layer
def _pool_dict(pool) -> dict[int, int]:
    """Normalise a Phase-1 pool (tuple of slot satellite ids) to ``{satellite: count}``."""
    if isinstance(pool, dict):
        return {int(k): int(v) for k, v in pool.items() if int(v) > 0}
    return {int(k): int(v) for k, v in Counter(int(u) for u in pool).items() if int(v) > 0}


def _place_layer(
    local_l: int,
    r: int,
    s: int,
    pool: dict[int, int],
    cost: CostModel,
    demand: Demand,
    *,
    use_coact: bool = True,
    surrogate_order: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """``ExpertPlacement(l, r, s, P_l)`` for one layer. Pure -> safe in a worker process.

    Algorithm switches (the defaults reproduce the full CAMP placement):

    * ``use_coact=False`` zeros the ``Δ``/co-activation term: every expert is scored by
      ``p_i * ē(u)`` only (the CAMP ordering ``Demand.order_experts`` is kept);
    * ``surrogate_order=1`` replaces the second-order surrogate by the first-order one:
      the experts are ordered by their marginal ``p_i`` and scored by ``p_i * ē(u)``.
    """
    if int(surrogate_order) not in (1, 2):
        raise ValueError(f"surrogate_order must be 1 or 2, got {surrogate_order!r}")
    ebar = cost.ebar(r, s)                       # (N,) mean detour ē(u; r, s)
    p = demand.p[local_l]
    neighbors = demand.neighbors(local_l)
    if int(surrogate_order) == 1:
        # A2: first-order proxy -> no pair mass, so the co-activation term is absent.
        order = np.argsort(-p, kind="stable").astype(np.int64)
        use_coact = False
    else:
        order = demand.order_experts(local_l)

    sats = np.fromiter(pool.keys(), dtype=np.int64)
    left = np.fromiter(pool.values(), dtype=np.int64)
    if int(left.sum()) != int(order.size):
        raise RuntimeError(
            f"layer {local_l}: pool has {int(left.sum())} slots for {order.size} experts"
        )
    if sats.size == 1 and int(left[0]) == int(order.size):
        # fast path: the whole layer fits on a single satellite (no detour choice at all)
        return order, np.full(int(order.size), int(sats[0]), dtype=np.int32)
    # Δ(u, v) = mean_t |e_t(u) - e_t(v)| between the pool satellites only (all the candidate
    # positions), precomputed once per layer instead of per (expert, slot) pair.
    delta = cost.delta_matrix(r, s, sats) if use_coact else None   # (Q, Q)
    placed = np.empty(int(order.size), dtype=np.int32)
    sat_of = np.full(int(order.size), -1, dtype=np.int64)

    for pos in range(int(order.size)):
        live = left > 0
        if not live.any():
            raise RuntimeError(f"layer {local_l}: reserved pool exhausted after {pos} experts")
        live_idx = np.nonzero(live)[0]
        i = int(order[pos])
        score = p[i] * ebar[sats[live_idx]]
        if use_coact and pos > 0:
            a, b = neighbors.indptr[i:i + 2]
            loc = sat_of[neighbors.indices[a:b]]
            known = loc >= 0
            score = score + delta[np.ix_(live_idx, loc[known])] @ neighbors.data[a:b][known].astype(np.float64)
        j = int(np.argmin(score))
        k = int(live_idx[j])
        u = int(sats[k])
        placed[pos] = u
        sat_of[i] = k
        left[k] -= 1

    return order, placed


# --------------------------------------------------------------- parallel chunk worker
def _run_chunk(job: tuple):
    """Worker entry point: place a contiguous chunk of layers in its own process."""
    (topo_path, n_snapshots, llm_path, expert_ids, K, chunk_ds_layers, tasks,
     use_coact, surrogate_order) = job
    topo = Topology.load(topo_path, n_snapshots=int(n_snapshots))
    cost = CostModel(topo)
    demand = Demand.load(llm_path, layer_ids=list(chunk_ds_layers), expert_ids=expert_ids, K=int(K))
    out = []
    for local_l, r, s, items in tasks:
        order, placed = _place_layer(local_l, int(r), int(s), dict(items), cost, demand,
                                     use_coact=bool(use_coact),
                                     surrogate_order=int(surrogate_order))
        out.append((local_l, order, placed))
    return out


def _run_ring(job: tuple):
    """Worker entry point: place **all** layers of one candidate ring (serial inside)."""
    (topo_path, n_snapshots, llm_path, expert_ids, K, ds_layers, tasks,
     use_coact, surrogate_order) = job
    topo = Topology.load(topo_path, n_snapshots=int(n_snapshots))
    cost = CostModel(topo)
    demand = Demand.load(llm_path, layer_ids=list(ds_layers), expert_ids=expert_ids, K=int(K))
    L, I = int(demand.L), int(demand.I)
    experts = np.full((L, I), -1, dtype=np.int32)
    for l, r, s, items in tasks:
        order, placed = _place_layer(l, int(r), int(s), dict(items), cost, demand,
                                     use_coact=bool(use_coact),
                                     surrogate_order=int(surrogate_order))
        experts[l, order] = placed
    return experts


def _ds_layers_of(cfg: Config) -> list[int]:
    """Dataset layer ids corresponding to the (possibly subset) placement layers."""
    if cfg.layer_ids is not None:
        return [int(x) for x in cfg.layer_ids]
    return list(range(int(cfg.L)))


def _chunk_layers(layers: list[int], n_jobs: int) -> list[list[int]]:
    n_jobs = max(1, min(int(n_jobs), len(layers)))
    bounds = np.linspace(0, len(layers), n_jobs + 1).round().astype(int)
    return [layers[bounds[k]: bounds[k + 1]] for k in range(n_jobs) if layers[bounds[k]: bounds[k + 1]]]


# ------------------------------------------------------------------ single-ring placement
def place_experts_pure(
    cfg: Config,
    cost: CostModel,
    demand: Demand,
    routers: np.ndarray,
    pools: list[dict[int, int]] | list[tuple[int, ...]],
    jobs: int | None = None,
) -> tuple[np.ndarray, dict]:
    """Place the experts of one ring; returns ``(experts (L, I), diag)`` (no capacity commit)."""
    L, I, K = int(cfg.L), int(cfg.I), int(cfg.K)
    if len(pools) != L:
        raise ValueError(f"expected {L} expert pools, got {len(pools)}")
    pool_dicts = [_pool_dict(p) for p in pools]
    n_jobs = int(cfg.jobs if jobs is None else jobs)

    results = None
    if n_jobs > 1 and L > 1:
        if not cfg.leo_npz or not cfg.llm_npz:
            raise RuntimeError(
                "parallel Phase 2 needs cfg.leo_npz / cfg.llm_npz (workers reload the datasets)"
            )
        ds_layers = _ds_layers_of(cfg)
        chunks = _chunk_layers(list(range(L)), n_jobs)
        jobs_payload = []
        for chunk in chunks:
            tasks = [
                (local_l, int(routers[l]), int(routers[(l + 1) % L]), list(pool_dicts[l].items()))
                for local_l, l in enumerate(chunk)
            ]
            chunk_ds = [int(ds_layers[l]) for l in chunk]
            jobs_payload.append((
                str(cfg.leo_npz), cfg.n_snapshots, str(cfg.llm_npz),
                None if cfg.expert_ids is None else tuple(int(e) for e in cfg.expert_ids),
                int(K), tuple(chunk_ds), tasks, bool(cfg.use_coact), int(cfg.surrogate_order),
            ))
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=len(chunks)) as pool:
            chunk_results = pool.map(_run_chunk, jobs_payload)
        results = [(chunk[l_local], order, placed)
                   for chunk, rows in zip(chunks, chunk_results)
                   for l_local, order, placed in rows]
        n_jobs = len(chunks)
    if results is None:
        n_jobs = 1
        results = []
        for l in range(L):
            r, s = int(routers[l]), int(routers[(l + 1) % L])
            order, placed = _place_layer(l, r, s, pool_dicts[l], cost, demand,
                                         use_coact=bool(cfg.use_coact),
                                         surrogate_order=int(cfg.surrogate_order))
            results.append((l, order, placed))

    experts = np.full((L, I), -1, dtype=np.int32)
    counts = np.zeros(cost.topo.n, dtype=np.int64)
    worst_detour = 0.0
    for l, order, placed in results:
        if order.size != I:
            raise RuntimeError(f"layer {l}: {order.size} experts ordered, expected {I}")
        experts[l, order] = placed
        counts += np.bincount(placed, minlength=counts.size).astype(np.int64)
        worst_detour = max(worst_detour, float(np.max(cost.ebar(int(routers[l]), int(routers[(l + 1) % L]))[placed])))
    diag = {
        "phase2_layers": L,
        "phase2_experts": int(L * I),
        "phase2_jobs": int(n_jobs),
        "worst_mean_detour_ms": worst_detour,
        "reserved_slots_total": int(sum(sum(p.values()) for p in pool_dicts)),
        "K": K,
    }
    return experts, diag


def place_experts(
    topo: Topology,
    cost: CostModel,
    cap: Capacity,
    demand: Demand,
    routers: np.ndarray,
    cfg: Config,
    pools=None,
    jobs: int | None = None,
) -> tuple[np.ndarray, dict]:
    """Place experts for one committed ring and **commit** the expert memory to ``cap``."""
    if pools is None:
        pools = pools_from_routers(cap, cost, routers, cfg)
    experts, diag = place_experts_pure(cfg, cost, demand, routers, pools, jobs=jobs)
    counts = np.bincount(experts.ravel(), minlength=cap.used_gb.size).astype(np.int64)
    over = cap.used_gb + counts * cap.m_e_GB > cap.limits + 1e-9
    if over.any():
        worst = int(np.argmax(cap.used_gb + counts * cap.m_e_GB - cap.limits))
        raise RuntimeError(
            f"satellite {worst}: Phase-2 expert pool overflows the memory budget "
            f"({cap.used_gb[worst] + counts[worst] * cap.m_e_GB:.4f} > {cap.limits[worst]:.4f} GB)"
        )
    cap.used_gb += counts * cap.m_e_GB
    cap.n_experts += counts
    return experts, diag


# --------------------------------------------------------------- multi-ring (selection)
def place_experts_for_rings(cfg: Config, rings, cost: CostModel | None = None, demand: Demand | None = None) -> list[np.ndarray]:
    """Place the experts of every candidate ring.

    With ``jobs > 1`` and several rings, one worker process handles one ring.  With a single
    ring the layer-parallel path of :func:`place_experts_pure` is used instead.  No capacity
    is committed here: the caller scores the rings and commits only the chosen one.
    Pass ``cost``/``demand`` (already loaded) to avoid reloading the datasets in-process.
    """
    L = int(cfg.L)
    ds_layers = _ds_layers_of(cfg)
    n_jobs = int(cfg.jobs)

    if n_jobs > 1 and len(rings) > 1:
        if not cfg.leo_npz or not cfg.llm_npz:
            raise RuntimeError("multi-ring Phase 2 needs cfg.leo_npz / cfg.llm_npz")
        payload = []
        for ring in rings:
            tasks = [
                (l, int(ring.routers[l]), int(ring.routers[(l + 1) % L]), list(_pool_dict(ring.pools[l]).items()))
                for l in range(L)
            ]
            payload.append((
                str(cfg.leo_npz), int(cfg.n_snapshots), str(cfg.llm_npz),
                None if cfg.expert_ids is None else tuple(int(e) for e in cfg.expert_ids),
                int(cfg.K), tuple(ds_layers), tasks, bool(cfg.use_coact), int(cfg.surrogate_order),
            ))
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=min(n_jobs, len(payload))) as pool:
            return pool.map(_run_ring, payload)

    # serial over rings; a single ring may still parallelise over layers
    if cost is None or demand is None:
        if not cfg.leo_npz or not cfg.llm_npz:
            raise RuntimeError("Phase 2 needs cfg.leo_npz / cfg.llm_npz")
        topo = Topology.load(cfg.leo_npz, n_snapshots=cfg.n_snapshots)
        cost = CostModel(topo)
        demand = Demand.load(cfg.llm_npz, layer_ids=ds_layers, expert_ids=cfg.expert_ids, K=int(cfg.K))
    jobs = n_jobs if len(rings) == 1 else 1
    out = []
    for ring in rings:
        experts, _diag = place_experts_pure(cfg, cost, demand, ring.routers, list(ring.pools), jobs=jobs)
        out.append(experts)
    return out


def pools_from_routers(cap: Capacity, cost: CostModel, routers: np.ndarray, cfg: Config):
    """Rebuild the expert pools ``P_l`` for a router cycle that is already committed in ``cap``.

    Useful when the routers come from somewhere other than the Phase-1 beam search (e.g. a
    user-supplied cycle): the ``|I_l|`` slots are reserved in ascending ``ē(r_l, r_{l+1})``
    order on the residual capacity, so Phase 2 sees the same kind of pool as CAMP.
    """
    from .routers import _ring_fill

    L, I = int(cfg.L), int(cfg.I)
    compute_idx = np.asarray(cap.compute_idx, dtype=np.int64)
    # _ring_fill works on the *remaining* memory per satellite: pass B_w - used
    residual = np.zeros(cap.used_gb.size, dtype=np.float64)
    residual[compute_idx] = cap.limits[compute_idx] - cap.used_gb[compute_idx]
    pools: list[dict[int, int]] = []
    for l in range(L):
        r, s = int(routers[l]), int(routers[(l + 1) % L])
        ebar = np.full(cap.used_gb.size, np.inf, dtype=np.float64)
        ebar[compute_idx] = cost.ebar(r, s)[compute_idx]
        slots, _theta, residual = _ring_fill(ebar, residual, I, cap.m_e_GB,
                                             pool_mode=cfg.pool_mode)
        if slots is None:
            raise RuntimeError(
                f"layer {l}: cannot reserve {I} expert slots for the committed router cycle"
            )
        pools.append({int(k): int(v) for k, v in Counter(int(u) for u in slots).items()})
    return pools
