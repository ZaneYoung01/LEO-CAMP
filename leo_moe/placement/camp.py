from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..config import Config
from ..cost import CostModel
from ..demand import Demand
from ..topology import Topology
from .capacity import Capacity
from .experts import place_experts_for_rings, place_experts_pure
from .routers import place_routers


@dataclass
class Placement:
    routers: np.ndarray      # (L,) satellite index of each layer's router
    experts: np.ndarray      # (L, I) satellite index of each (layer, expert)
    compute_idx: np.ndarray  # (N_c,) satellites of the compute constellation
    used_gb: np.ndarray      # (N,) committed memory per satellite
    meta: dict = field(default_factory=dict)


@dataclass
class CampResult:
    placement: Placement
    cost: CostModel
    capacity: Capacity
    diagnostics: dict


def _u2_of(cost: CostModel, routers: np.ndarray, experts: np.ndarray, demand: Demand) -> float:
    """Full ``U^(2)`` surrogate of one complete ring."""
    from ..evaluate import per_layer_terms  # local import: evaluate imports camp (cycle)

    terms = per_layer_terms(cost, routers, experts, demand)
    return float(sum(t["u2_ms"] for t in terms))


def solve(topo: Topology, demand: Demand, cfg: Config) -> CampResult:
    """Run CAMP end to end on one constellation + one activation block."""
    if int(demand.L) != int(cfg.L) or int(demand.I) != int(cfg.I):
        raise ValueError(
            f"demand shape ({demand.L}, {demand.I}) does not match cfg ({cfg.L}, {cfg.I})"
        )
    if not 1 <= cfg.K <= cfg.I or cfg.K != demand.K:
        raise ValueError("K must match the demand and lie between 1 and I")

    t0 = time.perf_counter()
    compute_idx = topo.select_compute(int(cfg.N_c), mode=cfg.compute_mode)
    cap = Capacity.create(
        n_sats=topo.n,
        compute_idx=compute_idx,
        B_w_GB=cfg.B_w_GB,
        m_e_GB=cfg.m_e_GB,
        m_r_GB=cfg.m_r_GB,
        capacity_gb=cfg.capacity_gb,
        kv_GB_per_layer=cfg.kv_GB_per_layer,
        kv_GB_per_attention_router=cfg.kv_GB_per_attention_router,
        kv_attention_layers=cfg.kv_attention_model_layers(),
    )
    cost = CostModel(topo)
    t_setup = time.perf_counter() - t0

    # ---- Phase 1: every complete router ring from the beam search
    t1 = time.perf_counter()
    rings, d1 = place_routers(topo, cost, cap, cfg)
    t_phase1 = time.perf_counter() - t1

    # ---- Phase 2 + selection: place experts for *every* ring, keep the best full U^(2)
    t2 = time.perf_counter()
    base_used = cap.used_gb.copy()
    # duplicate rings (same router cycle reached from different starts) need only one Phase-2
    seen: dict[bytes, int] = {}
    unique_rings = []
    unique_src = []
    for i, ring in enumerate(rings):
        key = np.asarray(ring.routers, dtype=np.int32).tobytes()
        if key in seen:
            continue
        seen[key] = i
        unique_rings.append(ring)
        unique_src.append(i)
    # place the experts of *every* complete ring, score it with the full U^(2) and keep the
    # best one.
    order = sorted(range(len(unique_rings)),
                   key=lambda i: (float(unique_rings[i].cost), int(unique_rings[i].start), i))
    if int(cfg.jobs) > 1:
        placed = place_experts_for_rings(cfg, [unique_rings[i] for i in order],
                                         cost=cost, demand=demand)
        experts_of = {i: e for i, e in zip(order, placed)}
        n_parallel = min(int(cfg.jobs), len(order) if len(order) > 1 else int(cfg.L))
    else:
        experts_of = {}
        for i in order:
            experts_of[i], _ = place_experts_pure(
                cfg, cost, demand, unique_rings[i].routers, list(unique_rings[i].pools), jobs=1
            )
        n_parallel = 1
    u2_of = {i: _u2_of(cost, unique_rings[i].routers, experts_of[i], demand) for i in order}
    dbar_sum = [
        float(sum(cost.dbar(int(r.routers[l]), int(r.routers[(l + 1) % int(cfg.L)]))
                  for l in range(int(cfg.L))))
        for r in unique_rings
    ]

    best_local_ring = min(order, key=u2_of.__getitem__)
    best_i = unique_src[best_local_ring]
    ringing = rings[best_i]
    experts = experts_of[best_local_ring]
    d2 = {
        "n_rings_found": int(len(rings)),
        "n_rings_unique": int(len(unique_rings)),
        "n_rings_evaluated": int(len(order)),
        "ring_u2_ms": [float(u2_of[i]) for i in order],
        "ring_dbar_lower_bound_ms": [float(dbar_sum[i]) for i in order],
        "ring_phase1_ms": [float(unique_rings[i].cost) for i in order],
        "ring_start": [int(unique_rings[i].start) for i in order],
        "chosen_ring": int(best_i),
        "chosen_u2_ms": float(u2_of[best_local_ring]),
        "phase2_jobs": int(n_parallel),
    }
    routers = np.asarray(ringing.routers, dtype=np.int32)

    # commit the chosen placement to the capacity ledger (checked, never silent)
    cap.used_gb[:] = base_used
    for l, u in enumerate(routers):
        cap.place_router(int(u), layer=int(l))
    counts = np.bincount(experts.ravel(), minlength=cap.used_gb.size).astype(np.int64)
    over = cap.used_gb + counts * cap.m_e_GB > cap.limits + 1e-9
    if over.any():
        worst = int(np.argmax(cap.used_gb + counts * cap.m_e_GB - cap.limits))
        raise RuntimeError(
            f"satellite {worst}: chosen ring overflows the memory budget "
            f"({cap.used_gb[worst] + counts[worst] * cap.m_e_GB:.4f} > {cap.limits[worst]:.4f} GB)"
        )
    cap.used_gb += counts * cap.m_e_GB
    cap.n_experts += counts
    t_phase2 = time.perf_counter() - t2

    violations = cap.violations()
    placement = Placement(
        routers=routers,
        experts=experts,
        compute_idx=compute_idx,
        used_gb=cap.used_gb.copy(),
        meta={
            "topo": topo.path,
            "n_sats": topo.n,
            "n_snapshots": topo.n_snapshots,
            "demand": demand.name,
        },
    )
    diagnostics = {
        "timing_s": {
            "setup": t_setup,
            "phase1_routers": t_phase1,
            "phase2_experts": t_phase2,
            "total": t_setup + t_phase1 + t_phase2,
        },
        "phase1": d1,
        "phase2": d2,
        "dijkstra_rows": cost.n_rows_computed,
        "capacity": cap.stats(),
        "feasible": len(violations) == 0,
        "violations": violations,
        "unplaced_experts": int((experts < 0).sum()),
    }
    return CampResult(placement=placement, cost=cost, capacity=cap, diagnostics=diagnostics)
