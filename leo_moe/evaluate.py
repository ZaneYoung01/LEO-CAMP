from __future__ import annotations

import numpy as np

from .config import Config
from .demand import Demand
from .placement.camp import CampResult


def per_layer_terms(
    cost,
    routers: np.ndarray,
    experts: np.ndarray,
    demand: Demand,
) -> list[dict]:
    """``D̄``, mean detour term and co-activation term for every layer."""
    L = routers.size
    I = experts.shape[1]
    K = demand.K
    out = []
    for l in range(L):
        r = int(routers[l])
        s = int(routers[(l + 1) % L])
        us = experts[l]
        ebar = cost.ebar(r, s)
        p = demand.p[l]
        pij = demand.pij[l]
        term_router = cost.dbar(r, s)
        term_detour = float((p * ebar[us]).sum()) / K
        # co-activation term: sum_{i<j} p_ij * Δ(u_i, u_j).  A layer usually holds its whole
        # expert set on one or two satellites, so evaluate Δ only on the *distinct* satellites
        # and aggregate the pair masses with a one-hot product (O(I^2 Q) instead of O(T I^2)).
        uniq, inv = np.unique(us, return_inverse=True)
        if uniq.size <= 1:
            term_pair = 0.0
        else:
            onehot = np.zeros((us.size, uniq.size), dtype=np.float32)
            onehot[np.arange(us.size), inv] = 1.0
            mass = onehot.T @ (pij @ onehot)               # (Q, Q) pair mass between satellites
            delta_q = cost.delta_matrix(r, s, uniq)        # (Q, Q)
            term_pair = float(0.5 * (mass * delta_q).sum()) / K
        out.append(
            {
                "layer": int(l),
                "router_r": r,
                "router_s": s,
                "dbar_ms": float(term_router),
                "route_term_ms": float(term_detour),
                "coact_term_ms": float(term_pair),
                "u2_ms": float(term_router + term_detour + term_pair),
            }
        )
    return out


def sampled_true_objective(
    cost,
    routers: np.ndarray,
    experts: np.ndarray,
    demand: Demand,
    cfg: Config,
    rng: np.random.Generator,
    sampler,
    n_samples: int | None = None,
) -> np.ndarray:
    """Per-layer ``F_l`` estimated by Monte-Carlo over activation sets and snapshots.

    ``sampler`` is required (pairwise-consistent, see :func:`evaluate`).
    """
    n_samples = int(n_samples or cfg.n_samples)
    L = routers.size
    T = cost.topo.n_snapshots
    f_l = np.zeros(L, dtype=np.float64)
    for l in range(L):
        r = int(routers[l])
        s = int(routers[(l + 1) % L])
        us = experts[l]
        E = cost.layer_traces(r, s)[1]                 # (T, N) detour traces
        base = cost.rows(r)[:, s][:, None]             # (T, 1) D_t(r, s)
        Dmat = base + E[:, us]                         # (T, I) full expert path delay
        sets = demand.sample_sets(l, n_samples, rng, sampler=sampler)   # (n_samples, K)
        acc = 0.0
        for t in range(T):
            d = Dmat[t][sets]                          # (n_samples, K)
            acc += float(d.max(axis=1).mean())
        f_l[l] = acc / max(T, 1)
    return f_l


def evaluate(res: CampResult, demand: Demand, cfg: Config, rng: np.random.Generator,
             sampler) -> dict:
    """Full metrics dict for one placement.

    ``sampler`` is **required**: F is estimated with the pairwise-consistent
    :class:`leo_moe.sampler.PairwiseSampler`, which matches both the marginals ``p_i`` and the
    co-activation ``p_ij``.  A marginal-only draw would estimate F off-target and make
    rho = U^(2)/F meaningless.
    """
    pl = res.placement
    cost = res.cost
    layers = per_layer_terms(cost, pl.routers, pl.experts, demand)
    u2_l = np.array([x["u2_ms"] for x in layers])
    f_l = sampled_true_objective(cost, pl.routers, pl.experts, demand, cfg, rng,
                                 sampler=sampler)

    u2_total = float(u2_l.sum())
    f_total = float(f_l.sum())
    rho = u2_total / f_total if f_total > 0 else float("nan")
    tpot = f_total + cfg.L * cfg.t_comp_ms
    token_rate = 1e3 / tpot if tpot > 0 else float("nan")

    for x, f in zip(layers, f_l):
        x["f_ms"] = float(f)
        x["rho"] = float(x["u2_ms"] / f) if f > 0 else float("nan")

    return {
        "u2_total_ms": u2_total,
        "f_total_ms": f_total,
        "rho": float(rho),
        "rho_partial": float(f_total / (u2_total + cfg.L * 1e-12)),  # F/U2 (sanity, <=1)
        "tpot_ms": float(tpot),
        "token_rate_per_s": float(token_rate),
        "layer": layers,
        "capacity": res.diagnostics.get("capacity", {}),
        "feasible": res.diagnostics.get("feasible", False),
        "violations": res.diagnostics.get("violations", []),
        "timing_s": res.diagnostics.get("timing_s", {}),
        "dijkstra_rows": res.diagnostics.get("dijkstra_rows", 0),
    }


def format_report(metrics: dict, cfg: Config, res: CampResult) -> str:
    """Human-readable one-screen summary for quick checks and run logs."""
    lines = []
    lines.append("== CAMP placement ==")
    budget_label = (f"B_w={cfg.B_w_GB:g} GB (slots/sat={cfg.slots_per_sat})"
                    if cfg.capacity_gb is None else "per-satellite GB budgets")
    lines.append(
        f"  config: L={cfg.L} I={cfg.I} K={cfg.K} N_c={cfg.N_c} "
        f"{budget_label} "
        f"snapshots={res.cost.topo.n_snapshots}"
    )
    t = metrics["timing_s"]
    lines.append(
        f"  runtime: total {t.get('total', 0):.2f} s "
        f"(setup {t.get('setup', 0):.2f}, phase1 {t.get('phase1_routers', 0):.2f}, "
        f"phase2 {t.get('phase2_experts', 0):.2f})"
    )
    lines.append(f"  dijkstra rows: {metrics['dijkstra_rows']}")
    cap = metrics["capacity"]
    lines.append(
        f"  capacity: used {cap.get('total_used_GB', 0):.2f} / "
        f"{cap.get('total_capacity_GB', 0):.2f} GB "
        f"(slack {cap.get('slack_x', 0):.2f}x, sats used {cap.get('n_sats_used', 0)}, "
        f"max util {cap.get('sat_utilisation_max', 0):.0%})"
    )
    lines.append(
        f"  U2 = {metrics['u2_total_ms']:.2f} ms | F = {metrics['f_total_ms']:.2f} ms | "
        f"rho = {metrics['rho']:.3f}"
    )
    lines.append(
        f"  TPOT = {metrics['tpot_ms']:.2f} ms | token rate = "
        f"{metrics['token_rate_per_s']:.2f} tok/s"
    )
    lines.append(f"  feasible: {metrics['feasible']}  violations: {len(metrics['violations'])}")
    lines.append("  per layer (first 8):")
    lines.append(
        "    l  router_pair  Dbar(ms)  detour(ms)  coact(ms)  U2(ms)   F(ms)   rho"
    )
    for x in metrics["layer"][:8]:
        lines.append(
            f"    {x['layer']:<3d}{x['router_r']:>5d}->{x['router_s']:<5d}"
            f"{x['dbar_ms']:>9.3f}{x['route_term_ms']:>11.3f}{x['coact_term_ms']:>10.3f}"
            f"{x['u2_ms']:>8.3f}{x['f_ms']:>8.3f}{x['rho']:>7.3f}"
        )
    return "\n".join(lines)
