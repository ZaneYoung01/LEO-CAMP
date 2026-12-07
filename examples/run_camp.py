"""End-to-end CAMP run on a user-supplied topology and activation archive.

Example
-------
    python examples/run_camp.py \
        --topology    /data/topology.npz \
        --activations /data/activations.npz \
        --layers L --experts I --top-k K \
        --B-w B_w --expert-gib m_e --router-gib m_r \
        --out results/run.json

All deployment quantities (memory budget, per-expert / per-router footprint, model shape)
are command-line inputs: the package itself contains no capacity or model constants.  The
script loads the two archives, runs CAMP Phase 1 (router cycle) and Phase 2
(co-activation-aware expert placement), then reports the surrogate ``U^(2)``, the sampled
true objective ``F``, ``rho = U^(2)/F``, TPOT and the token rate.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from leo_moe.config import Config  # noqa: E402
from leo_moe.demand import Demand  # noqa: E402
from leo_moe.evaluate import evaluate, format_report, per_layer_terms  # noqa: E402
from leo_moe.placement.camp import solve  # noqa: E402
from leo_moe.sampler import load_or_fit  # noqa: E402
from leo_moe.topology import Topology  # noqa: E402


def build_config(args: argparse.Namespace) -> Config:
    cfg = Config(
        B_w_GB=float(args.B_w),
        m_e_GB=float(args.expert_gib),
        m_r_GB=float(args.router_gib),
        L=int(args.layers),
        I=int(args.experts),
        K=int(args.top_k),
        n_snapshots=args.snapshots,
        n_samples=int(args.samples),
        t_comp_ms=float(args.t_comp),
        seed=int(args.seed),
        jobs=int(args.jobs),
        leo_npz=str(args.topology),
        llm_npz=str(args.activations),
        charge_kv=bool(args.kv_bytes_per_token is not None),
        kv_bytes_per_token=args.kv_bytes_per_token,
        kv_context=args.kv_context,
        kv_batch=args.kv_batch,
        kv_attention_stride=args.kv_stride,
        kv_attention_offset=int(args.kv_offset),
    )
    if args.capacity_json:
        payload = json.loads(Path(args.capacity_json).read_text(encoding="utf-8"))
        budgets = payload["capacities"] if isinstance(payload, dict) else payload
        budgets = tuple(float(x) for x in budgets)
        cfg = cfg.replace(B_w_GB=float(np.mean(budgets)), capacity_gb=budgets)
    n_c = args.N_c or int(math.ceil(cfg.total_GB / float(cfg.B_w_GB)))
    return cfg.replace(N_c=int(n_c))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--topology", required=True, help="topology archive (.npz)")
    ap.add_argument("--activations", required=True, help="activation archive (.npz)")
    ap.add_argument("--layers", type=int, required=True, help="number of MoE layers")
    ap.add_argument("--experts", type=int, required=True, help="experts per layer")
    ap.add_argument("--top-k", type=int, required=True, help="experts activated per token")
    ap.add_argument("--B-w", type=float, required=True, help="per-satellite budget (GiB)")
    ap.add_argument("--expert-gib", type=float, required=True, help="footprint of one expert instance (GiB)")
    ap.add_argument("--router-gib", type=float, required=True, help="footprint of one router instance (GiB)")
    ap.add_argument("--N-c", type=int, default=None, help="compute-constellation size (default: ceil(total/B_w))")
    ap.add_argument("--capacity-json", default=None, help="optional per-satellite budget vector (GiB)")
    ap.add_argument("--kv-bytes-per-token", type=float, default=None,
                    help="enable KV accounting: bytes per context token, whole model")
    ap.add_argument("--kv-context", type=int, default=None, help="served context length (tokens)")
    ap.add_argument("--kv-batch", type=int, default=None, help="concurrent sequences per router")
    ap.add_argument("--kv-stride", type=int, default=None, help="attention layout: stride")
    ap.add_argument("--kv-offset", type=int, default=0, help="attention layout: offset")
    ap.add_argument("--t-comp", type=float, default=0.0, help="per-layer compute time (ms) for TPOT")
    ap.add_argument("--snapshots", type=int, default=None, help="number of ISL snapshots (default: all)")
    ap.add_argument("--samples", type=int, default=2000, help="activation sets sampled for F")
    ap.add_argument("--jobs", type=int, default=1, help="Phase-2 worker processes (1 = serial)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="optional JSON file for the resulting metrics")
    ap.add_argument("--sampler-cache", default="sampler_cache", help="directory for the fitted sampler")
    ap.add_argument("--no-sampler-fit", action="store_true", help="skip fitting (report U^(2) only)")
    args = ap.parse_args(argv)

    cfg = build_config(args)
    print(
        f"CAMP: L={cfg.L} I={cfg.I} K={cfg.K}  B_w={cfg.B_w_GB:g} GiB  N_c={cfg.N_c}  "
        f"snapshots={cfg.n_snapshots or 'all'}  kv={'on' if cfg.charge_kv else 'off'}"
    )

    t0 = time.perf_counter()
    topo = Topology.load(args.topology, n_snapshots=cfg.n_snapshots)
    demand = Demand.load(args.activations, layer_ids=cfg.layer_ids,
                         expert_ids=cfg.expert_ids, K=cfg.K)
    t_load = time.perf_counter() - t0
    print(f"loaded topology ({topo.n} satellites, {topo.n_snapshots} snapshots) in {t_load:.2f}s")

    sampler = None
    if not args.no_sampler_fit:
        t1 = time.perf_counter()
        sampler = load_or_fit(demand, Path(args.sampler_cache), verbose=True)
        print(f"activation sampler ready in {time.perf_counter() - t1:.1f}s")

    t2 = time.perf_counter()
    res = solve(topo, demand, cfg)
    t_solve = time.perf_counter() - t2
    print(f"solved in {t_solve:.2f}s (Phase 1 {res.diagnostics['timing_s']['phase1_routers']:.2f}s, "
          f"Phase 2 {res.diagnostics['timing_s']['phase2_experts']:.2f}s)")

    rng = np.random.default_rng(cfg.seed)
    if sampler is None:
        layers = per_layer_terms(res.cost, res.placement.routers, res.placement.experts, demand)
        u2 = float(sum(x["u2_ms"] for x in layers))
        print()
        print("== CAMP placement (surrogate only: sampler fit skipped) ==")
        print(f"  U^(2) = {u2:.2f} ms  (run without --no-sampler-fit for F / rho / TPOT)")
        metrics = {"u2_total_ms": u2, "layer": layers,
                   "capacity": res.diagnostics.get("capacity", {}),
                   "feasible": res.diagnostics.get("feasible", False),
                   "timing_s": res.diagnostics.get("timing_s", {})}
    else:
        metrics = evaluate(res, demand, cfg, rng, sampler)
        print()
        print(format_report(metrics, cfg, res))

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": cfg.to_dict(),
            "metrics": metrics,
            "diagnostics": res.diagnostics,
            "timing_s": {"load": t_load, "solve": t_solve},
        }
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
                       encoding="utf-8")
        print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
