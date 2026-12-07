# CAMP — Co-Activation-Aware MoE Placement for LEO Satellite Constellations

Reference implementation of **CAMP**, a two-phase placement algorithm for serving
Mixture-of-Experts (MoE) large language models on a LEO satellite constellation.

A token's experts are spread over satellites; its end-to-end latency is the longest
propagation delay between the satellites that hold its experts on two adjacent layers.
CAMP places

* **one router per MoE layer** on a cycle of satellites (Phase 1, beam search over the
  ISL power graph), and
* **each layer's experts** onto the satellites of that cycle (Phase 2), ordered by a
  second-order surrogate `U^(2)` that combines the layer's routing marginals `p_i` with the
  pairwise co-activation `p_ij` and the detour geometry.

Everything is measured in propagation milliseconds (`dist_km / c`); hop counts are never
used.

```
U^(2) = sum_l [ D_bar_l
              + (1/K) sum_i p_i * e_bar_l(i)
              + (1/K) sum_{i<j} p_ij * Delta_l(i, j) ]
```

`U^(2)` is the placement surrogate; `F` is the *true* expected latency, estimated by Monte
Carlo over the activation sampler. `rho = U^(2) / F` is reported as the surrogate gap.

## Repository layout

```
leo_moe/
  config.py             interface: memory budget, model shape, algorithm switches
  topology.py           ISL snapshots, shortest-path delay rows, power graph
  demand.py             activation statistics (p_i, p_ij), layer/expert selection
  cost.py               CAMP precomputations: D_bar, e_bar, Delta
  sampler.py            pairwise-consistent activation sampler (fixed K)
  evaluate.py           U^(2), sampled F, rho, TPOT, token rate, feasibility
  placement/
    capacity.py         per-satellite memory ledger
    routers.py          Phase 1: router-cycle beam search
    experts.py          Phase 2: co-activation-aware expert placement
    camp.py             solve(): Phase 1 + Phase 2 + ring selection
examples/
  run_camp.py           end-to-end demo on your own topology/activation archives
```

## Install

```
python -m pip install -r requirements.txt
```

Python ≥ 3.10, `numpy` and `scipy` only. No data and no deployment constants are bundled:
the package contains the algorithm and the interface to the two input archives.

## Run

Every deployment quantity is an input, e.g.

```
python examples/run_camp.py \
    --topology    /path/to/topology.npz \
    --activations /path/to/activations.npz \
    --layers L --experts I --top-k K \
    --B-w B_w --expert-gib m_e --router-gib m_r \
    --out results/run.json
```

`--B-w` is the per-satellite memory budget (GiB); `--expert-gib` / `--router-gib` are the
footprints of one expert instance and one router instance. The compute-constellation size
defaults to `ceil(total footprint / B_w)`, where the footprint is the expert tensors, the
non-expert layer weights and (optionally) the KV cache of the served batch; pass `--N-c` to
set it explicitly or `--capacity-json` for a per-satellite budget vector.

KV accounting is opt-in: pass `--kv-bytes-per-token`, `--kv-context`, `--kv-batch` and the
attention layout (`--kv-stride`, `--kv-offset`) to charge the cache to the attention layers'
router satellites; without them the placement is weights-only.

The first run fits the activation sampler and caches it under `--sampler-cache`; subsequent
runs reuse the cache. `--no-sampler-fit` skips the fit and reports the surrogate `U^(2)`
only.

The script prints `U^(2)`, `F`, `rho`, TPOT, the token rate and the capacity ledger, and can
dump everything as JSON.

## Using the library

```python
import numpy as np
from leo_moe.config import Config
from leo_moe.topology import Topology
from leo_moe.demand import Demand
from leo_moe.placement.camp import solve
from leo_moe.evaluate import evaluate
from leo_moe.sampler import load_or_fit

cfg = Config(
    B_w_GB=..., m_e_GB=..., m_r_GB=...,     # your deployment numbers (GiB)
    L=..., I=..., K=..., N_c=...,
)
topo = Topology.load("topology.npz")
demand = Demand.load("activations.npz", K=cfg.K)
sampler = load_or_fit(demand, "sampler_cache")

res = solve(topo, demand, cfg)          # Placement(routers, experts, ...) + capacity ledger
metrics = evaluate(res, demand, cfg, np.random.default_rng(cfg.seed), sampler)
```

`solve()` is deterministic: identical inputs give a bit-identical placement, so seeds only
matter for the Monte-Carlo estimate of `F`. Phase 2 can use worker processes
(`cfg.jobs > 1`) without changing the result.

## Data

No constellation ephemerides, no activation dumps and no experimental artefacts are
distributed here; both input archives are supplied by the caller.

## License

MIT — see [LICENSE](LICENSE).
