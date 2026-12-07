from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass
class Config:
    # --- deployment inputs (no defaults: supply your own numbers) ----------
    B_w_GB: float | None = None       # per-satellite memory budget (GiB)
    m_e_GB: float | None = None       # footprint of one expert instance (GiB)
    m_r_GB: float | None = None       # footprint of one router instance (GiB)
    N_c: int | None = None            # compute-constellation size
    compute_mode: str = "cluster"     # cluster | spread | block (see Topology.select_compute)

    # --- model shape -------------------------------------------------------
    L: int | None = None              # MoE layers (= router instances)
    I: int | None = None              # experts per layer
    K: int | None = None              # experts activated per token

    # --- KV cache (optional; charged to the attention layers' router satellites) ------
    charge_kv: bool = False           # enable KV accounting
    kv_bytes_per_token: float | None = None  # bytes per context token, whole model
    kv_context: int | None = None            # served context length (tokens)
    kv_batch: int | None = None              # concurrent sequences resident per router
    kv_attention_stride: int | None = None   # attention layout: full-attention layers at
    kv_attention_offset: int = 0             #   (layer - offset) % stride == 0

    # --- dataset sampling -------------------------------------------------
    # ``None`` = use every snapshot of the dataset.  A positive int keeps only that many
    # evenly spaced snapshots (quick checks / searches).
    n_snapshots: int | None = None
    layer_ids: tuple | None = None
    expert_ids: tuple | None = None

    # --- CAMP knobs --------------------------------------------------------
    beam: int = 4             # beam width in Phase 1 (complete rings kept per start)
    starts: int = 4           # number of candidate first routers (r_1)
    jobs: int = 1             # Phase-2 worker processes (1 = serial; results are identical)

    # --- algorithm switches (defaults = full CAMP) --------------------------
    surrogate_order: int = 2   # 1 = first-order proxy U^(1), 2 = second-order surrogate U^(2)
    use_coact: bool = True     # False = drop the Delta / co-activation term from Phase 2
    candidate_mode: str = "power"  # "power" = G^power router candidates, "all" = every compute
    power_hops: int = 0        # 0 = auto (2-hop, fall back to 3); >0 = fixed hop limit
    router_mode: str = "beam"  # "beam" = RCS cycle beam search, "greedy" = no-RCS greedy cycle
    pool_mode: str = "latency"  # "latency" = LGEP ē-ordered pools, "capacity" = no latency grouping

    # --- evaluation --------------------------------------------------------
    n_samples: int = 2000     # sampled token activation sets for F
    t_comp_ms: float = 0.0    # per-layer compute time, if you want TPOT = F + L * t_comp
    seed: int = 0

    # --- I/O -----------------------------------------------------------------
    # Optional paths of the two input archives.  They are not needed for a serial run, but
    # Phase 2 worker processes (+ ``jobs > 1``) and the multi-ring search reload the data,
    # so set them whenever you use more than one worker.
    leo_npz: str | None = None
    llm_npz: str | None = None
    # Optional GiB budgets indexed by global satellite ID, overriding the uniform budget.
    capacity_gb: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        required = {"B_w_GB": self.B_w_GB, "m_e_GB": self.m_e_GB, "m_r_GB": self.m_r_GB,
                    "L": self.L, "I": self.I, "K": self.K}
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise ValueError(f"missing required Config field(s): {', '.join(missing)}")
        if float(self.B_w_GB) <= 0 or float(self.m_e_GB) <= 0 or float(self.m_r_GB) < 0:
            raise ValueError("B_w_GB and m_e_GB must be positive, m_r_GB non-negative")
        if int(self.L) <= 0 or int(self.I) <= 0 or not 1 <= int(self.K) <= int(self.I):
            raise ValueError("L, I must be positive and 1 <= K <= I")
        if self.N_c is not None and int(self.N_c) <= 0:
            raise ValueError("N_c must be positive when given")
        if self.charge_kv:
            kv = {"kv_bytes_per_token": self.kv_bytes_per_token, "kv_context": self.kv_context,
                  "kv_batch": self.kv_batch, "kv_attention_stride": self.kv_attention_stride}
            missing = [name for name, value in kv.items() if value is None]
            if missing:
                raise ValueError(
                    f"charge_kv=True needs Config field(s): {', '.join(missing)}")

    # ------------------------------------------------------------------ derived
    @property
    def slots_per_sat(self) -> int:
        """How many expert instances fit in one satellite at ``B_w_GB`` (weights only)."""
        return int(float(self.B_w_GB) / float(self.m_e_GB))

    @property
    def model_GB(self) -> float:
        """Total footprint of all placement units (router + expert weights, no KV)."""
        return (int(self.L) * int(self.I) * float(self.m_e_GB)
                + int(self.L) * float(self.m_r_GB))

    @property
    def total_GB(self) -> float:
        """Total footprint including the KV cache, if it is charged."""
        return self.model_GB + self.kv_GB_total

    @property
    def dataset_layer_ids(self) -> tuple[int, ...]:
        """Dataset layer index of every model layer (identity when not subsampled)."""
        return tuple(range(int(self.L))) if self.layer_ids is None else tuple(int(x) for x in self.layer_ids)

    def kv_attention_model_layers(self) -> tuple[int, ...]:
        """Model-layer positions ``l`` in ``range(L)`` that are full-attention layers."""
        if not self.charge_kv or self.kv_attention_stride is None:
            return ()
        stride, offset = int(self.kv_attention_stride), int(self.kv_attention_offset)
        return tuple(l for l, ds_id in enumerate(self.dataset_layer_ids)
                     if (int(ds_id) - offset) % stride == 0)

    @property
    def kv_GB_total(self) -> float:
        """KV footprint of the whole model for ``kv_batch`` sequences (GiB, all layers)."""
        if not self.charge_kv:
            return 0.0
        return (float(self.kv_bytes_per_token) * float(self.kv_context) * float(self.kv_batch)
                / 1024.0 ** 3)

    @property
    def kv_GB_per_attention_router(self) -> float:
        """KV footprint charged to the router satellite of one full-attention layer."""
        n_full = len(self.kv_attention_model_layers())
        if n_full == 0 or not self.charge_kv:
            return 0.0
        return self.kv_GB_total / float(n_full)

    @property
    def kv_GB_per_layer(self) -> float:
        """Average KV share per model layer (reporting only)."""
        if not self.charge_kv or int(self.L) <= 0:
            return 0.0
        return self.kv_GB_total / float(self.L)

    def router_gb_for(self, layer: int | None) -> float:
        """Capacity charged by the router instance of model layer ``layer`` (weights + KV)."""
        if layer is None or not self.charge_kv:
            return float(self.m_r_GB)
        if int(layer) in set(self.kv_attention_model_layers()):
            return float(self.m_r_GB) + self.kv_GB_per_attention_router
        return float(self.m_r_GB)

    @property
    def router_gb(self) -> float:
        """Largest per-router-slot footprint (a full-attention layer)."""
        return float(self.m_r_GB) + self.kv_GB_per_attention_router

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    def replace(self, **kw) -> "Config":
        data = self.to_dict()
        unknown = set(kw) - {f.name for f in fields(self)}
        if unknown:
            raise KeyError(f"unknown config field(s): {sorted(unknown)}")
        data.update(kw)
        return Config(**data)
