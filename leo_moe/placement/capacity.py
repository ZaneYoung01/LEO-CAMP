from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EPS = 1e-9


@dataclass
class Capacity:
    B_w_GB: float
    m_e_GB: float
    m_r_GB: float
    compute_idx: np.ndarray
    used_gb: np.ndarray
    n_routers: np.ndarray
    n_experts: np.ndarray
    limits: np.ndarray
    # Average KV share of one model layer (reporting only).
    kv_GB_per_layer: float = 0.0
    # KV charged to the router satellite of one full-attention layer.
    kv_GB_per_attention_router: float = 0.0
    # Model-layer positions that are full-attention layers (0..L-1).
    kv_attention_layers: tuple[int, ...] = ()
    kv_gb: np.ndarray = field(default=None)

    # ------------------------------------------------------------------ setup
    @classmethod
    def create(
        cls,
        n_sats: int,
        compute_idx: np.ndarray,
        B_w_GB: float,
        m_e_GB: float,
        m_r_GB: float,
        capacity_gb=None,
        kv_GB_per_layer: float = 0.0,
        kv_GB_per_attention_router: float = 0.0,
        kv_attention_layers=(),
    ) -> "Capacity":
        limits = (np.full(n_sats, B_w_GB, dtype=np.float64) if capacity_gb is None
                  else np.array(capacity_gb, dtype=np.float64, copy=True))
        if limits.shape != (n_sats,) or not np.isfinite(limits).all() or (limits < 0).any():
            raise ValueError("capacity_gb must provide one finite nonnegative GB budget per satellite")
        if not np.isfinite([m_e_GB, m_r_GB]).all() or m_e_GB <= 0 or m_r_GB < 0:
            raise ValueError("expert memory must be positive and router memory nonnegative")
        for name, value in (("kv_GB_per_layer", kv_GB_per_layer),
                            ("kv_GB_per_attention_router", kv_GB_per_attention_router)):
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        return cls(
            B_w_GB=float(B_w_GB),
            m_e_GB=float(m_e_GB),
            m_r_GB=float(m_r_GB),
            compute_idx=np.asarray(compute_idx, dtype=np.int64),
            used_gb=np.zeros(n_sats, dtype=np.float64),
            n_routers=np.zeros(n_sats, dtype=np.int64),
            n_experts=np.zeros(n_sats, dtype=np.int64),
            limits=limits,
            kv_GB_per_layer=float(kv_GB_per_layer),
            kv_GB_per_attention_router=float(kv_GB_per_attention_router),
            kv_attention_layers=tuple(int(x) for x in kv_attention_layers),
            kv_gb=np.zeros(n_sats, dtype=np.float64),
        )

    # ------------------------------------------------------------------ query
    def free_gb(self, u: int) -> float:
        return self.limits[u] - self.used_gb[u]

    def free_slots(self, u: int) -> int:
        return int(np.floor(self.free_gb(u) / self.m_e_GB + 1e-9))

    def free_slots_all(self) -> np.ndarray:
        """Free expert slots per satellite (0 outside the compute constellation)."""
        out = np.zeros(self.used_gb.size, dtype=np.int64)
        for u in self.compute_idx:
            out[u] = self.free_slots(u)
        return out

    def total_free_gb(self) -> float:
        return float(sum(self.free_gb(u) for u in self.compute_idx))

    def is_compute(self, u: int) -> bool:
        return bool(np.isin(int(u), self.compute_idx))

    def kv_gb_for(self, layer: int | None) -> float:
        """KV charged by the router instance of model layer ``layer`` (0 for GDN layers)."""
        if layer is None or not self.kv_attention_layers:
            return 0.0
        return (self.kv_GB_per_attention_router
                if int(layer) in self.kv_attention_layers else 0.0)

    def router_gb_for(self, layer: int | None = None) -> float:
        """Capacity charged by the router instance of model layer ``layer`` (weights + KV)."""
        return self.m_r_GB + self.kv_gb_for(layer)

    @property
    def router_gb(self) -> float:
        """Largest router-slot footprint: weights + one full-attention layer's KV."""
        return self.m_r_GB + self.kv_GB_per_attention_router

    # ----------------------------------------------------------------- commit
    def place_router(self, u: int, layer: int | None = None) -> None:
        """Place one layer's router on ``u``: weights + that layer's KV cache."""
        if not self.is_compute(u):
            raise ValueError(f"satellite {u} is not part of the compute constellation")
        cost = self.router_gb_for(layer)
        if self.used_gb[u] + cost > self.limits[u] + EPS:
            raise RuntimeError(
                f"satellite {u}: router does not fit (used {self.used_gb[u]:.4f} + "
                f"{cost:.4f} GB > {self.limits[u]:.4f} GB; layer {layer})"
            )
        self.used_gb[u] += cost
        self.kv_gb[u] += cost - self.m_r_GB
        self.n_routers[u] += 1

    def place_expert(self, u: int) -> None:
        if not self.is_compute(u):
            raise ValueError(f"satellite {u} is not part of the compute constellation")
        if self.used_gb[u] + self.m_e_GB > self.limits[u] + EPS:
            raise RuntimeError(f"satellite {u}: expert does not fit (used {self.used_gb[u]:.4f} GB)")
        self.used_gb[u] += self.m_e_GB
        self.n_experts[u] += 1

    # ------------------------------------------------------------------ copy
    def copy(self) -> "Capacity":
        return Capacity(
            B_w_GB=self.B_w_GB,
            m_e_GB=self.m_e_GB,
            m_r_GB=self.m_r_GB,
            compute_idx=self.compute_idx.copy(),
            used_gb=self.used_gb.copy(),
            n_routers=self.n_routers.copy(),
            n_experts=self.n_experts.copy(),
            limits=self.limits.copy(),
            kv_GB_per_layer=self.kv_GB_per_layer,
            kv_GB_per_attention_router=self.kv_GB_per_attention_router,
            kv_attention_layers=self.kv_attention_layers,
            kv_gb=self.kv_gb.copy() if self.kv_gb is not None else None,
        )

    # ------------------------------------------------------------ diagnostics
    def violations(self) -> list[str]:
        bad = []
        for u in self.compute_idx:
            if self.used_gb[u] > self.limits[u] + EPS:
                bad.append(f"sat {u}: {self.used_gb[u]:.4f} GB > {self.limits[u]:.4f} GB")
        outside = np.where((self.used_gb > 0) & ~np.isin(np.arange(self.used_gb.size), self.compute_idx))[0]
        for u in outside:
            bad.append(f"sat {u}: placement outside the compute constellation")
        return bad

    def stats(self) -> dict:
        used = self.used_gb[self.compute_idx]
        limits = self.limits[self.compute_idx]
        utilisation = np.divide(used, limits, out=np.zeros_like(used), where=limits > 0)
        weights = used - (self.kv_gb[self.compute_idx] if self.kv_gb is not None else 0.0)
        return {
            "n_compute": int(self.compute_idx.size),
            "B_w_GB": self.B_w_GB,
            "total_used_GB": float(used.sum()),
            "total_capacity_GB": float(limits.sum()),
            "slack_x": float(limits.sum() / max(used.sum(), 1e-9)),
            "sat_utilisation_max": float(utilisation.max()),
            "sat_utilisation_mean": float(utilisation.mean()),
            "n_sats_used": int((used > 0).sum()),
            "routers_per_sat_max": int(self.n_routers.max()),
            "experts_per_sat_max": int(self.n_experts.max()),
            "kv_GB_per_layer": float(self.kv_GB_per_layer),
            "kv_GB_per_attention_router": float(self.kv_GB_per_attention_router),
            "kv_attention_layers": list(self.kv_attention_layers),
            "kv_GB_total": float(self.kv_gb.sum()) if self.kv_gb is not None else 0.0,
            "kv_GB_per_sat_max": float(self.kv_gb.max()) if self.kv_gb is not None else 0.0,
            "weights_GB_total": float(weights.sum()),
        }
