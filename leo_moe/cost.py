from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .topology import Topology

# Cache eviction bound for ē(r, s): a pure memory guard, unrelated to any deployment.
EBAR_CACHE_ENTRIES = 1 << 13


@dataclass
class CostModel:
    topo: Topology
    _rows: dict = field(default_factory=dict, repr=False)     # src -> (T, N) float32
    _layer: dict = field(default_factory=dict, repr=False)    # (r, s) -> (ebar, E)
    _ebar: dict = field(default_factory=dict, repr=False)     # (r, s) -> (N,) float32
    n_rows_computed: int = 0

    # ------------------------------------------------------------------ rows
    def rows(self, src: int) -> np.ndarray:
        """``(T, N)`` shortest-path delay rows from *src*, one row per used snapshot."""
        key = int(src)
        got = self._rows.get(key)
        if got is None:
            got = np.stack(
                [self.topo.row(s, key) for s in range(self.topo.n_snapshots)]
            ).astype(np.float32)
            self._rows[key] = got
            self.n_rows_computed += 1
        return got

    # -------------------------------------------------------------- quantities
    def dbar(self, r: int, s: int) -> float:
        """Mean router-to-router delay ``D̄(r, s)`` (ms)."""
        return float(self.rows(r)[:, int(s)].mean())

    def layer_traces(self, r: int, s: int) -> tuple[np.ndarray, np.ndarray]:
        """``(ē(u) (N,), e_t(u) (T, N))`` for the router pair ``(r, s)``."""
        key = (int(r), int(s))
        got = self._layer.get(key)
        if got is None:
            Er = self.rows(r)
            Es = self.rows(s)
            base = Er[:, int(s)][:, None]
            E = (Er + Es - base).astype(np.float32)   # (T, N)
            got = (E.mean(axis=0), E)
            if len(self._layer) > 1536:               # bound the per-pair cache
                self._layer.clear()
            self._layer[key] = got
        return got

    def ebar(self, r: int, s: int) -> np.ndarray:
        """Mean detour ``ē(u; r, s)`` for every satellite (ms), cheap-cached.

        Phase 1 evaluates this for many router pairs, so it keeps only the ``(N,)`` mean
        (not the ``(T, N)`` traces) and falls back to the pair cache when already present.
        """
        key = (int(r), int(s))
        got = self._ebar.get(key)
        if got is not None:
            return got
        pair = self._layer.get(key)
        if pair is not None:
            got = pair[0]
        else:
            Er = self.rows(r)
            Es = self.rows(s)
            got = (Er + Es - Er[:, int(s)][:, None]).mean(axis=0).astype(np.float32)
        if len(self._ebar) > EBAR_CACHE_ENTRIES:
            self._ebar.clear()
        self._ebar[key] = got
        return got

    # ------------------------------------------------------------- reachability
    def pair_reachable(self, r: int, s: int) -> bool:
        """``pair_is_reachable(r, s)``: finite router-router delay in every snapshot."""
        return bool(np.isfinite(self.rows(r)[:, int(s)]).all())

    def position_reachable(self, r: int, s: int, u: int) -> bool:
        """``position_is_reachable`` for the expert position ``u``.

        The dataset is island-free (validated: one connected component in every snapshot),
        so routing through a compute satellite never creates an unreachable position; the
        only possible failure is a non-finite detour, which ``ē`` already encodes.
        """
        return bool(
            np.isfinite(self.ebar(r, s)[int(u)])
            and np.isfinite(self.rows(r)[:, int(u)]).all()
        )

    def delta(self, r: int, s: int, u: int, vs: np.ndarray) -> np.ndarray:
        """``Δ(u, v; r, s)`` for one candidate ``u`` against several satellites ``vs``."""
        E = self.layer_traces(r, s)[1]
        eu = E[:, int(u)][:, None]
        return np.abs(E[:, np.asarray(vs, dtype=np.int64)] - eu).mean(axis=0)

    def delta_matrix(self, r: int, s: int, us: np.ndarray) -> np.ndarray:
        """Full ``|us| x |us|`` matrix of ``Δ(u, v; r, s)``."""
        E = self.layer_traces(r, s)[1][:, np.asarray(us, dtype=np.int64)]
        return np.abs(E[:, :, None] - E[:, None, :]).mean(axis=0)

    def reset(self) -> None:
        self._rows.clear()
        self._layer.clear()
        self._ebar.clear()
        self.n_rows_computed = 0
