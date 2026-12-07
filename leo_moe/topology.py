from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

KM_PER_MS = 299.792458  # c = 299 792.458 km/s


@dataclass
class Topology:
    path: str
    t_s: np.ndarray          # (T,)  used snapshot times (s since epoch)
    edges: np.ndarray        # (E_flat, 2) all snapshots concatenated, u < v
    edge_ptr: np.ndarray     # (S+1,)  snapshot s edges = [ptr[s], ptr[s+1])
    dist_km: np.ndarray      # (E_flat,)
    delay_ms: np.ndarray     # (E_flat,)
    plane: np.ndarray        # (N,)
    slot: np.ndarray         # (N,)
    n: int
    snap_idx: np.ndarray     # snapshot indices actually kept
    name: str = ""
    _graphs: dict = field(default_factory=dict, repr=False)
    _rows: dict = field(default_factory=dict, repr=False)
    _g2: sparse.csr_matrix | None = field(default=None, repr=False)
    _power: dict = field(default_factory=dict, repr=False)
    _power_hops: dict = field(default_factory=dict, repr=False)

    def reset_cache(self) -> None:
        """Drop the memoised ISL graphs / shortest-path rows / power graphs.

        Needed for fair stand-alone timings: the first algorithm that touches a
        source satellite otherwise pays all the Dijkstra work and every later
        algorithm reuses it for free.
        """
        self._graphs.clear()
        self._rows.clear()
        self._g2 = None
        self._power.clear()
        self._power_hops.clear()

    # ------------------------------------------------------------------ load
    @classmethod
    def load(cls, path, n_snapshots: int | None = None) -> "Topology":
        z = np.load(path, allow_pickle=False)
        S = int(z["t_s"].size)
        n = int(z["plane"].size)
        if n_snapshots is None or n_snapshots >= S:
            idx = np.arange(S)
        else:
            # evenly spaced over one orbital period: deterministic and phase-covering
            idx = np.unique(np.linspace(0, S - 1, n_snapshots).round().astype(np.int64))
        meta_name = ""
        try:
            import json

            meta_path = Path(path).with_name("meta.json")
            meta_name = json.loads(meta_path.read_text(encoding="utf-8")).get("dataset", "")
        except Exception:  # meta.json is optional here
            pass
        return cls(
            path=str(path),
            t_s=np.asarray(z["t_s"])[idx],
            edges=np.asarray(z["edges"]),
            edge_ptr=np.asarray(z["edge_ptr"]),
            dist_km=np.asarray(z["dist_km"]),
            delay_ms=np.asarray(z["delay_ms"]),
            plane=np.asarray(z["plane"]),
            slot=np.asarray(z["slot"]),
            n=n,
            snap_idx=idx,
            name=meta_name,
        )

    # ------------------------------------------------------------- snapshots
    @property
    def n_snapshots(self) -> int:
        return int(self.snap_idx.size)

    def edges_at(self, s: int):
        """Return ``(edges (E,2), dist_km (E,), delay_ms (E,))`` of snapshot *s*."""
        raw = int(self.snap_idx[s])
        a = int(self.edge_ptr[raw])
        b = int(self.edge_ptr[raw + 1])
        return self.edges[a:b], self.dist_km[a:b], self.delay_ms[a:b]

    # ---------------------------------------------------------------- graphs
    def graph(self, s: int) -> sparse.csr_matrix:
        """Undirected weighted ISL graph of snapshot *s* (weight = delay in ms)."""
        if s in self._graphs:
            return self._graphs[s]
        e, _d, w = self.edges_at(s)
        rows = np.concatenate([e[:, 0], e[:, 1]])
        cols = np.concatenate([e[:, 1], e[:, 0]])
        data = np.concatenate([w, w]).astype(np.float64)
        g = sparse.csr_matrix((data, (rows, cols)), shape=(self.n, self.n))
        self._graphs[s] = g
        return g

    def row(self, s: int, src: int) -> np.ndarray:
        """Shortest-path delay (ms) from *src* to every satellite at snapshot *s*."""
        key = (int(s), int(src))
        cached = self._rows.get(key)
        if cached is None:
            cached = csgraph.dijkstra(self.graph(int(s)), directed=False, indices=[int(src)])[0]
            self._rows[key] = cached
        return cached

    # ------------------------------------------------------- 2-hop power graph
    def g2(self) -> sparse.csr_matrix:
        """Adjacency of the 2-hop power graph ``G^2`` (union over all snapshots)."""
        if self._g2 is not None:
            return self._g2
        self._g2, _ = self.power_graph(2, np.arange(self.n))
        return self._g2

    def g2_neighbors(self, v: int) -> np.ndarray:
        row = self.g2().getrow(int(v))
        return row.indices.copy()

    def g2_hops(self, src: int) -> np.ndarray:
        """Hop distance in ``G^2`` from *src* (inf where unreachable)."""
        return csgraph.shortest_path(self.g2(), unweighted=True, indices=[int(src)])[0]

    # ---------------------------------------------------------- power graph
    def _nominal_adjacency(self) -> sparse.csr_matrix:
        """Boolean physical adjacency of the nominal (union-of-snapshots) graph."""
        key = "__nominal__"
        got = self._graphs.get(key)
        if got is None:
            n = self.n
            keys = np.unique(
                self.edges[:, 0].astype(np.int64) * n + self.edges[:, 1].astype(np.int64)
            )
            u, v = keys // n, keys % n
            A = sparse.csr_matrix((np.ones(keys.size), (u, v)), shape=(n, n))
            got = ((A + A.T) > 0).astype(np.float64).tocsr()
            self._graphs[key] = got
        return got

    def power_graph(self, hops: int, compute_idx: np.ndarray) -> tuple[sparse.csr_matrix, np.ndarray]:
        """``G^power`` induced by the compute satellites (``hops`` = 2 or 3).

        This is ``build_power_graph(G_nominal, S_compute, hops)``: two
        compute satellites are adjacent when they are at most ``hops`` *physical* ISL hops
        apart. Any physical satellite may relay traffic between compute endpoints.

        Returns ``(Gp, sub2global)``: CSR boolean adjacency on the sub-index space and the
        mapping sub-index -> global satellite id.
        """
        compute_idx = np.unique(np.asarray(compute_idx, dtype=np.int64))
        key = (int(hops), compute_idx.tobytes())
        got = self._power.get(key)
        if got is not None:
            return got
        A = self._nominal_adjacency()
        sub = compute_idx
        M = A[sub]
        B = M.copy()
        for _ in range(2, int(hops) + 1):
            M = (M @ A).tocsr()
            B = B + M
        B = (B[:, sub] > 0).astype(np.float64).tocsr()
        B.setdiag(0.0)
        B.eliminate_zeros()
        got = (B, sub)
        self._power[key] = got
        return got

    def power_neighbors(self, hops: int, compute_idx: np.ndarray, v: int) -> np.ndarray:
        """Global ids of the ``G^power`` neighbours of compute satellite *v* (1..hops hops)."""
        Gp, sub = self.power_graph(hops, compute_idx)
        pos = np.searchsorted(sub, int(v))
        if pos >= sub.size or int(sub[pos]) != int(v):
            return np.empty(0, dtype=np.int64)
        return sub[Gp.getrow(int(pos)).indices]

    def power_hop_dist(self, hops: int, compute_idx: np.ndarray, src: int) -> np.ndarray:
        """Hop distance in ``G^power`` from *src* to every compute satellite (inf if none)."""
        Gp, sub = self.power_graph(hops, compute_idx)
        key = (int(hops), compute_idx.tobytes(), int(src))
        got = self._power_hops.get(key)
        if got is not None:
            return got
        out = np.full(self.n, np.inf, dtype=np.float64)
        pos = np.searchsorted(sub, int(src))
        if pos < sub.size and int(sub[pos]) == int(src):
            d = csgraph.shortest_path(Gp, unweighted=True, indices=[int(pos)])[0]
            out[sub] = d
        self._power_hops[key] = out
        return out

    # ------------------------------------------------------------- placement
    def select_compute(self, n_c: int, mode: str = "cluster") -> np.ndarray:
        """Choose the compute constellation (``n_c`` satellites out of ``n``).

        Three modes, all deterministic:

        ``cluster`` (default)
            A compact ``p x s`` patch of the Walker grid (``plane < p``, ``slot < s``,
            ``p = round(sqrt(n_c))``, ``s = ceil(n_c / p)``).  This is the geometry the
            +Grid ring argument assumes: the selected satellites are adjacent, so a
            router's delay rings are actually populated by compute satellites.
        ``spread``
            Even stride over the grid order, i.e. compute satellites scattered over the
            whole constellation (diagnostic use only).
        ``block``
            The first ``n_c`` satellites in grid order (a single contiguous strip).
        """
        n = self.n
        n_c = int(min(max(n_c, 1), n))
        if n_c >= n:
            return np.arange(n)
        if mode == "spread":
            order = np.lexsort((self.slot, self.plane))
            return order[np.floor(np.arange(n_c) * n / n_c).astype(np.int64)].astype(np.int64)
        if mode == "block":
            order = np.lexsort((self.slot, self.plane))
            return order[:n_c].astype(np.int64)
        if mode != "cluster":
            raise ValueError(f"unknown compute mode {mode!r}")
        p = max(1, int(round(np.sqrt(n_c))))
        s = int(np.ceil(n_c / p))
        u = self.plane * (int(self.slot.max()) + 1) + self.slot  # grid id, plane-major
        sel = np.nonzero((self.plane < p) & (self.slot < s))[0]
        if sel.size < n_c:  # degenerate grids: fall back to spread
            order = np.lexsort((self.slot, self.plane))
            sel = order[:n_c]
        else:
            sel = sel[np.argsort(u[sel], kind="stable")]
        return np.sort(sel[:n_c]).astype(np.int64)

