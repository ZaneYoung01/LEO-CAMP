from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import time

import numpy as np
from scipy.sparse import csr_matrix


def pair_index(i: np.ndarray | int, j: np.ndarray | int, n_experts: int):
    """Flat index of the (i, j) pair in the upper-triangular co-activation array."""
    return np.asarray(i) * (2 * n_experts - np.asarray(i) - 1) // 2 + (np.asarray(j) - np.asarray(i) - 1)


@dataclass
class Demand:
    name: str
    p: np.ndarray            # (L, I)  token-level marginals p_i = P(activated), row-sum K
    p_slot: np.ndarray       # (L, I)  slot-share marginals, row-sum 1
    pij: np.ndarray          # (L, I, I) symmetric pairwise co-activation (diag 0)
    token_rate: np.ndarray   # (L, I)  token-level activation rate (= p)
    K: int
    layer_ids: np.ndarray
    expert_ids: np.ndarray
    n_tokens: int = 0
    _order_cache: dict = field(default_factory=dict, repr=False, compare=False)
    _neighbors: dict = field(default_factory=dict, repr=False, compare=False)

    # ------------------------------------------------------------------ load
    @classmethod
    def load(
        cls,
        path,
        layer_ids=None,
        expert_ids=None,
        K: int = 10,
    ) -> "Demand":
        z = np.load(path, allow_pickle=False)
        p_all = np.asarray(z["activation_prob"], dtype=np.float64)      # (L0, I0)
        rate_all = np.asarray(z["token_activation_rate"], dtype=np.float64)
        co_all = np.asarray(z["coactivation_upper"], dtype=np.float32)
        L0, I0 = p_all.shape

        lid = np.arange(L0) if layer_ids is None else np.asarray(layer_ids, dtype=np.int64)
        eid = np.arange(I0) if expert_ids is None else np.asarray(expert_ids, dtype=np.int64)
        for ids, maximum in ((lid, L0), (eid, I0)):
            if (ids.ndim != 1 or ids.size == 0 or (ids < 0).any() or
                    (ids >= maximum).any() or np.unique(ids).size != ids.size):
                raise ValueError("layer and expert IDs must be unique, nonempty and in range")
        if not 1 <= K <= eid.size:
            raise ValueError("K must be between one and the number of selected experts")
        L, I = lid.size, eid.size

        # NOTE on the two marginals in the LLM data:
        #   activation_prob      = hits / (n_tokens * K)  -> row-sum 1  (share of routed slots)
        #   token_activation_rate = tok_any / n_tokens    -> row-sum K  (= P(expert activated))
        # The CAMP surrogate needs p_i = P(i activated), i.e. the *token-level* marginal,
        # so U^(2) = (1/K) sum p_i d_i + (1/K) sum_{i<j} p_ij |d_i - d_j| stays scale-consistent.
        p_slot = p_all[np.ix_(lid, eid)].copy()
        slot_mass = p_slot.sum(axis=1, keepdims=True)
        if (slot_mass <= 0).any():
            raise ValueError("selected experts have no observed activations in a selected layer")
        p_slot /= slot_mass
        p = np.asarray(rate_all[np.ix_(lid, eid)], dtype=np.float64).copy()   # row-sum K
        if p.sum(axis=1).mean() <= 0:
            p = p_slot.copy()
        # rescale so that the empirical row sum is exactly K on the selected expert subset
        # (truncating the expert set would otherwise shrink the pairwise masses)
        p *= float(K) / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)

        iu, ju = np.triu_indices(I0, 1)
        flat = pair_index(iu, ju, I0)   # (I0(I0-1)/2,)
        co = co_all[lid][:, flat].astype(np.float32)
        # pairwise matrix restricted to the selected experts
        sel = np.zeros((I0, I0), dtype=bool)
        sel[np.ix_(eid, eid)] = True
        sel_u = sel[iu, ju]
        co_sub = co[:, sel_u]
        iu_s, ju_s = iu[sel_u], ju[sel_u]
        inv = -np.ones(I0, dtype=np.int64)
        inv[eid] = np.arange(I)
        pij = np.zeros((L, I, I), dtype=np.float32)
        rows, cols = inv[iu_s], inv[ju_s]
        pij[:, rows, cols] = co_sub
        pij[:, cols, rows] = co_sub
        # keep the co-activation mass consistent with the selected expert subset:
        # target row sum is (K-1) * p_i; a truncated subset would otherwise lose mass.
        if I == I0 and np.allclose(rate_all[lid].sum(axis=1), K, atol=0.01):
            target = float(K - 1) * p
            row_sum = pij.sum(axis=2)
            ratio = target / np.maximum(row_sum, 1e-12)
            scale = np.array([r[s > 0].mean() if (s > 0).any() else 1.0
                              for r, s in zip(ratio, row_sum)])
            pij = (pij * scale[:, None, None]).astype(np.float32)
        else:
            # A restricted set has no measured fixed-K law. For reduced profiles
            # seed each activation with an observed pair, then fill uniformly
            # without replacement. These are the exact moments of that synthetic law.
            for l in range(L):
                weights = pij[l].astype(np.float64)
                mass = weights.sum() / 2
                if K >= 2 and mass > 0:
                    weights /= mass
                    anchor = weights.sum(axis=1)
                    size = 2
                else:
                    weights.fill(0)
                    anchor = p_slot[l].copy()
                    size = 1
                extra, available = K - size, I - size
                one = extra / available if available else 0.0
                two = one * (extra - 1) / (available - 1) if available > 1 else 0.0
                either = anchor[:, None] + anchor[None, :]
                p[l] = anchor + (1 - anchor) * one
                pij[l] = weights + one * (either - 2 * weights) + two * (1 - either + weights)
                np.fill_diagonal(pij[l], 0)
            p_slot = p / K

        name = str(z["name"]) if "name" in z else str(path).split("\\")[-1].split("/")[-1]
        n_tokens = int(z["n_tokens"]) if "n_tokens" in z else 0
        return cls(
            name=str(name),
            p=p.astype(np.float64),
            p_slot=p_slot.astype(np.float64),
            pij=pij,
            token_rate=np.asarray(p, dtype=np.float64),
            K=int(K),
            layer_ids=lid,
            expert_ids=eid,
            n_tokens=n_tokens,
        )

    # ------------------------------------------------------------- accessors
    @property
    def L(self) -> int:
        return int(self.p.shape[0])

    @property
    def I(self) -> int:
        return int(self.p.shape[1])

    @property
    def cache_key(self) -> str:
        """Short key used for on-disk caches (fitted samplers, ...).

        Strips the archive naming convention ``<split>__<tag>__<variant>`` down to the tag:
        ``__pooled_all_datasets__`` -> ``pooled``, ``gsm8k__test`` -> ``gsm8k``,
        ``mathvision__testmini`` -> ``mathvision``, ``mmlu__test`` -> ``mmlu``.
        """
        name = str(self.name)
        if name.startswith("__pooled"):
            return "pooled"
        return name.split("__")[0].strip("_") or name

    # ------------------------------------- Phase-2 co-activation ordering
    def neighbors(self, l: int):
        if l not in self._neighbors:
            self._neighbors[l] = csr_matrix(self.pij[l])
        return self._neighbors[l]

    def warm_preprocess(self) -> float:
        """Materialise the per-layer co-activation indices and greedy expert orders.

        This is pure *data* pre-processing: it depends only on the activation statistics,
        not on any transfer decision, so it can be shared by every placement algorithm and
        timed separately from the placement itself.  Returns the elapsed wall time in
        seconds.
        """
        t0 = time.perf_counter()
        for l in range(self.L):
            self.neighbors(l)
            self.order_experts(l)
        return time.perf_counter() - t0

    def order_experts(self, l: int) -> np.ndarray:
        """Order experts of layer *l* greedily by ``q_i(A) = sum_{j in A} p_ij``.

        First expert = largest marginal ``p_i``; afterwards the expert with the largest
        co-activation mass against the already ordered set wins (ties -> larger ``p_i``).

        The result only depends on the layer statistics, so it is computed once and cached
        (Phase 2 runs it for several candidate rings).  The returned array is **shared**:
        callers must treat it as read-only.
        """
        key = int(l)
        cached = self._order_cache.get(key)
        if cached is not None:
            return cached
        p = self.p[l]
        neighbors = self.neighbors(l)
        I = p.size
        order = np.empty(I, dtype=np.int64)
        chosen = np.zeros(I, dtype=bool)
        q = np.zeros(I, dtype=np.float64)
        queue = [(0.0, -p[i], int(self.expert_ids[i]), i) for i in range(I)]
        heapq.heapify(queue)
        for pos in range(I):
            while True:
                neg_q, _, _, i = heapq.heappop(queue)
                if not chosen[i] and -neg_q == q[i]:
                    break
            order[pos] = i
            chosen[i] = True
            a, b = neighbors.indptr[i:i + 2]
            for j, weight in zip(neighbors.indices[a:b], neighbors.data[a:b]):
                if not chosen[j]:
                    q[j] += weight
                    heapq.heappush(queue, (-q[j], -p[j], int(self.expert_ids[j]), j))
        self._order_cache[key] = order
        return order

    # ------------------------------------------------- activation sampling
    def sample_sets(self, l: int, n_samples: int, rng: np.random.Generator,
                    sampler) -> np.ndarray:
        """Sample ``n_samples`` activation sets (size ``K``) for layer *l*.

        Always draws from the **pairwise-consistent** sampler
        (:class:`leo_moe.sampler.PairwiseSampler`), i.e. F is estimated under a distribution
        that matches both the marginals ``p_i`` and the co-activation ``p_ij``.  A
        marginal-only draw would estimate ``F`` off-target and make rho = U2/F meaningless.
        """
        return sampler.draw(l, n_samples, rng=rng)

    def summary(self) -> dict:
        n_eff = 1.0 / np.square(self.p_slot).sum(axis=1)
        return {
            "block": self.name,
            "L": self.L,
            "I": self.I,
            "K": self.K,
            "n_tokens": self.n_tokens,
            "n_eff_median": float(np.median(n_eff)),
            "max_p_token": float(self.p.max()),
            "p_rowsum_mean": float(self.p.sum(axis=1).mean()),
            "pij_rowsum_ratio": float(
                (self.pij.sum(axis=2) / np.maximum((self.K - 1) * self.p, 1e-12)).mean()
            ),
        }
