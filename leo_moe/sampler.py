from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class LayerFit:
    layer: int
    theta: np.ndarray          # (I,) unary log-weight
    scale: float               # pair scale s
    tv_i: float
    tv_ij: float
    ratio: float               # median p̂_ij / p_ij over the strong pairs
    row_dev: float             # median |Σ_j p̂_ij / ((K-1)p_i) - 1|
    tv_i_noise: float          # Monte-Carlo noise floor of tv_i at n_eval
    n_eval: int
    history: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"layer": int(self.layer), "scale": float(self.scale), "tv_i": float(self.tv_i),
                "tv_ij": float(self.tv_ij), "ratio": float(self.ratio),
                "row_dev": float(self.row_dev), "tv_i_noise": float(self.tv_i_noise),
                "n_eval": int(self.n_eval)}


class PairwiseSampler:
    """Pairwise-consistent sampler for one activation block.

    Parameters
    ----------
    demand
        :class:`leo_moe.demand.Demand` (``p`` is ``(L, I)`` row-sum ``K``, ``pij`` is ``(L, I, I)``).
    n_fit
        Monte-Carlo sample size used inside the fitting loop.
    n_eval
        Sample size used for the reported validation numbers.
    n_iters
        Fitting iterations per layer.
    """

    def __init__(self, demand, n_fit: int = 12000, n_eval: int = 60000,
                 n_iters: int = 10, strong_pairs: int = 2000, seed: int = 0) -> None:
        self.demand = demand
        self.L = int(demand.L)
        self.I = int(demand.I)
        self.K = int(demand.K)
        self.n_fit = int(n_fit)
        self.n_eval = int(n_eval)
        self.n_iters = int(n_iters)
        self.strong_pairs = int(strong_pairs)
        self.rng = np.random.default_rng(seed)
        self.fits: dict[int, LayerFit] = {}
        self._lift: dict[int, np.ndarray] = {}
        self._strong: dict[int, tuple] = {}

    # ------------------------------------------------------------------ setup
    def lift_matrix(self, l: int) -> np.ndarray:
        """``L_ij = clip(log(p_ij/(p_i p_j)), -4, 4)``, symmetric, zero diagonal."""
        l = int(l)
        if l not in self._lift:
            p = np.asarray(self.demand.p[l], dtype=np.float64)
            pij = np.asarray(self.demand.pij[l], dtype=np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                lift = np.log(pij / np.outer(p, p))
            lift = np.nan_to_num(lift, nan=0.0, posinf=4.0, neginf=-4.0)
            lift = np.clip(0.5 * (lift + lift.T), -4.0, 4.0)
            np.fill_diagonal(lift, 0.0)
            self._lift[l] = lift
        return self._lift[l]

    def _strong_pair_idx(self, l: int):
        """Index array of the ``strong_pairs`` largest ``p_ij`` (upper triangle)."""
        l = int(l)
        if l not in self._strong:
            iu, ju = np.triu_indices(self.I, 1)
            vals = np.asarray(self.demand.pij[l], dtype=np.float64)[iu, ju]
            m = min(self.strong_pairs, vals.size)
            sel = np.argpartition(-vals, m - 1)[:m]
            self._strong[l] = (iu[sel], ju[sel], np.maximum(vals[sel], 1e-12))
        return self._strong[l]

    # ---------------------------------------------------------------- sampling
    def _sample(self, theta: np.ndarray, scale: float, n: int, lift: np.ndarray,
                rng: np.random.Generator | None = None) -> np.ndarray:
        rng = self.rng if rng is None else rng
        K, I = self.K, self.I
        state = np.empty((n, K), dtype=np.int64)
        free = np.ones((n, I), dtype=bool)
        acc = np.zeros((n, I), dtype=np.float64)
        rows = np.arange(n)
        for k in range(K):
            score = theta[None, :] + (scale * acc / k if k else 0.0)
            score = np.where(free, score, -np.inf)
            w = np.exp(score - score.max(axis=1, keepdims=True))
            cw = np.cumsum(w, axis=1)
            pick = np.argmax(cw > rng.random((n, 1)) * cw[:, -1:], axis=1)
            state[:, k] = pick
            free[rows, pick] = False
            acc += lift[pick, :]
        return state

    def _moments(self, state: np.ndarray):
        n, K, I = state.shape[0], self.K, self.I
        marg = np.bincount(state.ravel(), minlength=I) / n
        pair = np.zeros((I, I), dtype=np.float64)
        for a in range(K - 1):
            for b in range(a + 1, K):
                np.add.at(pair, (state[:, a], state[:, b]), 1.0)
                np.add.at(pair, (state[:, b], state[:, a]), 1.0)
        return marg, pair / n

    def _stats(self, l: int, state: np.ndarray, iu, ju) -> tuple:
        p = np.asarray(self.demand.p[l], dtype=np.float64)
        pij = np.asarray(self.demand.pij[l], dtype=np.float64)
        marg, pair = self._moments(state)
        tv_i = 0.5 * float(np.abs(marg - p).sum())
        # Monte-Carlo noise floor of TV_i at this sample size (i.i.d. binomial error)
        tv_i_noise = 0.5 * float(np.sqrt(p * (1.0 - p) / state.shape[0]).sum())
        tv_ij = 0.5 * float(np.abs(pair[iu, ju] - pij[iu, ju]).sum())
        si, sj, sv = self._strong_pair_idx(l)
        ratio = float(np.median(pair[si, sj] / sv))
        row_dev = float(np.median(np.abs(pair.sum(axis=1) / np.maximum((self.K - 1) * p, 1e-12) - 1.0)))
        return tv_i, tv_ij, ratio, row_dev, tv_i_noise

    # -------------------------------------------------------------------- fit
    def fit_layer(self, l: int, verbose: bool = False) -> LayerFit:
        l = int(l)
        p = np.asarray(self.demand.p[l], dtype=np.float64)
        iu, ju = np.triu_indices(self.I, 1)
        lift = self.lift_matrix(l)
        theta = np.log(np.maximum(p, 1e-6))
        scale = 2.0
        history = []
        best = None  # (score, theta, scale)
        for it in range(self.n_iters):
            state = self._sample(theta, scale, self.n_fit, lift)
            tv_i, tv_ij, ratio, row_dev, tv_noise = self._stats(l, state, iu, ju)
            marg = np.bincount(state.ravel(), minlength=self.I) / state.shape[0]
            history.append({"iter": it, "scale": float(scale), "tv_i": tv_i,
                            "tv_ij": tv_ij, "ratio": ratio, "row_dev": row_dev})
            if verbose:
                print(f"    L{l:02d} it{it}: s={scale:5.3f} TV_i={tv_i:.3f} TV_ij={tv_ij:5.2f} "
                      f"ratio={ratio:.3f} row_dev={row_dev:.3f}")
            score = tv_i + tv_ij
            if best is None or score < best[0]:
                best = (score, theta.copy(), float(scale))
            theta = theta + 0.45 * np.log(np.maximum(p, 1e-9) / np.maximum(marg, 1e-9))
            if it % 2 == 1:
                scale = float(np.clip(scale * max(ratio, 1e-3) ** 0.25, 0.2, 6.0))

        _, theta, scale = best
        # final marginal polish at the chosen scale (keeps the pair structure, fixes p_i)
        for _ in range(3):
            state = self._sample(theta, scale, self.n_fit, lift)
            marg = np.bincount(state.ravel(), minlength=self.I) / state.shape[0]
            theta = theta + 0.5 * np.log(np.maximum(p, 1e-9) / np.maximum(marg, 1e-9))

        state = self._sample(theta, scale, self.n_eval, lift)
        tv_i, tv_ij, ratio, row_dev, tv_noise = self._stats(l, state, iu, ju)
        fit = LayerFit(layer=l, theta=theta, scale=scale, tv_i=tv_i, tv_ij=tv_ij,
                       ratio=ratio, row_dev=row_dev, tv_i_noise=tv_noise,
                       n_eval=self.n_eval, history=history)
        self.fits[l] = fit
        if verbose:
            print(f"  L{l:02d} final: s={scale:.2f} TV_i={tv_i:.3f} TV_ij={tv_ij:.2f} "
                  f"ratio={ratio:.3f} row_dev={row_dev:.3f}")
        return fit

    def fit(self, layers=None, verbose: bool = False) -> dict:
        layers = range(self.L) if layers is None else layers
        for l in layers:
            self.fit_layer(int(l), verbose=verbose)
        return self.summary()

    # ------------------------------------------------------------------- draw
    def draw(self, l: int, n_samples: int, rng: np.random.Generator | None = None) -> np.ndarray:
        l = int(l)
        fit = self.fits.get(l)
        if fit is None:
            fit = self.fit_layer(l)
        return self._sample(fit.theta, fit.scale, int(n_samples), self.lift_matrix(l), rng=rng)

    # ------------------------------------------------------------- persistence
    def to_arrays(self) -> dict:
        arrs = {"format": np.array(["leo_moe.sampler.v1"]),
                "K": np.array([self.K]), "I": np.array([self.I]), "L": np.array([self.L]),
                "layers": np.array(sorted(self.fits), dtype=np.int64)}
        arrs["demand_digest"] = np.array([_demand_digest(self.demand)])
        for l, f in self.fits.items():
            arrs[f"theta_{l}"] = f.theta.astype(np.float32)
            arrs[f"scale_{l}"] = np.array([f.scale])
            arrs[f"stats_{l}"] = np.array([f.tv_i, f.tv_ij, f.ratio, f.row_dev])
        return arrs

    def save(self, path, extra: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrs = self.to_arrays()
        arrs["summary_json"] = np.array([json.dumps(self.summary())])
        if extra:
            for k, v in extra.items():
                arrs[f"cfg_{k}"] = np.array([v])
        np.savez_compressed(path, **arrs)

    def load_fits(self, path) -> dict:
        z = np.load(path, allow_pickle=False)
        K, I = int(z["K"][0]), int(z["I"][0])
        if K != self.K or I != self.I:
            raise ValueError(f"cached fit is (K={K}, I={I}), demand is (K={self.K}, I={self.I})")
        for l in np.asarray(z["layers"]).astype(int).tolist():
            stats = np.asarray(z[f"stats_{l}"], dtype=np.float64)
            self.fits[int(l)] = LayerFit(
                layer=int(l), theta=np.asarray(z[f"theta_{l}"], dtype=np.float64),
                scale=float(z[f"scale_{l}"][0]), tv_i=float(stats[0]), tv_ij=float(stats[1]),
                ratio=float(stats[2]), row_dev=float(stats[3]), tv_i_noise=float("nan"),
                n_eval=0, history=[],
            )
        return self.summary()

    # ---------------------------------------------------------------- summary
    def summary(self) -> dict:
        if not self.fits:
            return {}
        fits = list(self.fits.values())
        return {
            "n_layers": len(fits),
            "K": self.K,
            "I": self.I,
            "n_fit": self.n_fit,
            "n_eval": self.n_eval,
            "tv_i_median": float(np.median([f.tv_i for f in fits])),
            "tv_i_max": float(np.max([f.tv_i for f in fits])),
            "tv_ij_median": float(np.median([f.tv_ij for f in fits])),
            "tv_ij_max": float(np.max([f.tv_ij for f in fits])),
            "ratio_median": float(np.median([f.ratio for f in fits])),
            "row_dev_median": float(np.median([f.row_dev for f in fits])),
            "tv_i_noise_median": float(np.nanmedian([f.tv_i_noise for f in fits]))
            if np.isfinite([f.tv_i_noise for f in fits]).any() else float("nan"),
            "scale_median": float(np.median([f.scale for f in fits])),
            "layers": [f.as_dict() for f in fits],
        }


def _demand_digest(demand) -> str:
    h = hashlib.sha256()
    for a in (demand.layer_ids, demand.expert_ids, demand.p, demand.pij):
        h.update(np.ascontiguousarray(a).view(np.uint8))
    return h.hexdigest()


def _resolve_cache(demand, path) -> "Path":
    """Map a user-supplied cache path/dir to ``sampler_<key>_K<K>_I<I>.npz``.

    A directory (or a path without suffix) is interpreted as the cache directory; the file
    name carries the dataset key **and the shape (K, I)** so that fits for different
    profiles cannot overwrite each other.
    """
    from pathlib import Path

    name = f"sampler_{demand.cache_key}_K{int(demand.K)}_I{int(demand.I)}.npz"
    p = Path(path)
    if p.suffix == ".npz":
        return p
    return p / name


def load_or_fit(demand, path, verbose: bool = True, **kwargs) -> PairwiseSampler:
    """Return a :class:`PairwiseSampler` for ``demand``, reusing the cached fit.

    Fitting costs ~19 s/layer (≈19 min for all 60 layers), so repeated runs should share
    one cache.  ``path`` may be the ``.npz`` file or the cache directory; a mismatched or
    missing cache is refitted and reported loudly.
    """
    from pathlib import Path

    sampler = PairwiseSampler(demand, **kwargs)
    path = _resolve_cache(demand, path)
    layer_key = ",".join(str(int(x)) for x in np.asarray(getattr(demand, "layer_ids", []), dtype=int))

    def _log(msg: str) -> None:
        if verbose:
            print(f"[sampler] {msg}", flush=True)

    def _try_load(candidate: "Path") -> bool:
        try:
            z = np.load(candidate, allow_pickle=False)
            cached_key = str(z["cfg_layer_ids"][0]) if "cfg_layer_ids" in z.files else ""
            if "demand_digest" not in z:
                raise ValueError("cache predates demand digests; refit required")
            if str(z["demand_digest"][0]) != _demand_digest(demand):
                raise ValueError("activation statistics differ")
            if cached_key != layer_key:
                raise ValueError(f"fitted for layer_ids={cached_key!r}, demand has {layer_key!r}")
            sampler.load_fits(candidate)
            missing = [l for l in range(sampler.L) if l not in sampler.fits]
            if missing:
                _log(f"{candidate.name}: {len(missing)}/{sampler.L} layers missing; fitting them")
                sampler.fit(missing)
                sampler.save(candidate, extra={"layer_ids": layer_key})
            return True
        except Exception as exc:  # noqa: BLE001 - a stale cache must not break a run
            _log(f"{candidate.name} unusable ({exc})")
            sampler.fits.clear()
            return False

    if path.exists() and _try_load(path):
        return sampler
    _log(f"no usable cache for block {demand.cache_key!r}; fitting {sampler.L} layers "
         f"(~{sampler.L * 19 // 60 + 1} min)")
    sampler.fit()
    sampler.save(path, extra={"layer_ids": layer_key})
    return sampler
