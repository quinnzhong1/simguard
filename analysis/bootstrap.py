"""Query-level cluster bootstrap for confidence intervals and paired differences."""

from __future__ import annotations

import collections
from typing import Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

N_BOOT = 10_000
SEED = 20260930
LEVEL = 95.0


class CI(NamedTuple):
    """Point estimate with a percentile interval."""

    point: float
    lo: float
    hi: float
    n_skipped: int = 0


class ClusterBootstrap:
    """Percentile bootstrap that resamples a sorted set of clusters (queries) with replacement."""

    def __init__(self, clusters: Iterable[str], n_boot: int = N_BOOT, seed: int = SEED,
                 level: float = LEVEL) -> None:
        self.clusters: List[str] = sorted(set(clusters))
        if not self.clusters:
            raise ValueError("no clusters")
        self.index: Dict[str, int] = {c: i for i, c in enumerate(self.clusters)}
        rng = np.random.default_rng(seed)
        self.samples = rng.integers(0, len(self.clusters), size=(n_boot, len(self.clusters)))
        self.q = ((100.0 - level) / 2, 100.0 - (100.0 - level) / 2)

    def align(self, values: Mapping[str, float]) -> np.ndarray:
        """Return per-cluster values as an array in cluster order."""
        missing = [c for c in self.clusters if c not in values]
        extra = [c for c in values if c not in self.index]
        if missing or extra:
            raise ValueError(f"cluster mismatch: missing={missing[:5]} extra={extra[:5]}")
        return np.array([float(values[c]) for c in self.clusters])

    def sums(self, rows: Iterable[Any], cluster: Callable[[Any], str],
             f: Callable[[Any], float]) -> Tuple[np.ndarray, np.ndarray]:
        """Return the per-cluster sum of ``f`` and the per-cluster row count."""
        tot = np.zeros(len(self.clusters))
        cnt = np.zeros(len(self.clusters))
        for r in rows:
            i = self.index[cluster(r)]
            tot[i] += f(r)
            cnt[i] += 1
        return tot, cnt

    def _interval(self, point: float, boot: np.ndarray, skipped: int = 0) -> CI:
        lo, hi = np.percentile(boot, self.q[0]), np.percentile(boot, self.q[1])
        return CI(float(point), float(lo), float(hi), skipped)

    def mean(self, per_cluster: np.ndarray) -> CI:
        """Mean over clusters of a per-cluster value."""
        v = np.asarray(per_cluster, dtype=float)
        if np.isnan(v).any():
            raise ValueError("NaN in per-cluster values")
        return self._interval(v.mean(), v[self.samples].mean(axis=1))

    def ratio(self, num: np.ndarray, den: np.ndarray) -> CI:
        """Pooled ratio sum(num) / sum(den)."""
        n, d = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
        if d.sum() == 0:
            raise ValueError("zero pooled denominator")
        bn, bd = n[self.samples].sum(axis=1), d[self.samples].sum(axis=1)
        ok = bd > 0
        return self._interval(n.sum() / d.sum(), bn[ok] / bd[ok], int((~ok).sum()))

    def paired_mean(self, a: np.ndarray, b: np.ndarray) -> CI:
        """Paired difference of cluster means, mean(a) - mean(b)."""
        return self.mean(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))

    def paired_ratio(self, num_a: np.ndarray, den_a: np.ndarray,
                     num_b: np.ndarray, den_b: np.ndarray) -> CI:
        """Paired difference of pooled ratios on shared resamples."""
        na, da, nb, db = (np.asarray(x, dtype=float) for x in (num_a, den_a, num_b, den_b))
        if da.sum() == 0 or db.sum() == 0:
            raise ValueError("zero pooled denominator")
        s = self.samples
        bna, bda, bnb, bdb = na[s].sum(1), da[s].sum(1), nb[s].sum(1), db[s].sum(1)
        ok = (bda > 0) & (bdb > 0)
        boot = bna[ok] / bda[ok] - bnb[ok] / bdb[ok]
        return self._interval(na.sum() / da.sum() - nb.sum() / db.sum(), boot, int((~ok).sum()))


class RunBootstrap(ClusterBootstrap):
    """Cluster bootstrap over run rows grouped by system."""

    def __init__(self, runs: Sequence[Dict[str, Any]], cluster_key: str = "pb",
                 group_key: str = "system", **kw: Any) -> None:
        super().__init__((r[cluster_key] for r in runs), **kw)
        self.cluster_key = cluster_key
        self.by_v: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for r in runs:
            self.by_v[r[group_key]].append(r)

    def _sums(self, system: str, f: Callable[[Dict[str, Any]], float],
              where: Optional[Callable[[Dict[str, Any]], bool]] = None) -> Tuple[np.ndarray, np.ndarray]:
        rows = self.by_v[system] if where is None else [r for r in self.by_v[system] if where(r)]
        return self.sums(rows, lambda r: r[self.cluster_key], f)

    def per_query(self, system: str, f: Callable[[Dict[str, Any]], float]) -> np.ndarray:
        """Mean of ``f`` over each query's runs."""
        tot, cnt = self._sums(system, f)
        return tot / cnt

    def rate(self, system: str, f: Callable[[Dict[str, Any]], float]) -> CI:
        """Mean over queries of the per-query rate of ``f``."""
        return self.mean(self.per_query(system, f))

    def diff(self, a: str, b: str, f: Callable[[Dict[str, Any]], float]) -> CI:
        """Paired difference of rates, a - b."""
        return self.paired_mean(self.per_query(a, f), self.per_query(b, f))

    def ratio_rate(self, system: str, num: Callable[[Dict[str, Any]], float],
                   den: Callable[[Dict[str, Any]], float]) -> CI:
        """Pooled sum(num) / sum(den) over the system's runs."""
        n, _ = self._sums(system, num)
        d, _ = self._sums(system, den)
        return self.ratio(n, d)

    def ratio_diff(self, a: str, b: str, num: Callable[[Dict[str, Any]], float],
                   den: Callable[[Dict[str, Any]], float]) -> CI:
        """Paired difference of pooled ratios, a - b."""
        na, _ = self._sums(a, num)
        da, _ = self._sums(a, den)
        nb, _ = self._sums(b, num)
        db, _ = self._sums(b, den)
        return self.paired_ratio(na, da, nb, db)


def pct(x: float) -> str:
    """Format a fraction as a percentage."""
    return f"{100 * x:.1f}%"


def pc(t: Tuple[float, ...]) -> str:
    """Format a CI as a percentage with its interval."""
    return f"{100 * t[0]:.1f} [{100 * t[1]:.1f}, {100 * t[2]:.1f}]"


def pp(t: Tuple[float, ...]) -> str:
    """Format a CI as a signed difference in percentage points with its interval."""
    return f"{100 * t[0]:+.1f} [{100 * t[1]:+.1f}, {100 * t[2]:+.1f}]"
