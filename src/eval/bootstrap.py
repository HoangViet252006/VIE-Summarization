"""Paired bootstrap resampling for system comparison."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

DEFAULT_RESAMPLES = 1000
DEFAULT_CONFIDENCE = 0.95


@dataclass(frozen=True)
class BootstrapResult:
    """Paired bootstrap comparison of system B against system A on one metric."""

    metric: str
    mean_a: float
    mean_b: float
    delta: float
    ci_low: float
    ci_high: float
    p_b_better: float
    n_items: int
    n_resamples: int
    confidence: float

    @property
    def significant(self) -> bool:
        """True when the CI of the difference excludes zero."""
        return not (self.ci_low <= 0.0 <= self.ci_high)

    @property
    def verdict(self) -> str:
        if not self.significant:
            return "INCONCLUSIVE (CI contains 0)"
        return "B > A" if self.delta > 0 else "B < A"

    def format_row(self) -> str:
        return (
            f"{self.metric:8} A={self.mean_a:6.2f} B={self.mean_b:6.2f} "
            f"delta={self.delta:+6.2f} "
            f"[{self.ci_low:+.2f}, {self.ci_high:+.2f}] "
            f"P(B>A)={self.p_b_better:.3f}  {self.verdict}"
        )


def paired_bootstrap(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    metric: str = "metric",
    n_resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = 42,
    scale: float = 100.0,
) -> BootstrapResult:
    """Compare two systems' per-example scores on the same items."""
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"paired bootstrap needs equal lengths, got {a.shape} and {b.shape}")
    if a.size == 0:
        raise ValueError("no items to bootstrap")

    rng = np.random.default_rng(seed)
    n = a.size

    idx = rng.integers(0, n, size=(n_resamples, n))
    deltas = (b[idx].mean(axis=1) - a[idx].mean(axis=1)) * scale

    tail = (1.0 - confidence) / 2.0
    ci_low, ci_high = np.quantile(deltas, [tail, 1.0 - tail])

    return BootstrapResult(
        metric=metric,
        mean_a=float(a.mean() * scale),
        mean_b=float(b.mean() * scale),
        delta=float((b.mean() - a.mean()) * scale),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        p_b_better=float((deltas > 0).mean()),
        n_items=n,
        n_resamples=n_resamples,
        confidence=confidence,
    )


def compare_systems(
    per_example_a: dict[str, list[float]],
    per_example_b: dict[str, list[float]],
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = 42,
) -> dict[str, BootstrapResult]:
    """Run the paired bootstrap across every shared metric."""
    shared = [m for m in per_example_a if m in per_example_b]
    return {
        m: paired_bootstrap(
            per_example_a[m], per_example_b[m], metric=m, n_resamples=n_resamples, seed=seed
        )
        for m in shared
    }


def bootstrap_ci(
    scores: Sequence[float],
    n_resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = 42,
    scale: float = 100.0,
) -> tuple[float, float, float]:
    """CI for a single system's mean. Returns (mean, ci_low, ci_high)."""
    x = np.asarray(scores, dtype=float)
    if x.size == 0:
        raise ValueError("no items to bootstrap")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_resamples, x.size))
    means = x[idx].mean(axis=1) * scale
    tail = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(means, [tail, 1.0 - tail])
    return float(x.mean() * scale), float(lo), float(hi)
