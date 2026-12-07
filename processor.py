"""Bootstrap confidence intervals for the difference between two means.

This module uses an independent, nonparametric empirical bootstrap. It resamples
observations within each group, preserving the observed group sizes.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class BootstrapResult:
    estimate: float
    lower: float
    upper: float
    confidence_level: float
    method: str
    standard_error: float
    replicates: np.ndarray


def _validate(a: Iterable[float], b: Iterable[float], confidence_level: float,
              n_resamples: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(list(a), dtype=float)
    y = np.asarray(list(b), dtype=float)
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("Каждая группа должна быть одномерным набором чисел.")
    if len(x) < 2 or len(y) < 2:
        raise ValueError("В каждой группе нужно не менее двух наблюдений.")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Удалите пропуски и бесконечные значения до расчёта.")
    if not 0 < confidence_level < 1:
        raise ValueError("Уровень доверия должен быть между 0 и 1.")
    if n_resamples < 200:
        raise ValueError("Для устойчивой оценки задайте не менее 200 повторов.")
    return x, y


def bootstrap_difference(
    group_a: Iterable[float],
    group_b: Iterable[float],
    *,
    confidence_level: float = 0.95,
    n_resamples: int = 9999,
    method: str = "bca",
    seed: int | None = 2026,
) -> BootstrapResult:
    """Estimate mean(A)-mean(B) and a two-sided bootstrap confidence interval.

    Supported methods are percentile, basic (reverse percentile), BCa and
    studentized (bootstrap-t). For BCa, the acceleration is estimated by the
    delete-one jackknife. For studentized intervals, each bootstrap replicate
    is studentized with its within-replicate Welch standard error.
    """
    x, y = _validate(group_a, group_b, confidence_level, n_resamples)
    method = method.lower()
    if method not in {"percentile", "basic", "bca", "studentized"}:
        raise ValueError("Метод должен быть percentile, basic, bca или studentized.")

    rng = np.random.default_rng(seed)
    estimate = float(x.mean() - y.mean())
    bx = x[rng.integers(0, len(x), size=(n_resamples, len(x)))].mean(axis=1)
    by = y[rng.integers(0, len(y), size=(n_resamples, len(y)))].mean(axis=1)
    reps = bx - by
    alpha = 1.0 - confidence_level
    se = float(np.std(reps, ddof=1))

    if method == "percentile":
        lower, upper = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    elif method == "basic":
        lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
        lower, upper = 2 * estimate - hi, 2 * estimate - lo
    elif method == "bca":
        nd = NormalDist()
        prop = np.clip(np.mean(reps < estimate), 1 / (2 * n_resamples),
                       1 - 1 / (2 * n_resamples))
        z0 = nd.inv_cdf(float(prop))
        jack_x = np.array([np.delete(x, i).mean() for i in range(len(x))])
        jack_y = np.array([np.delete(y, i).mean() for i in range(len(y))])
        jack = np.concatenate((jack_x - y.mean(), x.mean() - jack_y))
        delta = jack.mean() - jack
        denom = 6 * (np.sum(delta ** 2) ** 1.5)
        acceleration = float(np.sum(delta ** 3) / denom) if denom else 0.0
        probs = []
        for tail in (alpha / 2, 1 - alpha / 2):
            z = nd.inv_cdf(tail)
            adjusted = nd.cdf(z0 + (z0 + z) / (1 - acceleration * (z0 + z)))
            probs.append(float(np.clip(adjusted, 0, 1)))
        lower, upper = np.quantile(reps, probs)
    else:  # bootstrap-t
        # Draw once more so the studentized statistic and SE use the same
        # resamples; t* is centered on the observed estimate.
        ix = rng.integers(0, len(x), size=(n_resamples, len(x)))
        iy = rng.integers(0, len(y), size=(n_resamples, len(y)))
        sx = x[ix]
        sy = y[iy]
        t_reps = (sx.mean(axis=1) - sy.mean(axis=1) - estimate) / np.sqrt(
            sx.var(axis=1, ddof=1) / len(x) + sy.var(axis=1, ddof=1) / len(y)
        )
        observed_se = float(np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y)))
        qlo, qhi = np.quantile(t_reps, [1 - alpha / 2, alpha / 2])
        lower, upper = estimate - qlo * observed_se, estimate - qhi * observed_se

    return BootstrapResult(estimate, float(lower), float(upper), confidence_level,
                           method, se, reps)

