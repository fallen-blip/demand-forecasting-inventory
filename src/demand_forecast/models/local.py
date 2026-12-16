"""Per-SKU forecasting methods written in plain numpy.

Every function takes the demand history ``y`` of one SKU (oldest first, no NaN,
at least one value) and a horizon ``h`` and returns ``h`` non-negative forecasts.
All of them produce a flat forecast except the seasonal naive.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

ForecastFn = Callable[..., np.ndarray]


def _flat(value: float, h: int) -> np.ndarray:
    return np.full(h, max(float(value), 0.0))


def naive(y: np.ndarray, h: int) -> np.ndarray:
    """Last observed value, repeated."""
    return _flat(y[-1], h)


def moving_average(y: np.ndarray, h: int, window: int = 8) -> np.ndarray:
    """Mean of the last ``window`` weeks (or of all weeks if there are fewer)."""
    return _flat(np.mean(y[-window:]), h)


def seasonal_naive(y: np.ndarray, h: int, season: int = 52, fallback_window: int = 8) -> np.ndarray:
    """Value from the same week one season earlier.

    The forecast for step ``k`` (1-based) is ``y[n - season + k - 1]``. When the
    history is shorter than a season, the moving average is used instead.
    """
    n = len(y)
    if n < season:
        return moving_average(y, h, fallback_window)
    # Horizons longer than a season repeat the last observed cycle.
    idx = n - season + (np.arange(h) % season)
    return np.maximum(y[idx], 0.0)


def ses(y: np.ndarray, h: int, alpha: float = 0.2) -> np.ndarray:
    """Simple exponential smoothing with a fixed smoothing constant.

    The level starts at the first observation and is updated with
    ``level = level + alpha * (y_t - level)`` for every later week.
    """
    level = float(y[0])
    for value in y[1:]:
        level += alpha * (value - level)
    return _flat(level, h)


def _croston_terms(y: np.ndarray, alpha: float) -> tuple[float, float] | None:
    """Smoothed demand size ``z`` and smoothed interval ``p`` used by Croston and SBA.

    With demand weeks at positions ``i_1 < i_2 < ...`` (0-based) the intervals are
    ``q_1 = i_1 + 1`` and ``q_j = i_j - i_(j-1)``. Both terms start at the first
    demand (``z = y[i_1]``, ``p = q_1``) and are updated only in weeks with demand:
    ``z += alpha * (y[i_j] - z)`` and ``p += alpha * (q_j - p)``.
    Returns None when the history has no demand at all.
    """
    idx = np.flatnonzero(y > 0)
    if idx.size == 0:
        return None
    intervals = np.diff(np.concatenate(([-1], idx)))
    z = float(y[idx[0]])
    p = float(intervals[0])
    for j in range(1, idx.size):
        z += alpha * (y[idx[j]] - z)
        p += alpha * (intervals[j] - p)
    return z, p


def croston(y: np.ndarray, h: int, alpha: float = 0.1) -> np.ndarray:
    """Croston's method: forecast = smoothed size / smoothed interval."""
    terms = _croston_terms(y, alpha)
    if terms is None:
        return np.zeros(h)
    z, p = terms
    return _flat(z / p, h)


def sba(y: np.ndarray, h: int, alpha: float = 0.1) -> np.ndarray:
    """Syntetos-Boylan approximation: Croston times ``(1 - alpha / 2)`` to remove its bias."""
    terms = _croston_terms(y, alpha)
    if terms is None:
        return np.zeros(h)
    z, p = terms
    return _flat((1.0 - alpha / 2.0) * z / p, h)


def tsb(y: np.ndarray, h: int, alpha: float = 0.1, beta: float = 0.1) -> np.ndarray:
    """Teunter-Syntetos-Babai: smoothed demand probability times smoothed size.

    Starts at the first demand week ``i_1`` with ``z = y[i_1]`` and
    ``pi = 1 / (i_1 + 1)``. In every later week the probability is updated, with
    ``pi += beta * (1 - pi)`` when there is demand and ``pi -= beta * pi`` when
    there is none; the size is updated only in demand weeks, ``z += alpha * (y_t - z)``.
    Unlike Croston, the forecast decays during long runs of zero demand, which
    suits items that are dying out.
    """
    idx = np.flatnonzero(y > 0)
    if idx.size == 0:
        return np.zeros(h)
    first = idx[0]
    z = float(y[first])
    pi = 1.0 / (first + 1)
    for value in y[first + 1:]:
        if value > 0:
            pi += beta * (1.0 - pi)
            z += alpha * (value - z)
        else:
            pi -= beta * pi
    return _flat(pi * z, h)


LOCAL_MODELS: dict[str, ForecastFn] = {
    "naive": naive,
    "seasonal_naive": seasonal_naive,
    "moving_average": moving_average,
    "ses": ses,
    "croston": croston,
    "sba": sba,
    "tsb": tsb,
}
