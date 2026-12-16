"""Exponential smoothing (ETS family) from statsmodels, used for the smooth SKUs."""

from __future__ import annotations

import warnings

import numpy as np

from .local import ses


def ets_forecast(y: np.ndarray, h: int, damped_trend: bool = True, min_obs: int = 10) -> np.ndarray:
    """Holt's linear method with an (optionally damped) additive trend.

    Parameters are estimated by statsmodels on the history only. A year of weekly
    data is too short to fit a 52-week seasonal component, so the model has level and
    trend only. If the history is very short or the fit fails, simple exponential
    smoothing is returned instead.
    """
    if len(y) < min_obs:
        return ses(y, h)
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ExponentialSmoothing(
                np.asarray(y, dtype=float),
                trend="add",
                damped_trend=damped_trend,
                initialization_method="estimated",
            )
            fit = model.fit(optimized=True)
            out = np.asarray(fit.forecast(h), dtype=float)
    except Exception:  # any numerical failure falls back to SES
        return ses(y, h)
    if not np.all(np.isfinite(out)):
        return ses(y, h)
    return np.maximum(out, 0.0)
