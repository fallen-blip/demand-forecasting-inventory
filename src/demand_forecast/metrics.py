"""Accuracy metrics.

* WAPE = sum |actual - forecast| / sum actual. Volume weighted, so fast movers count more.
* MASE = mean absolute error / in-sample naive MAE, where the naive MAE is the mean
  absolute week-on-week change of the SKU's history up to the forecast origin (so the
  scale uses no future data). Computed per SKU and origin, then averaged.
  Below 1 means better than the one-step naive forecast in-sample.
* Bias = sum forecast / sum actual - 1. Positive means over-forecasting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def wape(actual: np.ndarray, forecast: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    denom = np.abs(actual).sum()
    return float(np.abs(actual - forecast).sum() / denom) if denom > 0 else float("nan")


def bias(actual: np.ndarray, forecast: np.ndarray) -> float:
    total = np.asarray(actual, dtype=float).sum()
    return float(np.asarray(forecast, dtype=float).sum() / total - 1.0) if total > 0 else float("nan")


def naive_scale(history: np.ndarray) -> float:
    """Mean absolute one-step change of a history (NaN with fewer than two points)."""
    history = np.asarray(history, dtype=float)
    history = history[~np.isnan(history)]
    if history.size < 2:
        return float("nan")
    return float(np.mean(np.abs(np.diff(history))))


def mase(actual: np.ndarray, forecast: np.ndarray, scale: float) -> float:
    """MASE of one forecast window given the in-sample naive scale."""
    if not np.isfinite(scale) or scale <= 0:
        return float("nan")
    return float(np.mean(np.abs(np.asarray(actual, float) - np.asarray(forecast, float))) / scale)


def mase_frame(df: pd.DataFrame) -> float:
    """Average MASE over (SKU, origin) windows; windows with a zero scale are skipped."""
    d = df.loc[np.isfinite(df["scale"]) & (df["scale"] > 0)]
    if d.empty:
        return float("nan")
    per_window = (d["forecast"] - d["actual"]).abs().groupby([d["sku"], d["origin"]]).mean()
    scale = d.groupby(["sku", "origin"])["scale"].first()
    return float((per_window / scale).mean())


def summarise(df: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """WAPE, MASE, bias and row counts for a backtest frame, optionally grouped."""
    keys = ["model"] + (by or [])
    rows = []
    for key, g in df.groupby(keys, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        rows.append(
            dict(
                zip(keys, key, strict=True),
                wape=wape(g["actual"], g["forecast"]),
                mase=mase_frame(g),
                bias=bias(g["actual"], g["forecast"]),
                n_skus=int(g["sku"].nunique()),
                n_rows=int(len(g)),
            )
        )
    return pd.DataFrame(rows)
