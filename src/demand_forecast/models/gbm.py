"""Global LightGBM model trained across all SKUs.

The model is "direct": one row per (SKU, anchor week ``a``, horizon ``k``) with
features computed from weeks up to ``a`` and the target ``y[a + k]``. At a forecast
origin ``t`` the training rows are all anchors with ``a + k <= t`` (targets already
observed), and the forecast rows use ``a = t``.

The function only ever receives the history up to the origin, so no feature can
see the future. Features:

* level: smoothed SKU target encoding ``s`` = (sum of the SKU's demand up to ``a`` +
  m * all-SKU mean up to ``a``) / (weeks observed + m). Demand features and the target
  are divided by ``s`` so one model can serve fast and slow movers.
* lags 1 to 4, moving averages (4, 8, 13, 26), 8-week standard deviation, share of
  weeks with demand in the last 13, expanding ADI, weeks since the last sale, SKU age.
* same week last year for the SKU (``y[a + k - 52]`` and a 3-week mean around it).
* calendar from the data itself: store-wide demand in the same week last year
  relative to the trailing 52-week mean, a "closed last year" flag (store-wide demand
  under 10% of normal, e.g. the Christmas shutdown) and a "peak last year" flag (top
  15% week of the trailing year), plus week of year and month of the target week.
* price: last price paid, its ratio to the trailing 52-week median, and its change over 4 weeks.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from ..panel import Panel

log = logging.getLogger(__name__)

FEATURES = [
    "h", "log_level", "lag1", "lag2", "lag3", "lag4", "ma4", "ma8", "ma13", "ma26", "sd8", "nz13", "adi",
    "weeks_since_sale", "age", "yoy1", "yoy3", "store_yoy", "store_closed_ly", "store_peak_ly", "store_trend",
    "woy", "month", "price_last", "price_rel", "price_chg4",
]


class _HistoryStats:
    """Cumulative arrays over the history so any window can be read in O(1)."""

    def __init__(self, hist: Panel, smoothing: float) -> None:
        units = hist.units
        self.n, self.T = units.shape
        self.obs = ~np.isnan(units)
        self.y = np.nan_to_num(units)
        zeros = np.zeros((self.n, 1))
        self.cs = np.hstack([zeros, np.cumsum(self.y, axis=1)])
        self.cs2 = np.hstack([zeros, np.cumsum(self.y**2, axis=1)])
        self.cn = np.hstack([zeros, np.cumsum(self.obs, axis=1)])
        self.cnz = np.hstack([zeros, np.cumsum(self.y > 0, axis=1)])
        self.start = np.argmax(self.obs, axis=1)

        col = np.arange(self.T)
        last_sale = np.where(self.y > 0, col, -1)
        self.last_sale = np.maximum.accumulate(last_sale, axis=1)

        # global mean weekly demand per SKU-week observed up to each week
        tot_cs = self.cs.sum(axis=0)
        tot_cn = self.cn.sum(axis=0)
        self.global_mean = tot_cs[1:] / np.maximum(tot_cn[1:], 1)
        self.level = (self.cs[:, 1:] + smoothing * self.global_mean) / (self.cn[:, 1:] + smoothing)
        self.level = np.maximum(self.level, 1e-3)

        # store-wide weekly demand and its trailing statistics
        self.total = self.y.sum(axis=0)
        tcs = np.concatenate([[0.0], np.cumsum(self.total)])
        lo = np.maximum(col + 1 - 52, 0)
        self.total_mean52 = (tcs[col + 1] - tcs[lo]) / (col + 1 - lo)
        lo4 = np.maximum(col + 1 - 4, 0)
        self.total_mean4 = (tcs[col + 1] - tcs[lo4]) / (col + 1 - lo4)
        self.total_q85 = np.array([np.quantile(self.total[max(0, a - 51): a + 1], 0.85) for a in range(self.T)])

        # prices: forward filled last price and trailing 52-week median
        price = hist.price
        has = ~np.isnan(price)
        idx = np.maximum.accumulate(np.where(has, col, -1), axis=1)
        filled = np.take_along_axis(np.where(has, price, np.nan), np.maximum(idx, 0), axis=1)
        self.price_last = np.where(idx >= 0, filled, np.nan)
        self.price_med52 = pd.DataFrame(price.T).rolling(52, min_periods=1).median().to_numpy().T
        self.weeks = hist.weeks

    def window_mean(self, i: np.ndarray, a: np.ndarray, w: int) -> np.ndarray:
        lo = np.maximum(a + 1 - w, 0)
        s = self.cs[i, a + 1] - self.cs[i, lo]
        c = self.cn[i, a + 1] - self.cn[i, lo]
        return np.where(c > 0, s / np.maximum(c, 1), np.nan)

    def window_std(self, i: np.ndarray, a: np.ndarray, w: int) -> np.ndarray:
        lo = np.maximum(a + 1 - w, 0)
        c = self.cn[i, a + 1] - self.cn[i, lo]
        s = self.cs[i, a + 1] - self.cs[i, lo]
        s2 = self.cs2[i, a + 1] - self.cs2[i, lo]
        mean = s / np.maximum(c, 1)
        var = np.maximum(s2 / np.maximum(c, 1) - mean**2, 0.0)
        return np.where(c > 1, np.sqrt(var), np.nan)

    def value(self, i: np.ndarray, a: np.ndarray) -> np.ndarray:
        """Demand at week ``a`` for SKU ``i``; NaN before the SKU's first week or before week 0."""
        ok = (a >= 0) & (a >= self.start[i])
        return np.where(ok, self.y[i, np.clip(a, 0, self.T - 1)], np.nan)

    def features(self, i: np.ndarray, a: np.ndarray, k: int) -> pd.DataFrame:
        lvl = self.level[i, a]
        f: dict[str, np.ndarray] = {"h": np.full(i.shape, k, dtype=float), "log_level": np.log1p(lvl)}
        for lag in range(1, 5):
            f[f"lag{lag}"] = self.value(i, a - lag + 1) / lvl
        for w in (4, 8, 13, 26):
            f[f"ma{w}"] = self.window_mean(i, a, w) / lvl
        f["sd8"] = self.window_std(i, a, 8) / lvl
        lo13 = np.maximum(a + 1 - 13, 0)
        cnt13 = self.cn[i, a + 1] - self.cn[i, lo13]
        f["nz13"] = (self.cnz[i, a + 1] - self.cnz[i, lo13]) / np.maximum(cnt13, 1)
        nz = self.cnz[i, a + 1]
        f["adi"] = np.where(nz > 0, self.cn[i, a + 1] / np.maximum(nz, 1), np.nan)
        f["weeks_since_sale"] = np.minimum(a - self.last_sale[i, a], 52).astype(float)
        f["age"] = (a - self.start[i] + 1).astype(float)

        ly = a + k - 52
        f["yoy1"] = self.value(i, ly) / lvl
        around = np.vstack([self.value(i, ly + d) for d in (-1, 0, 1)])
        valid = ~np.isnan(around)
        count = valid.sum(axis=0)
        f["yoy3"] = np.where(count > 0, np.where(valid, around, 0.0).sum(axis=0) / np.maximum(count, 1), np.nan) / lvl
        ly_ok = ly >= 0
        ly_c = np.clip(ly, 0, self.T - 1)
        base = np.maximum(self.total_mean52[a], 1e-9)
        store_yoy = np.where(ly_ok, self.total[ly_c] / base, np.nan)
        f["store_yoy"] = store_yoy
        f["store_closed_ly"] = np.where(ly_ok, (store_yoy < 0.1).astype(float), np.nan)
        f["store_peak_ly"] = np.where(ly_ok, (self.total[ly_c] >= self.total_q85[a]).astype(float), np.nan)
        f["store_trend"] = self.total_mean4[a] / base

        target_dates = pd.DatetimeIndex(self.weeks[a]) + pd.Timedelta(weeks=k)
        f["woy"] = target_dates.isocalendar().week.to_numpy(dtype=float)
        f["month"] = target_dates.month.to_numpy(dtype=float)

        p_last = self.price_last[i, a]
        f["price_last"] = p_last
        f["price_rel"] = p_last / self.price_med52[i, a]
        a4 = np.maximum(a - 4, 0)
        f["price_chg4"] = p_last / self.price_last[i, a4] - 1.0
        return pd.DataFrame(f, columns=FEATURES)


def build_training_rows(stats: _HistoryStats, horizon: int, min_history: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Training rows for every anchor whose target week is already observed."""
    t = stats.T - 1
    frames, targets = [], []
    for k in range(1, horizon + 1):
        anchors = np.arange(0, t - k + 1)
        if anchors.size == 0:
            continue
        ii, aa = np.meshgrid(np.arange(stats.n), anchors, indexing="ij")
        ii, aa = ii.ravel(), aa.ravel()
        keep = (aa - stats.start[ii] + 1) >= min_history
        ii, aa = ii[keep], aa[keep]
        if ii.size == 0:
            continue
        frames.append(stats.features(ii, aa, k))
        targets.append(stats.y[ii, aa + k] / stats.level[ii, aa])
    if not frames:
        return pd.DataFrame(columns=FEATURES), np.array([])
    return pd.concat(frames, ignore_index=True), np.concatenate(targets)


def lightgbm_forecast(hist: Panel, horizon: int, cfg: dict[str, Any]) -> np.ndarray:
    """Forecast all SKUs in ``hist`` for weeks ``t+1 .. t+horizon`` (``t`` = last week of ``hist``).

    Returns an array of shape (n_skus, horizon).
    """
    import lightgbm as lgb

    if horizon > 52:
        raise ValueError("The year-ago features assume a horizon of at most 52 weeks")
    stats = _HistoryStats(hist, float(cfg.get("target_encoding_smoothing", 8)))
    X, y = build_training_rows(stats, horizon, int(cfg.get("min_anchor_history", 8)))
    t = stats.T - 1
    level_t = stats.level[:, t]
    if len(y) < 50:
        log.warning("Too few training rows (%d) for LightGBM; using the moving average", len(y))
        ma = stats.window_mean(np.arange(stats.n), np.full(stats.n, t), 8)
        return np.repeat(np.nan_to_num(ma)[:, None], horizon, axis=1)

    params = dict(cfg.get("params", {}))
    booster = lgb.train(params, lgb.Dataset(X, label=y, free_raw_data=True), int(cfg.get("num_boost_round", 300)))
    out = np.zeros((stats.n, horizon))
    idx = np.arange(stats.n)
    anchor = np.full(stats.n, t)
    for k in range(1, horizon + 1):
        out[:, k - 1] = booster.predict(stats.features(idx, anchor, k)) * level_t
    return np.maximum(out, 0.0)
