"""Rolling-origin backtest.

At each origin ``t`` every model is refitted on weeks ``0..t`` only and forecasts
weeks ``t+1 .. t+horizon``. Origins are spaced ``origin_step`` weeks apart and the
last one sits ``horizon`` weeks before the end of the data so every forecast can be
scored. The earliest ``n_selection_origins`` origins form the selection phase (used
to pick a model per demand class); the rest form the evaluation phase.
"""

from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from multiprocessing import get_context
from typing import Any

import numpy as np
import pandas as pd

from .metrics import naive_scale
from .models.ets import ets_forecast
from .models.gbm import lightgbm_forecast
from .models.local import LOCAL_MODELS
from .panel import Panel

log = logging.getLogger(__name__)


def origin_indices(n_weeks: int, horizon: int, n_origins: int, step: int = 1) -> list[int]:
    """Week indices of the forecast origins, oldest first."""
    last = n_weeks - 1 - horizon
    first = last - step * (n_origins - 1)
    if first < 1:
        raise ValueError(
            f"{n_origins} origins with step {step} and horizon {horizon} need more than {n_weeks} weeks of data"
        )
    return list(range(first, last + 1, step))


def _model_kwargs(models_cfg: dict[str, Any], name: str) -> dict[str, Any]:
    return dict(models_cfg.get(name, {}) or {})


def local_forecasts(
    hist: Panel, classes: np.ndarray, horizon: int, models_cfg: dict[str, Any], enabled: list[str]
) -> dict[str, np.ndarray]:
    """Forecasts of the per-SKU models (and ETS) from the history only.

    Returns ``{model: array (n_skus, horizon)}``; ETS is NaN for SKUs outside its classes.
    """
    out: dict[str, np.ndarray] = {}
    for name in enabled:
        if name in LOCAL_MODELS:
            fn = LOCAL_MODELS[name]
            kwargs = _model_kwargs(models_cfg, name)
            out[name] = np.vstack([fn(hist.series(i), horizon, **kwargs) for i in range(hist.n_skus)])
    if "ets" in enabled:
        ets_cfg = _model_kwargs(models_cfg, "ets")
        ets_classes = set(ets_cfg.get("classes", ["smooth"]))
        damped = bool(ets_cfg.get("damped_trend", True))
        fc = np.full((hist.n_skus, horizon), np.nan)
        for i in range(hist.n_skus):
            if classes[i] in ets_classes:
                fc[i] = ets_forecast(hist.series(i), horizon, damped_trend=damped)
        out["ets"] = fc
    return out


def _local_task(args: tuple) -> dict[str, np.ndarray]:
    return local_forecasts(*args)


_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


@contextmanager
def _single_threaded_children():
    """Make spawned workers start with one BLAS/OpenMP thread each.

    Without this every worker starts a full thread pool for numpy and scipy, and
    the workers fight over the cores (it made the ETS fits many times slower).
    """
    saved = {k: os.environ.get(k) for k in _THREAD_VARS}
    os.environ.update({k: "1" for k in _THREAD_VARS})
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def forecast_origin(
    hist: Panel, classes: np.ndarray, horizon: int, models_cfg: dict[str, Any], enabled: list[str]
) -> dict[str, np.ndarray]:
    """All enabled models at one origin. ``hist`` must hold only weeks up to the origin."""
    out = local_forecasts(hist, classes, horizon, models_cfg, enabled)
    if "lightgbm" in enabled:
        out["lightgbm"] = lightgbm_forecast(hist, horizon, _model_kwargs(models_cfg, "lightgbm"))
    return out


def _to_long(
    panel: Panel, classes: np.ndarray, origin: int, horizon: int, forecasts: dict[str, np.ndarray], phase: str
) -> pd.DataFrame:
    n = panel.n_skus
    actual = panel.units[:, origin + 1: origin + 1 + horizon]
    scale = np.array([naive_scale(panel.units[i, : origin + 1]) for i in range(n)])
    base = pd.DataFrame(
        {
            "sku": np.repeat(panel.skus, horizon),
            "cls": np.repeat(classes, horizon),
            "origin": origin,
            "origin_week": panel.weeks[origin],
            "h": np.tile(np.arange(1, horizon + 1), n),
            "actual": actual.ravel(),
            "scale": np.repeat(scale, horizon),
            "phase": phase,
        }
    )
    base["target"] = base["origin"] + base["h"]
    base["target_week"] = panel.weeks[base["target"].to_numpy()]
    frames = []
    for name, fc in forecasts.items():
        part = base.copy()
        part["model"] = name
        part["forecast"] = fc.ravel()
        frames.append(part.dropna(subset=["forecast"]))
    return pd.concat(frames, ignore_index=True)


def run_backtest(panel: Panel, classes: np.ndarray, cfg: dict[str, Any]) -> pd.DataFrame:
    """Run the rolling-origin backtest and return one row per SKU, origin, horizon and model."""
    bt = cfg["backtest"]
    horizon = int(bt["horizon"])
    origins = origin_indices(panel.n_weeks, horizon, int(bt["n_origins"]), int(bt.get("origin_step", 1)))
    n_sel = int(bt["n_selection_origins"])
    if not 0 < n_sel < len(origins):
        raise ValueError("n_selection_origins must be between 1 and n_origins - 1")
    models_cfg = cfg["models"]
    enabled = list(models_cfg["enabled"])
    n_jobs = int(bt.get("n_jobs", 1))
    log.info("Backtest: %d SKUs, %d origins (%s to %s), horizon %d, models %s", panel.n_skus, len(origins),
             panel.weeks[origins[0]].date(), panel.weeks[origins[-1]].date(), horizon, ", ".join(enabled))

    started = time.time()
    tasks = [(panel.history(t), classes, horizon, models_cfg, enabled) for t in origins]
    if n_jobs > 1:
        with _single_threaded_children(), ProcessPoolExecutor(
            max_workers=n_jobs, mp_context=get_context("spawn")
        ) as pool:
            local = list(pool.map(_local_task, tasks))
    else:
        local = [_local_task(t) for t in tasks]
    log.info("Local models done in %.1fs", time.time() - started)

    frames = []
    for pos, (t, fc) in enumerate(zip(origins, local, strict=True)):
        if "lightgbm" in enabled:
            fc["lightgbm"] = lightgbm_forecast(panel.history(t), horizon, _model_kwargs(models_cfg, "lightgbm"))
        phase = "selection" if pos < n_sel else "evaluation"
        frames.append(_to_long(panel, classes, t, horizon, fc, phase))
        if (pos + 1) % 10 == 0 or pos + 1 == len(origins):
            log.info("Origin %d/%d done (%.1fs elapsed)", pos + 1, len(origins), time.time() - started)
    return pd.concat(frames, ignore_index=True)
