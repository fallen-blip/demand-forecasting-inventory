"""Periodic review, order-up-to inventory simulation driven by the backtest forecasts.

Policy (review period R = 1 week, lead time L weeks):

* At the end of each week ``t`` (a backtest origin) the planner sees the forecast for
  weeks ``t+1 .. t+L+R`` and sets the order-up-to level
  ``S_t = sum of those forecasts + z * sigma``.
* ``sigma`` is the RMSE of past (L+R)-week cumulative forecast errors of the same
  method and SKU, using only origins whose whole (L+R)-week window was observed by
  week ``t`` (the most recent ``sigma_window`` of them). With fewer than
  ``min_residuals`` such errors, the standard deviation of weekly demand so far times
  ``sqrt(L+R)`` is used instead.
* The order quantity is ``max(0, S_t - inventory position)``, where inventory
  position = on hand - backorders + on order. It arrives at the start of week ``t+1+L``.
* Unmet demand is backordered (not lost) and served first when stock arrives. Fill
  rate counts only units served from stock in the week they were demanded.

The simulation starts in a steady state: L weeks of forecast demand already on
order and on hand stock equal to ``S_0`` minus that pipeline.
"""

from __future__ import annotations

import logging
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd

from .panel import Panel

log = logging.getLogger(__name__)


def simulate_policy(
    demand: np.ndarray,
    order_up_to: np.ndarray,
    lead_time: int,
    on_hand0: np.ndarray,
    pipeline0: np.ndarray,
) -> dict[str, np.ndarray]:
    """Simulate an order-up-to policy with weekly review and backorders.

    Parameters
    ----------
    demand : (n, W) demand in weeks ``1..W`` after the first review.
    order_up_to : (n, W) order-up-to level set at review ``j`` (end of week ``j``),
        just before demand week ``j + 1``.
    lead_time : weeks between placing an order and receiving it (order placed at the
        end of week ``j`` is available at the start of week ``j + 1 + lead_time``).
    on_hand0 : (n,) stock on hand at the first review.
    pipeline0 : (n, lead_time) quantities already on order, arriving in demand weeks 1..L.

    Returns per-week arrays of shape (n, W): ``received``, ``orders``, ``served``
    (from stock in the week of demand), ``late`` (backorders cleared), ``on_hand`` and
    ``backorders`` at the end of each week.
    """
    n, weeks = demand.shape
    pipeline = np.zeros((n, weeks + lead_time + 1))
    if lead_time > 0:
        pipeline[:, :lead_time] = pipeline0
    on_hand = on_hand0.astype(float).copy()
    backlog = np.zeros(n)
    out = {k: np.zeros((n, weeks)) for k in ("received", "orders", "served", "late", "on_hand", "backorders")}
    for j in range(weeks):
        # review at the end of week j: order up to S
        position = on_hand - backlog + pipeline[:, j:].sum(axis=1)
        order = np.maximum(order_up_to[:, j] - position, 0.0)
        pipeline[:, j + lead_time] += order
        out["orders"][:, j] = order
        # demand week j + 1 (array column j): receive, clear backorders, serve new demand
        arrive = pipeline[:, j]
        on_hand += arrive
        late = np.minimum(on_hand, backlog)
        on_hand -= late
        backlog -= late
        served = np.minimum(on_hand, demand[:, j])
        on_hand -= served
        backlog += demand[:, j] - served
        out["received"][:, j] = arrive
        out["served"][:, j] = served
        out["late"][:, j] = late
        out["on_hand"][:, j] = on_hand
        out["backorders"][:, j] = backlog
    return out


def _cube(bt: pd.DataFrame, method: str, skus: np.ndarray, origins: np.ndarray, horizon: int) -> np.ndarray:
    """Forecasts of one method as an array (n_skus, n_origins, horizon)."""
    d = bt.loc[bt["model"] == method, ["sku", "origin", "h", "forecast"]]
    sku_pos = pd.Series(np.arange(len(skus)), index=skus)
    org_pos = pd.Series(np.arange(len(origins)), index=origins)
    cube = np.full((len(skus), len(origins), horizon), np.nan)
    cube[sku_pos[d["sku"]].to_numpy(), org_pos[d["origin"]].to_numpy(), d["h"].to_numpy() - 1] = d["forecast"]
    return cube


def safety_sigma(
    errors: np.ndarray, origins: np.ndarray, review: int, cover: int, window: int, min_count: int,
    fallback: np.ndarray,
) -> np.ndarray:
    """RMSE of the cumulative errors that were fully observed by week ``review``.

    ``errors`` is (n_skus, n_origins); an error at origin ``o`` covers weeks
    ``o+1 .. o+cover`` and is known only once ``o + cover <= review``.
    """
    known = np.flatnonzero(origins + cover <= review)[-window:]
    if known.size < min_count:
        return fallback
    e = errors[:, known]
    count = np.sum(~np.isnan(e), axis=1)
    rmse = np.sqrt(np.nansum(e**2, axis=1) / np.maximum(count, 1))
    return np.where(count >= min_count, rmse, fallback)


def run_simulation(
    bt: pd.DataFrame, panel: Panel, sku_info: pd.DataFrame, cfg: dict[str, Any]
) -> pd.DataFrame:
    """Simulate every method and service level; returns one row per method, level and SKU."""
    sim = cfg["simulation"]
    lead, review = int(sim["lead_time"]), int(sim["review_period"])
    if review != 1 or int(cfg["backtest"].get("origin_step", 1)) != 1:
        raise ValueError("The simulation needs weekly origins and a review period of 1 week")
    cover = lead + review
    horizon = int(cfg["backtest"]["horizon"])
    if cover > horizon:
        raise ValueError(f"Lead time + review period ({cover}) must not exceed the backtest horizon ({horizon})")

    skus = panel.skus
    info = sku_info.set_index("sku").loc[skus]
    origins = np.sort(bt["origin"].unique())
    eval_origins = np.sort(bt.loc[bt["phase"] == "evaluation", "origin"].unique())
    first = int(np.searchsorted(origins, eval_origins[0]))
    weeks = eval_origins + 1
    demand = panel.units[:, weeks]
    price = info["median_price"].to_numpy(dtype=float)

    rows = []
    available = set(bt["model"].unique())
    for method in sim["methods"]:
        if method not in available:
            log.warning("Simulation method %s has no forecasts; skipped", method)
            continue
        cube = _cube(bt, method, skus, origins, horizon)
        if np.isnan(cube[:, first:, :cover]).any():
            log.warning("Method %s does not cover every SKU; skipped in the simulation", method)
            continue
        fsum = cube[:, :, :cover].sum(axis=2)
        actual_sum = np.vstack([np.nansum(panel.units[:, o + 1: o + 1 + cover], axis=1) for o in origins]).T
        errors = actual_sum - fsum
        sigmas = np.zeros((len(skus), len(eval_origins)))
        for j, t in enumerate(eval_origins):
            hist = panel.units[:, : t + 1]
            fallback = np.nan_to_num(np.nanstd(hist, axis=1)) * np.sqrt(cover)
            sigmas[:, j] = safety_sigma(errors, origins, int(t), cover, int(sim["sigma_window"]),
                                        int(sim["min_residuals"]), fallback)
        f_eval = fsum[:, first:]
        for level in sim["service_levels"]:
            z = NormalDist().inv_cdf(float(level))
            s_level = np.maximum(f_eval + z * sigmas, 0.0)
            weekly = f_eval[:, 0] / cover
            pipe0 = np.repeat(weekly[:, None], lead, axis=1)
            on_hand0 = np.maximum(s_level[:, 0] - pipe0.sum(axis=1), 0.0)
            res = simulate_policy(demand, s_level, lead, on_hand0, pipe0)
            total = demand.sum(axis=1)
            frame = pd.DataFrame(
                {
                    "method": method,
                    "service_level": float(level),
                    "sku": skus,
                    "cls": info["cls"].to_numpy(),
                    "demand": total,
                    "served": res["served"].sum(axis=1),
                    "stockout_weeks": (res["backorders"] > 1e-9).sum(axis=1),
                    "weeks": demand.shape[1],
                    "avg_on_hand": res["on_hand"].mean(axis=1),
                    "avg_backorders": res["backorders"].mean(axis=1),
                    "avg_value": res["on_hand"].mean(axis=1) * price,
                }
            )
            frame["fill_rate"] = np.where(total > 0, frame["served"] / np.maximum(total, 1e-12), np.nan)
            frame["cycle_service"] = 1.0 - frame["stockout_weeks"] / frame["weeks"]
            rows.append(frame)
    if not rows:
        raise ValueError("No simulation method had complete forecasts")
    return pd.concat(rows, ignore_index=True)


def summarise_simulation(results: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """Aggregate KPIs: fill rate (units), cycle service level (SKU-weeks), inventory units and value."""
    keys = ["method", "service_level"] + (by or [])
    g = results.groupby(keys, sort=True)
    out = pd.DataFrame(
        {
            "fill_rate": g["served"].sum() / g["demand"].sum(),
            "cycle_service": 1.0 - g["stockout_weeks"].sum() / g["weeks"].sum(),
            "avg_on_hand_units": g["avg_on_hand"].sum(),
            "avg_inventory_value": g["avg_value"].sum(),
            "avg_backorder_units": g["avg_backorders"].sum(),
            "n_skus": g["sku"].nunique(),
        }
    )
    return out.reset_index()
