"""Forecasts at an origin must depend only on data up to that origin."""

import numpy as np
import pandas as pd

from demand_forecast.backtest import _to_long, forecast_origin
from demand_forecast.models.gbm import _HistoryStats
from demand_forecast.panel import Panel
from demand_forecast.selector import add_selector, choose_by_class

ENABLED = ["naive", "seasonal_naive", "moving_average", "ses", "croston", "sba", "tsb", "ets", "lightgbm"]


def _perturb_future(panel: Panel, origin: int, seed: int = 1) -> Panel:
    rng = np.random.default_rng(seed)
    units = panel.units.copy()
    price = panel.price.copy()
    units[:, origin + 1:] = rng.poisson(500, units[:, origin + 1:].shape)
    price[:, origin + 1:] = rng.uniform(50, 100, price[:, origin + 1:].shape)
    return Panel(panel.skus, panel.weeks, units, price)


def _models_cfg(cfg):
    m = {**cfg["models"]}
    m["lightgbm"] = {**m["lightgbm"], "num_boost_round": 40, "params": {**m["lightgbm"]["params"], "num_threads": 1}}
    m["ets"] = {"classes": ["smooth", "erratic", "intermittent", "lumpy"], "damped_trend": True}
    return m


def test_changing_future_demand_does_not_change_any_forecast(cfg, random_panel):
    origin = 70
    classes = np.array(["smooth"] * random_panel.n_skus)
    models_cfg = _models_cfg(cfg)
    before = forecast_origin(random_panel.history(origin), classes, 4, models_cfg, ENABLED)
    changed = _perturb_future(random_panel, origin)
    after = forecast_origin(changed.history(origin), classes, 4, models_cfg, ENABLED)
    assert set(before) == set(ENABLED)
    for name in ENABLED:
        np.testing.assert_array_equal(before[name], after[name], err_msg=name)


def test_history_view_hides_the_future(random_panel):
    hist = random_panel.history(50)
    assert hist.units.shape[1] == 51
    assert hist.weeks[-1] == random_panel.weeks[50]


def test_gbm_features_at_an_anchor_ignore_later_weeks(cfg, random_panel):
    """Features for anchor a computed from history up to t equal those computed from history up to a."""
    a, t = 40, 70
    long_view = _HistoryStats(random_panel.history(t), 8.0)
    short_view = _HistoryStats(random_panel.history(a), 8.0)
    idx = np.arange(random_panel.n_skus)
    anchor = np.full(random_panel.n_skus, a)
    for k in (1, 4):
        pd.testing.assert_frame_equal(long_view.features(idx, anchor, k), short_view.features(idx, anchor, k))


def test_mase_scale_uses_only_history(random_panel):
    origin = 60
    fc = {"naive": np.ones((random_panel.n_skus, 4))}
    classes = np.array(["smooth"] * random_panel.n_skus)
    a = _to_long(random_panel, classes, origin, 4, fc, "evaluation")
    b = _to_long(_perturb_future(random_panel, origin), classes, origin, 4, fc, "evaluation")
    np.testing.assert_array_equal(a["scale"].to_numpy(), b["scale"].to_numpy())


def test_selector_only_uses_targets_observed_before_evaluation_starts():
    rows = []
    # origins 0..3 are selection, 4..5 evaluation, horizon 2
    for origin in range(6):
        phase = "selection" if origin < 4 else "evaluation"
        for h in (1, 2):
            target = origin + h
            for model in ("good_early", "good_late"):
                # good_early is right on targets <= 4, good_late is right only on later targets
                right = (target <= 4) == (model == "good_early")
                rows.append({"sku": "a", "cls": "smooth", "origin": origin, "h": h, "target": target,
                             "phase": phase, "model": model, "actual": 10.0,
                             "forecast": 10.0 if right else (0.0 if target > 4 else 30.0), "scale": 1.0})
    bt = pd.DataFrame(rows)
    choice = choose_by_class(bt)
    assert choice == {"smooth": "good_early"}
    out = add_selector(bt, choice)
    picked = out.loc[out["model"] == "best_by_class"]
    assert len(picked) == len(bt) // 2
    assert (picked["forecast"].to_numpy() == bt.loc[bt["model"] == "good_early", "forecast"].to_numpy()).all()
