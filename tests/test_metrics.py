import numpy as np
import pandas as pd
import pytest

from demand_forecast.metrics import bias, mase, mase_frame, naive_scale, summarise, wape


def test_wape_and_bias_hand_computed():
    actual = np.array([10.0, 0.0, 5.0])
    forecast = np.array([8.0, 1.0, 9.0])
    assert wape(actual, forecast) == pytest.approx((2 + 1 + 4) / 15)
    assert bias(actual, forecast) == pytest.approx(18 / 15 - 1)
    assert np.isnan(wape(np.zeros(3), forecast))


def test_naive_scale_and_mase_hand_computed():
    history = np.array([np.nan, 2.0, 4.0, 1.0])  # changes 2 and 3 -> scale 2.5
    assert naive_scale(history) == pytest.approx(2.5)
    assert mase([3.0, 5.0], [4.0, 2.0], 2.5) == pytest.approx(((1 + 3) / 2) / 2.5)
    assert np.isnan(mase([1.0], [1.0], 0.0))


def test_mase_frame_averages_windows_and_skips_zero_scale():
    df = pd.DataFrame({
        "sku": ["a", "a", "b", "b", "c"],
        "origin": [1, 1, 1, 1, 1],
        "actual": [2.0, 4.0, 1.0, 1.0, 5.0],
        "forecast": [3.0, 4.0, 3.0, 1.0, 0.0],
        "scale": [1.0, 1.0, 2.0, 2.0, 0.0],
    })
    # a: mean abs error 0.5 / 1 ; b: 1.0 / 2 ; c skipped
    assert mase_frame(df) == pytest.approx(0.5)


def test_summarise_groups_by_model_and_class():
    df = pd.DataFrame({
        "model": ["m1", "m1", "m2", "m2"], "cls": ["smooth", "lumpy", "smooth", "lumpy"],
        "sku": ["a", "b", "a", "b"], "origin": [1, 1, 1, 1],
        "actual": [10.0, 2.0, 10.0, 2.0], "forecast": [10.0, 4.0, 5.0, 2.0], "scale": [1.0] * 4,
    })
    overall = summarise(df).set_index("model")
    assert overall.loc["m1", "wape"] == pytest.approx(2 / 12)
    assert overall.loc["m2", "wape"] == pytest.approx(5 / 12)
    by_cls = summarise(df, ["cls"]).set_index(["model", "cls"])
    assert by_cls.loc[("m1", "lumpy"), "bias"] == pytest.approx(1.0)
