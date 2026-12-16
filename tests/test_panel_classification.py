import numpy as np
import pandas as pd
import pytest

from demand_forecast.backtest import origin_indices
from demand_forecast.classification import adi_cv2, classify, classify_series
from demand_forecast.panel import Panel, build_weekly_panel, full_week_range, select_skus
from tests.conftest import make_panel


def test_full_week_range_drops_partial_first_and_last_weeks():
    dates = pd.Series(pd.to_datetime(["2009-12-01 09:00", "2010-01-20 10:00", "2011-12-09 12:00"]))  # Tue ... Fri
    weeks = full_week_range(dates)
    assert weeks[0] == pd.Timestamp("2009-12-07")  # first Monday after the partial week
    assert weeks[-1] == pd.Timestamp("2011-11-28")  # the week of Dec 5 2011 is incomplete
    assert (np.diff(weeks.values).astype("timedelta64[D]").astype(int) == 7).all()


def test_weekly_panel_sums_units_and_zero_fills_from_first_sale():
    sales = pd.DataFrame({
        "stock_code": ["A1", "A1", "A1", "B2", "B2"],
        "invoice_date": pd.to_datetime(["2010-01-04", "2010-01-06", "2010-01-25", "2010-01-12", "2010-02-07"]),
        "quantity": [2.0, 3.0, 4.0, 1.0, 1.0],
        "revenue": [2.0, 3.0, 8.0, 5.0, 5.0],
    })
    panel = build_weekly_panel(sales, {"drop_partial_weeks": False})
    a = panel.loc[panel["sku"] == "A1"].set_index("week")
    assert a["units"].tolist() == [5.0, 0.0, 0.0, 4.0, 0.0]
    assert a.loc[pd.Timestamp("2010-01-25"), "price"] == pytest.approx(2.0)
    assert np.isnan(a.loc[pd.Timestamp("2010-01-11"), "price"])
    b = panel.loc[panel["sku"] == "B2"]
    assert b["week"].min() == pd.Timestamp("2010-01-11")  # no zeros before the SKU existed
    wide = Panel.from_long(panel)
    assert np.isnan(wide.units[list(wide.skus).index("B2"), 0])


def test_sku_selection_ignores_data_after_the_cutoff():
    units = np.array([[5.0] * 40, [1.0] * 40, [0.0] * 40])
    units[2, 30:] = 1000.0  # huge sales after the cutoff must not get this SKU selected
    panel = make_panel(units)
    chosen = select_skus(panel, cutoff=29, cfg={"min_history_weeks": 10, "min_nonzero_weeks": 5, "top_n": 2})
    assert chosen["sku"].tolist() == ["SKU0", "SKU1"]


def test_adi_cv2_hand_computed():
    adi, cv2 = adi_cv2(np.array([0, 4, 0, 0, 8, 0, np.nan]))
    assert adi == pytest.approx(6 / 2)
    assert cv2 == pytest.approx((2.0 / 6.0) ** 2)  # sizes 4 and 8: std 2, mean 6


@pytest.mark.parametrize(
    "adi, cv2, expected",
    [(1.0, 0.1, "smooth"), (1.2, 0.8, "erratic"), (2.0, 0.2, "intermittent"), (3.0, 1.5, "lumpy"),
     (1.32, 0.49, "lumpy")],
)
def test_classification_quadrants(adi, cv2, expected):
    assert classify(adi, cv2) == expected


def test_classify_series_examples():
    assert classify_series(np.full(20, 10.0))[0] == "smooth"
    assert classify_series(np.array([0, 0, 5, 0, 0, 6, 0, 5] * 3))[0] == "intermittent"
    assert classify_series(np.array([0, 0, 1, 0, 0, 40, 0, 2] * 3))[0] == "lumpy"


def test_origin_indices_end_one_horizon_before_the_last_week():
    assert origin_indices(100, 4, 3, 1) == [93, 94, 95]
    assert origin_indices(100, 4, 3, 2) == [91, 93, 95]
    with pytest.raises(ValueError):
        origin_indices(10, 4, 20, 1)
