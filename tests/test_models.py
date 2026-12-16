import numpy as np
import pytest

from demand_forecast.models.ets import ets_forecast
from demand_forecast.models.local import croston, moving_average, naive, sba, seasonal_naive, ses, tsb

Y = np.array([0, 3, 0, 0, 6, 0], dtype=float)


def test_croston_hand_computed():
    # demands at positions 1 and 4: intervals 2 and 3
    # z: 3 -> 3 + 0.5 * (6 - 3) = 4.5 ; p: 2 -> 2 + 0.5 * (3 - 2) = 2.5 ; forecast 4.5 / 2.5
    np.testing.assert_allclose(croston(Y, 3, alpha=0.5), [1.8, 1.8, 1.8])


def test_sba_applies_the_bias_correction():
    np.testing.assert_allclose(sba(Y, 2, alpha=0.5), [1.8 * 0.75] * 2)


def test_tsb_hand_computed():
    # start at the first demand: z = 3, pi = 1 / 2
    # t=2: pi 0.25, t=3: pi 0.125, t=4: pi 0.5625 and z 4.5, t=5: pi 0.28125
    np.testing.assert_allclose(tsb(Y, 2, alpha=0.5, beta=0.5), [0.28125 * 4.5] * 2)


def test_tsb_decays_through_zero_runs_while_croston_does_not():
    base = np.array([5, 0, 5, 0, 5, 0, 5], dtype=float)
    dying = np.concatenate([base, np.zeros(20)])
    assert croston(dying, 1)[0] == pytest.approx(croston(base, 1)[0])
    assert tsb(dying, 1)[0] < 0.2 * tsb(base, 1)[0]


def test_intermittent_methods_return_zero_without_demand():
    zeros = np.zeros(10)
    for fn in (croston, sba, tsb):
        np.testing.assert_array_equal(fn(zeros, 4), np.zeros(4))


def test_ses_hand_computed():
    # level 10 -> 10 + 0.5 * (20 - 10) = 15 -> 15 + 0.5 * (0 - 15) = 7.5
    np.testing.assert_allclose(ses(np.array([10.0, 20.0, 0.0]), 2, alpha=0.5), [7.5, 7.5])


def test_naive_and_moving_average():
    y = np.array([1.0, 2.0, 3.0, 10.0])
    np.testing.assert_allclose(naive(y, 2), [10.0, 10.0])
    np.testing.assert_allclose(moving_average(y, 1, window=2), [6.5])
    np.testing.assert_allclose(moving_average(y, 1, window=8), [4.0])


def test_seasonal_naive_uses_the_same_week_last_season():
    y = np.arange(10, dtype=float)  # season 4: last full season is 6, 7, 8, 9
    np.testing.assert_allclose(seasonal_naive(y, 6, season=4), [6, 7, 8, 9, 6, 7])
    # shorter than a season: falls back to the moving average
    np.testing.assert_allclose(seasonal_naive(np.array([2.0, 4.0]), 2, season=52, fallback_window=8), [3.0, 3.0])


def test_ets_tracks_a_linear_trend_and_is_never_negative():
    y = 50 + 2.0 * np.arange(40)
    fc = ets_forecast(y, 4, damped_trend=False)
    np.testing.assert_allclose(fc, 50 + 2.0 * np.arange(40, 44), rtol=0.02)
    falling = np.maximum(100 - 10.0 * np.arange(15), 0)
    assert (ets_forecast(falling, 8) >= 0).all()
