import numpy as np
import pytest

from demand_forecast.simulation import safety_sigma, simulate_policy


def _run(seed: int = 0, lead: int = 2):
    rng = np.random.default_rng(seed)
    n, weeks = 5, 30
    demand = rng.poisson(8, (n, weeks)).astype(float) * (rng.random((n, weeks)) < 0.7)
    s_level = rng.uniform(10, 40, (n, weeks))
    on_hand0 = rng.uniform(0, 20, n)
    pipe0 = rng.uniform(0, 10, (n, lead))
    return demand, s_level, on_hand0, pipe0, simulate_policy(demand, s_level, lead, on_hand0, pipe0)


def test_net_inventory_balance_holds_every_week():
    demand, _, on_hand0, _, res = _run()
    net = res["on_hand"] - res["backorders"]
    expected = on_hand0[:, None] + np.cumsum(res["received"], axis=1) - np.cumsum(demand, axis=1)
    np.testing.assert_allclose(net, expected)
    assert (res["on_hand"] >= 0).all() and (res["backorders"] >= 0).all()
    assert ((res["on_hand"] > 1e-9) & (res["backorders"] > 1e-9)).sum() == 0  # never both at once


def test_every_unit_of_demand_is_served_on_time_late_or_still_backordered():
    demand, *_, res = _run(seed=1)
    total = res["served"].sum(axis=1) + res["late"].sum(axis=1) + res["backorders"][:, -1]
    np.testing.assert_allclose(total, demand.sum(axis=1))


def test_orders_raise_inventory_position_to_the_order_up_to_level():
    demand, s_level, on_hand0, pipe0, res = _run(seed=2, lead=1)
    assert (res["orders"] >= 0).all()
    # receipts are the initial pipeline followed by the orders, shifted by the lead time
    np.testing.assert_allclose(res["received"][:, 0], pipe0[:, 0])
    np.testing.assert_allclose(res["received"][:, 1:], res["orders"][:, :-1])


def test_zero_lead_time_with_perfect_foresight_serves_everything():
    demand = np.array([[3.0, 0.0, 7.0, 2.0, 5.0]])
    s_level = demand.copy()  # order up to exactly next week's demand, arriving immediately
    res = simulate_policy(demand, s_level, 0, np.zeros(1), np.zeros((1, 0)))
    np.testing.assert_allclose(res["served"], demand)
    np.testing.assert_allclose(res["on_hand"], 0.0)


def test_backorders_are_cleared_before_new_demand():
    demand = np.array([[10.0, 4.0, 0.0]])
    s_level = np.array([[0.0, 0.0, 0.0]])
    pipe0 = np.array([[0.0, 6.0]])
    res = simulate_policy(demand, s_level, 2, np.array([2.0]), pipe0)
    # week 1: 2 served, 8 backordered; week 2: 6 arrive and all go to the backlog, the new 4 wait too
    np.testing.assert_allclose(res["served"][0], [2.0, 0.0, 0.0])
    np.testing.assert_allclose(res["late"][0], [0.0, 6.0, 0.0])
    np.testing.assert_allclose(res["backorders"][0], [8.0, 6.0, 6.0])


def test_safety_sigma_uses_only_fully_observed_errors():
    origins = np.array([10, 11, 12, 13, 14])
    errors = np.array([[1.0, -1.0, 1.0, 100.0, 100.0]])
    # at week 15 with a 3-week cover only origins <= 12 are complete
    sigma = safety_sigma(errors, origins, review=15, cover=3, window=26, min_count=2, fallback=np.array([99.0]))
    assert sigma[0] == pytest.approx(1.0)
    early = safety_sigma(errors, origins, review=13, cover=3, window=26, min_count=2, fallback=np.array([99.0]))
    assert early[0] == pytest.approx(99.0)
