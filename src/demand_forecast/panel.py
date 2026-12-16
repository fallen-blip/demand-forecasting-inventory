"""Weekly SKU demand panel: aggregation, zero filling and SKU selection."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def week_start(dates: pd.Series, freq: str = "W-SUN") -> pd.Series:
    """Label each date with the first day of its week (Monday for ``W-SUN``)."""
    return dates.dt.to_period(freq).dt.start_time


def full_week_range(dates: pd.Series, freq: str = "W-SUN", drop_partial: bool = True) -> pd.DatetimeIndex:
    """Weeks covered by the data, without the partial first and last weeks.

    A week counts as complete when the data starts on or before its first day and
    ends on or after its last day.
    """
    first_day = dates.min().normalize()
    last_day = dates.max().normalize()
    first = pd.Period(first_day, freq).start_time
    last = pd.Period(last_day, freq).start_time
    if drop_partial:
        if first_day > first:
            first = first + pd.Timedelta(days=7)
        if last_day < last + pd.Timedelta(days=6):
            last = last - pd.Timedelta(days=7)
    if last < first:
        raise ValueError("Not enough data for a single complete week")
    return pd.date_range(first, last, freq="7D")


def build_weekly_panel(sales: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Aggregate sales lines to SKU x week and zero-fill the weeks with no sales.

    Each SKU starts at its first week with a sale (weeks before an SKU existed are
    not zeros of demand) and runs to the last complete week of the data.
    Returns a long frame with ``sku, week, units, revenue, price`` where ``price`` is
    the average unit price paid that week (NaN in weeks without sales).
    """
    freq = cfg.get("week_freq", "W-SUN")
    weeks = full_week_range(sales["invoice_date"], freq, cfg.get("drop_partial_weeks", True))
    df = sales.assign(week=week_start(sales["invoice_date"], freq))
    df = df.loc[df["week"].between(weeks[0], weeks[-1])]
    agg = df.groupby(["stock_code", "week"], as_index=False).agg(units=("quantity", "sum"), revenue=("revenue", "sum"))
    agg = agg.rename(columns={"stock_code": "sku"})

    first_week = agg.groupby("sku")["week"].min()
    week_pos = {w: i for i, w in enumerate(weeks)}
    rows = []
    for sku, start in first_week.items():
        rows.append(pd.DataFrame({"sku": sku, "week": weeks[week_pos[start]:]}))
    grid = pd.concat(rows, ignore_index=True)
    panel = grid.merge(agg, on=["sku", "week"], how="left")
    panel[["units", "revenue"]] = panel[["units", "revenue"]].fillna(0.0)
    panel["price"] = np.where(panel["units"] > 0, panel["revenue"] / panel["units"].where(panel["units"] > 0), np.nan)
    return panel.sort_values(["sku", "week"]).reset_index(drop=True)


@dataclass
class Panel:
    """Wide view of the panel: one row per SKU, one column per week.

    ``units`` is NaN in the weeks before an SKU's first sale, so each SKU's history
    is the non-NaN tail of its row. ``price`` is NaN in weeks without sales.
    """

    skus: np.ndarray
    weeks: pd.DatetimeIndex
    units: np.ndarray
    price: np.ndarray

    @property
    def n_skus(self) -> int:
        return len(self.skus)

    @property
    def n_weeks(self) -> int:
        return len(self.weeks)

    @classmethod
    def from_long(cls, df: pd.DataFrame, weeks: pd.DatetimeIndex | None = None) -> Panel:
        """Build the wide view. Pass ``weeks`` to keep the full calendar when SKUs start late."""
        weeks = pd.DatetimeIndex(sorted(df["week"].unique())) if weeks is None else pd.DatetimeIndex(weeks)
        units = df.pivot(index="sku", columns="week", values="units").reindex(columns=weeks)
        price = df.pivot(index="sku", columns="week", values="price").reindex(index=units.index, columns=weeks)
        return cls(
            skus=units.index.to_numpy(dtype=object),
            weeks=weeks,
            units=units.to_numpy(dtype=float),
            price=price.to_numpy(dtype=float),
        )

    def to_long(self) -> pd.DataFrame:
        frame = pd.DataFrame(
            {
                "sku": np.repeat(self.skus, self.n_weeks),
                "week": np.tile(self.weeks, self.n_skus),
                "units": self.units.ravel(),
                "price": self.price.ravel(),
            }
        )
        return frame.dropna(subset=["units"]).reset_index(drop=True)

    def subset(self, skus: list[str] | np.ndarray) -> Panel:
        pos = {s: i for i, s in enumerate(self.skus)}
        idx = np.array([pos[s] for s in skus], dtype=int)
        return Panel(self.skus[idx], self.weeks, self.units[idx], self.price[idx])

    def history(self, origin: int) -> Panel:
        """Only the weeks up to and including ``origin``: all that is known at that point."""
        return Panel(self.skus, self.weeks[: origin + 1], self.units[:, : origin + 1], self.price[:, : origin + 1])

    def series(self, i: int) -> np.ndarray:
        """History of SKU ``i`` without the NaN weeks before its first sale."""
        row = self.units[i]
        return row[~np.isnan(row)]


def select_skus(panel: Panel, cutoff: int, cfg: dict[str, Any]) -> pd.DataFrame:
    """Pick the SKUs to model using only weeks up to ``cutoff`` (the first backtest origin).

    An SKU qualifies when it has at least ``min_history_weeks`` weeks since its first
    sale and ``min_nonzero_weeks`` weeks with sales by the cutoff. The top ``top_n``
    qualifying SKUs by units (or revenue) before the cutoff are kept.
    """
    hist = panel.history(cutoff)
    observed = (~np.isnan(hist.units)).sum(axis=1)
    nonzero = (np.nan_to_num(hist.units) > 0).sum(axis=1)
    units = np.nansum(hist.units, axis=1)
    revenue = np.nansum(np.nan_to_num(hist.units) * np.nan_to_num(hist.price), axis=1)
    info = pd.DataFrame(
        {"sku": panel.skus, "history_weeks": observed, "nonzero_weeks": nonzero, "units_pre": units,
         "revenue_pre": revenue}
    )
    eligible = info.loc[
        (info["history_weeks"] >= int(cfg.get("min_history_weeks", 26)))
        & (info["nonzero_weeks"] >= int(cfg.get("min_nonzero_weeks", 8)))
    ]
    rank_col = "revenue_pre" if cfg.get("rank_by", "units") == "revenue" else "units_pre"
    chosen = eligible.sort_values([rank_col, "sku"], ascending=[False, True]).head(int(cfg.get("top_n", 500)))
    log.info("%d of %d SKUs eligible, keeping %d", len(eligible), len(info), len(chosen))
    return chosen.reset_index(drop=True)


def median_price(panel: Panel, cutoff: int) -> np.ndarray:
    """Median weekly unit price per SKU up to ``cutoff``; used to value inventory."""
    hist = panel.price[:, : cutoff + 1]
    out = np.full(panel.n_skus, np.nan)
    for i in range(panel.n_skus):
        vals = hist[i][~np.isnan(hist[i])]
        if vals.size:
            out[i] = float(np.median(vals))
    return out
