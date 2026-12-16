"""Pick the best model per demand class on the selection origins only."""

from __future__ import annotations

import logging

import pandas as pd

from .metrics import summarise

log = logging.getLogger(__name__)


def choose_by_class(bt: pd.DataFrame, metric: str = "wape") -> dict[str, str]:
    """Best model for each class, judged on selection-phase forecasts.

    Only forecasts whose target week is on or before the first evaluation origin are
    used, so the choice never relies on demand that happens after the evaluation
    starts. A model is a candidate for a class only if it forecast every one of those
    rows (ETS, for example, only covers the smooth class).
    """
    first_eval = bt.loc[bt["phase"] == "evaluation", "origin"].min()
    sel = bt.loc[(bt["phase"] == "selection") & (bt["target"] <= first_eval)]
    choice: dict[str, str] = {}
    for cls, g in sel.groupby("cls"):
        n_rows = g.groupby("model").size()
        complete = n_rows[n_rows == n_rows.max()].index
        scores = summarise(g.loc[g["model"].isin(complete)]).set_index("model")[metric].dropna()
        if scores.empty:
            continue
        choice[str(cls)] = str(scores.abs().idxmin() if metric == "bias" else scores.idxmin())
    log.info("Selected models by class: %s", choice)
    return choice


def add_selector(bt: pd.DataFrame, choice: dict[str, str], name: str = "best_by_class") -> pd.DataFrame:
    """Append rows for the selector: each SKU takes the forecasts of its class's chosen model."""
    fallback = pd.Series(choice).mode().iloc[0] if choice else "moving_average"
    parts = []
    for cls in bt["cls"].unique():
        model = choice.get(cls, fallback)
        part = bt.loc[(bt["cls"] == cls) & (bt["model"] == model)].copy()
        part["model"] = name
        parts.append(part)
    return pd.concat([bt, *parts], ignore_index=True)
