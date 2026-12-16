"""Writes results/summary.md, results/metrics.json and the PNG charts."""

from __future__ import annotations

import logging
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from . import charts
from .config import RunContext
from .metrics import summarise
from .pipeline import BACKTEST, SIMULATION
from .simulation import summarise_simulation
from .storage import read_frame, read_json, write_json

log = logging.getLogger(__name__)


def value_at_fill(summary: pd.DataFrame, method: str, target: float) -> float:
    """Inventory value at which a method reaches ``target`` fill rate (linear interpolation).

    NaN when the method does not reach the target at any simulated service level.
    """
    d = summary.loc[summary["method"] == method].sort_values("fill_rate")
    fill, value = d["fill_rate"].to_numpy(), d["avg_inventory_value"].to_numpy()
    if fill.size == 0 or fill.max() < target:
        return float("nan")
    if fill.min() >= target:
        return float(value[np.argmin(fill)])
    return float(np.interp(target, fill, value))


def _fmt(x: Any, digits: int = 3) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{digits}f}"
    return str(x)


def _md_table(df: pd.DataFrame, formats: dict[str, str] | None = None) -> str:
    formats = formats or {}
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if c in formats and isinstance(v, (int, float, np.floating)) and np.isfinite(v):
                cells.append(format(v, formats[c]))
            else:
                cells.append(_fmt(v) if isinstance(v, float) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_report(ctx: RunContext) -> dict[str, Any]:
    cfg = ctx.cfg
    out_dir = ctx.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = read_json(ctx.processed_dir / "prepare_meta.json")
    selector = read_json(ctx.processed_dir / "selector.json")
    info = pd.read_csv(ctx.processed_dir / "skus.csv", dtype={"sku": str})
    bt = read_frame(ctx.processed_dir, BACKTEST)
    sim = read_frame(ctx.processed_dir, SIMULATION)
    sel_name = cfg.get("selector", {}).get("name", "best_by_class")

    ev = bt.loc[bt["phase"] == "evaluation"]
    n_skus = ev["sku"].nunique()
    overall = summarise(ev)
    full_cover = overall["n_skus"] == n_skus
    overall_tbl = overall.loc[full_cover].sort_values("wape").reset_index(drop=True)
    by_class = summarise(ev, ["cls"])
    sim_sum = summarise_simulation(sim)
    sim_cls = summarise_simulation(sim, ["cls"])

    head_sl = float(cfg["report"]["headline_service_level"])
    target_fill = float(cfg["report"].get("target_fill_rate", head_sl))
    methods = [m for m in cfg["simulation"]["methods"] if m in set(sim_sum["method"])]
    headline = []
    for m in methods:
        acc = overall.set_index("model").loc[m]
        s = sim_sum.loc[(sim_sum["method"] == m) & np.isclose(sim_sum["service_level"], head_sl)].iloc[0]
        headline.append(
            {
                "method": m,
                "wape": acc["wape"],
                "mase": acc["mase"],
                "bias": acc["bias"],
                "fill_rate": s["fill_rate"],
                "cycle_service": s["cycle_service"],
                "avg_inventory_value": s["avg_inventory_value"],
                "value_at_target_fill": value_at_fill(sim_sum, m, target_fill),
            }
        )
    headline_df = pd.DataFrame(headline).sort_values("wape").reset_index(drop=True)

    # charts
    c = cfg["classification"]
    charts.class_scatter(info, c["adi_threshold"], c["cv2_threshold"], out_dir / "demand_classes.png")
    charts.wape_by_class(by_class, sel_name, out_dir / "wape_by_class.png")
    charts.service_frontier(sim_sum, methods, out_dir / "service_frontier.png")
    best_global = overall_tbl["model"].iloc[0] if not overall_tbl.empty else "lightgbm"
    ex_methods = list(dict.fromkeys([m for m in ("lightgbm", sel_name) if m in set(bt["model"])] or [best_global]))
    charts.example_forecasts(bt, info, ex_methods, out_dir / "example_forecasts.png")

    eval_origins = np.sort(ev["origin"].unique())
    weeks = meta["weeks"]
    metrics = {
        "run": {
            "date": date.today().isoformat(),
            "sample": ctx.sample,
            "horizon_weeks": int(cfg["backtest"]["horizon"]),
            "n_origins": int(cfg["backtest"]["n_origins"]),
            "n_selection_origins": int(cfg["backtest"]["n_selection_origins"]),
            "evaluation_weeks": [weeks[int(eval_origins[0]) + 1], weeks[int(eval_origins[-1]) + 1]],
            "lead_time_weeks": int(cfg["simulation"]["lead_time"]),
            "backtest_seconds": selector.get("seconds"),
        },
        "data": {k: v for k, v in meta.items() if k != "weeks"},
        "selector_choice": selector["choice"],
        "accuracy_overall": overall.to_dict(orient="records"),
        "accuracy_by_class": by_class.to_dict(orient="records"),
        "inventory": sim_sum.to_dict(orient="records"),
        "inventory_by_class": sim_cls.to_dict(orient="records"),
        "headline": headline_df.to_dict(orient="records"),
    }
    metrics["run"]["target_fill_rate"] = target_fill
    write_json(metrics, out_dir / "metrics.json")
    text = _summary_md(metrics, overall_tbl, by_class, sim_sum, headline_df, head_sl, target_fill, sel_name)
    (out_dir / "summary.md").write_text(text, encoding="utf-8")
    log.info("Report written to %s", out_dir)
    return metrics


def _summary_md(
    metrics: dict[str, Any], overall: pd.DataFrame, by_class: pd.DataFrame, sim_sum: pd.DataFrame,
    headline: pd.DataFrame, head_sl: float, target_fill: float, sel_name: str,
) -> str:
    run, data = metrics["run"], metrics["data"]
    cl = data["cleaning"]
    pct = {"fill_rate": ".1%", "cycle_service": ".1%", "wape": ".3f", "mase": ".3f", "bias": "+.1%",
           "avg_inventory_value": ",.0f", "value_at_target_fill": ",.0f", "avg_on_hand_units": ",.0f",
           "service_level": ".1%"}
    lines = [
        "# Results summary" + (" (synthetic sample run)" if run["sample"] else ""),
        "",
        f"Run date: {run['date']}. Backtest: {run['n_origins']} weekly origins, horizon {run['horizon_weeks']} weeks; "
        f"the first {run['n_selection_origins']} origins pick the model per class, the remaining origins are evaluated "
        f"(target weeks {run['evaluation_weeks'][0]} to {run['evaluation_weeks'][1]}). "
        f"Inventory simulation: weekly review, lead time {run['lead_time_weeks']} weeks, backorders.",
        "",
        "## Data",
        "",
        f"- Transaction lines in the source: {cl['raw_rows']:,}; sales lines after cleaning: {cl['clean_rows']:,}",
        f"- Non-product lines removed: {cl['rows_non_product']:,}; cancelled units {cl['cancel_units']:,.0f}, "
        f"of which {cl['matched_units']:,.0f} were matched to the original purchase and netted out",
        f"- Weeks: {data['n_weeks']} complete weeks from {data['first_week']} to {data['last_week']}",
        f"- SKUs: {data['skus_selected']} modelled out of {data['skus_in_data']} "
        f"({data['units_selected_share']:.0%} of units); classes as of {data['classification_cutoff']}: "
        + ", ".join(f"{k} {v}" for k, v in sorted(data["class_counts"].items())),
        "",
        "![demand classes](demand_classes.png)",
        "",
        "## Forecast accuracy (evaluation origins)",
        "",
        "WAPE and bias are volume weighted; MASE is scaled by the in-sample naive error at each origin.",
        "",
        _md_table(overall[["model", "wape", "mase", "bias", "n_skus"]], pct),
        "",
        f"Model chosen per class on the selection origins ({sel_name}): "
        + ", ".join(f"{k}: {v}" for k, v in sorted(metrics["selector_choice"].items())),
        "",
        "### By demand class",
        "",
        _md_table(by_class.sort_values(["cls", "wape"])[["cls", "model", "wape", "mase", "bias", "n_skus"]], pct),
        "",
        "![WAPE by class](wape_by_class.png)",
        "",
        "## From forecast error to inventory",
        "",
        f"Each method drives the same order-up-to policy with a {head_sl:.0%} target service level. "
        "A target service level is an input; the fill rate is what actually happened. "
        f"`value_at_target_fill` is the average stock value each method needs to actually serve {target_fill:.0%} "
        "of units from stock, read off its curve below (n/a if it never gets there).",
        "",
        _md_table(headline, pct),
        "",
        "![service frontier](service_frontier.png)",
        "",
        "### All service levels",
        "",
        _md_table(sim_sum[["method", "service_level", "fill_rate", "cycle_service", "avg_on_hand_units",
                           "avg_inventory_value"]], pct),
        "",
        "![example forecasts](example_forecasts.png)",
        "",
    ]
    return "\n".join(lines)
