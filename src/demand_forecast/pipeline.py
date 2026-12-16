"""Pipeline steps. Each step reads the previous step's output from disk, so steps can be rerun one at a time."""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from .backtest import origin_indices, run_backtest
from .classification import classify_series
from .cleaning import clean_transactions
from .config import RunContext
from .data import RAW_FRAME, load_or_convert
from .panel import Panel, build_weekly_panel, median_price, select_skus
from .selector import add_selector, choose_by_class
from .simulation import run_simulation
from .storage import frame_exists, read_frame, read_json, write_frame, write_json
from .synthetic import generate_transactions

log = logging.getLogger(__name__)

PANEL = "panel"
BACKTEST = "backtest"
SIMULATION = "simulation"


def step_download(ctx: RunContext) -> pd.DataFrame:
    """Fetch the raw data (or generate the synthetic sample) and cache it as a frame."""
    ctx.ensure_dirs()
    if ctx.sample:
        if frame_exists(ctx.raw_dir, RAW_FRAME):
            return read_frame(ctx.raw_dir, RAW_FRAME)
        from .data import normalise_columns

        sample_cfg = ctx.cfg["sample"]
        raw = normalise_columns(generate_transactions(int(sample_cfg["n_skus"]), int(sample_cfg["seed"])))
        write_frame(raw, ctx.raw_dir, RAW_FRAME)
        log.info("Generated %d synthetic transaction lines", len(raw))
        return raw
    d = ctx.cfg["data"]
    return load_or_convert(ctx.raw_dir, d["url"], d["zip_name"], d["xlsx_name"], d.get("sheets"))


def load_panel(ctx: RunContext) -> tuple[Panel, pd.DataFrame, dict]:
    meta = read_json(ctx.processed_dir / "prepare_meta.json")
    weeks = pd.DatetimeIndex(pd.to_datetime(meta["weeks"]))
    sku_info = pd.read_csv(ctx.processed_dir / "skus.csv", dtype={"sku": str})
    panel = Panel.from_long(read_frame(ctx.processed_dir, PANEL), weeks).subset(sku_info["sku"].to_numpy())
    return panel, sku_info, meta


def step_prepare(ctx: RunContext) -> dict:
    """Clean, build the weekly panel, select SKUs and classify them."""
    ctx.ensure_dirs()
    raw = step_download(ctx)
    sales, stats = clean_transactions(raw, ctx.cfg["cleaning"])
    long = build_weekly_panel(sales, ctx.cfg["panel"])
    full = Panel.from_long(long)
    bt = ctx.cfg["backtest"]
    origins = origin_indices(full.n_weeks, int(bt["horizon"]), int(bt["n_origins"]), int(bt.get("origin_step", 1)))
    cutoff = origins[0]
    chosen = select_skus(full, cutoff, ctx.cfg["panel"])
    if chosen.empty:
        raise ValueError("No SKU passed the history filters; relax panel.min_history_weeks / min_nonzero_weeks")
    panel = full.subset(chosen["sku"].to_numpy())

    c = ctx.cfg["classification"]
    labels = [classify_series(panel.units[i, : cutoff + 1], c["adi_threshold"], c["cv2_threshold"])
              for i in range(panel.n_skus)]
    descriptions = (
        sales.groupby("stock_code")["description"].agg(lambda s: s.dropna().mode().iloc[0] if s.notna().any() else "")
    )
    info = chosen.assign(
        cls=[lab[0] for lab in labels],
        adi=[lab[1] for lab in labels],
        cv2=[lab[2] for lab in labels],
        median_price=median_price(panel, cutoff),
        first_week=[panel.weeks[int(np.argmax(~np.isnan(panel.units[i])))].date() for i in range(panel.n_skus)],
        description=descriptions.reindex(chosen["sku"]).fillna("").to_numpy(),
    )
    write_frame(panel.to_long(), ctx.processed_dir, PANEL)
    info.to_csv(ctx.processed_dir / "skus.csv", index=False)
    meta = {
        "cleaning": stats,
        "weeks": [str(w.date()) for w in full.weeks],
        "n_weeks": full.n_weeks,
        "first_week": str(full.weeks[0].date()),
        "last_week": str(full.weeks[-1].date()),
        "skus_in_data": int(full.n_skus),
        "skus_selected": int(panel.n_skus),
        "classification_cutoff": str(full.weeks[cutoff].date()),
        "class_counts": info["cls"].value_counts().to_dict(),
        "units_selected_share": float(np.nansum(panel.units) / np.nansum(full.units)),
    }
    write_json(meta, ctx.processed_dir / "prepare_meta.json")
    log.info("Panel: %d SKUs x %d weeks (%s to %s); classes %s", panel.n_skus, full.n_weeks, meta["first_week"],
             meta["last_week"], meta["class_counts"])
    return meta


def step_backtest(ctx: RunContext) -> pd.DataFrame:
    """Rolling-origin backtest of all models plus the per-class selector."""
    panel, sku_info, _ = load_panel(ctx)
    classes = sku_info.set_index("sku").loc[panel.skus, "cls"].to_numpy()
    started = time.time()
    bt = run_backtest(panel, classes, ctx.cfg)
    sel_cfg = ctx.cfg.get("selector", {})
    choice = choose_by_class(bt, sel_cfg.get("metric", "wape"))
    bt = add_selector(bt, choice, sel_cfg.get("name", "best_by_class"))
    write_frame(bt, ctx.processed_dir, BACKTEST)
    write_json({"choice": choice, "seconds": round(time.time() - started, 1)}, ctx.processed_dir / "selector.json")
    log.info("Backtest finished in %.1fs, %d forecast rows", time.time() - started, len(bt))
    return bt


def step_simulate(ctx: RunContext) -> pd.DataFrame:
    """Inventory simulation for each method and target service level."""
    panel, sku_info, _ = load_panel(ctx)
    bt = read_frame(ctx.processed_dir, BACKTEST)
    results = run_simulation(bt, panel, sku_info, ctx.cfg)
    write_frame(results, ctx.processed_dir, SIMULATION)
    log.info("Simulation finished: %d rows", len(results))
    return results


def step_report(ctx: RunContext) -> dict:
    from .report import build_report

    return build_report(ctx)


def run_all(ctx: RunContext) -> dict:
    started = time.time()
    step_prepare(ctx)
    step_backtest(ctx)
    step_simulate(ctx)
    out = step_report(ctx)
    log.info("Pipeline finished in %.1f minutes", (time.time() - started) / 60)
    return out
