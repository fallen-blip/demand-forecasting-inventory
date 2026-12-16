import json

import pandas as pd

from demand_forecast import pipeline
from demand_forecast.cleaning import clean_transactions
from demand_forecast.cli import build_parser
from demand_forecast.config import make_context
from demand_forecast.data import normalise_columns
from demand_forecast.synthetic import RAW_COLUMNS, generate_transactions


def test_synthetic_data_has_the_real_schema_and_quirks():
    raw = generate_transactions(n_skus=20, seed=1)
    assert list(raw.columns) == RAW_COLUMNS
    assert raw["Invoice"].str.startswith("C").any()
    assert raw["Invoice"].str.startswith("A").any()
    assert raw["StockCode"].isin(["POST", "DOT", "M", "AMAZONFEE"]).any()
    assert raw["Customer ID"].isna().any()
    assert (raw["Price"] == 0).any()
    # Saturdays are closed, like the real shop
    assert (pd.to_datetime(raw["InvoiceDate"]).dt.dayofweek != 5).all()


def test_synthetic_data_cleans_to_products_only(cfg):
    sales, stats = clean_transactions(normalise_columns(generate_transactions(20, 1)), cfg["cleaning"])
    assert sales["stock_code"].str.contains(r"\d").all()
    assert (sales["quantity"] > 0).all() and (sales["price"] > 0).all()
    assert stats["matched_units"] > 50000 * 0.99  # the big cancelled order is netted out


def test_sample_pipeline_end_to_end(small_cfg, tmp_path):
    ctx = make_context(small_cfg, sample=True, base_dir=tmp_path)
    assert ctx.results_dir.name == "results_sample"
    metrics = pipeline.run_all(ctx)

    for name in ("summary.md", "metrics.json", "service_frontier.png", "wape_by_class.png", "demand_classes.png",
                 "example_forecasts.png"):
        assert (ctx.results_dir / name).exists(), name
    assert not (tmp_path / "results").exists()  # the real results folder is never touched

    saved = json.loads((ctx.results_dir / "metrics.json").read_text())
    models = {row["model"] for row in saved["accuracy_overall"]}
    assert {"lightgbm", "tsb", "sba", "croston", "best_by_class"} <= models
    assert set(saved["selector_choice"]) <= {"smooth", "erratic", "intermittent", "lumpy"}
    for row in saved["inventory"]:
        assert 0.0 <= row["fill_rate"] <= 1.0
        assert row["avg_inventory_value"] >= 0
    # a higher target service level never needs less stock
    inv = pd.DataFrame(saved["inventory"]).sort_values(["method", "service_level"])
    assert (inv.groupby("method")["avg_on_hand_units"].diff().dropna() >= -1e-9).all()
    assert metrics["data"]["skus_selected"] == 20
    assert "Results summary" in (ctx.results_dir / "summary.md").read_text()


def test_cli_has_all_steps():
    parser = build_parser()
    for step in ("download", "prepare", "backtest", "simulate", "report", "run"):
        args = parser.parse_args([step, "--sample"])
        assert args.command == step and args.sample
