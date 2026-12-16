"""Static PNG charts for the report (matplotlib, Agg backend)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
CLASS_ORDER = ["smooth", "erratic", "intermittent", "lumpy"]


def _style(ax: plt.Axes) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.xaxis.label.set_color(TEXT_2)
    ax.yaxis.label.set_color(TEXT_2)
    ax.title.set_color(TEXT)


def class_scatter(info: pd.DataFrame, adi_t: float, cv2_t: float, path: Path) -> None:
    """ADI against CV squared, one dot per SKU, with the class boundaries."""
    fig, ax = plt.subplots(figsize=(7, 5), dpi=130)
    adi = info["adi"].clip(upper=20)
    ax.scatter(adi, info["cv2"], s=18, color=PALETTE[0], alpha=0.6, edgecolors="white", linewidths=0.5)
    ax.axvline(adi_t, color=TEXT_2, linewidth=1, linestyle="--")
    ax.axhline(cv2_t, color=TEXT_2, linewidth=1, linestyle="--")
    ax.set_xscale("log")
    ax.set_xlabel("ADI, average weeks between demand (log scale)")
    ax.set_ylabel("CV squared of demand size")
    counts = info["cls"].value_counts()
    xmax, ymax = max(adi.max(), adi_t * 2), max(info["cv2"].max(), cv2_t * 2) * 1.05
    spots = {"smooth": (1.0, cv2_t * 0.95, "top"), "erratic": (1.0, ymax * 0.98, "top"),
             "intermittent": (adi_t * 1.04, cv2_t * 0.95, "top"), "lumpy": (adi_t * 1.04, ymax * 0.98, "top")}
    for cls, (x, y, va) in spots.items():
        ax.text(x, y, f"  {cls} ({counts.get(cls, 0)})", color=TEXT, fontsize=9, va=va)
    ticks = [t for t in (1, adi_t, 2, 3, 5, 10, 20) if t <= xmax * 1.1]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(0.95, xmax * 1.1)
    ax.set_ylim(0, ymax)
    ax.set_title("Demand classes of the modelled SKUs (Syntetos-Boylan)", fontsize=11, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def wape_by_class(table: pd.DataFrame, highlight: str, path: Path) -> None:
    """Small multiples: WAPE per model, one panel per class; the selector is highlighted."""
    classes = [c for c in CLASS_ORDER if c in set(table["cls"])]
    fig, axes = plt.subplots(1, len(classes), figsize=(3.2 * len(classes), 4.2), dpi=130, sharey=False)
    axes = np.atleast_1d(axes)
    for ax, cls in zip(axes, classes, strict=True):
        d = table.loc[table["cls"] == cls].sort_values("wape", ascending=False)
        colors = [PALETTE[1] if m == highlight else PALETTE[0] for m in d["model"]]
        ax.barh(d["model"], d["wape"], color=colors, height=0.6, edgecolor="white", linewidth=1)
        for y, v in enumerate(d["wape"]):
            ax.text(v, y, f" {v:.2f}", va="center", fontsize=8, color=TEXT_2)
        ax.set_title(f"{cls} ({int(d['n_skus'].max())} SKUs)", fontsize=10, loc="left")
        ax.set_xlim(0, d["wape"].max() * 1.25)
        ax.set_xlabel("WAPE")
        _style(ax)
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"Forecast error by demand class, evaluation origins (orange = {highlight})", fontsize=11,
                 x=0.01, ha="left", color=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def service_frontier(summary: pd.DataFrame, methods: list[str], path: Path) -> None:
    """Average inventory value against achieved fill rate, one line per method across service levels."""
    fig, ax = plt.subplots(figsize=(7.5, 5), dpi=130)
    for idx, method in enumerate(methods):
        d = summary.loc[summary["method"] == method].sort_values("service_level")
        if d.empty:
            continue
        ax.plot(d["avg_inventory_value"], d["fill_rate"] * 100, color=PALETTE[idx % len(PALETTE)], linewidth=2,
                marker="o", markersize=5, markeredgecolor="white", markeredgewidth=1, label=method)
    ax.set_xlabel("Average inventory on hand (value at median unit price)")
    ax.set_ylabel("Fill rate, % of units served from stock")
    ax.set_title("Inventory needed for each level of service", fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def example_forecasts(bt: pd.DataFrame, info: pd.DataFrame, methods: list[str], path: Path) -> None:
    """One SKU per class: weekly demand and the one-week-ahead forecasts in the evaluation period."""
    ev = bt.loc[(bt["phase"] == "evaluation") & (bt["h"] == 1)]
    picks = []
    for cls in CLASS_ORDER:
        cand = info.loc[info["cls"] == cls].sort_values("units_pre", ascending=False)
        if not cand.empty:
            picks.append((cls, cand["sku"].iloc[0]))
    if not picks:
        return
    fig, axes = plt.subplots(len(picks), 1, figsize=(8, 2.3 * len(picks)), dpi=130, sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (cls, sku) in zip(axes, picks, strict=True):
        d = ev.loc[ev["sku"] == sku]
        actual = d.drop_duplicates("target_week").sort_values("target_week")
        ax.plot(actual["target_week"], actual["actual"], color=TEXT_2, linewidth=1.5, label="actual")
        for idx, m in enumerate(methods):
            dm = d.loc[d["model"] == m].sort_values("target_week")
            ax.plot(dm["target_week"], dm["forecast"], color=PALETTE[idx], linewidth=2, label=m)
        ax.set_title(f"{sku} ({cls})", fontsize=10, loc="left")
        ax.set_ylabel("units / week")
        _style(ax)
    axes[0].legend(frameon=False, fontsize=8, ncol=len(methods) + 1, labelcolor=TEXT, loc="upper left")
    fig.suptitle("One-week-ahead forecasts against actual demand", fontsize=11, x=0.01, ha="left", color=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
