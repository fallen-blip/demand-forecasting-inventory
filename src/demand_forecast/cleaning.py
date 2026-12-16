"""Cleaning rules for the transaction lines.

The rules, in order:

1. Drop lines with a missing stock code, date, quantity or price.
2. Upper-case and strip stock codes, so ``85123a`` and ``85123A`` are one SKU.
3. Drop stock codes that are not merchandise: codes in ``excluded_codes``, codes
   starting with one of ``excluded_prefixes`` (gift vouchers, tests) and, when
   ``require_digit`` is on, codes without a single digit (POST, DOT, M, AMAZONFEE and
   similar fee or service codes). Real product codes in this dataset always contain digits.
4. Keep only normal invoices (starting with a digit) and cancellations (starting
   with ``C``). Bad debt adjustments (``A...``) are dropped.
5. Sales lines are normal invoices with a positive quantity and a price above
   ``min_price``. Negative quantities on normal invoices are stock write-offs, not demand.
6. Cancellations are netted against the purchase they cancel: each cancellation
   line is matched to the most recent earlier purchase line of the same customer and
   stock code, and the cancelled quantity is subtracted from that line (floored at
   zero). This puts the correction in the week of the original order instead of the
   week of the cancellation. Cancellations with no customer ID or no earlier matching
   purchase in the data are dropped.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

_DIGIT = re.compile(r"\d")


def is_product_code(
    code: str, excluded_codes: set[str], excluded_prefixes: tuple[str, ...], require_digit: bool
) -> bool:
    """True when a (normalised, upper-case) stock code looks like merchandise."""
    if not code or code in excluded_codes:
        return False
    if excluded_prefixes and code.startswith(excluded_prefixes):
        return False
    if require_digit and not _DIGIT.search(code):
        return False
    return True


def product_mask(codes: pd.Series, cfg: dict[str, Any]) -> pd.Series:
    excluded = {c.strip().upper() for c in cfg.get("excluded_codes", [])}
    prefixes = tuple(p.strip().upper() for p in cfg.get("excluded_prefixes", []))
    require_digit = bool(cfg.get("require_digit", True))
    unique = pd.Series(codes.unique())
    keep = {c: is_product_code(c, excluded, prefixes, require_digit) for c in unique}
    return codes.map(keep).astype(bool)


def net_cancellations(sales: pd.DataFrame, cancels: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Subtract cancelled quantities from the purchase lines they refer to.

    ``sales`` and ``cancels`` both need ``invoice_date``, ``customer_id``,
    ``stock_code`` and ``quantity`` (positive in ``cancels``). Returns the sales
    frame with ``quantity`` reduced and lines netted to zero removed, plus counts.
    """
    sales = sales.reset_index(drop=True).copy()
    sales["_row"] = np.arange(len(sales))
    stats = {"cancel_lines": float(len(cancels)), "cancel_units": float(cancels["quantity"].sum())}
    usable = cancels.dropna(subset=["customer_id"])
    known = sales.dropna(subset=["customer_id"])
    if usable.empty or known.empty:
        stats.update(matched_units=0.0, unmatched_units=stats["cancel_units"])
        return sales.drop(columns="_row"), stats

    left = usable[["invoice_date", "customer_id", "stock_code", "quantity"]].sort_values("invoice_date")
    right = known[["invoice_date", "customer_id", "stock_code", "_row"]].sort_values("invoice_date")
    matched = pd.merge_asof(
        left,
        right,
        on="invoice_date",
        by=["customer_id", "stock_code"],
        direction="backward",
        allow_exact_matches=True,
    )
    hit = matched.dropna(subset=["_row"])
    to_remove = hit.groupby(hit["_row"].astype(int))["quantity"].sum()
    before = sales.loc[to_remove.index, "quantity"].to_numpy(dtype=float)
    after = np.maximum(before - to_remove.to_numpy(dtype=float), 0.0)
    sales.loc[to_remove.index, "quantity"] = after
    stats["matched_units"] = float((before - after).sum())
    stats["unmatched_units"] = stats["cancel_units"] - stats["matched_units"]
    sales = sales.loc[sales["quantity"] > 0].drop(columns="_row").reset_index(drop=True)
    return sales, stats


def clean_transactions(raw: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply the cleaning rules and return sales lines with ``revenue`` plus a stats dict."""
    stats: dict[str, Any] = {"raw_rows": int(len(raw))}
    df = raw.dropna(subset=["stock_code", "invoice_date", "quantity", "price"]).copy()
    df["stock_code"] = df["stock_code"].astype(str).str.strip().str.upper()
    df["invoice"] = df["invoice"].astype(str).str.strip().str.upper()
    stats["rows_missing_fields"] = int(len(raw) - len(df))

    is_product = product_mask(df["stock_code"], cfg)
    stats["rows_non_product"] = int((~is_product).sum())
    stats["non_product_codes"] = sorted(df.loc[~is_product, "stock_code"].unique().tolist())[:50]
    df = df.loc[is_product]

    is_cancel = df["invoice"].str.startswith("C")
    is_normal = df["invoice"].str.match(r"^\d")
    stats["rows_other_invoice_types"] = int((~is_cancel & ~is_normal).sum())

    min_price = float(cfg.get("min_price", 0.0))
    sales = df.loc[is_normal & (df["quantity"] > 0) & (df["price"] > min_price)].copy()
    valid_line = (df["quantity"] > 0) & (df["price"] > min_price)
    stats["rows_dropped_bad_qty_or_price"] = int((is_normal & ~valid_line).sum())

    cancels = df.loc[is_cancel & (df["quantity"] < 0)].copy()
    cancels["quantity"] = -cancels["quantity"]
    sales, cstats = net_cancellations(sales, cancels)
    stats.update(cstats)

    sales["revenue"] = sales["quantity"] * sales["price"]
    stats["clean_rows"] = int(len(sales))
    stats["clean_units"] = float(sales["quantity"].sum())
    stats["clean_skus"] = int(sales["stock_code"].nunique())
    log.info(
        "Cleaning kept %d of %d rows; %.0f of %.0f cancelled units matched to purchases",
        stats["clean_rows"], stats["raw_rows"], stats["matched_units"], stats["cancel_units"],
    )
    return sales.reset_index(drop=True), stats
