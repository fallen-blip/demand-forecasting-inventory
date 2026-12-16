"""Synthetic transactions with the same schema and quirks as Online Retail II.

Used by the tests and by ``dfi run --sample`` so the whole pipeline runs offline.
The generator produces:

* SKUs of all four demand classes (smooth, erratic, intermittent, lumpy), some
  launched part way through, some discontinued, with a peak before Christmas;
* no trading on Saturdays and a Christmas shutdown each year;
* cancellations (``C`` invoices) that refer to earlier purchases, including one very
  large order that is cancelled straight away, plus a few with no matching purchase;
* non-product lines (postage, fees, manual adjustments, gift vouchers, tests),
  zero-price lines, stock write-offs with negative quantity, bad debt adjustments;
* missing customer IDs and a lower-case stock code variant.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

START = pd.Timestamp("2009-12-01 08:00")
END = pd.Timestamp("2011-12-09 12:50")
RAW_COLUMNS = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]
NON_PRODUCT = ["POST", "DOT", "M", "BANK CHARGES", "AMAZONFEE", "ADJUST", "ADJUST2", "gift_0001_20", "TEST001",
               "C2", "D", "S", "CRUK", "PADS"]


def _trading_days(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    days = pd.date_range(start.normalize(), end.normalize(), freq="D")
    days = days[days.dayofweek != 5]  # closed on Saturdays
    closed = ((days.month == 12) & (days.day >= 23)) | ((days.month == 1) & (days.day <= 3))
    return days[~closed]


def _season(week_of_year: np.ndarray) -> np.ndarray:
    return 1.0 + 0.8 * np.exp(-(((week_of_year - 46) / 5.0) ** 2))


def generate_transactions(n_skus: int = 80, seed: int = 7) -> pd.DataFrame:
    """Return a raw transaction frame with the Online Retail II column names."""
    rng = np.random.default_rng(seed)
    days = _trading_days(START, END)
    day_week = days.to_period("W-SUN").start_time
    weeks = pd.DatetimeIndex(sorted(set(day_week)))
    days_by_week = {w: days[day_week == w] for w in weeks}
    season = _season(weeks.isocalendar().week.to_numpy(dtype=float))
    n_weeks = len(weeks)
    customers = np.arange(12346, 12346 + 300).astype(float)

    kinds = np.array(["smooth", "erratic", "intermittent", "lumpy"])[rng.choice(4, n_skus, p=[0.3, 0.2, 0.3, 0.2])]
    codes = [f"{20000 + 37 * i}" + ("" if i % 3 else "A") for i in range(n_skus)]
    lines: list[tuple] = []

    for code, kind in zip(codes, kinds, strict=True):
        base = rng.uniform(5, 60)
        price = round(float(rng.uniform(0.4, 9.0)), 2)
        start = int(rng.integers(0, 25)) if rng.random() < 0.3 else 0
        stop = n_weeks if rng.random() > 0.1 else int(rng.integers(n_weeks - 30, n_weeks - 5))
        for w in range(start, stop):
            wk_days = days_by_week[weeks[w]]
            if len(wk_days) == 0:
                continue
            level = base * season[w]
            if kind == "smooth":
                qty = rng.poisson(level)
            elif kind == "erratic":
                qty = int(level * rng.lognormal(-0.5, 1.0))
            elif kind == "intermittent":
                qty = int(rng.poisson(level / 3) + 1) if rng.random() < 0.3 else 0
            else:
                qty = int(level * rng.lognormal(0.0, 1.0) + 1) if rng.random() < 0.25 else 0
            if qty <= 0:
                continue
            n_lines = int(min(qty, rng.integers(1, 4)))
            split = rng.multinomial(qty - n_lines, np.ones(n_lines) / n_lines) + 1
            for q in split:
                day = wk_days[int(rng.integers(len(wk_days)))]
                when = day + pd.Timedelta(minutes=int(rng.integers(8 * 60, 18 * 60)))
                cust = customers[int(rng.integers(len(customers)))] if rng.random() > 0.15 else np.nan
                p = round(price * float(rng.uniform(0.95, 1.05)), 2)
                lines.append((code, f"ITEM {code}", int(q), when, p, cust))

    df = pd.DataFrame(lines, columns=["StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID"])
    df = df.sort_values("InvoiceDate").reset_index(drop=True)

    # A lower-case variant of one code (the real data has a few of these).
    variant = df.index[df["StockCode"] == codes[0]][:5]
    df.loc[variant, "StockCode"] = df.loc[variant, "StockCode"].str.lower()

    extra: list[dict] = []
    trading = days[(days > START) & (days < END - pd.Timedelta(days=14))]

    def any_time() -> pd.Timestamp:
        return trading[int(rng.integers(len(trading)))] + pd.Timedelta(hours=int(rng.integers(9, 17)))

    # Cancellations of earlier purchases (same customer and stock code, a few days later).
    known = df.dropna(subset=["Customer ID"])
    for _, row in known.sample(frac=0.03, random_state=seed).iterrows():
        extra.append({"kind": "C", "StockCode": row["StockCode"], "Description": row["Description"],
                      "Quantity": -int(rng.integers(1, row["Quantity"] + 1)),
                      "InvoiceDate": row["InvoiceDate"] + pd.Timedelta(days=int(rng.integers(0, 10))),
                      "Price": row["Price"], "Customer ID": row["Customer ID"]})
    # A very large order cancelled the same day.
    big_when = pd.Timestamp("2011-06-15 10:00")
    extra.append({"kind": "N", "StockCode": codes[1], "Description": f"ITEM {codes[1]}", "Quantity": 50000,
                  "InvoiceDate": big_when, "Price": 1.0, "Customer ID": 99999.0})
    extra.append({"kind": "C", "StockCode": codes[1], "Description": f"ITEM {codes[1]}", "Quantity": -50000,
                  "InvoiceDate": big_when + pd.Timedelta(minutes=5), "Price": 1.0, "Customer ID": 99999.0})
    # Cancellations with no earlier purchase in the data, and without a customer ID.
    for _ in range(10):
        extra.append({"kind": "C", "StockCode": codes[int(rng.integers(n_skus))], "Description": "x",
                      "Quantity": -3, "InvoiceDate": any_time(), "Price": 2.0, "Customer ID": 55555.0})
        extra.append({"kind": "C", "StockCode": codes[int(rng.integers(n_skus))], "Description": "x",
                      "Quantity": -2, "InvoiceDate": any_time(), "Price": 2.0, "Customer ID": np.nan})
    # Non-product lines, zero prices, write-offs and bad debt adjustments.
    for code in NON_PRODUCT:
        for _ in range(8):
            extra.append({"kind": "N", "StockCode": code, "Description": code, "Quantity": 1,
                          "InvoiceDate": any_time(), "Price": float(rng.uniform(1, 40)), "Customer ID": np.nan})
    for _ in range(15):
        code = codes[int(rng.integers(n_skus))]
        extra.append({"kind": "N", "StockCode": code, "Description": "?", "Quantity": 10,
                      "InvoiceDate": any_time(), "Price": 0.0, "Customer ID": np.nan})
        extra.append({"kind": "N", "StockCode": code, "Description": "damaged", "Quantity": -12,
                      "InvoiceDate": any_time(), "Price": 0.0, "Customer ID": np.nan})
    for _ in range(3):
        extra.append({"kind": "A", "StockCode": "B", "Description": "Adjust bad debt", "Quantity": 1,
                      "InvoiceDate": any_time(), "Price": 100.0, "Customer ID": np.nan})

    ext = pd.DataFrame(extra)
    saturday = ext["InvoiceDate"].dt.dayofweek == 5
    ext.loc[saturday, "InvoiceDate"] += pd.Timedelta(days=1)  # the shop is closed on Saturdays
    df["kind"] = "N"
    df = pd.concat([df, ext], ignore_index=True).sort_values("InvoiceDate", kind="stable").reset_index(drop=True)
    number = 489434 + np.arange(len(df))
    prefix = df["kind"].map({"N": "", "C": "C", "A": "A"})
    df["Invoice"] = prefix + pd.Series(number, index=df.index).astype(str)
    df["Country"] = np.where(rng.random(len(df)) < 0.9, "United Kingdom", "France")
    df["Customer ID"] = df["Customer ID"].astype(float)
    return df[RAW_COLUMNS]
