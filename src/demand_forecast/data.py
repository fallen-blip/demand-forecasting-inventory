"""Downloading the UCI Online Retail II file and loading it into a tidy frame."""

from __future__ import annotations

import logging
import shutil
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from .storage import frame_exists, read_frame, write_frame

log = logging.getLogger(__name__)

RAW_FRAME = "transactions_raw"

# Canonical column names used everywhere after loading.
COLUMNS = ["invoice", "stock_code", "description", "quantity", "invoice_date", "price", "customer_id", "country"]

# Accepted spellings (lower-cased, spaces and underscores removed) for each canonical column.
# Covers the Online Retail II headers and the older Online Retail (2011) headers.
_ALIASES = {
    "invoice": {"invoice", "invoiceno"},
    "stock_code": {"stockcode"},
    "description": {"description"},
    "quantity": {"quantity"},
    "invoice_date": {"invoicedate"},
    "price": {"price", "unitprice"},
    "customer_id": {"customerid"},
    "country": {"country"},
}


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename the source columns to the canonical snake_case names and fix their types.

    Stock codes and invoices are read as text. Excel stores numeric codes as
    numbers, so a trailing ``.0`` is stripped. Customer IDs become text too.
    """
    lookup = {}
    for col in df.columns:
        key = str(col).strip().lower().replace(" ", "").replace("_", "")
        for canonical, aliases in _ALIASES.items():
            if key in aliases:
                lookup[col] = canonical
    out = df.rename(columns=lookup)
    missing = [c for c in COLUMNS if c not in out.columns]
    if missing:
        raise ValueError(f"Input is missing expected columns {missing}; found {list(df.columns)}")
    out = out[COLUMNS].copy()
    for col in ("invoice", "stock_code"):
        out[col] = out[col].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    cust = out["customer_id"]
    out["customer_id"] = cust.where(cust.isna(), cust.astype(str).str.replace(r"\.0$", "", regex=True))
    out.loc[out["customer_id"].isin(["nan", "None", ""]), "customer_id"] = None
    out["description"] = out["description"].astype("string")
    out["quantity"] = pd.to_numeric(out["quantity"], errors="coerce")
    out["price"] = pd.to_numeric(out["price"], errors="coerce")
    out["invoice_date"] = pd.to_datetime(out["invoice_date"], errors="coerce")
    out["country"] = out["country"].astype("string")
    return out


def download(url: str, raw_dir: Path, zip_name: str, timeout: int = 120) -> Path:
    """Download the zip archive once; later calls reuse the cached file."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / zip_name
    if target.exists() and target.stat().st_size > 0:
        log.info("Using cached archive %s", target)
        return target
    log.info("Downloading %s", url)
    tmp = target.with_suffix(".part")
    request = urllib.request.Request(url, headers={"User-Agent": "demand-forecast-pipeline"})
    with urllib.request.urlopen(request, timeout=timeout) as resp, open(tmp, "wb") as fh:
        shutil.copyfileobj(resp, fh)
    tmp.rename(target)
    log.info("Saved %s (%.1f MB)", target, target.stat().st_size / 1e6)
    return target


def extract_xlsx(zip_path: Path, xlsx_name: str) -> Path:
    """Extract the workbook from the archive (matched by file name, case-insensitive)."""
    out = zip_path.parent / xlsx_name
    if out.exists():
        return out
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if Path(m).name.lower() == xlsx_name.lower()]
        if not members:
            members = [m for m in zf.namelist() if m.lower().endswith(".xlsx")]
        if not members:
            raise FileNotFoundError(f"No .xlsx file inside {zip_path}: {zf.namelist()}")
        with zf.open(members[0]) as src, open(out, "wb") as dst:
            shutil.copyfileobj(src, dst)
    return out


def read_workbook(xlsx_path: Path, sheets: list[str] | None = None) -> pd.DataFrame:
    """Read and stack the yearly sheets. This is slow (a few minutes), so the result is cached."""
    log.info("Reading %s (this takes a while)", xlsx_path)
    book = pd.read_excel(
        xlsx_path,
        sheet_name=sheets if sheets else None,
        dtype={"Invoice": str, "StockCode": str},
        engine="openpyxl",
    )
    frames = [normalise_columns(f) for f in (book.values() if isinstance(book, dict) else [book])]
    return combine_sheets(frames)


def combine_sheets(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Stack the yearly sheets without double counting.

    The yearly sheets can overlap at the boundary (early December 2010). An invoice
    number identifies one invoice, so when a later sheet contains an invoice that an
    earlier sheet also has, the earlier copy is dropped.
    """
    if not frames:
        raise ValueError("No sheets to combine")
    combined = frames[-1]
    for earlier in reversed(frames[:-1]):
        overlap = earlier["invoice"].isin(set(combined["invoice"]))
        if overlap.any():
            log.info("Dropping %d rows duplicated across sheets", int(overlap.sum()))
        combined = pd.concat([earlier.loc[~overlap], combined], ignore_index=True)
    return combined


def load_or_convert(raw_dir: Path, url: str, zip_name: str, xlsx_name: str, sheets: list[str]) -> pd.DataFrame:
    """Return the raw transactions, downloading and converting the workbook on first use."""
    if frame_exists(raw_dir, RAW_FRAME):
        return read_frame(raw_dir, RAW_FRAME)
    zip_path = download(url, raw_dir, zip_name)
    xlsx_path = extract_xlsx(zip_path, xlsx_name)
    df = read_workbook(xlsx_path, sheets)
    path = write_frame(df, raw_dir, RAW_FRAME)
    log.info("Cached %d raw rows to %s", len(df), path)
    return df
