import pandas as pd
import pytest

from demand_forecast.cleaning import clean_transactions, is_product_code, net_cancellations
from demand_forecast.data import combine_sheets, normalise_columns

EXCLUDED = {"POST", "DOT", "M", "BANK CHARGES", "AMAZONFEE", "ADJUST", "ADJUST2", "D", "C2", "PADS", "TEST001",
            "TEST002", "S", "B", "CRUK"}
PREFIXES = ("GIFT_", "TEST", "ADJUST")


@pytest.mark.parametrize(
    "code, expected",
    [
        ("85123A", True), ("22423", True), ("84029E", True), ("POST", False), ("DOT", False), ("M", False),
        ("BANK CHARGES", False), ("AMAZONFEE", False), ("C2", False), ("ADJUST2", False), ("TEST001", False),
        ("GIFT_0001_20", False), ("PADS", False), ("CRUK", False), ("SAMPLES", False), ("", False),
    ],
)
def test_product_code_rules(code, expected):
    assert is_product_code(code, EXCLUDED, PREFIXES, require_digit=True) is expected


def _raw(rows):
    return pd.DataFrame(rows, columns=["invoice", "stock_code", "description", "quantity", "invoice_date", "price",
                                       "customer_id", "country"]).assign(
        invoice_date=lambda d: pd.to_datetime(d["invoice_date"]))


def test_cancellation_is_netted_against_the_latest_earlier_purchase(cfg):
    raw = _raw([
        ["500001", "11111", "a", 10, "2010-03-01 10:00", 1.0, "1", "UK"],
        ["500002", "11111", "a", 6, "2010-03-08 10:00", 1.0, "1", "UK"],
        ["C500003", "11111", "a", -4, "2010-03-10 10:00", 1.0, "1", "UK"],
        ["500004", "11111", "a", 5, "2010-03-09 10:00", 1.0, "2", "UK"],  # other customer, untouched
    ])
    sales, stats = clean_transactions(raw, cfg["cleaning"])
    by_invoice = sales.set_index("invoice")["quantity"]
    assert by_invoice["500001"] == 10
    assert by_invoice["500002"] == 2  # 6 - 4, the most recent purchase of customer 1
    assert by_invoice["500004"] == 5
    assert stats["matched_units"] == 4
    assert "C500003" not in by_invoice.index


def test_full_cancellation_removes_the_line_and_excess_is_not_carried(cfg):
    raw = _raw([
        ["500001", "11111", "a", 3, "2010-03-01 10:00", 1.0, "1", "UK"],
        ["C500002", "11111", "a", -5, "2010-03-02 10:00", 1.0, "1", "UK"],
    ])
    sales, stats = clean_transactions(raw, cfg["cleaning"])
    assert sales.empty
    assert stats["matched_units"] == 3
    assert stats["unmatched_units"] == 2


def test_unmatched_and_anonymous_cancellations_are_dropped():
    sales = pd.DataFrame({"invoice_date": pd.to_datetime(["2010-03-05"]), "customer_id": ["1"],
                          "stock_code": ["11111"], "quantity": [10.0], "price": [1.0]})
    cancels = pd.DataFrame({"invoice_date": pd.to_datetime(["2010-03-01", "2010-03-06", "2010-03-06"]),
                            "customer_id": ["1", None, "9"], "stock_code": ["11111"] * 3, "quantity": [2.0, 3.0, 4.0]})
    out, stats = net_cancellations(sales, cancels)
    # the first cancellation is dated before the purchase, the others have no customer or no purchase
    assert out["quantity"].tolist() == [10.0]
    assert stats["matched_units"] == 0


def test_bad_lines_and_non_products_are_removed(cfg):
    raw = _raw([
        ["500001", "11111", "a", 4, "2010-03-01 10:00", 1.0, "1", "UK"],
        ["500002", "11111", "a", 4, "2010-03-01 10:00", 0.0, "1", "UK"],     # zero price
        ["500003", "11111", "damaged", -7, "2010-03-01 10:00", 0.0, None, "UK"],  # write-off
        ["A500004", "B", "Adjust bad debt", 1, "2010-03-01 10:00", 50.0, None, "UK"],
        ["500005", "POST", "postage", 1, "2010-03-01 10:00", 18.0, "1", "UK"],
        ["500006", "gift_0001_20", "voucher", 1, "2010-03-01 10:00", 20.0, "1", "UK"],
        ["500007", " 11111 ", "a", 2, "2010-03-02 10:00", 1.5, None, "UK"],  # padded code, no customer
    ])
    sales, stats = clean_transactions(raw, cfg["cleaning"])
    assert sorted(sales["invoice"]) == ["500001", "500007"]
    assert set(sales["stock_code"]) == {"11111"}
    assert sales["revenue"].sum() == pytest.approx(4 * 1.0 + 2 * 1.5)
    assert stats["rows_non_product"] == 3


def test_normalise_columns_accepts_old_headers_and_numeric_codes():
    df = pd.DataFrame({"InvoiceNo": [536365], "StockCode": [85123.0], "Description": ["x"], "Quantity": [6],
                       "InvoiceDate": ["2010-12-01 08:26"], "UnitPrice": [2.55], "CustomerID": [17850.0],
                       "Country": ["United Kingdom"]})
    out = normalise_columns(df)
    assert list(out.columns)[:3] == ["invoice", "stock_code", "description"]
    assert out.loc[0, "stock_code"] == "85123"
    assert out.loc[0, "customer_id"] == "17850"
    assert out.loc[0, "invoice"] == "536365"


def test_combine_sheets_drops_invoices_present_in_both():
    a = pd.DataFrame({"invoice": ["1", "2", "3"], "quantity": [1, 2, 3]})
    b = pd.DataFrame({"invoice": ["3", "4"], "quantity": [3, 4]})
    out = combine_sheets([a, b])
    assert sorted(out["invoice"]) == ["1", "2", "3", "4"]
    assert out["quantity"].sum() == 10
