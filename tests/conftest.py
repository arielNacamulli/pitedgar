"""Shared test setup: an edgar stub, and real companyfacts excerpts as fixtures.

Inject a lightweight edgar stub before any test imports pitedgar.mapping:
edgartools >=5 performs a network download at import time, which hangs
test collection in environments without network access or when the SEC
endpoint is slow. By placing a stub in sys.modules first, the real
edgar package is never imported during the test suite.
"""

import json
import sys
from types import ModuleType
from unittest.mock import MagicMock

import pytest

# Only install the stub if edgar hasn't already been imported (e.g. in
# an integration test environment where the real library is needed).
if "edgar" not in sys.modules:
    _edgar_stub = ModuleType("edgar")
    _edgar_stub.set_identity = MagicMock()
    _edgar_stub.Company = MagicMock()
    sys.modules["edgar"] = _edgar_stub


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "adversarial: regression tests for adversarial-review findings (see #38).",
    )


# --- MSFT fiscal 2014 (July 2013 - June 2014), an excerpt of SEC companyfacts -------------
#
# CIK 0000789019, values as filed. Before about 2021 many 10-Ks tagged both the fiscal year
# and its fourth quarter, so one filing carries two facts ending 2014-06-30 (issue #44).
# Fields the parser ignores (fy, fp, frame) are left out.

_MSFT_CIK = "0000789019"
_K2014 = ("0001193125-14-289961", "10-K", "2014-07-31")
_K2015 = ("0001193125-15-272806", "10-K", "2015-07-31")
_K2016 = ("0001193125-16-662209", "10-K", "2016-07-28")

# (start, end, val, (accn, form, filed))
_MSFT_NET_INCOME = [
    ("2013-07-01", "2013-09-30", 5_244_000_000, ("0001193125-13-409855", "10-Q", "2013-10-24")),
    ("2013-07-01", "2013-12-31", 11_802_000_000, ("0001193125-14-018634", "10-Q", "2014-01-23")),
    ("2013-10-01", "2013-12-31", 6_558_000_000, ("0001193125-14-018634", "10-Q", "2014-01-23")),
    ("2013-07-01", "2014-03-31", 17_462_000_000, ("0001193125-14-157088", "10-Q", "2014-04-24")),
    ("2014-01-01", "2014-03-31", 5_660_000_000, ("0001193125-14-157088", "10-Q", "2014-04-24")),
    ("2013-07-01", "2014-06-30", 22_074_000_000, _K2014),  # the fiscal year
    ("2013-07-01", "2014-06-30", 22_074_000_000, _K2015),  # comparative, unchanged
    ("2013-07-01", "2014-06-30", 22_074_000_000, _K2016),  # comparative, unchanged
    ("2014-04-01", "2014-06-30", 4_612_000_000, _K2014),  # its fourth quarter
    ("2014-04-01", "2014-06-30", 4_612_000_000, _K2015),  # comparative, unchanged
]

_MSFT_SALES_REVENUE_NET = [
    ("2013-07-01", "2014-06-30", 86_833_000_000, _K2014),
    ("2013-07-01", "2014-06-30", 86_833_000_000, _K2015),
    ("2013-07-01", "2014-06-30", 86_833_000_000, _K2016),
    ("2014-04-01", "2014-06-30", 23_382_000_000, _K2014),
    ("2014-04-01", "2014-06-30", 23_382_000_000, _K2015),
]


def _entries(facts: list[tuple]) -> list[dict]:
    """companyfacts unit entries from ``(start, end, val, (accn, form, filed))`` tuples."""
    return [
        {"start": start, "end": end, "val": val, "accn": accn, "form": form, "filed": filed}
        for start, end, val, (accn, form, filed) in facts
    ]


@pytest.fixture
def msft_fy2014(tmp_path):
    """A companyfacts directory holding the MSFT excerpt as ``CIK0000789019.json``."""
    facts = {
        "cik": 789019,
        "entityName": "MICROSOFT CORPORATION",
        "facts": {
            "us-gaap": {
                "NetIncomeLoss": {"units": {"USD": _entries(_MSFT_NET_INCOME)}},
                "SalesRevenueNet": {"units": {"USD": _entries(_MSFT_SALES_REVENUE_NET)}},
            }
        },
    }
    (tmp_path / f"CIK{_MSFT_CIK}.json").write_text(json.dumps(facts), encoding="utf-8")
    return tmp_path


# --- AAPL fiscal 2023 (Sept 2022 - Sept 2023), per-share amounts as filed (#49) -------------
#
# CIK 0000320193. companyfacts files per-share amounts under the unit "USD/shares". Each 10-K
# repeats the prior year as a comparative; the Q3 10-Q tags the quarter and the nine months.

AAPL_CIK = "0000320193"
_AAPL_K2022 = ("0000320193-22-000108", "10-K", "2022-10-28")
_AAPL_Q3_2023 = ("0000320193-23-000077", "10-Q", "2023-08-04")
_AAPL_K2023 = ("0000320193-23-000106", "10-K", "2023-11-03")
_AAPL_K2024 = ("0000320193-24-000123", "10-K", "2024-11-01")


def _aapl_per_share(fy2022: float, nine_months: float, q3: float, fy2023: float) -> list[tuple]:
    return [
        ("2021-09-26", "2022-09-24", fy2022, _AAPL_K2022),
        ("2021-09-26", "2022-09-24", fy2022, _AAPL_K2023),  # comparative, unchanged
        ("2022-09-25", "2023-07-01", nine_months, _AAPL_Q3_2023),
        ("2023-04-02", "2023-07-01", q3, _AAPL_Q3_2023),
        ("2022-09-25", "2023-09-30", fy2023, _AAPL_K2023),
        ("2022-09-25", "2023-09-30", fy2023, _AAPL_K2024),  # comparative, unchanged
    ]


@pytest.fixture
def aapl_fy2023(tmp_path):
    """A companyfacts directory holding the AAPL excerpt as ``CIK0000320193.json``."""
    facts = {
        "cik": 320193,
        "entityName": "Apple Inc.",
        "facts": {
            "us-gaap": {
                "EarningsPerShareBasic": {
                    "units": {"USD/shares": _entries(_aapl_per_share(6.15, 4.69, 1.27, 6.16))}
                },
                "EarningsPerShareDiluted": {
                    "units": {"USD/shares": _entries(_aapl_per_share(6.11, 4.67, 1.26, 6.13))}
                },
                "CommonStockDividendsPerShareDeclared": {
                    "units": {"USD/shares": _entries(_aapl_per_share(0.90, 0.70, 0.24, 0.94))}
                },
                "NetIncomeLoss": {
                    "units": {"USD": _entries([("2022-09-25", "2023-09-30", 96_995_000_000, _AAPL_K2023)])}
                },
            }
        },
    }
    (tmp_path / f"CIK{AAPL_CIK}.json").write_text(json.dumps(facts), encoding="utf-8")
    return tmp_path
