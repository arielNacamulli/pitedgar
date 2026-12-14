"""Tests for parser.py"""

import json

import pandas as pd
import pytest

from pitedgar.config import CONCEPT_ALIASES, DEFAULT_CONCEPTS, LOSSY_CONCEPT_ALIASES, PitEdgarConfig
from pitedgar.parser import parse_all, parse_company

SAMPLE_FACTS = {
    "facts": {
        "us-gaap": {
            "Revenues": {
                "units": {
                    "USD": [
                        {
                            "start": "2022-01-01",
                            "end": "2022-12-31",
                            "filed": "2023-02-01",
                            "val": 1000000,
                            "form": "10-K",
                            "accn": "A1",
                        },
                        {
                            "start": "2022-01-01",
                            "end": "2022-12-31",
                            "filed": "2023-03-15",
                            "val": 1050000,
                            "form": "10-K",
                            "accn": "A2",
                        },
                        # Q3 discreto (92 giorni) — deve essere preferito nel dedup
                        {
                            "start": "2022-07-01",
                            "end": "2022-09-30",
                            "filed": "2022-11-01",
                            "val": 300000,
                            "form": "10-Q",
                            "accn": "A3",
                        },
                        # Q3 YTD (272 giorni) — stesso end, deve essere scartato a favore del discreto
                        {
                            "start": "2022-01-01",
                            "end": "2022-09-30",
                            "filed": "2022-11-01",
                            "val": 900000,
                            "form": "10-Q",
                            "accn": "A4",
                        },
                    ]
                }
            },
            "EarningsPerShareBasic": {
                "units": {
                    "shares": [
                        {
                            "start": "2022-01-01",
                            "end": "2022-12-31",
                            "filed": "2023-02-01",
                            "val": 5.5,
                            "form": "10-K",
                            "accn": "B1",
                        },
                    ]
                }
            },
        }
    }
}


@pytest.fixture
def facts_dir(tmp_path):
    cik = "0000320193"
    json_path = tmp_path / f"CIK{cik}.json"
    json_path.write_text(json.dumps(SAMPLE_FACTS), encoding="utf-8")
    return tmp_path


def test_parse_company_returns_correct_columns(facts_dir):
    df = parse_company("0000320193", ["us-gaap:Revenues"], facts_dir, ["10-K", "10-Q"])
    assert set(df.columns) == {
        "cik",
        "concept",
        "start",
        "end",
        "duration_days",
        "filed",
        "val",
        "form",
        "accn",
        "scale_corrected",
        "alias_source",
    }


def test_parse_company_pit_deduplication(facts_dir):
    df = parse_company("0000320193", ["us-gaap:Revenues"], facts_dir, ["10-K", "10-Q"])
    revenues_annual = df[(df["concept"] == "us-gaap:Revenues") & (df["form"] == "10-K")]
    # Two entries for same end date but different filed dates — both preserved for PIT query layer.
    assert len(revenues_annual) == 2
    assert set(revenues_annual["accn"]) == {"A1", "A2"}


def test_parse_company_prefers_discrete_quarter_over_ytd(facts_dir):
    """Per lo stesso end date, il parser deve tenere il quarter discreto (90gg) e scartare il YTD."""
    df = parse_company("0000320193", ["us-gaap:Revenues"], facts_dir, ["10-Q"])
    q3 = df[df["end"] == "2022-09-30"]
    assert len(q3) == 1
    assert q3.iloc[0]["accn"] == "A3"  # discreto, non A4 (YTD)
    assert q3.iloc[0]["duration_days"] == 91


# --- an annual and a quarterly fact with the same end (#44) -----------------


def _facts_by_period(df: pd.DataFrame, end: str) -> list[tuple]:
    rows = df[df["end"] == pd.Timestamp(end)].sort_values(["filed", "duration_days"])
    return [
        (str(r.start.date()), int(r.duration_days), r.val, r.accn, str(r.filed.date()))
        for r in rows.itertuples()
    ]


def test_parse_company_keeps_annual_and_q4_from_the_same_10k(msft_fy2014):
    """MSFT's FY2014 10-K tags the fiscal year and its fourth quarter, both ending 2014-06-30.

    Both are facts of that filing, kept side by side and told apart by duration. The FY2015
    and FY2016 10-Ks repeat them unchanged as comparatives: each is dropped against the
    earlier fact of its own duration, so the annual is not first seen two years late.
    """
    df = parse_company("0000789019", ["us-gaap:NetIncomeLoss"], msft_fy2014, ["10-K", "10-Q"])

    assert _facts_by_period(df, "2014-06-30") == [
        ("2014-04-01", 90, 4_612_000_000, "0001193125-14-289961", "2014-07-31"),
        ("2013-07-01", 364, 22_074_000_000, "0001193125-14-289961", "2014-07-31"),
    ]


def test_parse_company_keeps_annual_and_q4_read_through_an_alias(msft_fy2014):
    """MSFT tagged revenue as SalesRevenueNet, an alias of us-gaap:Revenues: both durations stay."""
    df = parse_company("0000789019", ["us-gaap:Revenues"], msft_fy2014, ["10-K", "10-Q"])

    assert set(df["concept"]) == {"us-gaap:Revenues"}
    assert _facts_by_period(df, "2014-06-30") == [
        ("2014-04-01", 90, 23_382_000_000, "0001193125-14-289961", "2014-07-31"),
        ("2013-07-01", 364, 86_833_000_000, "0001193125-14-289961", "2014-07-31"),
    ]


def test_parse_company_still_prefers_discrete_quarter_over_ytd_in_real_10qs(msft_fy2014):
    """MSFT's 10-Qs tag the discrete quarter and the year-to-date figure; only the quarter stays."""
    df = parse_company("0000789019", ["us-gaap:NetIncomeLoss"], msft_fy2014, ["10-K", "10-Q"])

    assert _facts_by_period(df, "2013-12-31") == [
        ("2013-10-01", 91, 6_558_000_000, "0001193125-14-018634", "2014-01-23"),
    ]
    assert _facts_by_period(df, "2014-03-31") == [
        ("2014-01-01", 89, 5_660_000_000, "0001193125-14-157088", "2014-04-24"),
    ]


def test_parse_company_form_filter(facts_dir):
    df = parse_company("0000320193", ["us-gaap:Revenues"], facts_dir, ["10-K"])
    assert all(df["form"] == "10-K")


def test_parse_company_share_concept_uses_shares_units(facts_dir):
    df = parse_company("0000320193", ["us-gaap:EarningsPerShareBasic"], facts_dir, ["10-K"])
    assert len(df) == 1
    assert df.iloc[0]["val"] == pytest.approx(5.5)


def test_parse_company_concept_alias(tmp_path):
    """Companies that use the post-ASC 606 revenue tag should be stored under the canonical us-gaap:Revenues."""
    facts = {
        "facts": {
            "us-gaap": {
                "RevenueFromContractWithCustomerExcludingAssessedTax": {
                    "units": {
                        "USD": [
                            {
                                "start": "2023-01-01",
                                "end": "2023-12-31",
                                "filed": "2024-02-01",
                                "val": 500000000,
                                "form": "10-K",
                                "accn": "Z1",
                            },
                        ]
                    }
                }
            }
        }
    }
    cik = "0000000001"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(facts), encoding="utf-8")
    df = parse_company(cik, ["us-gaap:Revenues"], tmp_path, ["10-K"])
    assert len(df) == 1
    assert df.iloc[0]["concept"] == "us-gaap:Revenues"
    assert df.iloc[0]["val"] == pytest.approx(500_000_000)


def test_parse_company_scale_correction(tmp_path):
    """Filers that report USD values in thousands (max < $1M) are auto-corrected by 1000x
    when scale_correction='auto' and at least 2 distinct USD concepts are below threshold."""
    facts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            # Values in thousands: 500 reported → $500k after correction
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2023-02-01",
                                "val": 500,
                                "form": "10-K",
                                "accn": "S1",
                            },
                        ]
                    }
                },
                # Second USD concept below threshold — required for auto heuristic to fire.
                "Assets": {
                    "units": {
                        "USD": [
                            {
                                "end": "2022-12-31",
                                "filed": "2023-02-01",
                                "val": 800,
                                "form": "10-K",
                                "accn": "S1A",
                            },
                        ]
                    }
                },
            }
        }
    }
    cik = "0000000002"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(facts), encoding="utf-8")
    df = parse_company(
        cik,
        ["us-gaap:Revenues", "us-gaap:Assets"],
        tmp_path,
        ["10-K"],
        scale_correction="auto",
    )
    rev_row = df[df["concept"] == "us-gaap:Revenues"].iloc[0]
    assert rev_row["val"] == pytest.approx(500_000)


def test_parse_company_scale_correct_does_not_affect_shares(tmp_path):
    """Scale correction must not touch share/EPS concepts."""
    facts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2023-02-01",
                                "val": 400,
                                "form": "10-K",
                                "accn": "S2",
                            },
                        ]
                    }
                },
                "EarningsPerShareBasic": {
                    "units": {
                        "shares": [
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2023-02-01",
                                "val": 2.5,
                                "form": "10-K",
                                "accn": "S3",
                            },
                        ]
                    }
                },
            }
        }
    }
    cik = "0000000003"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(facts), encoding="utf-8")
    df = parse_company(cik, ["us-gaap:Revenues", "us-gaap:EarningsPerShareBasic"], tmp_path, ["10-K"])
    eps_row = df[df["concept"] == "us-gaap:EarningsPerShareBasic"].iloc[0]
    assert eps_row["val"] == pytest.approx(2.5)  # unchanged


def test_parse_company_scale_no_correction_above_threshold(tmp_path):
    """Values with max >= $1M must NOT be multiplied — they are already in dollars."""
    facts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2023-02-01",
                                "val": 1_500_000,
                                "form": "10-K",
                                "accn": "T1",
                            },
                        ]
                    }
                }
            }
        }
    }
    cik = "0000000004"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(facts), encoding="utf-8")
    df = parse_company(cik, ["us-gaap:Revenues"], tmp_path, ["10-K"])
    assert df.iloc[0]["val"] == pytest.approx(1_500_000)  # unchanged


def test_parse_company_canonical_wins_over_alias(tmp_path):
    """If a company reports both the canonical and alias tag, canonical takes priority
    and the result has exactly one row (no double-counting)."""
    facts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "start": "2023-01-01",
                                "end": "2023-12-31",
                                "filed": "2024-02-01",
                                "val": 800_000_000,
                                "form": "10-K",
                                "accn": "C1",
                            },
                        ]
                    }
                },
                "RevenueFromContractWithCustomerExcludingAssessedTax": {
                    "units": {
                        "USD": [
                            {
                                "start": "2023-01-01",
                                "end": "2023-12-31",
                                "filed": "2024-02-01",
                                "val": 900_000_000,
                                "form": "10-K",
                                "accn": "C2",
                            },
                        ]
                    }
                },
            }
        }
    }
    cik = "0000000005"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(facts), encoding="utf-8")
    df = parse_company(cik, ["us-gaap:Revenues"], tmp_path, ["10-K"])
    assert len(df) == 1
    # Canonical (Revenues) is tried first, so its value wins
    assert df.iloc[0]["val"] == pytest.approx(800_000_000)


def test_parse_company_restatements_preserve_filed_dates(tmp_path):
    """Both the original and restated filings for the same period must be retained
    with their exact filed dates intact."""
    facts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2023-02-01",
                                "val": 1_000_000_000,
                                "form": "10-K",
                                "accn": "R1",
                            },
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2023-04-15",
                                "val": 1_050_000_000,
                                "form": "10-K",
                                "accn": "R2",
                            },
                        ]
                    }
                }
            }
        }
    }
    cik = "0000000006"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(facts), encoding="utf-8")
    df = parse_company(cik, ["us-gaap:Revenues"], tmp_path, ["10-K"])
    assert len(df) == 2
    filed_dates = set(df["filed"].dt.strftime("%Y-%m-%d"))
    assert filed_dates == {"2023-02-01", "2023-04-15"}
    vals = set(df["val"])
    assert vals == {1_000_000_000.0, 1_050_000_000.0}


def test_parse_company_drops_unchanged_comparative_filings(tmp_path):
    """Later re-filings of the same unchanged value (comparative periods in
    subsequent 10-Ks) must be dropped to preserve PIT accuracy."""
    facts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            # Original FY2022 10-K (filed Feb 2023)
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2023-02-01",
                                "val": 1_000_000_000,
                                "form": "10-K",
                                "accn": "P1",
                            },
                            # Same period/value re-filed 2 years later as comparative in FY2024 10-K
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2025-02-01",
                                "val": 1_000_000_000,
                                "form": "10-K",
                                "accn": "P2",
                            },
                        ]
                    }
                }
            }
        }
    }
    cik = "0000000007"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(facts), encoding="utf-8")
    df = parse_company(cik, ["us-gaap:Revenues"], tmp_path, ["10-K"])
    # Only the earliest filing must survive — the later re-filing adds no new information
    assert len(df) == 1
    assert df.iloc[0]["filed"] == pd.Timestamp("2023-02-01")
    assert df.iloc[0]["accn"] == "P1"


def test_parse_company_restated_value_preserved_after_dedup(tmp_path):
    """A genuine restatement (changed value) must be kept even after cross-filing dedup."""
    facts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2023-02-01",
                                "val": 1_000_000_000,
                                "form": "10-K",
                                "accn": "R1",
                            },
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2023-04-01",
                                "val": 1_050_000_000,
                                "form": "10-K",
                                "accn": "R2",
                            },
                        ]
                    }
                }
            }
        }
    }
    cik = "0000000008"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(facts), encoding="utf-8")
    df = parse_company(cik, ["us-gaap:Revenues"], tmp_path, ["10-K"])
    assert len(df) == 2
    assert set(df["accn"]) == {"R1", "R2"}


def test_parse_company_sales_revenue_net_alias(tmp_path):
    """A filer that uses only the deprecated SalesRevenueNet tag (no us-gaap:Revenues)
    must still produce rows under the canonical us-gaap:Revenues concept."""
    facts = {
        "facts": {
            "us-gaap": {
                "SalesRevenueNet": {
                    "units": {
                        "USD": [
                            {
                                "start": "2017-01-01",
                                "end": "2017-12-31",
                                "filed": "2018-02-15",
                                "val": 250_000_000,
                                "form": "10-K",
                                "accn": "SRN1",
                            },
                        ]
                    }
                }
            }
        }
    }
    cik = "0000000010"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(facts), encoding="utf-8")
    df = parse_company(cik, ["us-gaap:Revenues"], tmp_path, ["10-K"])
    assert len(df) == 1
    assert df.iloc[0]["concept"] == "us-gaap:Revenues"
    assert df.iloc[0]["val"] == pytest.approx(250_000_000)


def test_parse_company_unions_canonical_and_alias_across_periods(tmp_path):
    """A filer may report disjoint periods under canonical and alias tags (e.g.
    pre-ASC 606 years under us-gaap:Revenues and post-ASC 606 years under
    us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax). The parser
    must union all rows — not stop at the first tag that has data."""
    facts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            # Period A — only reported under canonical
                            {
                                "start": "2016-01-01",
                                "end": "2016-12-31",
                                "filed": "2017-02-15",
                                "val": 200_000_000,
                                "form": "10-K",
                                "accn": "OLD1",
                            },
                        ]
                    }
                },
                "RevenueFromContractWithCustomerExcludingAssessedTax": {
                    "units": {
                        "USD": [
                            # Periods B, C, D — only reported under the post-ASC 606 alias
                            {
                                "start": "2018-01-01",
                                "end": "2018-12-31",
                                "filed": "2019-02-15",
                                "val": 300_000_000,
                                "form": "10-K",
                                "accn": "NEW1",
                            },
                            {
                                "start": "2019-01-01",
                                "end": "2019-12-31",
                                "filed": "2020-02-15",
                                "val": 400_000_000,
                                "form": "10-K",
                                "accn": "NEW2",
                            },
                            {
                                "start": "2020-01-01",
                                "end": "2020-12-31",
                                "filed": "2021-02-15",
                                "val": 500_000_000,
                                "form": "10-K",
                                "accn": "NEW3",
                            },
                        ]
                    }
                },
            }
        }
    }
    cik = "0000000020"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(facts), encoding="utf-8")
    df = parse_company(cik, ["us-gaap:Revenues"], tmp_path, ["10-K"])
    # 1 canonical + 3 alias = 4 rows, all stored under the canonical concept name.
    assert len(df) == 4
    assert set(df["concept"]) == {"us-gaap:Revenues"}
    assert set(df["accn"]) == {"OLD1", "NEW1", "NEW2", "NEW3"}
    assert set(df["val"]) == {200_000_000.0, 300_000_000.0, 400_000_000.0, 500_000_000.0}


def test_parse_company_canonical_wins_over_alias_same_period_different_value(tmp_path):
    """When canonical and alias both report the same (end, filed, form), the
    canonical value must win — no double-counting, canonical takes precedence."""
    facts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "start": "2023-01-01",
                                "end": "2023-12-31",
                                "filed": "2024-02-01",
                                "val": 1_000_000_000,
                                "form": "10-K",
                                "accn": "CANON",
                            },
                        ]
                    }
                },
                "RevenueFromContractWithCustomerExcludingAssessedTax": {
                    "units": {
                        "USD": [
                            # Same (end, filed, form) as the canonical row, different value
                            {
                                "start": "2023-01-01",
                                "end": "2023-12-31",
                                "filed": "2024-02-01",
                                "val": 1_200_000_000,
                                "form": "10-K",
                                "accn": "ALIAS",
                            },
                        ]
                    }
                },
            }
        }
    }
    cik = "0000000021"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(facts), encoding="utf-8")
    df = parse_company(cik, ["us-gaap:Revenues"], tmp_path, ["10-K"])
    assert len(df) == 1
    assert df.iloc[0]["val"] == pytest.approx(1_000_000_000)
    assert df.iloc[0]["accn"] == "CANON"


def test_parse_company_canonical_revenues_wins_over_sales_revenue_net(tmp_path):
    """When both us-gaap:Revenues and the deprecated SalesRevenueNet are present,
    the canonical Revenues value must win (no double-counting)."""
    facts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "start": "2017-01-01",
                                "end": "2017-12-31",
                                "filed": "2018-02-15",
                                "val": 700_000_000,
                                "form": "10-K",
                                "accn": "REV1",
                            },
                        ]
                    }
                },
                "SalesRevenueNet": {
                    "units": {
                        "USD": [
                            {
                                "start": "2017-01-01",
                                "end": "2017-12-31",
                                "filed": "2018-02-15",
                                "val": 250_000_000,
                                "form": "10-K",
                                "accn": "SRN1",
                            },
                        ]
                    }
                },
            }
        }
    }
    cik = "0000000011"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(facts), encoding="utf-8")
    df = parse_company(cik, ["us-gaap:Revenues"], tmp_path, ["10-K"])
    assert len(df) == 1
    assert df.iloc[0]["concept"] == "us-gaap:Revenues"
    # Canonical (Revenues) is tried first, so its value wins (no double-counting)
    assert df.iloc[0]["val"] == pytest.approx(700_000_000)


def test_parse_company_missing_file(tmp_path):
    df = parse_company("9999999999", ["us-gaap:Revenues"], tmp_path, ["10-K"])
    assert df.empty


def test_parse_company_none_concepts_extracts_non_default_concept(tmp_path):
    """concepts=None must pull in tags that are NOT part of the curated DEFAULT_CONCEPTS list."""
    obscure_concept = "us-gaap:GoodwillImpairmentLoss"
    assert obscure_concept not in DEFAULT_CONCEPTS  # guard against future curation changes
    facts = {
        "facts": {
            "us-gaap": {
                "GoodwillImpairmentLoss": {
                    "units": {
                        "USD": [
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2023-02-01",
                                "val": 25_000_000,
                                "form": "10-K",
                                "accn": "G1",
                            },
                        ]
                    }
                },
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2023-02-01",
                                "val": 800_000_000,
                                "form": "10-K",
                                "accn": "R1",
                            },
                        ]
                    }
                },
            }
        }
    }
    cik = "0000000100"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(facts), encoding="utf-8")

    df = parse_company(cik, None, tmp_path, ["10-K"])
    assert obscure_concept in set(df["concept"])
    assert "us-gaap:Revenues" in set(df["concept"])
    goodwill_row = df[df["concept"] == obscure_concept].iloc[0]
    assert goodwill_row["val"] == pytest.approx(25_000_000)


def test_parse_company_empty_concepts_behaves_like_none(tmp_path):
    """An empty concepts list must trigger the same "parse all" code path as None."""
    facts = {
        "facts": {
            "us-gaap": {
                "AccruedLiabilitiesCurrent": {
                    "units": {
                        "USD": [
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2023-02-01",
                                "val": 50_000_000,
                                "form": "10-K",
                                "accn": "AL1",
                            },
                        ]
                    }
                },
            }
        }
    }
    cik = "0000000101"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(facts), encoding="utf-8")

    df = parse_company(cik, [], tmp_path, ["10-K"])
    assert "us-gaap:AccruedLiabilitiesCurrent" in set(df["concept"])


def test_parse_company_none_canonicalizes_aliases(tmp_path):
    """When parsing all concepts, alias tags must still be stored under the canonical name."""
    facts = {
        "facts": {
            "us-gaap": {
                # Alias-only filer (post-ASC 606 revenue tag, no canonical Revenues)
                "RevenueFromContractWithCustomerExcludingAssessedTax": {
                    "units": {
                        "USD": [
                            {
                                "start": "2023-01-01",
                                "end": "2023-12-31",
                                "filed": "2024-02-01",
                                "val": 600_000_000,
                                "form": "10-K",
                                "accn": "AL1",
                            },
                        ]
                    }
                },
            }
        }
    }
    cik = "0000000102"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(facts), encoding="utf-8")

    df = parse_company(cik, None, tmp_path, ["10-K"])
    # Concept must appear as the canonical name, not the alias
    assert set(df["concept"]) == {"us-gaap:Revenues"}
    assert df.iloc[0]["val"] == pytest.approx(600_000_000)


def test_parse_company_none_skips_unknown_non_usd_non_shares(tmp_path):
    """Concepts reported only in foreign/exotic units must be silently skipped, not crash."""
    facts = {
        "facts": {
            "us-gaap": {
                "SomeForeignCurrencyConcept": {
                    "units": {
                        "EUR": [
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2023-02-01",
                                "val": 1_000_000,
                                "form": "10-K",
                                "accn": "F1",
                            },
                        ]
                    }
                },
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2023-02-01",
                                "val": 800_000_000,
                                "form": "10-K",
                                "accn": "R1",
                            },
                        ]
                    }
                },
            }
        }
    }
    cik = "0000000103"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(facts), encoding="utf-8")

    df = parse_company(cik, None, tmp_path, ["10-K"])
    # The EUR-only concept must NOT appear; Revenues must.
    assert "us-gaap:SomeForeignCurrencyConcept" not in set(df["concept"])
    assert "us-gaap:Revenues" in set(df["concept"])


def test_parse_all_default_config_parses_all_concepts(tmp_path):
    """A PitEdgarConfig with no explicit concepts should extract every us-gaap tag."""
    cik = "0000320193"
    facts_dir = tmp_path / "companyfacts"
    facts_dir.mkdir()
    facts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2023-02-01",
                                "val": 1_000_000_000,
                                "form": "10-K",
                                "accn": "X1",
                            },
                        ]
                    }
                },
                "GoodwillImpairmentLoss": {
                    "units": {
                        "USD": [
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2023-02-01",
                                "val": 25_000_000,
                                "form": "10-K",
                                "accn": "X2",
                            },
                        ]
                    }
                },
            }
        }
    }
    (facts_dir / f"CIK{cik}.json").write_text(json.dumps(facts), encoding="utf-8")

    config = PitEdgarConfig(
        edgar_identity="Test test@example.com",
        data_dir=tmp_path,
        facts_dir=facts_dir,
    )
    # Sanity check: the new default is "parse everything"
    assert config.concepts is None

    master = parse_all(config, pd.DataFrame({"cik": [cik]}, index=pd.Index(["AAPL"], name="ticker")))
    assert "us-gaap:GoodwillImpairmentLoss" in set(master["concept"])
    assert "us-gaap:Revenues" in set(master["concept"])


def test_parse_all(tmp_path):
    # Write fact for one company
    cik = "0000320193"
    facts_dir = tmp_path / "companyfacts"
    facts_dir.mkdir()
    (facts_dir / f"CIK{cik}.json").write_text(json.dumps(SAMPLE_FACTS), encoding="utf-8")

    config = PitEdgarConfig(
        edgar_identity="Test test@example.com",
        data_dir=tmp_path,
        facts_dir=facts_dir,
    )
    cik_map = pd.DataFrame({"cik": [cik]}, index=pd.Index(["AAPL"], name="ticker"))
    master = parse_all(config, cik_map)

    assert "ticker" in master.columns
    assert set(master["ticker"]) == {"AAPL"}
    assert (tmp_path / "pit_financials.parquet").exists()


def test_parse_all_skips_when_parquet_exists(tmp_path):
    """parse_all must return cached parquet without running the parse loop."""
    cik = "0000320193"
    facts_dir = tmp_path / "companyfacts"
    facts_dir.mkdir()
    (facts_dir / f"CIK{cik}.json").write_text(json.dumps(SAMPLE_FACTS), encoding="utf-8")

    config = PitEdgarConfig(
        edgar_identity="Test test@example.com",
        data_dir=tmp_path,
        facts_dir=facts_dir,
    )
    cik_map = pd.DataFrame({"cik": [cik]}, index=pd.Index(["AAPL"], name="ticker"))

    # First call: produces the parquet.
    first = parse_all(config, cik_map)

    # Second call (force=False): must return the cached file, not re-parse.
    # We verify by patching parse_company — it must NOT be called.
    from unittest.mock import patch

    with patch("pitedgar.parser.parse_company") as mock_pc:
        second = parse_all(config, cik_map, force=False)
        mock_pc.assert_not_called()

    assert list(second.columns) == list(first.columns)
    assert len(second) == len(first)


def test_parse_all_reparses_when_the_map_gains_a_ticker(tmp_path):
    """A cached master that lacks a requested ticker is not reused."""
    facts_dir = tmp_path / "companyfacts"
    facts_dir.mkdir()
    for cik in ("0000320193", "0000789019"):
        (facts_dir / f"CIK{cik}.json").write_text(json.dumps(SAMPLE_FACTS), encoding="utf-8")
    config = PitEdgarConfig(edgar_identity="Test test@example.com", data_dir=tmp_path)

    parse_all(
        config, pd.DataFrame({"cik": ["0000320193"]}, index=pd.Index(["AAPL"], name="ticker")), n_workers=1
    )
    grown = pd.DataFrame(
        {"cik": ["0000320193", "0000789019"]}, index=pd.Index(["AAPL", "MSFT"], name="ticker")
    )
    master = parse_all(config, grown, n_workers=1)

    assert set(master["ticker"]) == {"AAPL", "MSFT"}
    assert set(pd.read_parquet(tmp_path / "pit_financials.parquet")["ticker"]) == {"AAPL", "MSFT"}


def test_parse_all_reparses_when_the_concepts_change(tmp_path):
    cik = "0000320193"
    facts_dir = tmp_path / "companyfacts"
    facts_dir.mkdir()
    (facts_dir / f"CIK{cik}.json").write_text(json.dumps(SAMPLE_FACTS), encoding="utf-8")
    cik_map = pd.DataFrame({"cik": [cik]}, index=pd.Index(["AAPL"], name="ticker"))

    narrow = PitEdgarConfig(
        edgar_identity="Test test@example.com", data_dir=tmp_path, concepts=["us-gaap:EarningsPerShareBasic"]
    )
    assert set(parse_all(narrow, cik_map, n_workers=1)["concept"]) == {"us-gaap:EarningsPerShareBasic"}
    wide = PitEdgarConfig(edgar_identity="Test test@example.com", data_dir=tmp_path)
    assert "us-gaap:Revenues" in set(parse_all(wide, cik_map, n_workers=1)["concept"])


def test_parse_all_accepts_any_issuer_map_shape(tmp_path):
    """Ticker as a column and an unpadded integer CIK still find CIK0000320193.json."""
    facts_dir = tmp_path / "companyfacts"
    facts_dir.mkdir()
    (facts_dir / "CIK0000320193.json").write_text(json.dumps(SAMPLE_FACTS), encoding="utf-8")
    config = PitEdgarConfig(edgar_identity="Test test@example.com", data_dir=tmp_path)

    master = parse_all(config, pd.DataFrame({"ticker": ["AAPL"], "cik": [320193]}), n_workers=1)

    assert set(master["ticker"]) == {"AAPL"}
    assert set(master["cik"]) == {"0000320193"}


def test_parse_all_force_reparses(tmp_path):
    """force=True must re-run the parse loop even if parquet exists."""
    cik = "0000320193"
    facts_dir = tmp_path / "companyfacts"
    facts_dir.mkdir()
    (facts_dir / f"CIK{cik}.json").write_text(json.dumps(SAMPLE_FACTS), encoding="utf-8")

    config = PitEdgarConfig(
        edgar_identity="Test test@example.com",
        data_dir=tmp_path,
        facts_dir=facts_dir,
    )
    cik_map = pd.DataFrame({"cik": [cik]}, index=pd.Index(["AAPL"], name="ticker"))

    # Create the parquet first. Use n_workers=1 to keep mock-based assertions simple.
    parse_all(config, cik_map, n_workers=1)

    from unittest.mock import patch

    import pitedgar.parser as parser_mod

    with patch.object(parser_mod, "parse_company", wraps=parser_mod.parse_company) as mock_pc:
        parse_all(config, cik_map, force=True, n_workers=1)
        assert mock_pc.call_count >= 1


def test_parse_company_keeps_10ka_alongside_10k(tmp_path):
    """A 10-K/A amendment with a restated value for the same period_end as the
    original 10-K must be retained in the parquet so the query layer can pick
    the latest-filed value. This is the core invariant that makes including
    amendments in DEFAULT_FORMS safe — the parser does not collapse them."""
    facts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            # Original 10-K
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2023-02-01",
                                "val": 1_000_000_000,
                                "form": "10-K",
                                "accn": "ORIG",
                            },
                            # 10-K/A amendment with a restated value for the same period
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2023-09-15",
                                "val": 1_120_000_000,
                                "form": "10-K/A",
                                "accn": "AMEND",
                            },
                        ]
                    }
                }
            }
        }
    }
    cik = "0000000099"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(facts), encoding="utf-8")
    df = parse_company(cik, ["us-gaap:Revenues"], tmp_path, ["10-K", "10-K/A"])
    assert len(df) == 2
    assert set(df["form"]) == {"10-K", "10-K/A"}
    assert set(df["accn"]) == {"ORIG", "AMEND"}
    assert set(df["val"]) == {1_000_000_000.0, 1_120_000_000.0}


def _write_multi_company_facts(facts_dir):
    """Create a small multi-company facts directory for parallel-equivalence tests."""
    companies = {
        "0000000101": ("AAA", 100_000_000, "M1"),
        "0000000102": ("BBB", 250_000_000, "M2"),
        "0000000103": ("CCC", 500_000_000, "M3"),
        "0000000104": ("DDD", 750_000_000, "M4"),
    }
    for cik, (_ticker, val, accn) in companies.items():
        facts = {
            "facts": {
                "us-gaap": {
                    "Revenues": {
                        "units": {
                            "USD": [
                                {
                                    "start": "2022-01-01",
                                    "end": "2022-12-31",
                                    "filed": "2023-02-01",
                                    "val": val,
                                    "form": "10-K",
                                    "accn": accn,
                                },
                            ]
                        }
                    }
                }
            }
        }
        (facts_dir / f"CIK{cik}.json").write_text(json.dumps(facts), encoding="utf-8")
    cik_map = pd.DataFrame(
        {"cik": list(companies)},
        index=pd.Index([t for _c, (t, _v, _a) in companies.items()], name="ticker"),
    )
    return cik_map


@pytest.mark.parametrize("n_workers", [1, 2])
def test_parse_all_parallel_equivalence(tmp_path, n_workers):
    """parse_all with n_workers > 1 must produce identical output to the serial path."""
    facts_dir = tmp_path / "companyfacts"
    facts_dir.mkdir()
    cik_map = _write_multi_company_facts(facts_dir)

    # Each call uses its own data_dir so the cached parquet doesn't short-circuit.
    serial_dir = tmp_path / "serial"
    serial_dir.mkdir()
    parallel_dir = tmp_path / "parallel"
    parallel_dir.mkdir()

    serial_cfg = PitEdgarConfig(
        edgar_identity="Test test@example.com",
        data_dir=serial_dir,
        facts_dir=facts_dir,
    )
    parallel_cfg = PitEdgarConfig(
        edgar_identity="Test test@example.com",
        data_dir=parallel_dir,
        facts_dir=facts_dir,
    )

    serial = parse_all(serial_cfg, cik_map, n_workers=1)
    parallel = parse_all(parallel_cfg, cik_map, n_workers=n_workers)

    # Order of returned rows is not guaranteed across workers — sort before comparing.
    sort_cols = ["ticker", "concept", "end", "filed"]
    serial_sorted = serial.sort_values(sort_cols).reset_index(drop=True)
    parallel_sorted = parallel.sort_values(sort_cols).reset_index(drop=True)

    pd.testing.assert_frame_equal(serial_sorted, parallel_sorted)
    assert set(parallel_sorted["ticker"]) == {"AAA", "BBB", "CCC", "DDD"}


def test_parse_all_n_workers_default_uses_cpu_count(tmp_path):
    """n_workers=None should default to os.cpu_count() (or 1) — verify it runs without error."""
    facts_dir = tmp_path / "companyfacts"
    facts_dir.mkdir()
    cik_map = _write_multi_company_facts(facts_dir)

    config = PitEdgarConfig(
        edgar_identity="Test test@example.com",
        data_dir=tmp_path,
        facts_dir=facts_dir,
    )
    master = parse_all(config, cik_map)  # n_workers=None
    assert set(master["ticker"]) == {"AAA", "BBB", "CCC", "DDD"}


def test_parse_all_invalid_n_workers(tmp_path):
    """n_workers < 1 must raise ValueError."""
    facts_dir = tmp_path / "companyfacts"
    facts_dir.mkdir()
    cik_map = _write_multi_company_facts(facts_dir)

    config = PitEdgarConfig(
        edgar_identity="Test test@example.com",
        data_dir=tmp_path,
        facts_dir=facts_dir,
    )
    with pytest.raises(ValueError, match="n_workers"):
        parse_all(config, cik_map, n_workers=0)


# ---------------------------------------------------------------------------
# Scale correction mode tests (Issue #12)
# ---------------------------------------------------------------------------


def _microcap_facts_single_concept():
    """A micro-cap filer with $500k revenue — one USD concept below $1M threshold."""
    return {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2023-02-01",
                                "val": 500_000,
                                "form": "10-K",
                                "accn": "MC1",
                            },
                        ]
                    }
                }
            }
        }
    }


def _microcap_facts_two_concepts():
    """A micro-cap filer with 2 USD concepts both below $1M threshold."""
    return {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2023-02-01",
                                "val": 500_000,
                                "form": "10-K",
                                "accn": "MC2",
                            },
                        ]
                    }
                },
                "Assets": {
                    "units": {
                        "USD": [
                            {
                                "end": "2022-12-31",
                                "filed": "2023-02-01",
                                "val": 750_000,
                                "form": "10-K",
                                "accn": "MC3",
                            },
                        ]
                    }
                },
            }
        }
    }


def test_microcap_not_corrected_by_default(tmp_path):
    """Micro-cap with $500k revenue must NOT be corrected when scale_correction='off'
    (the default), protecting legitimate small companies from silent corruption."""
    cik = "0000111001"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(_microcap_facts_single_concept()), encoding="utf-8")
    df = parse_company(cik, ["us-gaap:Revenues"], tmp_path, ["10-K"])
    # Default is "off" — value must be untouched.
    assert df.iloc[0]["val"] == pytest.approx(500_000)
    assert not df.iloc[0]["scale_corrected"]


def test_microcap_auto_single_concept_not_corrected(tmp_path):
    """With scale_correction='auto', a micro-cap with only ONE USD concept below
    the threshold must NOT be corrected — the heuristic requires at least two."""
    cik = "0000111002"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(_microcap_facts_single_concept()), encoding="utf-8")
    df = parse_company(cik, ["us-gaap:Revenues"], tmp_path, ["10-K"], scale_correction="auto")
    assert df.iloc[0]["val"] == pytest.approx(500_000)
    assert not df.iloc[0]["scale_corrected"]


def test_auto_two_concepts_below_threshold_corrects_and_warns(tmp_path, capsys):
    """With scale_correction='auto' AND 2+ concepts below threshold, correction fires
    and a visible warning is emitted (not just a debug message)."""
    from loguru import logger

    cik = "0000111003"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(_microcap_facts_two_concepts()), encoding="utf-8")

    # Capture loguru output by adding a temporary sink.
    warning_messages: list[str] = []

    def _sink(message):
        if message.record["level"].no >= 30:  # WARNING = 30
            warning_messages.append(str(message))

    sink_id = logger.add(_sink, level="WARNING")
    try:
        df = parse_company(
            cik,
            ["us-gaap:Revenues", "us-gaap:Assets"],
            tmp_path,
            ["10-K"],
            scale_correction="auto",
        )
    finally:
        logger.remove(sink_id)

    rev_row = df[df["concept"] == "us-gaap:Revenues"].iloc[0]
    assert rev_row["val"] == pytest.approx(500_000 * 1000)
    assert rev_row["scale_corrected"]
    # A WARNING-level log entry must mention the CIK.
    assert any(cik in msg for msg in warning_messages), (
        f"Expected a WARNING mentioning CIK {cik}; got: {warning_messages}"
    )


def test_scale_correction_force_always_multiplies(tmp_path):
    """With scale_correction='force', USD values are always multiplied ×1000
    regardless of their magnitude."""
    facts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2023-02-01",
                                "val": 5_000_000,  # already well above $1M threshold
                                "form": "10-K",
                                "accn": "F1",
                            },
                        ]
                    }
                }
            }
        }
    }
    cik = "0000111004"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(facts), encoding="utf-8")
    df = parse_company(cik, ["us-gaap:Revenues"], tmp_path, ["10-K"], scale_correction="force")
    assert df.iloc[0]["val"] == pytest.approx(5_000_000 * 1000)
    assert df.iloc[0]["scale_corrected"]


def test_scale_correction_off_never_multiplies(tmp_path):
    """With scale_correction='off', values are never multiplied even if they look
    like thousands-reporting (only 1 concept, tiny value)."""
    facts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2023-02-01",
                                "val": 250,
                                "form": "10-K",
                                "accn": "O1",
                            },
                        ]
                    }
                }
            }
        }
    }
    cik = "0000111005"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(facts), encoding="utf-8")
    df = parse_company(cik, ["us-gaap:Revenues"], tmp_path, ["10-K"], scale_correction="off")
    assert df.iloc[0]["val"] == pytest.approx(250)
    assert not df.iloc[0]["scale_corrected"]


# ---------------------------------------------------------------------------
# C3 alias_source column / lossy aliases (issue #14)
# ---------------------------------------------------------------------------


def _profit_loss_facts(val: int = 500_000_000) -> dict:
    return {
        "facts": {
            "us-gaap": {
                "ProfitLoss": {
                    "units": {
                        "USD": [
                            {
                                "start": "2023-01-01",
                                "end": "2023-12-31",
                                "filed": "2024-02-01",
                                "val": val,
                                "form": "10-K",
                                "accn": "PL1",
                            },
                        ]
                    }
                }
            }
        }
    }


def test_lossy_alias_disabled_by_default(tmp_path):
    cik = "0000099101"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(_profit_loss_facts()), encoding="utf-8")
    df = parse_company(cik, ["us-gaap:NetIncomeLoss"], tmp_path, ["10-K"])
    assert df.empty


def test_lossy_alias_enabled_substitutes_with_marker(tmp_path):
    from pitedgar.config import LOSSY_CONCEPT_ALIASES

    cik = "0000099102"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(_profit_loss_facts(600_000_000)), encoding="utf-8")
    df = parse_company(
        cik,
        ["us-gaap:NetIncomeLoss"],
        tmp_path,
        ["10-K"],
        lossy_alias_map=LOSSY_CONCEPT_ALIASES,
    )
    assert len(df) == 1
    assert df.iloc[0]["concept"] == "us-gaap:NetIncomeLoss"
    assert df.iloc[0]["alias_source"] == "us-gaap:ProfitLoss"
    assert df.iloc[0]["val"] == pytest.approx(600_000_000)


def test_non_lossy_alias_unmarked(tmp_path):
    facts = {
        "facts": {
            "us-gaap": {
                "SalesRevenueNet": {
                    "units": {
                        "USD": [
                            {
                                "start": "2017-01-01",
                                "end": "2017-12-31",
                                "filed": "2018-02-15",
                                "val": 250_000_000,
                                "form": "10-K",
                                "accn": "SRN1",
                            },
                        ]
                    }
                }
            }
        }
    }
    cik = "0000099103"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(facts), encoding="utf-8")
    df = parse_company(cik, ["us-gaap:Revenues"], tmp_path, ["10-K"])
    assert len(df) == 1
    assert df.iloc[0]["concept"] == "us-gaap:Revenues"
    assert df.iloc[0]["alias_source"] is None


# ---------------------------------------------------------------------------
# Fallback aliases: operating cash flow of continuing operations (#47)
# ---------------------------------------------------------------------------

OCF = "us-gaap:NetCashProvidedByUsedInOperatingActivities"
OCF_CONTINUING = "us-gaap:NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"


def _write_facts(tmp_path, cik: str, tags: dict[str, list[tuple]]) -> None:
    """A companyfacts file from ``{"us-gaap:Tag": [(start, end, filed, val, form, accn), ...]}``."""
    facts = {
        tag.removeprefix("us-gaap:"): {
            "units": {
                "USD": [
                    {"start": a, "end": b, "filed": f, "val": v, "form": form, "accn": accn}
                    for a, b, f, v, form, accn in entries
                ]
            }
        }
        for tag, entries in tags.items()
    }
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps({"facts": {"us-gaap": facts}}), encoding="utf-8")


def _sources(df: pd.DataFrame) -> list:
    return [None if pd.isna(s) else s for s in df["alias_source"]]


# ABBV ($m): the FY2017 10-K tagged the year only under the continuing-operations tag, its
# 10-Qs the total; the FY2019 10-K tagged the total, FY2017 among its comparatives.
ABBV_OCF = {
    OCF: [
        ("2017-01-01", "2017-09-30", "2017-11-03", 7_154.0, "10-Q", "Q3-17"),
        ("2017-01-01", "2017-12-31", "2020-02-21", 9_960.0, "10-K", "K-19"),
        ("2019-01-01", "2019-12-31", "2020-02-21", 13_324.0, "10-K", "K-19"),
    ],
    OCF_CONTINUING: [
        ("2016-01-01", "2016-12-31", "2018-02-16", 7_041.0, "10-K", "K-17"),
        ("2017-01-01", "2017-12-31", "2018-02-16", 9_960.0, "10-K", "K-17"),
        ("2019-01-01", "2019-12-31", "2020-02-21", 13_000.0, "10-K", "K-19"),
    ],
}


def test_fallback_alias_fills_a_period_only_the_continuing_operations_tag_has(tmp_path):
    """The FY2017 10-K's year comes from the fallback, recorded; the 10-Q's total is untouched.

    The FY2019 10-K repeats FY2017 unchanged under the total tag: an unchanged comparative.
    """
    _write_facts(tmp_path, "0001551152", ABBV_OCF)
    df = parse_company("0001551152", [OCF], tmp_path, ["10-K", "10-Q"])
    got = df[df["end"] <= "2017-12-31"]
    assert list(
        zip(got["end"].astype(str), got["filed"].astype(str), got["val"], _sources(got), strict=True)
    ) == [
        ("2017-09-30", "2017-11-03", 7_154.0, None),
        ("2016-12-31", "2018-02-16", 7_041.0, OCF_CONTINUING),
        ("2017-12-31", "2018-02-16", 9_960.0, OCF_CONTINUING),
    ]


def test_canonical_beats_the_fallback_alias_in_the_same_filing(tmp_path):
    """The FY2019 10-K tags both: the total (13,324) is the fact, not continuing operations."""
    _write_facts(tmp_path, "0001551152", ABBV_OCF)
    df = parse_company("0001551152", [OCF], tmp_path, ["10-K", "10-Q"])
    fy2019 = df[df["end"] == "2019-12-31"]
    assert list(zip(fy2019["val"], _sources(fy2019), strict=True)) == [(13_324.0, None)]


def test_fallback_tag_stays_a_concept_of_its_own(tmp_path):
    """Parsing every concept, the continuing-operations series keeps all its values."""
    _write_facts(tmp_path, "0001551152", ABBV_OCF)
    df = parse_company("0001551152", None, tmp_path, ["10-K", "10-Q"])
    own = df[df["concept"] == OCF_CONTINUING]
    assert own["val"].tolist() == [7_041.0, 9_960.0, 13_000.0]
    assert _sources(own) == [None, None, None]
    assert len(df[df["concept"] == OCF]) == 4


@pytest.mark.parametrize("lossy_aliases_enabled", [False, True])
def test_default_build_reads_the_fallback_alias(tmp_path, lossy_aliases_enabled):
    """A default build fills the canonical from the fallback; enabling lossy aliases keeps it."""
    facts_dir = tmp_path / "companyfacts"
    facts_dir.mkdir()
    _write_facts(facts_dir, "0001551152", ABBV_OCF)
    cfg = PitEdgarConfig(
        edgar_identity="Test test@example.com",
        data_dir=tmp_path,
        facts_dir=facts_dir,
        lossy_aliases_enabled=lossy_aliases_enabled,
    )
    master = parse_all(cfg, pd.DataFrame({"cik": ["1551152"]}, index=pd.Index(["ABBV"], name="ticker")))
    filled = master[(master["concept"] == OCF) & master["alias_source"].notna()]
    assert filled["alias_source"].unique().tolist() == [OCF_CONTINUING]
    assert filled["end"].dt.year.tolist() == [2016, 2017]


# ---------------------------------------------------------------------------
# Fallback alias: net income from continuing operations (#49)
# ---------------------------------------------------------------------------

NET_INCOME = "us-gaap:NetIncomeLoss"
NET_INCOME_CONTINUING = "us-gaap:IncomeLossFromContinuingOperations"
PROFIT_LOSS = "us-gaap:ProfitLoss"

# One issuer ($): its FY2018 10-K tagged the year only under the continuing-operations tag
# (and ProfitLoss), its FY2019 10-K both the bottom line and continuing operations.
CONTINUING_ONLY = {
    NET_INCOME: [
        ("2018-07-01", "2018-09-30", "2018-11-01", 210.0, "10-Q", "Q3-18"),
        ("2019-01-01", "2019-12-31", "2020-02-20", 900.0, "10-K", "K-19"),
    ],
    NET_INCOME_CONTINUING: [
        ("2018-01-01", "2018-12-31", "2019-02-21", 800.0, "10-K", "K-18"),
        ("2019-01-01", "2019-12-31", "2020-02-20", 950.0, "10-K", "K-19"),
    ],
    PROFIT_LOSS: [
        ("2018-01-01", "2018-12-31", "2019-02-21", 820.0, "10-K", "K-18"),
    ],
}


@pytest.mark.parametrize("lossy_aliases_enabled", [False, True])
def test_continuing_operations_income_fills_a_year_without_net_income(tmp_path, lossy_aliases_enabled):
    """FY2018 comes from the fallback, recorded, before ProfitLoss; FY2019's own net income wins."""
    _write_facts(tmp_path, "0000000777", CONTINUING_ONLY)
    lossy = LOSSY_CONCEPT_ALIASES if lossy_aliases_enabled else None
    df = parse_company("0000000777", [NET_INCOME], tmp_path, ["10-K", "10-Q"], lossy_alias_map=lossy)
    assert list(zip(df["end"].astype(str), df["val"], _sources(df), strict=True)) == [
        ("2018-09-30", 210.0, None),
        ("2018-12-31", 800.0, NET_INCOME_CONTINUING),
        ("2019-12-31", 900.0, None),
    ]


def test_continuing_operations_income_stays_a_concept_of_its_own(tmp_path):
    _write_facts(tmp_path, "0000000777", CONTINUING_ONLY)
    df = parse_company("0000000777", None, tmp_path, ["10-K", "10-Q"])
    own = df[df["concept"] == NET_INCOME_CONTINUING]
    assert own["val"].tolist() == [800.0, 950.0]
    assert _sources(own) == [None, None]


# ---------------------------------------------------------------------------
# Per-share amounts under the unit USD/shares (#49)
# ---------------------------------------------------------------------------

AAPL_CIK = "0000320193"  # the aapl_fy2023 fixture (conftest)
EPS_BASIC = "us-gaap:EarningsPerShareBasic"
EPS_DILUTED = "us-gaap:EarningsPerShareDiluted"
DPS = "us-gaap:CommonStockDividendsPerShareDeclared"


def _write_units(tmp_path, cik: str, tags: dict[str, dict[str, list[tuple]]]) -> None:
    """A companyfacts file from ``{"Tag": {"unit": [(start, end, filed, val, form, accn), ...]}}``."""
    facts = {
        tag: {
            "units": {
                unit: [
                    {"start": a, "end": b, "filed": f, "val": v, "form": form, "accn": accn}
                    for a, b, f, v, form, accn in entries
                ]
                for unit, entries in units.items()
            }
        }
        for tag, units in tags.items()
    }
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps({"facts": {"us-gaap": facts}}), encoding="utf-8")


def _facts(df: pd.DataFrame, concept: str) -> list[tuple]:
    got = df[df["concept"] == concept]
    return list(zip(got["end"].astype(str), got["filed"].astype(str), got["val"], strict=True))


def test_eps_is_read_from_the_per_share_unit(aapl_fy2023):
    """Each fiscal year once, at its first 10-K; the Q3 10-Q's quarter beats its nine months."""
    df = parse_company(AAPL_CIK, [EPS_BASIC, EPS_DILUTED], aapl_fy2023, ["10-K", "10-Q"])
    assert _facts(df, EPS_BASIC) == [
        ("2022-09-24", "2022-10-28", 6.15),
        ("2023-07-01", "2023-08-04", 1.27),
        ("2023-09-30", "2023-11-03", 6.16),
    ]
    assert _facts(df, EPS_DILUTED) == [
        ("2022-09-24", "2022-10-28", 6.11),
        ("2023-07-01", "2023-08-04", 1.26),
        ("2023-09-30", "2023-11-03", 6.13),
    ]


def test_a_default_build_reads_every_per_share_concept(aapl_fy2023):
    """Parsing every concept, a per-share concept tagged only under USD/shares is there too."""
    df = parse_company(AAPL_CIK, None, aapl_fy2023, ["10-K", "10-Q"])
    assert _facts(df, DPS) == [
        ("2022-09-24", "2022-10-28", 0.90),
        ("2023-07-01", "2023-08-04", 0.24),
        ("2023-09-30", "2023-11-03", 0.94),
    ]


def test_eps_prefers_the_per_share_unit_to_a_mistagged_one(tmp_path):
    _write_units(
        tmp_path,
        "0000000888",
        {
            "EarningsPerShareBasic": {
                "shares": [("2023-01-01", "2023-12-31", "2024-02-01", 2_000_000.0, "10-K", "K")],
                "USD/shares": [("2023-01-01", "2023-12-31", "2024-02-01", 1.25, "10-K", "K")],
            }
        },
    )
    df = parse_company("0000000888", [EPS_BASIC], tmp_path, ["10-K"])
    assert df["val"].tolist() == [1.25]


def test_a_concept_with_a_usd_unit_keeps_reading_it(tmp_path):
    """USD/shares is the last unit of every other concept: what it read before stays."""
    _write_units(
        tmp_path,
        "0000000888",
        {
            "EquityIssuancePerShareAmount": {
                "USD": [("2023-03-01", "2023-03-01", "2023-05-01", 12.5, "10-Q", "Q")],
                "USD/shares": [("2023-06-01", "2023-06-01", "2023-08-01", 13.0, "10-Q", "Q2")],
            }
        },
    )
    df = parse_company("0000000888", None, tmp_path, ["10-Q"])
    assert df["val"].tolist() == [12.5]


def test_a_per_share_restatement_under_half_a_cent_is_kept(tmp_path):
    """A dividend of 0.0425 restated to 0.045: the tight tolerance sees the change."""
    _write_units(
        tmp_path,
        "0000000888",
        {
            "CommonStockDividendsPerShareDeclared": {
                "USD/shares": [
                    ("2023-01-01", "2023-03-31", "2023-05-01", 0.0425, "10-Q", "Q1-23"),
                    ("2023-01-01", "2023-03-31", "2024-05-01", 0.045, "10-Q", "Q1-24"),
                ]
            }
        },
    )
    df = parse_company("0000000888", None, tmp_path, ["10-Q"])
    assert df["val"].tolist() == [0.0425, 0.045]


def test_force_scale_correction_never_scales_a_per_share_amount(aapl_fy2023):
    df = parse_company(AAPL_CIK, None, aapl_fy2023, ["10-K", "10-Q"], scale_correction="force")
    scaled = df[df["scale_corrected"]]
    assert scaled["concept"].unique().tolist() == ["us-gaap:NetIncomeLoss"]
    assert _facts(df, DPS)[-1] == ("2023-09-30", "2023-11-03", 0.94)
    assert _facts(df, EPS_BASIC)[-1] == ("2023-09-30", "2023-11-03", 6.16)


def test_auto_scale_correction_does_not_count_per_share_amounts(tmp_path):
    """One small USD concept and a per-share one: below the two-concept trigger, nothing is scaled."""
    _write_units(
        tmp_path,
        "0000000888",
        {
            "OtherNonoperatingIncomeExpense": {
                "USD": [("2023-01-01", "2023-12-31", "2024-02-01", 500_000.0, "10-K", "K")]
            },
            "CommonStockDividendsPerShareDeclared": {
                "USD/shares": [("2023-01-01", "2023-12-31", "2024-02-01", 0.94, "10-K", "K")]
            },
        },
    )
    df = parse_company("0000000888", None, tmp_path, ["10-K"], scale_correction="auto")
    assert not df["scale_corrected"].any()
    assert sorted(df["val"].tolist()) == [0.94, 500_000.0]


# ---------------------------------------------------------------------------
# M1 alias priority (issue #25)
# ---------------------------------------------------------------------------


def test_alias_precedence_follows_priority_list_order(tmp_path):
    facts = {
        "facts": {
            "us-gaap": {
                "RevenueFromContractWithCustomerExcludingAssessedTax": {
                    "units": {
                        "USD": [
                            {
                                "start": "2023-01-01",
                                "end": "2023-12-31",
                                "filed": "2024-02-01",
                                "val": 111_000_000,
                                "form": "10-K",
                                "accn": "EXCL",
                            },
                        ]
                    }
                },
                "SalesRevenueNet": {
                    "units": {
                        "USD": [
                            {
                                "start": "2023-01-01",
                                "end": "2023-12-31",
                                "filed": "2024-02-01",
                                "val": 999_000_000,
                                "form": "10-K",
                                "accn": "SRN",
                            },
                        ]
                    }
                },
            }
        }
    }
    cik = "0000000200"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(facts), encoding="utf-8")
    df = parse_company(cik, ["us-gaap:Revenues"], tmp_path, ["10-K"])
    assert len(df) == 1
    assert df.iloc[0]["val"] == pytest.approx(111_000_000)
    assert df.iloc[0]["accn"] == "EXCL"


def test_reversing_priority_changes_winner(tmp_path, monkeypatch):
    import pitedgar.config as config_mod
    import pitedgar.parser as parser_mod

    reversed_priority = {
        "us-gaap:Revenues": list(reversed(config_mod.CONCEPT_ALIAS_PRIORITY["us-gaap:Revenues"])),
    }
    monkeypatch.setattr(config_mod, "CONCEPT_ALIAS_PRIORITY", reversed_priority)
    monkeypatch.setattr(parser_mod, "CONCEPT_ALIAS_PRIORITY", reversed_priority)

    facts = {
        "facts": {
            "us-gaap": {
                "RevenueFromContractWithCustomerExcludingAssessedTax": {
                    "units": {
                        "USD": [
                            {
                                "start": "2023-01-01",
                                "end": "2023-12-31",
                                "filed": "2024-02-01",
                                "val": 111_000_000,
                                "form": "10-K",
                                "accn": "EXCL",
                            },
                        ]
                    }
                },
                "SalesRevenueNet": {
                    "units": {
                        "USD": [
                            {
                                "start": "2023-01-01",
                                "end": "2023-12-31",
                                "filed": "2024-02-01",
                                "val": 999_000_000,
                                "form": "10-K",
                                "accn": "SRN",
                            },
                        ]
                    }
                },
            }
        }
    }
    cik = "0000000201"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(facts), encoding="utf-8")
    df = parse_company(cik, ["us-gaap:Revenues"], tmp_path, ["10-K"])
    assert len(df) == 1
    assert df.iloc[0]["val"] == pytest.approx(999_000_000)
    assert df.iloc[0]["accn"] == "SRN"


# ---------------------------------------------------------------------------
# M7 is_scale_corrected helper (issue #31)
# ---------------------------------------------------------------------------


def test_is_scale_corrected_returns_boolean_series():
    from pitedgar.parser import is_scale_corrected

    df = pd.DataFrame({"val": [1_000_000, 2_000_000, 3_000_000], "scale_corrected": [True, False, True]})
    result = is_scale_corrected(df)
    assert isinstance(result, pd.Series)
    assert result.dtype == bool
    assert list(result) == [True, False, True]


def test_is_scale_corrected_missing_column_returns_false_series():
    from pitedgar.parser import is_scale_corrected

    df = pd.DataFrame({"val": [1_000_000, 2_000_000], "concept": ["us-gaap:Revenues", "us-gaap:Assets"]})
    result = is_scale_corrected(df)
    assert isinstance(result, pd.Series)
    assert result.dtype == bool
    assert not result.any()


def test_is_scale_corrected_exported_from_package():
    import pitedgar
    from pitedgar.parser import is_scale_corrected as from_parser

    assert hasattr(pitedgar, "is_scale_corrected")
    assert pitedgar.is_scale_corrected is from_parser


# ---------------------------------------------------------------------------
# C4 tolerant dedup (issue #15)
# ---------------------------------------------------------------------------


def test_dedup_tolerates_float_representation_drift(tmp_path):
    facts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2023-02-01",
                                "val": 1_000_000_000.0,
                                "form": "10-K",
                                "accn": "F1",
                            },
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2024-02-01",
                                "val": 1_000_000_000.0 + 1e-7,
                                "form": "10-K",
                                "accn": "F2",
                            },
                        ]
                    }
                }
            }
        }
    }
    cik = "0001000001"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(facts), encoding="utf-8")
    df = parse_company(cik, ["us-gaap:Revenues"], tmp_path, ["10-K"])
    assert len(df) == 1
    assert df.iloc[0]["accn"] == "F1"


def test_dedup_preserves_cent_level_restatement(tmp_path):
    facts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2023-02-01",
                                "val": 1_000_000_000.00,
                                "form": "10-K",
                                "accn": "CR1",
                            },
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2023-04-01",
                                "val": 1_000_000_001.00,
                                "form": "10-K",
                                "accn": "CR2",
                            },
                        ]
                    }
                }
            }
        }
    }
    cik = "0001000002"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(facts), encoding="utf-8")
    df = parse_company(cik, ["us-gaap:Revenues"], tmp_path, ["10-K"])
    assert len(df) == 2
    assert set(df["accn"]) == {"CR1", "CR2"}


def test_dedup_preserves_small_restatement_proportional(tmp_path):
    facts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2023-02-01",
                                "val": 1_000_000_000,
                                "form": "10-K",
                                "accn": "SR1",
                            },
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2023-04-01",
                                "val": 1_010_000_000,
                                "form": "10-K",
                                "accn": "SR2",
                            },
                        ]
                    }
                }
            }
        }
    }
    cik = "0001000003"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(facts), encoding="utf-8")
    df = parse_company(cik, ["us-gaap:Revenues"], tmp_path, ["10-K"])
    assert len(df) == 2
    assert set(df["accn"]) == {"SR1", "SR2"}


def test_dedup_share_concept_tolerates_float_drift(tmp_path):
    facts = {
        "facts": {
            "us-gaap": {
                "EarningsPerShareBasic": {
                    "units": {
                        "shares": [
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2023-02-01",
                                "val": 5.5,
                                "form": "10-K",
                                "accn": "EP1",
                            },
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2024-02-01",
                                "val": 5.499999999,
                                "form": "10-K",
                                "accn": "EP2",
                            },
                        ]
                    }
                }
            }
        }
    }
    cik = "0001000004"
    (tmp_path / f"CIK{cik}.json").write_text(json.dumps(facts), encoding="utf-8")
    df = parse_company(cik, ["us-gaap:EarningsPerShareBasic"], tmp_path, ["10-K"])
    assert len(df) == 1
    assert df.iloc[0]["accn"] == "EP1"


# ---------------------------------------------------------------------------
# Tests for _preferred_units helper and cross-class alias unit selection
# ---------------------------------------------------------------------------


def test_preferred_units_share_concepts_ordering():
    """EPS prefers 'USD/shares', share counts 'shares', everything else 'USD'; 'USD/shares' closes every list."""
    from pitedgar.parser import _preferred_units

    assert _preferred_units("EarningsPerShareBasic") == ["USD/shares", "shares", "USD"]
    assert _preferred_units("EarningsPerShareDiluted") == ["USD/shares", "shares", "USD"]
    assert _preferred_units("CommonStockSharesOutstanding") == ["shares", "USD", "USD/shares"]
    assert _preferred_units("Revenues") == ["USD", "shares", "USD/shares"]
    assert _preferred_units("NetIncomeLoss") == ["USD", "shares", "USD/shares"]
    assert _preferred_units("SomeUnknownConcept") == ["USD", "shares", "USD/shares"]


def test_unit_selection_supports_cross_class_alias(tmp_path, monkeypatch):
    """A share-denominated alias whose canonical is a USD concept must still be
    picked up, because units_to_try is now the union of canonical-class and
    candidate-class preferences (canonical-class first).

    We register a temporary alias  us-gaap:FakeSharesAlias -> us-gaap:Revenues
    via monkeypatch.  The JSON fixture has FakeSharesAlias data only in 'shares'
    units.  Without the fix the parser would look for 'USD' only (canonical class)
    and silently skip the entry; with the fix it falls through to 'shares' and
    picks it up.
    """
    import pitedgar.config as config_mod
    import pitedgar.parser as parser_mod

    # Register the cross-class alias in CONCEPT_ALIASES and CONCEPT_ALIAS_PRIORITY
    patched_aliases = dict(config_mod.CONCEPT_ALIASES)
    patched_aliases["us-gaap:FakeSharesAlias"] = "us-gaap:Revenues"
    patched_priority = {k: list(v) for k, v in config_mod.CONCEPT_ALIAS_PRIORITY.items()}
    patched_priority.setdefault("us-gaap:Revenues", []).append("us-gaap:FakeSharesAlias")
    monkeypatch.setattr(config_mod, "CONCEPT_ALIASES", patched_aliases)
    monkeypatch.setattr(parser_mod, "CONCEPT_ALIASES", patched_aliases)
    monkeypatch.setattr(config_mod, "CONCEPT_ALIAS_PRIORITY", patched_priority)
    monkeypatch.setattr(parser_mod, "CONCEPT_ALIAS_PRIORITY", patched_priority)

    facts = {
        "facts": {
            "us-gaap": {
                # Only the alias tag present, reported in 'shares' units (cross-class)
                "FakeSharesAlias": {
                    "units": {
                        "shares": [
                            {
                                "start": "2023-01-01",
                                "end": "2023-12-31",
                                "filed": "2024-02-01",
                                "val": 999_000_000,
                                "form": "10-K",
                                "accn": "XA1",
                            },
                        ]
                    }
                }
            }
        }
    }
    cik = "0000000200"
    (tmp_path / f"CIK{cik}.json").write_text(__import__("json").dumps(facts), encoding="utf-8")

    df = parser_mod.parse_company(cik, ["us-gaap:Revenues"], tmp_path, ["10-K"])
    # The cross-class alias entry must be found and stored under the canonical concept
    assert len(df) == 1
    assert df.iloc[0]["concept"] == "us-gaap:Revenues"
    assert df.iloc[0]["val"] == pytest.approx(999_000_000)
    assert df.iloc[0]["accn"] == "XA1"


def test_parse_company_share_concept_uses_shares_units_regression(facts_dir):
    """Regression guard: CommonStockSharesOutstanding (a share concept) must still
    resolve through 'shares' units when the canonical concept is itself a share concept.
    The units_to_try union must not alter existing canonical-first behaviour."""
    # Reuse the top-level fixture which has EarningsPerShareBasic in 'shares'
    df = parse_company("0000320193", ["us-gaap:EarningsPerShareBasic"], facts_dir, ["10-K"])
    assert len(df) == 1
    assert df.iloc[0]["val"] == pytest.approx(5.5)


# ---------------------------------------------------------------------------
# Worker error isolation tests (issue #33)
# ---------------------------------------------------------------------------


def _make_single_company_facts(facts_dir, cik="0000000200", val=1_000_000_000):
    """Write a minimal facts file for one company and return a cik_map."""
    facts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "start": "2022-01-01",
                                "end": "2022-12-31",
                                "filed": "2023-02-01",
                                "val": val,
                                "form": "10-K",
                                "accn": "W1",
                            },
                        ]
                    }
                }
            }
        }
    }
    (facts_dir / f"CIK{cik}.json").write_text(json.dumps(facts), encoding="utf-8")
    return cik


@pytest.mark.parametrize("n_workers", [1, 2])
def test_parse_all_worker_error_tolerant(tmp_path, n_workers):
    """strict=False: one failing ticker must not discard successful results."""
    facts_dir = tmp_path / "companyfacts"
    facts_dir.mkdir()

    # Two good companies + one bad one built into cik_map
    good_cik_1 = "0000000201"
    good_cik_2 = "0000000202"
    bad_cik = "0000000203"

    for cik, val in [(good_cik_1, 100_000_000), (good_cik_2, 200_000_000)]:
        _make_single_company_facts(facts_dir, cik=cik, val=val)
    # bad ticker has no JSON file, but we will make parse_company raise for it via monkeypatch

    cik_map = pd.DataFrame(
        {"cik": [good_cik_1, good_cik_2, bad_cik]},
        index=pd.Index(["GOOD1", "GOOD2", "BAD"], name="ticker"),
    )

    config = PitEdgarConfig(
        edgar_identity="Test test@example.com",
        data_dir=tmp_path,
        facts_dir=facts_dir,
    )

    import pitedgar.parser as parser_mod

    original_parse_company = parser_mod.parse_company

    def failing_parse_company(cik_padded, concepts, facts_dir, forms, **_kwargs):
        if cik_padded == bad_cik:
            raise RuntimeError("Simulated worker failure")
        return original_parse_company(cik_padded, concepts, facts_dir, forms)

    from unittest.mock import patch

    with patch.object(parser_mod, "parse_company", side_effect=failing_parse_company):
        master = parse_all(config, cik_map, strict=False, n_workers=n_workers)

    # Both good companies should be present; BAD should be absent.
    assert set(master["ticker"]) == {"GOOD1", "GOOD2"}
    assert "BAD" not in set(master["ticker"])


@pytest.mark.parametrize("n_workers", [1, 2])
def test_parse_all_worker_error_strict_raises(tmp_path, n_workers):
    """strict=True: any worker failure must raise RuntimeError mentioning failure count."""
    facts_dir = tmp_path / "companyfacts"
    facts_dir.mkdir()

    good_cik = "0000000301"
    bad_cik = "0000000302"

    _make_single_company_facts(facts_dir, cik=good_cik, val=500_000_000)

    cik_map = pd.DataFrame(
        {"cik": [good_cik, bad_cik]},
        index=pd.Index(["GOOD", "BAD"], name="ticker"),
    )

    config = PitEdgarConfig(
        edgar_identity="Test test@example.com",
        data_dir=tmp_path,
        facts_dir=facts_dir,
    )

    import pitedgar.parser as parser_mod

    original_parse_company = parser_mod.parse_company

    def failing_parse_company(cik_padded, concepts, facts_dir, forms, **_kwargs):
        if cik_padded == bad_cik:
            raise RuntimeError("Simulated worker failure")
        return original_parse_company(cik_padded, concepts, facts_dir, forms)

    from unittest.mock import patch

    with (
        patch.object(parser_mod, "parse_company", side_effect=failing_parse_company),
        pytest.raises(RuntimeError, match="1 workers failed"),
    ):
        parse_all(config, cik_map, strict=True, n_workers=n_workers)


def test_parse_all_matches_concatenating_the_issuers_whatever_their_alias_columns(tmp_path):
    """The master is built per issuer in Arrow (#48): a column all-None for one issuer and set for
    another still ends as pd.concat of the per-issuer frames would have it."""
    facts_dir = tmp_path / "companyfacts"
    facts_dir.mkdir()
    cik_map = _write_multi_company_facts(facts_dir)
    cfg = PitEdgarConfig(edgar_identity="Test test@example.com", data_dir=tmp_path, facts_dir=facts_dir)

    master = parse_all(cfg, cik_map, n_workers=1)

    frames = []
    for ticker, row in cik_map.iterrows():
        frame = parse_company(
            cik_padded=str(row["cik"]),
            concepts=cfg.concepts,
            facts_dir=facts_dir,
            forms=cfg.forms,
            scale_correction=cfg.scale_correction,
            scale_correction_threshold=cfg.scale_correction_threshold,
            alias_map=CONCEPT_ALIASES,
            lossy_alias_map=LOSSY_CONCEPT_ALIASES if cfg.lossy_aliases_enabled else {},
        )
        frame.insert(0, "ticker", str(ticker))
        frames.append(frame)
    expected = pd.concat(frames, ignore_index=True)
    pd.testing.assert_frame_equal(master, expected, check_dtype=False)
