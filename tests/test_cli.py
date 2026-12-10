"""Tests for the click-based CLI in pitedgar.cli.

These cover error paths that previously tracebacked with raw pandas/OS exceptions:
missing input files, unreadable tickers lists, invalid dates, missing build artifacts.
"""

import io
import json

import pandas as pd
import pytest
from click.testing import CliRunner

from pitedgar.cli import cli
from pitedgar.store import ArtefactStore


@pytest.fixture
def runner():
    return CliRunner()


def test_map_rejects_empty_tickers_file(runner, tmp_path):
    tickers_file = tmp_path / "tickers.txt"
    tickers_file.write_text("")

    result = runner.invoke(
        cli,
        [
            "map",
            "--tickers",
            str(tickers_file),
            "--identity",
            "Test test@example.com",
            "--data-dir",
            str(tmp_path),
        ],
    )
    assert result.exit_code != 0
    assert "empty" in result.output.lower()


def test_map_rejects_missing_tickers_file(runner, tmp_path):
    result = runner.invoke(
        cli,
        [
            "map",
            "--tickers",
            str(tmp_path / "does_not_exist.txt"),
            "--identity",
            "Test test@example.com",
            "--data-dir",
            str(tmp_path),
        ],
    )
    # Click's Path(exists=True) validator rejects before our handler runs.
    assert result.exit_code != 0


def test_map_rejects_empty_identity(runner, tmp_path):
    tickers_file = tmp_path / "tickers.txt"
    tickers_file.write_text("AAPL\n")

    result = runner.invoke(
        cli,
        [
            "map",
            "--tickers",
            str(tickers_file),
            "--identity",
            "   ",
            "--data-dir",
            str(tmp_path),
        ],
    )
    assert result.exit_code != 0
    assert "edgar_identity" in result.output or "identity" in result.output.lower()


def test_build_fails_helpfully_when_cik_map_missing(runner, tmp_path):
    # No ticker_cik_map.parquet exists: we expect a ClickException, not a
    # FileNotFoundError traceback.
    result = runner.invoke(
        cli,
        [
            "build",
            "--identity",
            "Test test@example.com",
            "--data-dir",
            str(tmp_path),
        ],
    )
    assert result.exit_code != 0
    assert "ticker_cik_map.parquet" in result.output
    assert "pitedgar map" in result.output


def test_query_fails_helpfully_when_parquet_missing(runner, tmp_path):
    result = runner.invoke(
        cli,
        [
            "query",
            "--ticker",
            "AAPL",
            "--concept",
            "us-gaap:Revenues",
            "--as-of",
            "2023-01-01",
            "--data-dir",
            str(tmp_path),
        ],
    )
    assert result.exit_code != 0
    assert "pit_financials.parquet" in result.output
    assert "pitedgar build" in result.output


def test_query_rejects_invalid_date(runner, tmp_path):
    # Even with a valid parquet in place, a garbage --as-of should fail usage-early.
    parquet = tmp_path / "pit_financials.parquet"
    pd.DataFrame(
        {
            "ticker": ["AAPL"],
            "concept": ["us-gaap:Revenues"],
            "end": [pd.Timestamp("2022-12-31")],
            "filed": [pd.Timestamp("2023-02-01")],
            "val": [1.0e9],
            "form": ["10-K"],
            "duration_days": [365],
        }
    ).to_parquet(parquet)

    result = runner.invoke(
        cli,
        [
            "query",
            "--ticker",
            "AAPL",
            "--concept",
            "us-gaap:Revenues",
            "--as-of",
            "not-a-date",
            "--data-dir",
            str(tmp_path),
        ],
    )
    assert result.exit_code != 0
    assert "as-of" in result.output.lower() or "not-a-date" in result.output


def test_query_happy_path(runner, tmp_path):
    """End-to-end cmd_query with a prebuilt parquet."""
    parquet = tmp_path / "pit_financials.parquet"
    pd.DataFrame(
        {
            "ticker": ["AAPL"],
            "concept": ["us-gaap:Revenues"],
            "end": [pd.Timestamp("2022-12-31")],
            "filed": [pd.Timestamp("2023-02-01")],
            "val": [1.0e9],
            "form": ["10-K"],
            "duration_days": [365],
        }
    ).to_parquet(parquet)

    result = runner.invoke(
        cli,
        [
            "query",
            "--ticker",
            "aapl",  # lowercase should be uppercased
            "--concept",
            "us-gaap:Revenues",
            "--as-of",
            "2023-02-15",
            "--data-dir",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "AAPL" in result.output


def _make_query_parquet(tmp_path):
    """Create a minimal pit_financials.parquet for query tests."""
    parquet = tmp_path / "pit_financials.parquet"
    pd.DataFrame(
        {
            "ticker": ["AAPL"],
            "concept": ["us-gaap:Revenues"],
            "end": [pd.Timestamp("2022-12-31")],
            "filed": [pd.Timestamp("2023-02-01")],
            "val": [1.0e9],
            "form": ["10-K"],
            "duration_days": [365],
        }
    ).to_parquet(parquet)
    return parquet


def test_query_format_json(runner, tmp_path):
    """--format json produces a valid JSON array of dicts with expected keys."""
    _make_query_parquet(tmp_path)
    result = runner.invoke(
        cli,
        [
            "query",
            "--ticker",
            "AAPL",
            "--concept",
            "us-gaap:Revenues",
            "--as-of",
            "2023-02-15",
            "--data-dir",
            str(tmp_path),
            "--format",
            "json",
        ],
    )
    assert result.exit_code == 0, result.output
    parsed = json.loads(result.output)
    assert isinstance(parsed, list)
    assert len(parsed) > 0
    assert "ticker" in parsed[0]
    assert "val" in parsed[0]


def test_query_format_csv(runner, tmp_path):
    """--format csv produces a parseable CSV with the expected columns."""
    _make_query_parquet(tmp_path)
    result = runner.invoke(
        cli,
        [
            "query",
            "--ticker",
            "AAPL",
            "--concept",
            "us-gaap:Revenues",
            "--as-of",
            "2023-02-15",
            "--data-dir",
            str(tmp_path),
            "--format",
            "csv",
        ],
    )
    assert result.exit_code == 0, result.output
    df = pd.read_csv(io.StringIO(result.output))
    assert "ticker" in df.columns
    assert "val" in df.columns


def test_query_format_default_is_table(runner, tmp_path):
    """Default output format remains 'table' (to_string) for back-compat."""
    _make_query_parquet(tmp_path)
    result = runner.invoke(
        cli,
        [
            "query",
            "--ticker",
            "AAPL",
            "--concept",
            "us-gaap:Revenues",
            "--as-of",
            "2023-02-15",
            "--data-dir",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 0, result.output
    # to_string output should not start with '[' (JSON) or end with a bare newline after CSV header
    assert "AAPL" in result.output
    # Ensure it is NOT valid JSON (table format is not JSON)
    try:
        json.loads(result.output)
        is_json = True
    except ValueError:
        is_json = False
    assert not is_json


def test_query_format_case_insensitive(runner, tmp_path):
    """--format JSON (uppercase) is accepted and emits valid JSON."""
    _make_query_parquet(tmp_path)
    result = runner.invoke(
        cli,
        [
            "query",
            "--ticker",
            "AAPL",
            "--concept",
            "us-gaap:Revenues",
            "--as-of",
            "2023-02-15",
            "--data-dir",
            str(tmp_path),
            "--format",
            "JSON",
        ],
    )
    assert result.exit_code == 0, result.output
    parsed = json.loads(result.output)
    assert isinstance(parsed, list)


def test_map_happy_path_with_stubbed_edgar(runner, tmp_path, mocker):
    """cmd_map should write the parquet and echo a summary."""
    import pitedgar.mapping as mapping_mod

    mock_company = mocker.MagicMock()
    mock_company.cik = 320193
    mock_company.name = "Apple Inc."
    mock_company.sic = "3571"
    mock_company.fiscal_year_end = "09-28"
    mock_company.exchange = "NASDAQ"
    mocker.patch.object(mapping_mod.edgar, "set_identity")
    mocker.patch.object(mapping_mod.edgar, "Company", return_value=mock_company)
    mocker.patch.object(mapping_mod.time, "sleep")

    tickers_file = tmp_path / "tickers.txt"
    tickers_file.write_text("AAPL\n")

    result = runner.invoke(
        cli,
        [
            "map",
            "--tickers",
            str(tickers_file),
            "--identity",
            "Test test@example.com",
            "--data-dir",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "ticker_cik_map.parquet").exists()
    assert "1" in result.output  # "Mapped 1 tickers"


# --- map from an issuer file -------------------------------------------------


def _canonical_map(cik_by_ticker):
    return pd.DataFrame(
        {"cik": list(cik_by_ticker.values())}, index=pd.Index(list(cik_by_ticker), name="ticker")
    )


def test_map_from_an_issuer_file_writes_the_map_without_edgar(runner, tmp_path, mocker):
    import pitedgar.mapping as mapping_mod

    company = mocker.patch.object(mapping_mod.edgar, "Company")
    issuers = tmp_path / "issuers.csv"
    # one CIK under two labels (two share classes), CIKs padded or not
    issuers.write_text("ticker,cik\nGOOGL,1652044\nGOOG,0001652044\nBRK-B,1067983\n")

    result = runner.invoke(cli, ["map", "--issuers", str(issuers), "--data-dir", str(tmp_path)])

    assert result.exit_code == 0, result.output
    company.assert_not_called()
    stored = ArtefactStore(tmp_path).read_issuer_map()
    assert stored["cik"].to_dict() == {
        "GOOGL": "0001652044",
        "GOOG": "0001652044",
        "BRK-B": "0001067983",
    }
    assert "3 issuers" in result.output


def test_map_from_an_issuer_file_rejects_a_label_with_two_ciks(runner, tmp_path):
    issuers = tmp_path / "issuers.csv"
    issuers.write_text("ticker,cik\nGM,1467858\ngm,40730\nF,37996\n")

    result = runner.invoke(cli, ["map", "--issuers", str(issuers), "--data-dir", str(tmp_path)])

    assert result.exit_code != 0
    assert "GM" in result.output
    assert not (tmp_path / "ticker_cik_map.parquet").exists()


def test_map_from_an_issuer_file_replaces_the_map_and_labels_the_artefacts(runner, tmp_path):
    ArtefactStore(tmp_path).write_issuer_map(_canonical_map({"AAPL": "0000320193"}))
    facts = {"facts": {**_revenue_facts(2.0e9)["facts"], **_dei_facts(7.0)["facts"]}}
    _seed_companyfacts(tmp_path, {"0000789019": facts})
    issuers = tmp_path / "issuers.csv"
    issuers.write_text("ticker,cik\nMSFT,789019\n")
    common = ["--data-dir", str(tmp_path)]

    assert runner.invoke(cli, ["map", "--issuers", str(issuers), *common]).exit_code == 0
    assert runner.invoke(cli, ["build", "-j", "1", *common]).exit_code == 0
    assert runner.invoke(cli, ["dei", *common]).exit_code == 0

    assert ArtefactStore(tmp_path).read_issuer_map().index.tolist() == ["MSFT"]
    assert pd.read_parquet(tmp_path / "pit_financials.parquet")["ticker"].unique().tolist() == ["MSFT"]
    assert pd.read_parquet(tmp_path / "dei_shares.parquet")["cticker"].tolist() == ["MSFT"]


def test_map_from_an_issuer_file_without_a_usable_cik_writes_nothing(runner, tmp_path):
    issuers = tmp_path / "issuers.csv"
    issuers.write_text("ticker,cik\nAAN,\n")

    result = runner.invoke(cli, ["map", "--issuers", str(issuers), "--data-dir", str(tmp_path)])

    assert result.exit_code != 0
    assert "usable CIK" in result.output
    assert not (tmp_path / "ticker_cik_map.parquet").exists()


@pytest.mark.parametrize(
    "args",
    [[], ["--tickers", "T", "--issuers", "I"], ["--tickers", "T"]],
    ids=["neither", "both", "tickers-without-identity"],
)
def test_map_usage_errors(runner, tmp_path, args):
    (tmp_path / "T").write_text("AAPL\n")
    (tmp_path / "I").write_text("ticker,cik\nAAPL,320193\n")
    args = [str(tmp_path / a) if a in ("T", "I") else a for a in args]

    result = runner.invoke(cli, ["map", *args, "--data-dir", str(tmp_path)])

    assert result.exit_code == 2, result.output
    assert not (tmp_path / "ticker_cik_map.parquet").exists()


def test_build_happy_path_with_stubbed_facts(runner, tmp_path):
    """cmd_build should read the CIK map and call parse_all, writing a parquet."""
    # Pre-seed the CIK map (normally produced by cmd_map).
    cik_map = pd.DataFrame({"cik": ["0000320193"]}, index=pd.Index(["AAPL"], name="ticker"))
    cik_map.to_parquet(tmp_path / "ticker_cik_map.parquet")

    # Pre-seed a minimal company facts JSON under the default facts_dir.
    facts_dir = tmp_path / "companyfacts"
    facts_dir.mkdir()
    _sample = {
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
                                "accn": "A1",
                            }
                        ]
                    }
                }
            }
        }
    }
    import json as _json

    (facts_dir / "CIK0000320193.json").write_text(_json.dumps(_sample))

    result = runner.invoke(
        cli,
        [
            "build",
            "--identity",
            "Test test@example.com",
            "--data-dir",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "pit_financials.parquet").exists()


def test_help_works(runner):
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "map" in result.output
    assert "fetch" in result.output
    assert "build" in result.output
    assert "query" in result.output


# --- dei -------------------------------------------------------------------


def _dei_facts(*vals):
    shares = [
        {"end": f"20{10 + i}-03-31", "val": v, "form": "10-Q", "filed": f"20{10 + i}-04-20"}
        for i, v in enumerate(vals)
    ]
    return {"facts": {"dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": shares}}}}}


def _seed_companyfacts(data_dir, payloads):
    facts_dir = data_dir / "companyfacts"
    facts_dir.mkdir(parents=True, exist_ok=True)
    for cik, payload in payloads.items():
        (facts_dir / f"CIK{cik}.json").write_text(json.dumps(payload))
    return facts_dir


def test_dei_reads_the_map_written_by_pitedgar_map(runner, tmp_path):
    _seed_companyfacts(tmp_path, {"0000320193": _dei_facts(100.0, 101.0)})
    pd.DataFrame({"cik": ["0000320193"]}, index=pd.Index(["AAPL"], name="ticker")).to_parquet(
        tmp_path / "ticker_cik_map.parquet"
    )

    result = runner.invoke(cli, ["dei", "--data-dir", str(tmp_path)])

    assert result.exit_code == 0, result.output
    out = pd.read_parquet(tmp_path / "dei_shares.parquet")
    assert out["cticker"].tolist() == ["AAPL", "AAPL"]
    assert out["val"].tolist() == [100.0, 101.0]
    assert "2 rows for 1 issuers" in result.output


def test_dei_falls_back_to_pit_financials_for_issuers(runner, tmp_path):
    _seed_companyfacts(tmp_path, {"0000320193": _dei_facts(100.0)})
    pd.DataFrame(
        {"ticker": ["AAPL", "AAPL"], "cik": ["0000320193", "0000320193"], "val": [1.0, 2.0]}
    ).to_parquet(tmp_path / "pit_financials.parquet", index=False)

    result = runner.invoke(cli, ["dei", "--data-dir", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert pd.read_parquet(tmp_path / "dei_shares.parquet")["cticker"].tolist() == ["AAPL"]


def test_dei_explicit_paths(runner, tmp_path):
    facts = tmp_path / "elsewhere" / "facts"
    facts.mkdir(parents=True)
    (facts / "CIK0000320193.json").write_text(json.dumps(_dei_facts(5.0, 6.0, 7.0)))
    # a user-supplied map with ticker as a column and an unpadded integer CIK
    map_path = tmp_path / "my_map.parquet"
    pd.DataFrame({"ticker": ["AAPL"], "cik": [320193]}).to_parquet(map_path, index=False)
    out = tmp_path / "out" / "shares.parquet"
    out.parent.mkdir()

    result = runner.invoke(
        cli,
        [
            "dei",
            "--data-dir",
            str(tmp_path),
            "--facts-dir",
            str(facts),
            "--map-parquet",
            str(map_path),
            "--out",
            str(out),
        ],
    )

    assert result.exit_code == 0, result.output
    df = pd.read_parquet(out)
    assert df["cik"].tolist() == ["0000320193"] * 3
    assert not (tmp_path / "dei_shares.parquet").exists()
    assert str(out) in result.output


def test_dei_fails_helpfully_without_companyfacts(runner, tmp_path):
    result = runner.invoke(cli, ["dei", "--data-dir", str(tmp_path)])
    assert result.exit_code != 0
    assert "companyfacts" in result.output
    assert "pitedgar fetch" in result.output


def test_dei_fails_helpfully_without_an_issuer_map(runner, tmp_path):
    _seed_companyfacts(tmp_path, {})
    result = runner.invoke(cli, ["dei", "--data-dir", str(tmp_path)])
    assert result.exit_code != 0
    assert "ticker_cik_map.parquet" in result.output
    assert "pit_financials.parquet" in result.output


# --- sic -------------------------------------------------------------------


def _fake_fsds(monkeypatch):
    """Serve every FSDS quarter from memory: CIK 816761 moves from SIC 3571 to 7372 in 2018q1."""
    import zipfile

    from pitedgar import sic as sic_mod

    calls = []

    class _Resp:
        status_code = 200

        def __init__(self, content):
            self.content = content

    def fake_get(url, headers=None, timeout=None):
        calls.append(headers)
        quarter = url.rsplit("/", 1)[-1].removesuffix(".zip")
        year, q = int(quarter[:4]), int(quarter[-1])
        sic = "7372" if (year, q) >= (2018, 1) else "3571"
        filed = f"{year}{q * 3:02d}15"
        sub = f"adsh\tcik\tname\tsic\tform\tfiled\n{quarter}-1\t816761\tTERADATA\t{sic}\t10-Q\t{filed}\n"
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("sub.txt", sub)
        return _Resp(buf.getvalue())

    monkeypatch.setattr(sic_mod.requests, "get", fake_get)
    return calls


def test_sic_builds_the_pit_series_under_the_data_dir(runner, tmp_path, monkeypatch):
    calls = _fake_fsds(monkeypatch)

    result = runner.invoke(cli, ["sic", "--identity", "Test test@example.com", "--data-dir", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert calls
    assert all(h == {"User-Agent": "Test test@example.com"} for h in calls)
    assert (tmp_path / "fsds" / "sub_2009q2.parquet").exists()
    df = pd.read_parquet(tmp_path / "pit_sic.parquet")
    assert df.loc[df["filed"] < "2018-01-01", "sic"].unique().tolist() == [3571]
    assert df.loc[df["filed"] >= "2018-01-01", "sic"].unique().tolist() == [7372]
    report = json.loads((tmp_path / "pit_sic.report.json").read_text())
    assert report["ciks_with_sic_changes"] == 1
    assert "CIKs with SIC changes: 1" in result.output

    # published quarters are immutable: a second run reuses every cached slice
    calls.clear()
    again = runner.invoke(cli, ["sic", "--identity", "Test test@example.com", "--data-dir", str(tmp_path)])
    assert again.exit_code == 0, again.output
    assert calls == []


def test_sic_out_option_moves_series_and_report(runner, tmp_path, monkeypatch):
    _fake_fsds(monkeypatch)
    out = tmp_path / "custom" / "sic.parquet"
    out.parent.mkdir()

    result = runner.invoke(
        cli, ["sic", "--identity", "Test test@example.com", "--data-dir", str(tmp_path), "--out", str(out)]
    )

    assert result.exit_code == 0, result.output
    assert out.exists()
    assert (tmp_path / "custom" / "sic.report.json").exists()
    assert not (tmp_path / "pit_sic.parquet").exists()


def test_sic_rejects_a_malformed_identity_before_any_request(runner, tmp_path, monkeypatch):
    calls = _fake_fsds(monkeypatch)

    result = runner.invoke(cli, ["sic", "--identity", "not-an-identity", "--data-dir", str(tmp_path)])

    assert result.exit_code != 0
    assert "identity" in result.output.lower()
    assert calls == []


# --- dei-class -------------------------------------------------------------


def _fake_fsnds(monkeypatch, tmp_path):
    """Serve the FSNDS index and its one archive (Alphabet's and Erie's 10-Qs) from the test fixtures."""
    from pitedgar import dei_class as dei_class_mod
    from tests.test_dei_class import FakeSec, archive

    fake = FakeSec({"2024_10_notes.zip": archive(tmp_path, "2024_10").read_bytes()})
    monkeypatch.setattr(dei_class_mod.requests, "get", fake)
    return fake


def test_dei_class_builds_the_series_under_the_data_dir(runner, tmp_path, monkeypatch):
    fake = _fake_fsnds(monkeypatch, tmp_path)
    data = tmp_path / "data"

    result = runner.invoke(cli, ["dei-class", "--identity", "Test test@example.com", "--data-dir", str(data)])

    assert result.exit_code == 0, result.output
    assert (data / "fsnds" / "dei_2024_10_notes.parquet").exists()
    df = pd.read_parquet(data / "dei_class_shares.parquet")
    assert sorted(df.loc[df["cik"] == "0001652044", "member"]) == [
        "CapitalClassC",
        "CommonClassA",
        "CommonClassB",
    ]
    report = json.loads((data / "dei_class_shares.report.json").read_text())
    assert report["filings"] == 2
    assert "dei_class_shares: 5 rows, 2 filings, 2 CIKs" in result.output

    # published archives are immutable: a second run only reads the index again
    fake.urls.clear()
    again = runner.invoke(cli, ["dei-class", "--identity", "Test test@example.com", "--data-dir", str(data)])
    assert again.exit_code == 0, again.output
    assert len(fake.urls) == 1


def test_dei_class_out_option_moves_series_and_report(runner, tmp_path, monkeypatch):
    _fake_fsnds(monkeypatch, tmp_path)
    data = tmp_path / "data"
    out = tmp_path / "custom" / "classes.parquet"

    result = runner.invoke(
        cli,
        ["dei-class", "--identity", "Test test@example.com", "--data-dir", str(data), "--out", str(out)],
    )

    assert result.exit_code == 0, result.output
    assert out.exists()
    assert (tmp_path / "custom" / "classes.report.json").exists()
    assert not (data / "dei_class_shares.parquet").exists()


def test_dei_class_rejects_a_malformed_identity_before_any_request(runner, tmp_path, monkeypatch):
    fake = _fake_fsnds(monkeypatch, tmp_path)

    result = runner.invoke(cli, ["dei-class", "--identity", "not-an-identity", "--data-dir", str(tmp_path)])

    assert result.exit_code != 0
    assert "identity" in result.output.lower()
    assert fake.urls == []


# --- build runs offline ----------------------------------------------------


def test_build_does_not_need_an_identity(runner, tmp_path):
    pd.DataFrame({"cik": ["0000320193"]}, index=pd.Index(["AAPL"], name="ticker")).to_parquet(
        tmp_path / "ticker_cik_map.parquet"
    )
    _seed_companyfacts(
        tmp_path,
        {
            "0000320193": {
                "facts": {
                    "us-gaap": {
                        "Revenues": {
                            "units": {
                                "USD": [
                                    {
                                        "start": "2022-01-01",
                                        "end": "2022-12-31",
                                        "filed": "2023-02-01",
                                        "val": 1.0e9,
                                        "form": "10-K",
                                        "accn": "A1",
                                    }
                                ]
                            }
                        }
                    }
                }
            }
        },
    )

    result = runner.invoke(cli, ["build", "--data-dir", str(tmp_path), "--workers", "1"])

    assert result.exit_code == 0, result.output
    assert pd.read_parquet(tmp_path / "pit_financials.parquet")["ticker"].tolist() == ["AAPL"]


def _revenue_facts(val):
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
                                "val": val,
                                "form": "10-K",
                                "accn": "A1",
                            }
                        ]
                    }
                }
            }
        }
    }


def test_build_picks_up_tickers_that_map_added(runner, tmp_path, mocker):
    import pitedgar.mapping as mapping_mod

    def company(ticker):
        c = mocker.MagicMock()
        c.cik = {"AAPL": 320193, "MSFT": 789019}[ticker]
        c.name, c.sic, c.fiscal_year_end, c.exchange = ticker, "3571", "12-31", "NASDAQ"
        return c

    mocker.patch.object(mapping_mod.edgar, "set_identity")
    mocker.patch.object(mapping_mod.edgar, "Company", side_effect=company)
    mocker.patch.object(mapping_mod.time, "sleep")
    _seed_companyfacts(tmp_path, {"0000320193": _revenue_facts(1.0e9), "0000789019": _revenue_facts(2.0e9)})
    tickers = tmp_path / "tickers.txt"
    common = ["--data-dir", str(tmp_path)]
    identity = ["--identity", "Test test@example.com"]

    tickers.write_text("AAPL\n")
    assert runner.invoke(cli, ["map", "--tickers", str(tickers), *identity, *common]).exit_code == 0
    assert runner.invoke(cli, ["build", "-j", "1", *common]).exit_code == 0

    tickers.write_text("AAPL\nMSFT\n")
    assert runner.invoke(cli, ["map", "--tickers", str(tickers), *identity, *common]).exit_code == 0
    result = runner.invoke(cli, ["build", "-j", "1", *common])

    assert result.exit_code == 0, result.output
    assert sorted(pd.read_parquet(tmp_path / "pit_financials.parquet")["ticker"].unique()) == ["AAPL", "MSFT"]
