"""ArtefactStore: the data directory's layout, the issuer map, and artefact provenance."""

from __future__ import annotations

import json

import pandas as pd
import pyarrow.parquet as pq
import pytest

import pitedgar.store as store_module
from pitedgar.config import PitEdgarConfig
from pitedgar.store import (
    ArtefactMissingError,
    ArtefactStore,
    cik_to_ticker,
    load_issuer_map,
    normalize_issuer_map,
)
from pitedgar.util import normalize_cik


def _canonical(tickers, ciks, **extra):
    return pd.DataFrame({"cik": ciks, **extra}, index=pd.Index(tickers, name="ticker"))


# --- layout ----------------------------------------------------------------


def test_layout_is_the_on_disk_contract(tmp_path):
    # pitdata and users' scripts read these names directly: changing one is a breaking change.
    store = ArtefactStore(tmp_path)
    assert store.issuer_map_path == tmp_path / "ticker_cik_map.parquet"
    assert store.bulk_zip_path == tmp_path / "companyfacts.zip"
    assert store.facts_dir == tmp_path / "companyfacts"
    assert store.financials_path == tmp_path / "pit_financials.parquet"
    assert store.dei_shares_path == tmp_path / "dei_shares.parquet"
    assert store.fsds_dir == tmp_path / "fsds"
    assert store.pit_sic_path == tmp_path / "pit_sic.parquet"
    assert store.fsnds_dir == tmp_path / "fsnds"
    assert store.dei_class_shares_path == tmp_path / "dei_class_shares.parquet"


def test_facts_dir_can_live_elsewhere(tmp_path):
    assert ArtefactStore(tmp_path, facts_dir=tmp_path / "x").facts_dir == tmp_path / "x"


# --- CIKs ------------------------------------------------------------------


@pytest.mark.parametrize("raw", [320193, "320193", "0000320193", " 320193 ", 320193.0])
def test_normalize_cik_pads_to_ten_digits(raw):
    assert normalize_cik(raw) == "0000320193"


@pytest.mark.parametrize("raw", [-1, 10_000_000_000, "abc", "", None, float("nan"), 3.5, True])
def test_normalize_cik_rejects_what_is_not_a_cik(raw):
    with pytest.raises(ValueError):
        normalize_cik(raw)


# --- the issuer map: one shape ---------------------------------------------


def test_issuer_map_round_trips_in_one_shape(tmp_path):
    store = ArtefactStore(tmp_path)
    written = store.write_issuer_map(
        pd.DataFrame({"ticker": ["AAPL", "MSFT"], "cik": [320193, "789019"], "name": ["Apple", "Microsoft"]})
    )
    read = store.read_issuer_map()
    for df in (written, read):
        assert df.index.name == "ticker"
        assert df.index.tolist() == ["AAPL", "MSFT"]
        assert df["cik"].tolist() == ["0000320193", "0000789019"]
        assert df["name"].tolist() == ["Apple", "Microsoft"]


def test_issuer_map_accepts_any_index_name_as_the_ticker(tmp_path):
    store = ArtefactStore(tmp_path)
    store.write_issuer_map(_canonical(["AAPL"], ["320193"]).rename_axis("symbol"))
    assert store.read_issuer_map().index.tolist() == ["AAPL"]
    assert store.read_issuer_map().index.name == "ticker"


def test_issuer_map_without_tickers_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="ticker"):
        ArtefactStore(tmp_path).write_issuer_map(pd.DataFrame({"cik": ["320193"]}))


def test_issuer_map_drops_unusable_ciks_and_duplicate_pairs(tmp_path):
    store = ArtefactStore(tmp_path)
    df = store.write_issuer_map(
        pd.DataFrame({"ticker": ["AAPL", "AAPL", "BAD", "NONE"], "cik": ["320193", 320193, "x", None]})
    )
    assert df.index.tolist() == ["AAPL"]


def test_missing_issuer_map_names_the_step_that_makes_it(tmp_path):
    with pytest.raises(ArtefactMissingError, match="pitedgar map") as exc:
        ArtefactStore(tmp_path).read_issuer_map()
    assert isinstance(exc.value, FileNotFoundError)
    assert "ticker_cik_map.parquet" in str(exc.value)


def test_known_issuers_prefers_the_map(tmp_path):
    store = ArtefactStore(tmp_path)
    store.write_issuer_map(_canonical(["AAPL"], ["320193"]))
    pd.DataFrame({"ticker": ["MSFT"], "cik": ["0000789019"]}).to_parquet(store.financials_path, index=False)
    assert store.known_issuers().index.tolist() == ["AAPL"]


def test_known_issuers_falls_back_to_the_financials(tmp_path):
    store = ArtefactStore(tmp_path)
    pd.DataFrame(
        {
            "ticker": ["MSFT", "MSFT", "AAPL"],
            "cik": ["0000789019"] * 2 + ["0000320193"],
            "val": [1.0, 2.0, 3.0],
        }
    ).to_parquet(store.financials_path, index=False)
    issuers = store.known_issuers()
    assert issuers.index.tolist() == ["MSFT", "AAPL"]
    assert issuers.columns.tolist() == ["cik"]


def test_known_issuers_without_either_file(tmp_path):
    with pytest.raises(ArtefactMissingError) as exc:
        ArtefactStore(tmp_path).known_issuers()
    assert "ticker_cik_map.parquet" in str(exc.value)
    assert "pit_financials.parquet" in str(exc.value)


def test_load_issuer_map_reads_only_tickers_and_ciks(tmp_path):
    path = tmp_path / "anything.parquet"
    pd.DataFrame({"ticker": ["AAPL"], "cik": ["320193"], "val": [1.0]}).to_parquet(path, index=False)
    issuers = load_issuer_map(path)
    assert issuers.columns.tolist() == ["cik"]
    assert issuers.loc["AAPL", "cik"] == "0000320193"


def test_cik_to_ticker_first_ticker_wins():
    issuers = pd.DataFrame({"ticker": ["GOOGL", "GOOG", "AAPL"], "cik": [1652044, 1652044, 320193]})
    assert cik_to_ticker(issuers) == {"0001652044": "GOOGL", "0000320193": "AAPL"}


# --- pit_financials: what it was derived from -------------------------------


def _config(tmp_path, **kw):
    return PitEdgarConfig(edgar_identity="Test test@example.com", data_dir=tmp_path, **kw)


def _master(issuers):
    return pd.DataFrame(
        {
            "ticker": list(issuers.index),
            "cik": list(issuers["cik"]),
            "concept": "us-gaap:Revenues",
            "val": 1.0,
        }
    )


@pytest.fixture
def built(tmp_path):
    """A store whose pit_financials was built from AAPL + MSFT with default settings."""
    store, config = ArtefactStore(tmp_path), _config(tmp_path)
    issuers = normalize_issuer_map(_canonical(["AAPL", "MSFT"], [320193, 789019]))
    store.write_financials(_master(issuers), issuers, config)
    return store, config, issuers


def test_financials_read_back_unchanged(built):
    store, _, issuers = built
    pd.testing.assert_frame_equal(store.read_financials(), _master(issuers))
    pd.testing.assert_frame_equal(pd.read_parquet(store.financials_path), _master(issuers))


def test_financials_are_current_for_what_they_were_built_from(built):
    store, config, issuers = built
    current = store.current_financials(issuers, config)
    assert current is not None
    assert sorted(current["ticker"]) == ["AAPL", "MSFT"]


def test_financials_cover_a_subset_of_their_issuers(built):
    store, config, issuers = built
    assert store.current_financials(issuers.loc[["AAPL"]], config) is not None


def test_financials_go_stale_when_the_map_gains_a_ticker(built):
    store, config, issuers = built
    grown = pd.concat([issuers, _canonical(["JPM"], ["0000019617"])])
    assert store.current_financials(grown, config) is None


def test_financials_go_stale_when_a_ticker_moves_to_another_cik(built):
    store, config, _ = built
    moved = _canonical(["AAPL", "MSFT"], ["0000320193", "0000000001"])
    assert store.current_financials(moved, config) is None


@pytest.mark.parametrize(
    "change",
    [
        {"concepts": ["us-gaap:Revenues"]},
        {"forms": ["10-K"]},
        {"scale_correction": "auto"},
        {"scale_correction_threshold": 5.0},
        {"lossy_aliases_enabled": True},
    ],
)
def test_financials_go_stale_when_parse_settings_change(built, tmp_path, change):
    store, _, issuers = built
    assert store.current_financials(issuers, _config(tmp_path, **change)) is None


def test_financials_ignore_concept_and_form_order(tmp_path):
    store = ArtefactStore(tmp_path)
    issuers = normalize_issuer_map(_canonical(["AAPL"], [320193]))
    store.write_financials(_master(issuers), issuers, _config(tmp_path, forms=["10-K", "10-Q"]))
    assert store.current_financials(issuers, _config(tmp_path, forms=["10-Q", "10-K"])) is not None


def test_financials_go_stale_when_the_bulk_zip_changes(tmp_path):
    store, config = ArtefactStore(tmp_path), _config(tmp_path)
    issuers = normalize_issuer_map(_canonical(["AAPL"], [320193]))
    store.bulk_zip_sha256_path.write_text("a" * 64)
    store.write_financials(_master(issuers), issuers, config)
    assert store.current_financials(issuers, config) is not None

    store.bulk_zip_sha256_path.write_text("b" * 64)  # `pitedgar fetch --force` fetched a newer ZIP
    assert store.current_financials(issuers, config) is None


def test_financials_go_stale_when_the_parser_changes(built, monkeypatch):
    store, config, issuers = built
    monkeypatch.setattr(store_module, "PARSER_VERSION", store_module.PARSER_VERSION + 1)
    assert store.current_financials(issuers, config) is None


def test_financials_recorded_before_the_parser_version_are_stale(built):
    # recorded by pitedgar before #44, whose parser kept a Q4 and dropped the annual with the same end
    store, config, issuers = built
    table = pq.read_table(store.financials_path)
    recorded = json.loads(table.schema.metadata[b"pitedgar.provenance"])
    del recorded["derived_from"]["parser_version"]
    metadata = {**table.schema.metadata, b"pitedgar.provenance": json.dumps(recorded).encode()}
    pq.write_table(table.replace_schema_metadata(metadata), store.financials_path)

    assert store.current_financials(issuers, config) is None


def test_financials_without_a_record_are_reused(tmp_path):
    # written by pitedgar <= 0.4 or by hand: nothing says what they came from
    store, config = ArtefactStore(tmp_path), _config(tmp_path)
    issuers = normalize_issuer_map(_canonical(["AAPL"], [320193]))
    _master(issuers).to_parquet(store.financials_path, index=False)
    assert store.current_financials(issuers, config) is not None


def test_absent_financials_are_not_current(tmp_path):
    store = ArtefactStore(tmp_path)
    assert store.current_financials(_canonical(["AAPL"], [320193]), _config(tmp_path)) is None
    with pytest.raises(ArtefactMissingError, match="pitedgar build"):
        store.read_financials()


# --- dei_shares and pit_sic ------------------------------------------------


def test_dei_shares_round_trip(tmp_path):
    store = ArtefactStore(tmp_path)
    df = pd.DataFrame({"cticker": ["AAPL"], "cik": ["0000320193"], "val": [1.0], "quality": ["ok"]})
    assert store.write_dei_shares(df) == store.dei_shares_path
    pd.testing.assert_frame_equal(store.read_dei_shares(), df)

    elsewhere = tmp_path / "out" / "shares.parquet"
    assert store.write_dei_shares(df, dest=elsewhere) == elsewhere
    pd.testing.assert_frame_equal(pd.read_parquet(elsewhere), df)


def test_pit_sic_is_written_with_its_report(tmp_path):
    store = ArtefactStore(tmp_path)
    df = pd.DataFrame({"cik": ["0000000001"], "sic": [2911]})
    assert store.write_pit_sic(df, {"rows": 1}) == store.pit_sic_path
    pd.testing.assert_frame_equal(store.read_pit_sic(), df)
    assert json.loads((tmp_path / "pit_sic.report.json").read_text()) == {"rows": 1}

    elsewhere = tmp_path / "out" / "sic.parquet"
    store.write_pit_sic(df, {"rows": 1}, dest=elsewhere)
    assert (tmp_path / "out" / "sic.report.json").exists()


def test_dei_class_shares_are_written_with_their_report(tmp_path):
    store = ArtefactStore(tmp_path)
    df = pd.DataFrame({"cik": ["0001652044"], "member": ["CommonClassA"], "val": [5.8e9]})
    assert store.write_dei_class_shares(df, {"rows": 1}) == store.dei_class_shares_path
    pd.testing.assert_frame_equal(store.read_dei_class_shares(), df)
    assert json.loads((tmp_path / "dei_class_shares.report.json").read_text()) == {"rows": 1}

    elsewhere = tmp_path / "out" / "classes.parquet"
    store.write_dei_class_shares(df, {"rows": 1}, dest=elsewhere)
    assert (tmp_path / "out" / "classes.report.json").exists()


def test_missing_derived_artefacts_name_their_step(tmp_path):
    store = ArtefactStore(tmp_path)
    with pytest.raises(ArtefactMissingError, match="pitedgar dei"):
        store.read_dei_shares()
    with pytest.raises(ArtefactMissingError, match="pitedgar sic"):
        store.read_pit_sic()
    with pytest.raises(ArtefactMissingError, match="pitedgar dei-class"):
        store.read_dei_class_shares()
    with pytest.raises(ArtefactMissingError, match="pitedgar fetch"):
        store.require(store.facts_dir)
