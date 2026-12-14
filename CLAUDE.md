# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install dependencies
poetry install

# Run all tests
pytest

# Run a single test file
pytest tests/test_parser.py

# Run a single test
pytest tests/test_parser.py::test_parse_company_pit_deduplication

# Run the CLI
pitedgar --help
pitedgar map --tickers tickers.txt --identity "Name name@email.com"
pitedgar map --issuers issuers.csv           # ticker,cik rows taken as the map, no EDGAR lookup
pitedgar fetch --identity "Name name@email.com"
pitedgar build
pitedgar query --ticker AAPL --concept Revenues --as-of 2023-01-01
pitedgar dei-class --identity "Name name@email.com"   # per-class cover share counts (first run: ~28 GB download)
```

## Architecture

This is a 4-stage point-in-time financial data pipeline for SEC EDGAR data. "Point-in-time" means data is timestamped by `filed` date, not period-end date, to prevent look-ahead bias in backtesting.

**Pipeline stages:**

1. **`mapping.py`** — The issuer map (`ticker_cik_map.parquet`): ticker symbols resolved → CIK numbers via `edgartools.Company()` (today's holder of each ticker), or read from a `ticker,cik` CSV (`read_issuer_file`, `map --issuers`) when the caller knows each issuer's CIK, as for recycled tickers. The ticker is a label the artefacts carry; one label with two CIKs is rejected
2. **`downloader.py`** — Bulk download `companyfacts.zip` (~1.5GB) from SEC EDGAR and extract to `data/companyfacts/`
3. **`parser.py`** — Parse per-company JSON files into a master `pit_financials.parquet`. Key logic: a fact is `(concept, end, period kind)`, the kind (`periods.period_kind`: instant, quarterly, annual, other) telling a fiscal year from the Q4 ending the same day. Each fact keeps its earliest filing and every later filing whose value changed (a restatement keeps its own `filed`); later filings repeating it unchanged are dropped. Within one filing a discrete quarter beats a year-to-date figure with the same end. A change to which rows are kept must bump `store.PARSER_VERSION`. The master is never one DataFrame: `build_financials` collects a dictionary-encoded Arrow table per issuer and `ArtefactStore.write_financials_batches` writes it in row groups (a full build peaks ~1.5 GB, #48); `parse_all` is `build_financials` plus reading the result back.
4. **`query.py`** — `PitQuery` class loads the parquet and exposes `as_of()`, `history()`, `cross_section()`, `ttm()` and `ttm_cross_section()`, all enforcing no look-ahead bias. Where one period end has both a quarterly fact and another duration (a 10-K tagging the year and its Q4), the methods keeping one value per end return the quarter; the annual value is in `history(freq="A")` and feeds TTM.

**`config.py`** — `PitEdgarConfig` (Pydantic model) is the single config object threaded through all stages. Contains `DEFAULT_CONCEPTS` (15 curated XBRL metrics; the config's `concepts` defaults to `None`, every us-gaap concept) and `DEFAULT_FORMS` (10-K, 10-K/A, 10-Q, 10-Q/A, 20-F, 20-F/A).

**`store.py`** — `ArtefactStore` is the data directory: the only place that knows artefact file names (layout in its module docstring), reads and writes each artefact atomically, and decides whether a cached `pit_financials.parquet` is current (from the provenance recorded in its parquet footer). The issuer map has one shape everywhere: ticker-indexed, `cik` as a 10-digit string (`normalize_issuer_map`; CIK padding is `util.normalize_cik`). New stages read and write through the store; never hardcode a file name.

**`dei.py`, `sic.py`, `dei_class.py`** — side stages beside the pipeline. `dei` reads cover-page share counts from companyfacts, which hold no dimensioned fact. `sic` builds the PIT SIC series from the Financial Statement Data Sets (`fsds/`). `dei_class` builds per-class cover-page share counts from the Financial Statement and Notes data sets (`fsnds/`; a month-end-rounded `ddate` minus `datp` days is the exact date). Each source decision is recorded in its module docstring.

**`cli.py`** — Click-based CLI wrapping the pipeline stages, plus `dei`, `sic` and `dei-class`. All commands take `--data-dir`; those that contact SEC (`map --tickers`, `fetch`, `sic`, `dei-class`) take `--identity` (SEC User-Agent string), validated by `PitEdgarConfig`. A missing artefact surfaces as an `ArtefactMissingError` naming the step to run.

**Data flow:** `data/ticker_cik_map.parquet` → `data/companyfacts/*.json` → `data/pit_financials.parquet`

**Unit selection in parser:** a tag is read under the first of its units the companyfacts entry has. EPS reads `"USD/shares"`, then `"shares"`, then `"USD"`; share counts (`CommonStockSharesOutstanding`) `"shares"` first; every other concept `"USD"`, then `"shares"`, then `"USD/shares"` (#49). Per-share and share rows get the tight comparison tolerance and are never scale-corrected.
