# pitedgar

[![CI](https://github.com/arielNacamulli/pitedgar/actions/workflows/ci.yml/badge.svg)](https://github.com/arielNacamulli/pitedgar/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/pitedgar.svg)](https://pypi.org/project/pitedgar/)
[![Python versions](https://img.shields.io/pypi/pyversions/pitedgar.svg)](https://pypi.org/project/pitedgar/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Point-in-time SEC EDGAR financial data pipeline.

Downloads SEC EDGAR `companyfacts.zip`, parses XBRL JSON facts into a local
parquet file, and exposes a query API with **zero look-ahead bias** — every
value is stamped with the `filed` date (when the data was actually available
to the market), not the period-end date.

---

## Installation

```bash
pip install pitedgar
# or with Poetry
poetry install
```

---

## Quick start

```python
from pathlib import Path
from pitedgar import PitEdgarConfig, build_cik_map, download_bulk, parse_all, PitQuery

config = PitEdgarConfig(
    edgar_identity="Mario Rossi mario@example.com",  # required by SEC
    data_dir=Path("./data"),
)

# Step 1 — one-shot ticker → CIK mapping
tickers = ["AAPL", "MSFT", "JPM", "GOOGL"]
cik_map = build_cik_map(tickers, config)

# Step 2 — download ~1.5 GB bulk ZIP (do this periodically, not every run)
download_bulk(config)

# Step 3 — parse JSON → parquet (sub-minute for 500 companies)
master = parse_all(config, cik_map)

# Step 4 — query
q = PitQuery(config.data_dir / "pit_financials.parquet")

# What revenue figure was available to the market on 2022-06-30?
result = q.as_of(["AAPL", "MSFT"], "us-gaap:Revenues", "2022-06-30")

# Full history
hist = q.history("AAPL", "us-gaap:NetIncomeLoss", freq="A")

# Portfolio cross-section signal
xs = q.cross_section("us-gaap:NetIncomeLoss", "2023-12-31")
```

---

## CLI

```bash
# Resolve tickers (tickers.txt has one ticker per line) to today's holder of each ticker
pitedgar map --tickers tickers.txt --identity "Name name@email.com"

# ...or take the issuer map from a CSV of ticker,cik rows, with no EDGAR lookup
pitedgar map --issuers issuers.csv

# Download bulk ZIP
pitedgar fetch --identity "Name name@email.com"

# Parse to parquet (offline; re-parses only when the map or settings changed)
pitedgar build

# Query a single value
pitedgar query --ticker AAPL --concept us-gaap:Revenues --as-of 2023-06-30

# Cover-page share counts per share class (multi-class issuers), from the
# SEC Financial Statement and Notes data sets; the first run downloads ~28 GB
pitedgar dei-class --identity "Name name@email.com"
```

`dei_class_shares.parquet` has one row per cover-page share count of every
XBRL filing since 2009: `cik, accession, form, filed, period, end, axis, member,
segments, val, quality`. A class count has `axis == "ClassOfStock"` and its
class in `member` (`CommonClassA`, `CapitalClassC`, …). An undimensioned
total has neither. `end` is the count's as-of date and `filed` is the
point-in-time stamp.

`map --tickers` asks EDGAR who holds each ticker *today*, which is the wrong
company for a recycled ticker (an old index member whose symbol was later
reused). When you know each issuer's CIK, state it: `map --issuers` takes the
file as the issuer map, replacing the stored one. The `ticker` column is the
label the artefacts carry (`pit_financials.ticker`, `dei_shares.cticker`), so it
can be any handle you use (a security id, say); one CIK may carry several
labels, but a label with two CIKs is rejected.

Everything lives under `--data-dir` (default `./data`); `pitedgar.store`
documents the layout (`ticker_cik_map.parquet`, `companyfacts/`,
`pit_financials.parquet`, `dei_shares.parquet`, `pit_sic.parquet`,
`dei_class_shares.parquet`, …).

---

## Key design decisions

| Decision | Rationale |
|---|---|
| `filed` as PIT timestamp | The date the filing was submitted to SEC — this is when information became public |
| Deduplication keeps each distinct value of a `(concept, end, period kind)` fact, from the filing that first reported it | Companies refile restated figures (each kept from its own `filed`) and repeat unchanged comparatives (dropped); a 10-K's fiscal year and its Q4 are separate facts |
| Raw USD values, no scale conversion | SEC reports values as-filed; downstream code applies any needed normalization |
| Local parquet, no runtime HTTP | Queries run at DataFrame speed with no network dependency |

---

## Supported XBRL concepts (defaults)

See `pitedgar.config.DEFAULT_CONCEPTS` for the full list, which includes
revenues, net income, assets, liabilities, equity, EPS, cash, debt, operating
cash flow, capex, and R&D expense.

---

## Examples

- [`examples/fcf_sp500.py`](examples/fcf_sp500.py) — S&P 500 free cash flow benchmark: fetches constituents, builds the parquet, and queries FCF cross-sections across 20 quarters. Useful as an end-to-end performance reference.

---

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup instructions, coding conventions, and the PR process.

---

## License

[MIT](LICENSE)
