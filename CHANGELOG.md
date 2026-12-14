# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.5.0] - 2026-12-14

### Added
- **Cover-page share counts per share class** (#45): `pitedgar dei-class`
  builds `dei_class_shares.parquet`. For each XBRL filing it holds every
  `dei:EntityCommonStockSharesOutstanding` fact with its dimension: the
  undimensioned total and each class count, with the class member
  (`axis` `ClassOfStock`, `member` e.g. `CommonClassA`). Multi-class issuers
  tag their cover counts per class, which companyfacts (and so `dei_shares`)
  drops. Alphabet's A/B/C, Erie's A/B and Berkshire's A/B are there. The
  source is the SEC Financial Statement and Notes data sets (2009 onward,
  every CIK, every form), PIT by `filed`. `end` is the exact as-of date of the
  count. FSNDS rounds the date to a month end, and the build undoes that.
  The first run downloads about 28 GB, once: each archive leaves a slim
  slice under `fsnds/` and its zip is deleted. FSNDS quotes loosely (a value
  holding a tab is quoted, yet a cut-short footnote can open a quote it never
  closes), so each line is a record, split on tabs, with a quoted run rejoined
  only when the line has too many values; a needed record that still doesn't
  fit fails loud. Duplicates and conflicting
  counts are reported in `dei_class_shares.report.json`, and rows carry the
  `dei_shares` quality flags, per class. Decision record in
  `pitedgar/dei_class.py` and issue #45.
- `pitedgar.dei.quality_flags`: the `dei_shares` quality rule, public so
  `dei_class` applies the same flags.
- **`pitedgar map --issuers FILE`** (#43): takes the issuer map from a CSV of
  `ticker,cik` rows, replacing the stored one, with no EDGAR lookup (and no
  `--identity`). For callers that know each issuer's CIK: `map --tickers`
  resolves a ticker to its holder today, the wrong company for a recycled one.
  The ticker is the label the artefacts carry; one CIK may have several labels,
  a label with two CIKs is rejected. `pitedgar.mapping.read_issuer_file` reads
  the file in the store's issuer-map shape. `--tickers` is unchanged, but
  `--identity` is now required only with it.
- **PIT SIC series** (#40): `pitedgar sic` builds `pit_sic.parquet` — for
  each CIK, the SIC in force as of any date with filed-date semantics —
  from the SEC Financial Statement Data Sets quarterly `sub.txt` files
  (2009q2 onward; slim per-quarter slices cached under `fsds/`, source
  zips discarded). All forms kept with a `form` column; invalid SICs and
  same-day conflicts counted in `pit_sic.report.json`, never silently
  dropped. Decision record in `pitedgar/sic.py` and issue #40.
- **`pitedgar.store.ArtefactStore`**: the data directory as one module. It owns
  every artefact file name (the layout is unchanged), typed atomic reads and
  writes for each artefact, and errors that name the step producing a missing
  file. Not exported from the top-level `pitedgar` package yet.
- **One issuer-map shape**: ticker-indexed DataFrame, `cik` as a 10-digit
  string. `pitedgar.store.normalize_issuer_map` turns any shape in circulation
  (ticker as index or column, integer or unpadded CIKs) into it;
  `pitedgar.util.normalize_cik` is the single CIK-padding rule.
- **`pit_financials.parquet` records what it was derived from** in its parquet
  footer (key `pitedgar.provenance`): the issuers, the parse settings, the
  SHA-256 of the bulk ZIP, the pitedgar version. Columns are unchanged.

### Changed
- **`parse_all` / `pitedgar build` re-parse a stale master** instead of
  returning any existing `pit_financials.parquet`. Stale means: the issuer map
  has a ticker (or a ticker→CIK pair) the master was not built for, the
  concepts/forms/scale-correction/lossy-alias settings differ, or
  `companyfacts.zip` changed. A request for a subset of the master's issuers is
  still served from it. A master without a provenance record (built by ≤ 0.4.0
  or by hand) is reused as before, with a warning; `--force` / `force=True`
  still always re-parses.
- **The provenance records the parser version** (`pitedgar.store.PARSER_VERSION`,
  now 3): a master parsed by another version, or recorded before the version
  existed, is stale, so the next `pitedgar build` re-parses a master built
  before #44.
- `parse_all` accepts the issuer map with ticker as a column and with integer
  or unpadded CIKs (these used to look for `CIK320193.json` and parse nothing).
- `pitedgar build` no longer requires `--identity`: it runs offline. The option
  is still accepted, and still checked, so existing scripts keep working.
- `pitedgar sic` checks `--identity` with the same rule as `map` and `fetch`,
  before any request (it used to send whatever it was given).
- `pitedgar dei --map-parquet` must point to an existing file; it used to fall
  back silently to `pit_financials.parquet`. The map may hold tickers as a
  column or as the index.
- `pitedgar.sic.build_pit_sic` raises `SicExtractionError` on a non-numeric CIK
  in `sub.txt` instead of zero-padding it as text.
- `build_cik_map`'s docstring now flags that its `sic` column is the issuer's
  SIC on the day the ticker was resolved (look-ahead if used historically);
  use `pit_sic.parquet` for industry as of a date. The column is unchanged.
- `examples/fetch_earnings.py` uses the library's TTM (`PitQuery.ttm`) and
  parser instead of its own 4-quarter sum, whose 400-day span check let a
  missing quarter through (#47). It takes `--identity` like the other examples
  and no longer shows EPS, which summed quarterly EPS.

### Fixed
- **Per-share amounts are read** (#49). companyfacts files them under the unit
  `USD/shares`, which the parser never tried, so `EarningsPerShareBasic` held
  only what a filer put under another unit. The EPS concepts now read
  `USD/shares` first (then `shares`, where a few filers put EPS by mistake,
  then `USD`); every other concept keeps `USD`, then `shares`, and reads
  `USD/shares` last, so a per-share concept tagged only there is read and no
  concept that had a `USD` or `shares` unit changes. Per-share rows are
  compared with the tight tolerance and never scale-corrected. On the
  2026-12-09 companyfacts (1,559 issuers): `EarningsPerShareBasic` 32 rows in
  6 issuers → 105,012 in 1,472, `EarningsPerShareDiluted` 34 in 7 → 105,434
  in 1,473; 111 per-share concepts appear (186,729 rows), 19 more grow
  (dividends per share, par values, per-share income from continuing
  operations).
- **Net income from continuing operations fills a missing `NetIncomeLoss`**
  (#49). `IncomeLossFromContinuingOperations` (attributable to the parent,
  without discontinued operations) is a fallback alias of `NetIncomeLoss`,
  like the continuing-operations operating cash flow of #47: read by
  default, only where a filing tags no `NetIncomeLoss` for the period, its
  rows carrying the tag in `alias_source`; the tag stays a concept of its
  own. On the same companyfacts it adds 3,525 rows (2,650 facts, 726 annual
  rows) in 201 issuers, 8 of which had no `NetIncomeLoss` at all.
  `PARSER_VERSION` is 4 for both, and the next `pitedgar build` re-parses:
  the master grows from 15,382,007 to 16,068,313 rows.
- **A TTM is re-dated only when it changes** (#47). `ttm()` and
  `ttm_cross_section()` emitted a TTM at every filing date, so a filing that
  only restates an old quarter, outside the four-quarter window, re-emitted
  the unchanged TTM with a newer `filed`, and it looked fresher than it is to
  a consumer carrying values forward by `filed`. A filing date now gives a TTM
  only when its value or the quarters it covers change; `ttm_cross_section`
  keeps the earlier `filed` and `age_days` in between.
- **A 16-week quarter is a quarter** (#47). Issuers on a 52-week calendar of
  4-week periods report one 16-week quarter a year (the Q1 of AAP, ACI, KR,
  JACK; the Q4 of COST): 111 days from start to end, over the 105-day quarterly
  bound, so every four-quarter window missed a quarter and, since #46, they had
  no TTM at all. `periods.Q_MAX` is now 112, for the quarter's duration and for
  the gap between consecutive quarter ends; a missing quarter still fails the
  gap (two quarters are at least 168 days). The 17-week quarter of a 53-week year
  (118 days) is left out: 113–121 days is mostly stub periods around a merger or
  an emergence from bankruptcy. `history(freq="Q")` and the methods keeping one
  value per period end now treat 106–112-day periods as quarters. The parser
  keys them as quarters too, so `PARSER_VERSION` is 3 and the next
  `pitedgar build` re-parses.
- **Operating cash flow tagged only for continuing operations is read** (#47).
  Some 10-Ks tag the year only as
  `NetCashProvidedByUsedInOperatingActivitiesContinuingOperations` (ABBV
  FY2016–FY2018), so `NetCashProvidedByUsedInOperatingActivities` had no annual,
  no Q4 could be derived, and the TTM was lost: the largest cause of lost
  operating-cash-flow TTM. The tag is now a fallback alias
  (`pitedgar.config.FALLBACK_CONCEPT_ALIASES`): lossy, since it leaves out
  discontinued operations, but read by default, whatever
  `lossy_aliases_enabled` says. It fills the total only where a filing has no
  total for that period, and those rows carry the tag in `alias_source`. The
  tag also stays a concept of its own. `ProfitLoss` → `NetIncomeLoss` is
  unchanged (opt-in). `PARSER_VERSION` is 3.
- **TTM sums four consecutive quarters** (#46). `ttm()` and
  `ttm_cross_section()` summed the four latest quarter ends whenever they
  spanned at most 400 days, so a fiscal year whose Q4 is neither tagged nor
  derivable gave Q1–Q3 plus the next Q1 (AIG at 2010-05-07), and a second end
  inside one quarter counted that quarter twice. Adjacent ends must now lie
  `Q_MIN`–`Q_MAX` (60–105; 60–112 since #47) days apart; otherwise that filing
  gives no TTM, and `ttm_cross_section` keeps the previous one with its own
  `filed` and `age_days` (NaN if there is none). `max_ttm_span_days` still caps
  the span, and `None` still turns the guard off.
- **A Q4 is derived when Q1–Q3 are complete only after the 10-K** (#46). The Q4
  (annual − Q1 − Q2 − Q3) used to need the three quarters filed by the 10-K
  date, so a first XBRL year, whose Q1 arrives as next year's comparative, had
  no Q4 and so no TTM for a year. It is now dated on the latest filing date of
  the annual and the three quarters, never earlier, unless a Q4 is already
  tagged by then (AIG: −5,145m at 2010-05-07).
- **The derived-Q4 sanity check measures against the quarters too** (#46). A Q4
  was rejected as absurd when over twice the annual, which dropped real Q4s
  taking net income across zero (AA FY2022: annual −123m, Q4 −395m) or a
  profitable year into a Q4 loss (AMGN 2017). Beyond twice the annual, a Q4 is
  now kept when it is within twice the largest of Q1–Q3 and the annual is at
  least 1/250 of that quarter (an annual tagged a thousand times too small, or
  zero, sits below it). For revenue, capex and R&D, which can't be negative, a
  Q4 below zero is still rejected: it means a quarter's value tagged as the year.
- **Annual facts were lost when a Q4 fact shared their period end** (#44).
  Before about 2021 many 10-Ks tagged both the fiscal year and its fourth
  quarter, ending the same day; the parser kept one fact per period end per
  filing, the Q4, so the annual value first appeared in a later 10-K's
  comparatives, one or two years late (NetIncomeLoss: about two thirds of
  fiscal years 2011–2019). The period kind (`pitedgar.periods.period_kind`:
  instant, quarterly, annual, other) is now part of every dedup key (alias
  union, within a filing, across filings), so both facts are kept,
  distinguished by `duration_days`, and unchanged comparatives are still
  dropped per kind. A discrete quarter still beats a year-to-date figure with
  the same end, and now also for concepts read through aliases (Revenues, cash,
  operating cash flow): their alias union keyed `(end, filed, form)`, and
  companyfacts lists the longer period first, so it used to keep a 10-Q's
  6- or 9-month figure and drop its discrete quarter, which then arrived only
  with a later 10-K. `pit_financials.parquet` gains the annual rows (and those
  discrete quarters); columns are unchanged. TTM of those concepts changes
  where it was built from year-to-date differences instead of the quarters.
- **Methods keeping one value per period end prefer the quarterly fact**
  (#44): `as_of`, `cross_section` and `history` with neither `freq="Q"` nor
  `"A"` return the Q4 where a 10-K also tags the year, whatever the row order
  (they kept the latest-filed row whatever its duration, and between two rows
  of one filing whichever an unstable sort put last). The annual value is in
  `history(freq="A")` and in the parquet.
- **TTM takes a 10-K's own Q4 over the one derived from its annual value**
  (annual − Q1 − Q2 − Q3) at the same filing, deterministically (#44).
- **`pitedgar dei` crashed on its default issuer map**: `ticker_map_from_financials`
  read `ticker_cik_map.parquet` with `columns=["ticker", "cik"]`; pandas restores
  `ticker` as the index there, so the row loop raised `AttributeError`. Only the
  fallback to `pit_financials.parquet` worked. Both files are now read correctly.
- Every pipeline write (issuer map, master, dei shares, PIT SIC and its report)
  is atomic: `.tmp` sidecar plus rename.

### Tooling
- The CI's mypy step passes again: it had failed since 2026-12-12 on three
  errors from the pandas stubs and an unannotated list.

## [0.4.0] - 2026-04-25

Adversarial-review hardening pass: correctness fixes (PIT, scale, aliases),
security hardening (zip-slip, zip-bomb, ZIP integrity, HTTP retry), and
robustness improvements (mapping retry/rate-limit, concept validation,
contiguity checks). 27 issues landed (#12–#38).

### Changed (potentially breaking)
- **Scale correction is opt-in** (#12): `PitEdgarConfig.scale_correction`
  defaults to `"off"`. Pass `"auto"` for the heuristic (now requires ≥2 USD
  concepts below `scale_correction_threshold` and emits a `WARNING`) or
  `"force"` for unconditional ×1000. Previously legitimate micro/nano-caps
  with revenues under $1M were silently multiplied.
- **Lossy aliases are opt-in** (#14): `PitEdgarConfig.lossy_aliases_enabled`
  (default `False`) gates the three financially non-equivalent aliases
  (`ProfitLoss → NetIncomeLoss`, `LongTermDebtNoncurrent → LongTermDebt`,
  `CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents → CashAndCashEquivalentsAtCarryingValue`).
  When enabled the parser records the original tag in the new `alias_source` column.
- **TTM rejects non-contiguous quarters by default** (#18): `ttm()` /
  `ttm_cross_section()` now drop top-4 sets whose end span exceeds
  `max_ttm_span_days=400`. Pass `None` to disable.

### Added
- `PitQuery.history(as_of=...)` (#13): explicit PIT filter; default `None`
  preserves legacy "latest filed" behaviour with a docstring warning.
- `PitQuery(parquet_path, tickers=, concepts=, since=)` (#24): pyarrow
  filter pushdown to cut peak memory on R3000-scale parquets.
- `PitQuery(strict_concepts=True)` and `q.known_concepts()` (#29): typo'd
  concept names now warn (or raise) with `difflib` suggestions instead of
  silently returning NaN.
- `pitedgar.is_scale_corrected(df)` helper (#31).
- `pitedgar.normalize_ticker(t)` helper (#37).
- `tests/test_adversarial.py` umbrella + `pytest -m adversarial` marker (#38).
- CLI `pitedgar query --format {table,json,csv}` (#35).
- Adversarial fix coverage: future-date warning (#34), Q4 structural validation (#30),
  worker error isolation in parse_all (#33).

### Fixed (correctness)
- **Float-tolerance dedup** (#15): cross-filing dedup uses `np.isclose` with
  concept-appropriate atol (0.005 USD / 1e-6 shares) so 1-ULP serialisation
  drift no longer breaks the "unchanged comparative re-filing" guard.
- **Q4 derivation for 52/53-week fiscal years** (#16): prefers the 10-K's own
  `start` when present, falls back to a 355-day window (was 366), and validates
  monotonic ends + per-quarter gaps + Q1→Q3 span before computing.
- **YTD synthesis O(N+M) sweep** (#17): replaces the O(N×M) cartesian product
  on heavily-restated YTD pairs.
- **Explicit alias priority** (#25): new `CONCEPT_ALIAS_PRIORITY` makes
  precedence between competing aliases independent of dict insertion order.
- **Unit selection union** (#26): `parse_company` tries canonical-class then
  candidate-class unit preferences (defensive against future cross-class aliases).
- **Legacy parquet `duration_days` fallback** (#27): balance-sheet concepts
  (Assets, Liabilities, etc.) get `duration_days=-1` instead of the form-derived
  365 so they no longer leak into `is_annual` / TTM filters.
- **`ttm_cross_section` n_periods=0** for missing matches (#28): unifies "no
  data ever" and "no data before as_of_date" semantics.

### Fixed (security / robustness)
- **Zip-slip protection** (#19): every ZIP member now routes through
  `_safe_extract` which rejects absolute paths, parent-traversal, symlinks,
  and any target resolving outside `facts_dir`.
- **Zip-bomb cap** (#20): `_check_zip_size` rejects archives whose declared
  decompressed size exceeds `PitEdgarConfig.max_extracted_bytes` (default 25 GiB)
  or any single member > 10 GiB.
- **Bulk ZIP integrity** (#21): SHA-256 + `companyfacts.zip.meta.json` sidecars
  are written on download and verified on cache hit. Mismatch raises;
  legacy caches without sidecar warn and proceed.
- **Retry 429/5xx with `Retry-After`** (#22): 429/502/503/504 now retried
  (cap 5 min total wait) instead of propagating immediately.
- **`build_cik_map` retry + adaptive rate limit** (#23): per-call latency is
  measured to keep ≥105 ms between requests (well under SEC's 10 req/s cap);
  `AttributeError` / `KeyError` no longer silently swallowed (3 consecutive
  raises a schema-drift `RuntimeError`).
- **Worker error isolation** (#33): a per-worker exception in `parse_all` no
  longer discards results from already-completed workers; pass `strict=True`
  for the previous fail-fast behaviour.
- **`edgar_identity` regex validation** (#32): rejects malformed strings up
  front to avoid SEC IP bans.
- **CIK range validation** (#36): `build_cik_map` skips and warns on negative
  or oversized CIKs instead of writing 11-char padded strings.

### Tooling
- 229 tests (was 122 on master); regression coverage doubled.
- Adversarial test suite runnable in isolation: `pytest -m adversarial`.

## [0.3.2] - 2026-04-21

### Fixed
- **`PitQuery.ttm()` / `ttm_cross_section()` inflated TTM for YTD-only filers**: companies that tag their quarterly disclosures only as year-to-date cumulative values (notably AAPL post-2021 for `us-gaap:NetIncomeLoss` / `us-gaap:Revenues` — Q1=90d, Q2=181d, Q3=272d, 10-K=363d, all sharing the same fiscal-year `start`) had no discrete 3-month rows for the TTM algorithm to sum. Result: `_ttm_events` fell back to summing the four most recent 90-day Q1 entries from consecutive fiscal years, producing a ~35% inflated TTM (AAPL TTM NetIncomeLoss at 2024-11-01 returned ~$127B instead of the published FY2024 figure of $93.7B). The query layer now synthesizes the missing 3-month rows from consecutive YTD records sharing the same `start`: `Q2_3m = YTD_6m − YTD_3m`, `Q3_3m = YTD_9m − YTD_6m`, `Q4_3m = FY − YTD_9m`. Synthetic rows are filed at `max(prev.filed, curr.filed)` (no look-ahead) and their `accn` is suffixed with `:DERIVED_YTD_DIFF` for audit. Explicit 3-month rows continue to take precedence over synthesized ones at the same `(end, filed)`, so filers with discrete quarterly tags (e.g. pre-2020 MSFT) see identical TTM output.
- **`_parse_one_for_pool` type annotation**: `config.concepts` is `list[str] | None` (None means "parse every us-gaap concept"), which `parse_company` already accepts, but the pool helper's arg-tuple type was narrower — mypy flagged the mismatch and CI had been red on `master` since v0.3.1 ship.

## [0.3.1] - 2026-04-20

### Fixed
- **Parser alias resolution silently dropped post-ASC 606 data**: `parse_company` stopped at the first candidate tag (canonical or alias) that had entries, ignoring all others. Filers that reported `us-gaap:Revenues` even for a single historical period had their modern `RevenueFromContractWithCustomerExcludingAssessedTax` / `SalesRevenueNet` records discarded — e.g. AAPL's 109 post-2017 revenue records were lost because 11 pre-2019 rows under canonical `Revenues` matched first. The parser now unions entries from every candidate and dedups by `(end, filed, form)` with canonical-first precedence. Rebuild with `pitedgar build --force` to recover the missing coverage.
- **`PitQuery.history(freq='Q')` returned empty for companies reporting quarterly breakdowns in 10-K filings**: the filter previously required `form ∈ {10-Q, 10-Q/A}`, but companies like AAPL report historical quarterly `Revenues` as comparative data inside the annual 10-K. `history()` now uses `is_quarterly(duration_days)` (aligning with `ttm()`, which already did the right thing) so quarterly values filed on any form are surfaced.

## [0.3.0] - 2026-04-20

### Changed
- **BREAKING for callers relying on auto-nullification**: `PitQuery.as_of`,
  `PitQuery.cross_section`, and `PitQuery.ttm_cross_section` now default
  `max_staleness_days=None`. Previously the default was `100`, which silently
  set `val` / `ttm_val` to NaN whenever the most recent filing was older than
  100 days. The new default returns the value as-is and lets the caller decide.
  To restore the previous behavior, pass `max_staleness_days=100` explicitly.

### Added
- **`age_days` column** on every `as_of`, `cross_section`, and
  `ttm_cross_section` result: `(as_of_date − filed)` in days as a nullable
  `Int64`. Missing-data rows surface `<NA>` (not `0`) so they are
  distinguishable from a same-day filing. Use this to threshold staleness in
  user code instead of (or in addition to) `max_staleness_days`.

## [0.2.9] - 2026-04-18

### Changed
- **Parser default now extracts every us-gaap concept**: `PitEdgarConfig.concepts` defaults to `None`, which causes `parse_company` / `parse_all` to iterate every `us-gaap:*` tag present in the per-company JSON instead of only the 15 in `DEFAULT_CONCEPTS`. Disk is cheap and parquet compresses well, so the broader output eliminates the need to re-parse the 1.5 GB cache when iterating on new quant signals. `CONCEPT_ALIASES` is still applied, so e.g. a filer reporting only `RevenueFromContractWithCustomerExcludingAssessedTax` still lands under `us-gaap:Revenues` in the parquet. **Migration**: rebuild the parquet with `pitedgar build --force` to populate the broader concept set; pass `concepts=DEFAULT_CONCEPTS` to keep the curated subset.

## [0.2.8] - 2026-04-18

### Added
- **`n_workers` parameter on `parse_all`**: parallelizes JSON parsing across worker processes via `concurrent.futures.ProcessPoolExecutor`. Default `None` uses `os.cpu_count()`; `n_workers=1` keeps the legacy serial loop for debugging and single-core environments.
- **`--workers` / `-j` flag on `pitedgar build`**: surfaces the new parallelism on the CLI (e.g. `pitedgar build -j 8`).

### Changed
- **`parse_all` is parallel by default**: JSON parsing is CPU-bound, so fanning out across all cores yields a roughly 5–10x speedup on a typical laptop for ~500 companies. Pass `n_workers=1` (or `--workers 1`) to restore the old serial behavior.

## [0.2.7] - 2026-04-18

### Added
- **Amendments and foreign private issuers in `DEFAULT_FORMS`**: `10-K/A`, `10-Q/A`, `20-F`, and `20-F/A` are now ingested by default. Amendments carry corrected (often substantially restated) data and were previously dropped silently; foreign private issuers reporting on `20-F` were missing entirely. The parser's `(concept, end)` PIT dedup keeps both the original and the amendment as separate rows so the query layer can still pick the latest-filed value at any as-of date.
- **Tests**: parser keeps a `10-K/A` alongside the original `10-K` for the same `period_end`; `as_of()` returns the `10-K/A` restated value once the amendment has been filed; `is_annual()` accepts `10-K/A`, `20-F`, and `20-F/A`.

### Changed
- **Form-based filtering centralised**: `pitedgar.periods` now exposes `_ANNUAL_FORMS = {10-K, 10-K/A, 20-F, 20-F/A}` and `_QUARTERLY_FORMS = {10-Q, 10-Q/A}`. `is_annual()` and `PitQuery.history(freq=...)` use these sets instead of bare `form == "10-K"` / `"10-Q"` comparisons, so amendments and 20-F filings flow through the annual/quarterly code paths consistently.

### Migration
- Run `pitedgar build --force` to pick up `10-K/A`, `10-Q/A`, `20-F`, and `20-F/A` filings already present under `data/companyfacts/` — the parquet must be rebuilt for the new forms to appear.

## [0.2.6] - 2026-04-18

### Added
- **Expanded `CONCEPT_ALIASES`** for revenue, net income, cash, and long-term debt families. Companies that file under deprecated or variant XBRL tags (e.g. `SalesRevenueNet`, `RevenueFromContractWithCustomerIncludingAssessedTax`, `Cash`, `CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents`, `LongTermDebtNoncurrent`, `ProfitLoss`) now appear in the parquet under the canonical concept, eliminating coverage gaps for filers that never used the canonical tag. The canonical-first lookup in `parse_company` ensures the canonical value always wins when both tags are present, so existing parquets are unaffected for those filers — only previously-empty rows are filled in. Rebuild with `pitedgar build --force` to backfill historical coverage.
- **Tests**: alias-only filers now resolve under the canonical concept; canonical-vs-alias precedence is verified for every newly added family.

## [0.2.4] - 2026-04-18

### Added
- **QA tooling baseline**: ruff (lint + format), mypy with pandas-stubs, pre-commit hooks, and a coverage gate (>= 90%) enforced in CI.
- **`scale_corrected` column** in the parser output: marks rows where the 1000x thousands-to-dollars rescale fired, making the correction auditable downstream.
- **CLI, downloader-error, and end-to-end integration tests**: coverage raised from 85% to 94% (cli.py was previously excluded entirely).

### Fixed
- **`__version__` drift**: `pitedgar.__version__` is now read from package metadata instead of a hardcoded literal that had fallen behind `pyproject.toml`.
- **CLI tracebacks on missing inputs**: `pitedgar build` and `pitedgar query` now emit a ClickException pointing users at the prior pipeline step instead of a raw `FileNotFoundError`. `--as-of` is validated up-front and unreadable/empty tickers files are rejected early.
- **Downloader atomicity and resilience**: the 1.5 GB bulk ZIP is now streamed to a `.part` sidecar and atomically renamed; transient `ConnectionError`/`Timeout`/`ChunkedEncodingError` are retried with exponential backoff; a corrupt ZIP on disk is deleted with a clear error so the next run re-fetches.
- **Atomic parquet writes** in `mapping.py` and `parser.py`: a crash mid-write no longer leaves a truncated parquet that later reads would choke on.
- **Narrowed `build_cik_map` exception handling**: only `ValueError`/`KeyError`/`LookupError`/`AttributeError` are treated as unresolvable-ticker skips; genuine network or auth failures now propagate.

## [0.2.3] - 2026-04-12

### Fixed
- **Period classification inconsistency between parser and query**: the parser used 60–100 days for "quarterly" during within-filing dedup while the query layer used 60–105 days for Q4 derivation, TTM, and snapshot selection. Companies with ~101–105 day quarters (e.g. JNJ Q4) could be misclassified during dedup. Both layers now share a single source of truth in the new `pitedgar.periods` module (60–105 days).

### Changed
- **New `pitedgar.periods` module**: centralizes day-count thresholds (`Q_MIN`/`Q_MAX`/`A_MIN`/`A_MAX`) and exposes `is_quarterly` / `is_annual` boolean masks. Internal refactor; no public API changes.

## [0.2.2] - 2026-04-12

### Fixed
- **`build_cik_map` crashed when no new tickers resolved**: if every new ticker failed resolution (e.g. delisted/historical symbols), the empty `records` list raised `KeyError: 'ticker'` on `set_index`. Now returns the existing map unchanged, or an empty typed frame when no map exists yet.

## [0.2.1] - 2026-03-29

### Fixed
- **Parser cross-filing dedup kept latest instead of earliest**: the initial parser kept the most-recently-filed record per `(concept, end)`, inflating PIT filing dates by months or years for companies with restatements (e.g. JNJ post-Kenvue spinoff). The dedup now keeps the **earliest** distinct-value filing, preserving the original PIT date. Affected parquets must be rebuilt with `pitedgar build --force`.
- **`pitedgar build` missing `--force` flag**: the CLI `build` command did not expose the `force` parameter of `parse_all()`. Added `--force` flag so re-parsing can be triggered without manually deleting the parquet.

### Changed
- **Example `pit_earnings_csv.py`**: `max_staleness_days` corrected to 100 (was inflated to work around the parser bug above).

## [0.2.0] - 2026-03-28

### Fixed
- **Restatement history preserved**: parser no longer deduplicates across different filing dates; the query layer now enforces PIT dedup at query time (`filed <= as_of_date`, then latest-filed per period end). A Q1 restatement filed after Q2 now correctly supersedes the original Q1 value from its restatement date onward.
- **Wrong CapEx concept**: replaced `CapitalExpendituresIncurredButNotYetPaid` (accrued-but-unpaid capex) with `PaymentsToAcquirePropertyPlantAndEquipment` (actual cash capex) in `DEFAULT_CONCEPTS`.
- **Duplicate OCF concept**: removed `OperatingCashFlow` from `DEFAULT_CONCEPTS`; `NetCashProvidedByUsedInOperatingActivities` is the canonical tag.
- **`as_of()` returns latest period end, not latest filing**: after PIT dedup by `(ticker, end)`, the method now picks `idxmax("end")` per ticker so a late restatement of an old period never shadows the most recent quarter.
- **Quarterly dedup window widened**: lower bound changed from 70 to 60 days to correctly identify discrete quarters in 52/53-week fiscal calendars.
- **USD scale correction**: companies that report USD values in thousands (max absolute value < $1M) are silently corrected by 1000× at parse time. Share/EPS concepts are unaffected.

### Added
- **`CONCEPT_ALIASES`**: maps deprecated/variant XBRL tags to canonical names (e.g. `RevenueFromContractWithCustomerExcludingAssessedTax` → `Revenues`). Applied at parse time so the parquet always uses canonical names; post-ASC 606 filers are now captured under `us-gaap:Revenues` automatically.
- **`PitQuery.ttm()`**: point-in-time trailing-twelve-month series for a single ticker/concept from 10-Q filings. Uses a running-state dict (O(n log n)) instead of a per-date DataFrame scan.
- **`PitQuery.ttm_cross_section()`**: bulk TTM for a full universe across multiple rebalance dates. Optimized with a single grouped `_ttm_events` pass + one vectorized `merge_asof(by="ticker")` — no per-date or per-ticker Python loops.
- **`PitQuery.cross_section()` multi-date support**: now accepts a list or `DatetimeIndex` of dates (same interface as `ttm_cross_section`). Uses `_snapshot_events` step-functions + single `merge_asof(by="ticker")` for S&P 500 / Russell 3000 scale.
- **Clean public API**: `DEFAULT_CONCEPTS`, `DEFAULT_FORMS`, and `CONCEPT_ALIASES` are now exported from the top-level `pitedgar` package alongside `PitQuery`, `PitEdgarConfig`, and the pipeline functions.
- **`max_staleness_days` default reduced**: 180 → 100 days, matching a quarterly filing cycle.
- 15 new tests covering restatement PIT correctness, concept aliasing, scale correction, `ttm()`, `ttm_cross_section()`, and multi-date `cross_section()`.

## [0.1.2] - 2026-03-26

### Changed
- `download_bulk()` now skips the HTTP download if `companyfacts.zip` already exists and `force=False` (~1.27 GB saved per run)
- `parse_all()` now skips the parse loop if `pit_financials.parquet` already exists and `force=False` (~16s saved per run); added `force: bool = False` parameter

### Added
- 5 new unit tests covering cache-skip and `force` flag behaviour for both `download_bulk` and `parse_all`

## [0.1.1] - 2026-03-26

### Changed
- `build_cik_map()` now caches results to `ticker_cik_map.parquet` and performs incremental updates — only unresolved tickers are fetched from EDGAR, avoiding redundant HTTP calls (~50s saved per run on S&P 500)
- Added `force: bool = False` parameter to `build_cik_map()` to bypass the cache when needed
- Added `--force` flag to `pitedgar map` CLI command

### Added
- `tests/conftest.py` — lightweight `edgar` stub injected via `sys.modules` to keep the test suite fast and offline
- 4 new unit tests covering cache hit, incremental update, `force` flag, and ticker normalization

## [0.1.0] - 2024-03-24

### Added
- 4-stage point-in-time pipeline: ticker mapping → bulk download → parquet build → query
- `PitEdgarConfig` Pydantic config model with 16 default XBRL concepts
- `build_cik_map()` — resolves ticker symbols to CIK numbers via edgartools
- `download_bulk()` — downloads `companyfacts.zip` (~1.5 GB) from SEC EDGAR
- `parse_all()` — parses per-company JSON into `pit_financials.parquet` with deduplication by `filed` date
- `PitQuery` — `as_of()`, `history()`, `cross_section()` methods with zero look-ahead bias
- Click-based CLI (`pitedgar map / fetch / build / query`)
- S&P 500 FCF benchmark example (`examples/fcf_sp500.py`)
