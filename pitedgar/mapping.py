"""Step 1: the issuer map, resolved ticker → CIK via edgartools or read from a file."""

import time
from pathlib import Path
from typing import Any

import edgar
import pandas as pd
from loguru import logger

from pitedgar.config import PitEdgarConfig
from pitedgar.store import ArtefactStore, normalize_issuer_map
from pitedgar.util import normalize_cik, normalize_ticker

# Exceptions we expect edgartools to raise for unresolvable tickers (delisted,
# typos, historical symbols). Anything outside this set — network/auth/parse
# errors — should propagate so operators notice and fix the environment.
#
# NOTE: AttributeError and KeyError are intentionally excluded. If edgartools
# starts raising those for valid tickers it likely indicates schema drift in
# the library. We surface that via the consecutive-error guard below rather
# than silently skipping tickers.
_TICKER_LOOKUP_SKIPPABLE: tuple[type[Exception], ...] = (
    ValueError,
    LookupError,
)

# Exceptions that indicate a transient network problem worth retrying.
_TRANSIENT_EXCEPTIONS: tuple[type[Exception], ...] = (
    ConnectionError,
    TimeoutError,
)

_MAX_RETRIES = 3
_MIN_CALL_INTERVAL = 0.105  # seconds — keeps us safely under SEC's 10 req/s cap
_CONSECUTIVE_SCHEMA_ERRORS_LIMIT = 3
_HIGH_FAILURE_RATE_THRESHOLD = 0.20  # 20 %


def _fetch_company_with_retry(ticker: str) -> Any:
    """Call ``edgar.Company(ticker)`` with up to *_MAX_RETRIES* retries.

    Retries on :class:`ConnectionError` / :class:`TimeoutError` with
    exponential back-off (``2**attempt`` seconds).  All other exceptions
    propagate immediately.
    """
    last_exc: Exception | None = None
    for attempt in range(_MAX_RETRIES):
        try:
            return edgar.Company(ticker)
        except _TRANSIENT_EXCEPTIONS as exc:
            last_exc = exc
            backoff = 2**attempt
            logger.warning(
                f"Transient error for '{ticker}' (attempt {attempt + 1}/{_MAX_RETRIES}): "
                f"{exc!r}. Retrying in {backoff}s…"
            )
            time.sleep(backoff)
    # All retries exhausted — propagate the last transient exception.
    raise last_exc  # type: ignore[misc]


def build_cik_map(tickers: list[str], config: PitEdgarConfig, force: bool = False) -> pd.DataFrame:
    """Resolve a list of tickers to CIK numbers via edgartools.

    Saves the result as the store's issuer map (``ticker_cik_map.parquet``).
    Returns a DataFrame indexed by ticker with columns:
        cik, name, sic, fiscal_year_end, exchange

    ``sic`` is the issuer's SIC *as of the day the ticker was resolved*, not as
    of any past date: using it in a backtest is look-ahead. For industry as of
    a date use the PIT series built by ``pitedgar sic`` (``pit_sic.parquet``).

    If the map already exists, only resolves tickers not yet present.
    Pass force=True to re-resolve all tickers from scratch.
    """
    edgar.set_identity(config.edgar_identity)
    config.ensure_dirs()
    store = ArtefactStore.from_config(config)

    existing_df = pd.DataFrame()
    if not force and store.issuer_map_path.exists():
        existing_df = store.read_issuer_map()
        logger.info(f"Loaded existing CIK map: {len(existing_df)} tickers cached")

    tickers_upper = [normalize_ticker(t) for t in tickers]
    cached_tickers = set(existing_df.index) if not existing_df.empty else set()
    new_tickers = [t for t in tickers_upper if t not in cached_tickers]

    if not new_tickers:
        logger.info("All tickers already cached, nothing to resolve")
        return existing_df

    logger.info(f"Resolving {len(new_tickers)} new ticker(s) via EDGAR...")
    records: list[dict] = []
    failed_count = 0
    consecutive_schema_errors = 0

    for ticker in new_tickers:
        t0 = time.time()
        try:
            company = _fetch_company_with_retry(ticker)
            cik = company.cik
            try:
                if not isinstance(cik, int):  # edgartools returns int; anything else is drift
                    raise ValueError(cik)
                cik_padded = normalize_cik(cik)
            except ValueError:
                logger.warning(f"Invalid CIK for ticker {ticker!r}: {cik!r} (skipping)")
                continue
            records.append(
                {
                    "ticker": ticker,
                    "cik": cik_padded,
                    "name": getattr(company, "name", None),
                    "sic": getattr(company, "sic", None),
                    "fiscal_year_end": getattr(company, "fiscal_year_end", None),
                    "exchange": getattr(company, "exchange", None),
                }
            )
            logger.debug(f"{ticker} → CIK {cik_padded}")
            consecutive_schema_errors = 0
        except _TICKER_LOOKUP_SKIPPABLE as exc:
            logger.warning(f"Could not resolve ticker '{ticker}': {exc!r}")
            failed_count += 1
            consecutive_schema_errors = 0
        except (AttributeError, KeyError) as exc:
            consecutive_schema_errors += 1
            logger.warning(
                f"Schema-like error for '{ticker}' ({consecutive_schema_errors} consecutive): {exc!r}"
            )
            failed_count += 1
            if consecutive_schema_errors >= _CONSECUTIVE_SCHEMA_ERRORS_LIMIT:
                raise RuntimeError(
                    f"{consecutive_schema_errors} consecutive schema-drift errors encountered "
                    f"(last ticker: '{ticker}'). This likely indicates edgartools has changed "
                    "its internal schema. Please update or pin edgartools and re-run."
                ) from exc
        finally:
            # Adaptive rate limit: sleep only the remainder of the minimum interval.
            latency = time.time() - t0
            time.sleep(max(0.0, _MIN_CALL_INTERVAL - latency))

    # Aggregate failure warning.
    if new_tickers and failed_count / len(new_tickers) > _HIGH_FAILURE_RATE_THRESHOLD:
        logger.warning(
            f"{failed_count}/{len(new_tickers)} tickers ({failed_count / len(new_tickers):.0%}) "
            "failed to resolve. Verify your --identity string and consider retrying. "
            "Some tickers may be delisted or historical."
        )

    if not records:
        # All new tickers failed resolution (e.g. historical/delisted symbols).
        # Return the existing map unchanged rather than crashing on set_index.
        logger.info("No new tickers resolved; returning existing CIK map unchanged.")
        if not existing_df.empty:
            return existing_df
        return pd.DataFrame(
            index=pd.Index([], name="ticker"),
            columns=["cik", "name", "sic", "fiscal_year_end", "exchange"],
        )

    new_df = pd.DataFrame(records).set_index("ticker")

    df = pd.concat([existing_df, new_df]) if not existing_df.empty else new_df

    df = store.write_issuer_map(df)
    logger.info(f"CIK map saved: {store.issuer_map_path} ({len(df)} rows, {len(new_df)} new)")
    return df


def read_issuer_file(path: str | Path) -> pd.DataFrame:
    """Issuers from a CSV of ``ticker,cik`` rows (with that header), in the one shape.

    No EDGAR lookup: the file says which CIK each label stands for, so a caller
    that knows an issuer's CIK at the time it mattered (a recycled ticker, a
    delisted name) states it instead of resolving the ticker to its holder today.
    The ``ticker`` is the label the artefacts carry (``pit_financials.ticker``,
    ``dei_shares.cticker``), canonicalised like a ticker. One CIK may carry
    several labels (share classes); a label with two CIKs is ambiguous and
    raises ``ValueError``. Other columns ride along.
    """
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    if not {"ticker", "cik"} <= set(raw.columns):
        raise ValueError(f"needs 'ticker' and 'cik' columns, found {list(raw.columns)}")
    raw["ticker"] = raw["ticker"].map(normalize_ticker)
    issuers = normalize_issuer_map(raw)
    ambiguous = sorted(set(issuers.index[issuers.index.duplicated()]))
    if ambiguous:
        raise ValueError(f"{len(ambiguous)} label(s) with more than one CIK, e.g. {ambiguous[:5]}")
    return issuers
