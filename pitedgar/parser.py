"""Step 3: parse local JSON facts into a point-in-time parquet master."""

import ctypes
import json
import os
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from loguru import logger
from tqdm import tqdm

from pitedgar.config import (
    CONCEPT_ALIAS_PRIORITY,
    CONCEPT_ALIASES,
    FALLBACK_CONCEPT_ALIASES,
    LOSSY_CONCEPT_ALIASES,
    PitEdgarConfig,
)
from pitedgar.periods import OTHER, QUARTERLY, period_kind
from pitedgar.store import ArtefactStore, normalize_issuer_map

# Units to attempt per concept, in priority order: a tag is read under the first of them its
# companyfacts entry has, so one issuer's tag never mixes units. companyfacts files a per-share
# amount under "USD/shares" (#49), a share count under "shares", money under "USD".
# The EPS concepts read "USD/shares" first; "shares", where a few filers put EPS by mistake, is
# their fallback. Every other concept keeps USD, then shares, and reads "USD/shares" last, so a
# per-share concept tagged only there (dividends per share, option exercise prices, ...) is read
# without changing what a concept with a USD or shares unit reads.
_PER_SHARE_UNIT = "USD/shares"
_PER_SHARE_CONCEPTS = {
    "EarningsPerShareBasic",
    "EarningsPerShareDiluted",
}
_SHARE_CONCEPTS = {
    "CommonStockSharesOutstanding",
}
# Concepts compared with the tight tolerance and never scale-corrected, whatever unit they came in.
_SMALL_VALUE_CONCEPTS = _PER_SHARE_CONCEPTS | _SHARE_CONCEPTS


# Rows per row group in pit_financials.parquet: pyarrow's default.
_ROW_GROUP = 1024 * 1024


# parse_company's output columns, in order.
_COLUMNS = [
    "cik",
    "concept",
    "start",
    "end",
    "filed",
    "val",
    "form",
    "accn",
    "alias_source",
    "scale_corrected",
    "duration_days",
]


def _is_small_value(concept: pd.Series, unit: pd.Series) -> pd.Series:
    """True for rows holding a share count or a per-share amount: an EPS or share concept, or the per-share unit."""
    return concept.str.split(":").str[-1].isin(_SMALL_VALUE_CONCEPTS) | (unit == _PER_SHARE_UNIT)


def _values_equal_tol(a: pd.Series, b: pd.Series, small: pd.Series) -> pd.Series:
    """True where a ≈ b under value-appropriate tolerance; NaN in b → False.

    Share counts and per-share amounts (``small``, see ``_is_small_value``) use a tighter
    absolute tolerance (1e-6): a dividend of 0.0425 restated to 0.045 is a change. All other
    (USD) values use atol=0.005 (half a cent) to absorb 1-ULP float representation drift
    between JSON serialisations.
    """
    atol = np.where(small.to_numpy(dtype=bool), 1e-6, 0.005)
    # rtol=0: purely absolute tolerance. Using a non-zero rtol on USD values
    # would scale the tolerance with magnitude (e.g. rtol=1e-9 on $1B yields
    # $1 tolerance, swallowing genuine $1 restatements).
    rtol = 0.0
    a_np = a.to_numpy(dtype=float, na_value=np.nan)
    b_np = b.to_numpy(dtype=float, na_value=np.nan)
    # np.isclose returns False when either operand is NaN, which is the
    # desired behaviour: NaN in b means "no previous value" → not equal.
    result = np.isclose(a_np, b_np, atol=atol, rtol=rtol, equal_nan=False)
    return pd.Series(result, index=a.index)


def _preferred_units(concept_short: str) -> list[str]:
    if concept_short in _PER_SHARE_CONCEPTS:
        return [_PER_SHARE_UNIT, "shares", "USD"]
    if concept_short in _SHARE_CONCEPTS:
        return ["shares", "USD", _PER_SHARE_UNIT]
    return ["USD", "shares", _PER_SHARE_UNIT]


def is_scale_corrected(df: pd.DataFrame) -> pd.Series:
    """Boolean series indicating which rows had the 1000x scale correction applied.

    Use this to filter or exclude corrected rows when merging parquets from
    different parse runs, since the correction is applied in-place and not
    re-detectable from values alone.
    """
    if "scale_corrected" not in df.columns:
        return pd.Series(False, index=df.index)
    return df["scale_corrected"].astype(bool)


def parse_company(
    cik_padded: str,
    concepts: list[str] | None,
    facts_dir: Path,
    forms: list[str],
    scale_correction: str = "off",
    scale_correction_threshold: float = 1_000_000.0,
    alias_map: dict[str, str] | None = None,
    lossy_alias_map: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Parse a single company's JSON into a tidy PIT DataFrame.

    Args:
        cik_padded:      zero-padded 10-digit CIK string.
        concepts:        list of "us-gaap:ConceptName" strings, or None for all.
        facts_dir:       directory containing CIK*.json files.
        forms:           filing forms to keep, e.g. ["10-K", "10-Q"].
        scale_correction: "off" | "auto" | "force" — controls 1000x USD correction.
        scale_correction_threshold: threshold USD value for the "auto" heuristic.
        alias_map:       non-lossy alias dict (defaults to ``CONCEPT_ALIASES``).
        lossy_alias_map: lossy alias dict (defaults to ``{}``). Rows produced via a
                         lossy alias carry the original tag in ``alias_source``.

    The fallback aliases (``FALLBACK_CONCEPT_ALIASES``) are read whatever ``lossy_alias_map``
    says: after the non-lossy aliases and before the lossy ones, their rows carrying the
    original tag in ``alias_source``. A canonical concept takes an alias's fact only where no
    tag before it has that fact in the same filing (see ``_union_aliases``). Reading every
    concept (``concepts`` None), a fallback tag also stays a concept of its own.

    Returns:
        DataFrame with columns: ticker, cik, concept, start, end, duration_days,
        filed, val, form, accn, scale_corrected, alias_source.

    Note:
        The ``scale_corrected`` column is an audit marker. Do NOT re-run scale
        detection on an already-parsed parquet — use ``is_scale_corrected`` to
        identify affected rows before merging with another parse.
    """
    effective_alias_map: dict[str, str] = CONCEPT_ALIASES if alias_map is None else alias_map
    effective_lossy_map: dict[str, str] = lossy_alias_map if lossy_alias_map is not None else {}
    # Aliases whose rows record their tag in alias_source: the fallbacks, always, then the lossy ones.
    recorded_map: dict[str, str] = {**FALLBACK_CONCEPT_ALIASES, **effective_lossy_map}
    combined_alias_map: dict[str, str] = {**effective_alias_map, **recorded_map}
    warned_lossy: set[str] = set()

    json_path = facts_dir / f"CIK{cik_padded}.json"
    if not json_path.exists():
        logger.debug(f"No JSON for CIK {cik_padded}, skipping.")
        return pd.DataFrame()

    with open(json_path, encoding="utf-8") as fh:
        data = json.load(fh)

    usgaap = data.get("facts", {}).get("us-gaap", {})
    if not usgaap:
        return pd.DataFrame()

    if not concepts:
        canonical_set: set[str] = set()
        for short_name in usgaap:
            full_name = f"us-gaap:{short_name}"
            canonical = combined_alias_map.get(full_name, full_name)
            canonical_set.add(canonical)
            if full_name in FALLBACK_CONCEPT_ALIASES:
                canonical_set.add(full_name)
        concepts = sorted(canonical_set)

    rows: list[dict] = []

    # Build reverse alias map: canonical -> [alias, ...] in explicit priority order.
    # CONCEPT_ALIAS_PRIORITY is the source of truth for non-lossy ordering;
    # recorded aliases (the fallbacks, then the lossy ones when enabled) are appended after it.
    alias_lookup: dict[str, list[str]] = {c: list(CONCEPT_ALIAS_PRIORITY.get(c, [])) for c in concepts}
    for recorded_alias, canonical in recorded_map.items():
        if canonical in alias_lookup and recorded_alias not in alias_lookup[canonical]:
            alias_lookup[canonical].append(recorded_alias)

    for concept_full in concepts:
        candidates = [concept_full, *alias_lookup.get(concept_full, [])]
        canonical_short = concept_full.split(":", 1)[-1]

        candidate_rows: list[dict] = []
        for candidate_full in candidates:
            concept_short = candidate_full.split(":", 1)[-1]
            concept_data = usgaap.get(concept_short)
            if concept_data is None:
                continue
            units_dict: dict = concept_data.get("units", {})
            # Union canonical-class and candidate-class unit preferences so a
            # cross-class alias still finds its entries. Canonical takes priority.
            units_to_try = _preferred_units(canonical_short)
            if concept_short != canonical_short:
                for u in _preferred_units(concept_short):
                    if u not in units_to_try:
                        units_to_try.append(u)
            unit_entries: list[dict] | None = None
            unit_read = ""
            for unit_key in units_to_try:
                if unit_key in units_dict:
                    unit_entries = units_dict[unit_key]
                    unit_read = unit_key
                    break
            if not unit_entries:
                continue

            is_recorded = candidate_full != concept_full and candidate_full in recorded_map
            alias_source_value: str | None = candidate_full if is_recorded else None

            if is_recorded and candidate_full in effective_lossy_map and candidate_full not in warned_lossy:
                logger.warning(
                    f"CIK {cik_padded}: lossy alias {candidate_full!r} → "
                    f"{concept_full!r}; rows will have alias_source set."
                )
                warned_lossy.add(candidate_full)

            for entry in unit_entries:
                form = entry.get("form", "")
                if form not in forms:
                    continue
                start = entry.get("start")
                end = entry.get("end")
                filed = entry.get("filed")
                val = entry.get("val")
                accn = entry.get("accn", "")
                if end is None or filed is None or val is None:
                    continue
                candidate_rows.append(
                    {
                        "cik": cik_padded,
                        "concept": concept_full,
                        "start": start,
                        "end": end,
                        "filed": filed,
                        "val": float(val),
                        "form": form,
                        "accn": accn,
                        "alias_source": alias_source_value,
                        "_aliased": len(candidates) > 1,
                        "_unit": unit_read,
                    }
                )

        rows.extend(candidate_rows)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["end"] = pd.to_datetime(df["end"], errors="coerce")
    df["start"] = pd.to_datetime(df["start"], errors="coerce")
    df["filed"] = pd.to_datetime(df["filed"], errors="coerce")
    df = df.dropna(subset=["end", "filed"])
    df["duration_days"] = (df["end"] - df["start"]).dt.days.where(df["start"].notna(), -1)
    df["_kind"] = period_kind(df["duration_days"])

    df = _union_aliases(df)

    # Scale correction (config-driven, opt-in). Share counts and per-share amounts are never scaled.
    df["scale_corrected"] = False
    df["_small"] = _is_small_value(df["concept"], df["_unit"])
    usd_mask = ~df["_small"]

    if scale_correction == "force":
        if usd_mask.any():
            df.loc[usd_mask, "val"] *= 1000
            df.loc[usd_mask, "scale_corrected"] = True
            logger.debug(
                f"CIK {cik_padded}: force scale correction applied to {int(usd_mask.sum())} USD rows"
            )
    elif scale_correction == "auto" and usd_mask.any():
        usd_df = df.loc[usd_mask]
        concepts_below = usd_df.groupby("concept")["val"].apply(
            lambda s: s.abs().max() < scale_correction_threshold
        )
        n_below = int(concepts_below.sum())
        if n_below >= 2:
            max_val = usd_df["val"].abs().max()
            df.loc[usd_mask, "val"] *= 1000
            df.loc[usd_mask, "scale_corrected"] = True
            logger.warning(
                f"CIK {cik_padded}: auto scale correction applied "
                f"({n_below} USD concepts below threshold; "
                f"max_val={max_val:.2f}, threshold={scale_correction_threshold:.0f})"
            )
    # scale_correction == "off": do nothing

    df = _drop_unchanged_comparatives(_one_fact_per_filing(df))
    return df[_COLUMNS]


# Which rows the three steps below keep is what a pit_financials master holds: a change to
# it must bump pitedgar.store.PARSER_VERSION, so masters built before it are re-parsed.
#
# A fact is identified by (concept, end, period kind): the period kind (periods.period_kind)
# tells a fiscal year from the fourth quarter ending on the same day, which pre-2021 10-Ks
# often tag side by side (#44). Every step keys on it.


def _union_aliases(df: pd.DataFrame) -> pd.DataFrame:
    """One fact per (concept, end, period kind, filed, form) for a concept read from several tags.

    Rows come in tag priority order (canonical first, then ``CONCEPT_ALIAS_PRIORITY``), so the
    first one wins and an alias only fills in facts the tags before it lack.
    """
    dup = df.duplicated(subset=["concept", "end", "_kind", "filed", "form"], keep="first")
    return df[~(dup & df["_aliased"])]


def _one_fact_per_filing(df: pd.DataFrame) -> pd.DataFrame:
    """One fact per (concept, end, period kind) in each filing, a discrete quarter beating a YTD.

    A filing is approximated by its ``filed`` date. Same-kind duplicates keep the last in
    companyfacts order. A 6- or 9-month year-to-date fact is dropped when the filing also tags
    the discrete quarter ending the same day; a fiscal year and its fourth quarter both stay.
    """
    filing = ["concept", "end", "filed"]
    df = df.drop_duplicates(subset=[*filing, "_kind"], keep="last")
    has_quarter = (df["_kind"] == QUARTERLY).groupby([df[c] for c in filing]).transform("max")
    return df[~(has_quarter & (df["_kind"] == OTHER))]


def _drop_unchanged_comparatives(df: pd.DataFrame) -> pd.DataFrame:
    """Keep a filing's fact only when its value differs from the previous filing's for that fact.

    Later 10-Ks repeat earlier periods as comparatives: an unchanged one adds nothing and is
    dropped, a restatement is kept with its own ``filed`` date. Each fact is compared only with
    earlier filings of the same period kind, never an annual with a quarter.
    """
    fact = ["concept", "end", "_kind"]
    df = df.sort_values([*fact, "filed"])
    prev_val = df.groupby(fact, sort=False)["val"].shift(1)
    keep = prev_val.isna() | ~_values_equal_tol(df["val"], prev_val, df["_small"])
    return df[keep].sort_values("filed", kind="stable").reset_index(drop=True)


def _parse_one_for_pool(
    args: tuple[
        str,
        str,
        list[str] | None,
        Path,
        list[str],
        str,
        float,
        dict[str, str],
        dict[str, str],
    ],
) -> tuple[str, pd.DataFrame]:
    """Top-level helper for ProcessPoolExecutor (must be picklable)."""
    (
        ticker,
        cik_padded,
        concepts,
        facts_dir,
        forms,
        scale_correction,
        scale_correction_threshold,
        alias_map,
        lossy_alias_map,
    ) = args
    df = parse_company(
        cik_padded=cik_padded,
        concepts=concepts,
        facts_dir=facts_dir,
        forms=forms,
        scale_correction=scale_correction,
        scale_correction_threshold=scale_correction_threshold,
        alias_map=alias_map,
        lossy_alias_map=lossy_alias_map,
    )
    return ticker, df


def parse_all(
    config: PitEdgarConfig,
    cik_map: pd.DataFrame,
    force: bool = False,
    n_workers: int | None = None,
    strict: bool = False,
) -> pd.DataFrame:
    """:func:`build_financials`, then the stored master as a DataFrame (empty if nothing parsed)."""
    build_financials(config, cik_map, force=force, n_workers=n_workers, strict=strict)
    store = ArtefactStore.from_config(config)
    return store.read_financials() if store.financials_path.exists() else pd.DataFrame()


def build_financials(
    config: PitEdgarConfig,
    cik_map: pd.DataFrame,
    force: bool = False,
    n_workers: int | None = None,
    strict: bool = False,
) -> int:
    """Parse all companies in cik_map into a single PIT master parquet.

    cik_map: the issuer map — ticker as index (as ``build_cik_map`` returns it) or
    as a column, CIKs padded or not.

    Without ``force``, the stored master is returned instead of re-parsing when it
    is current: parsed with the same concepts/forms/scale/alias settings by the same
    parser version, from the same companyfacts ZIP, for issuers covering ``cik_map``.
    Otherwise every issuer in ``cik_map`` is parsed and the master replaced.

    strict: when False (default), worker exceptions are logged and skipped so
    successful workers' results are preserved. When True, raises RuntimeError
    after all workers complete if any failed.

    Returns the number of rows in the stored master. The master is never held as one frame: it is
    built issuer by issuer in Arrow, strings dictionary-encoded, and written in row groups, so a
    full build stays well under 2.5 GB (#48).
    """
    config.ensure_dirs()
    store = ArtefactStore.from_config(config)
    issuers = normalize_issuer_map(cik_map)
    _return_freed_memory_to_os()

    if not force:
        cached = store.current_financials(issuers, config)
        if cached is not None:
            return len(cached)

    if n_workers is None:
        n_workers = os.cpu_count() or 1
    if n_workers < 1:
        raise ValueError(f"n_workers must be >= 1, got {n_workers}")

    effective_lossy_map: dict[str, str] = LOSSY_CONCEPT_ALIASES if config.lossy_aliases_enabled else {}

    # One Arrow table per issuer, converted as it arrives: a pandas master of 13M rows plus the
    # frames it was concatenated from does not fit in 2.5 GB (#48).
    all_tables: list[pa.Table] = []
    errors: list[tuple[str, BaseException]] = []

    if n_workers == 1:
        for ticker, row in tqdm(issuers.iterrows(), total=len(issuers), desc="Parsing"):
            cik_padded = str(row["cik"])
            try:
                df = parse_company(
                    cik_padded=cik_padded,
                    concepts=config.concepts,
                    facts_dir=config.facts_dir,
                    forms=config.forms,
                    scale_correction=config.scale_correction,
                    scale_correction_threshold=config.scale_correction_threshold,
                    alias_map=CONCEPT_ALIASES,
                    lossy_alias_map=effective_lossy_map,
                )
            except BaseException as exc:
                logger.error(f"Worker failed for ticker {ticker!r}: {exc!r}")
                errors.append((str(ticker), exc))
                continue
            if df.empty:
                continue
            df.insert(0, "ticker", str(ticker))
            all_tables.append(_issuer_table(df))
    else:
        tasks = [
            (
                str(ticker),
                str(row["cik"]),
                config.concepts,
                config.facts_dir,
                config.forms,
                config.scale_correction,
                config.scale_correction_threshold,
                CONCEPT_ALIASES,
                effective_lossy_map,
            )
            for ticker, row in issuers.iterrows()
        ]
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            pending = {pool.submit(_parse_one_for_pool, task) for task in tasks}
            del tasks
            for future in tqdm(
                as_completed(pending), total=len(pending), desc=f"Parsing ({n_workers} workers)"
            ):
                pending.discard(future)
                try:
                    ticker, df = future.result()
                except BaseException as exc:
                    logger.error(f"Worker failed: {exc!r}")
                    errors.append(("<unknown>", exc))
                    continue
                if df.empty:
                    continue
                df.insert(0, "ticker", ticker)
                all_tables.append(_issuer_table(df))

    if errors:
        if strict:
            raise RuntimeError(f"{len(errors)} workers failed; first: {errors[0][1]!r}") from errors[0][1]
        logger.warning(f"{len(errors)} workers failed (strict=False); continuing with partial results.")

    if not all_tables:
        logger.warning("No data parsed — check facts_dir and CIK map.")
        return 0

    encoded = pa.unify_schemas([t.schema for t in all_tables], promote_options="permissive")
    plain = pa.schema([_decoded(f) for f in encoded], metadata=encoded.metadata)
    n_rows = sum(t.num_rows for t in all_tables)
    store.write_financials_batches(plain, _plain_row_groups(all_tables, encoded, plain), issuers, config)
    logger.info(f"Master parquet saved: {store.financials_path} ({n_rows:,} rows)")
    return n_rows


def _return_freed_memory_to_os() -> None:
    """Make freed memory go back to the OS: 1,570 issuers' frames come and go, and without this the
    allocators keep the lot (a full build measured over 3.5 GB; with it, 1.4 GB). Best effort."""
    pa.set_memory_pool(pa.system_memory_pool())
    try:
        libc = ctypes.CDLL(None)
        libc.mallopt(-3, 65536)  # M_MMAP_THRESHOLD: big blocks are mmapped, so free() unmaps them
        libc.mallopt(-1, 16 * 1024 * 1024)  # M_TRIM_THRESHOLD
    except (OSError, AttributeError):  # not glibc
        pass


def _encoded(field: pa.Field) -> pa.Field:
    """``field``, its strings dictionary-encoded: a column of 1,500 issuers repeats few values."""
    if pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
        return field.with_type(pa.dictionary(pa.int32(), field.type))
    return field


def _decoded(field: pa.Field) -> pa.Field:
    """The inverse of :func:`_encoded`."""
    if pa.types.is_dictionary(field.type):
        return field.with_type(field.type.value_type)
    return field


def _issuer_table(df: pd.DataFrame) -> pa.Table:
    """One issuer's rows as an Arrow table with every string column dictionary-encoded."""
    table = pa.Table.from_pandas(df, preserve_index=False)
    for i, field in enumerate(table.schema):
        if _encoded(field) is not field:
            table = table.set_column(i, _encoded(field), table.column(i).dictionary_encode())
    return table


def _plain_row_groups(tables: list[pa.Table], encoded: pa.Schema, plain: pa.Schema) -> Iterator[pa.Table]:
    """The issuers' tables, in order, as plain-string tables of at most :data:`_ROW_GROUP` rows.

    Consumes ``tables``: each is dropped once its rows are out.
    """
    pending: list[pa.Table] = []
    n_pending = 0
    while tables or pending:
        while tables and n_pending < _ROW_GROUP:
            table = tables.pop(0)
            pending.append(table.cast(encoded))
            n_pending += table.num_rows
        merged = pa.concat_tables(pending)
        pending = []
        group, rest = merged.slice(0, _ROW_GROUP), merged.slice(_ROW_GROUP)
        yield group.cast(plain)
        if rest.num_rows:
            pending, n_pending = [rest], rest.num_rows
        else:
            n_pending = 0
