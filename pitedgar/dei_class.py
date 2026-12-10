"""Cover-page share counts per share class, from the SEC Financial Statement and Notes data sets.

companyfacts holds only facts without a dimension, so a multi-class issuer's
cover-page counts (``dei:EntityCommonStockSharesOutstanding`` tagged per class
on ``us-gaap:StatementClassOfStockAxis``) never reach ``dei_shares``: Alphabet
has no count there at all, Berkshire's counts Class A only. The Financial
Statement and Notes data sets (FSNDS, DERA,
https://www.sec.gov/data-research/sec-markets-data/financial-statement-notes-data-sets)
keep every numeric XBRL fact of every filing with its dimensions. This module
turns them into ``dei_class_shares.parquet``: for each filing, each cover-page
share count with the class it counts, point-in-time by ``filed``.

Decision record (arielNacamulli/pitedgar#45):

- **Source**: FSNDS beats the Financial Statement Data Sets (which carry almost
  no cover-page facts: 4 rows in all of 2024q3) and per-filing XBRL instances
  (issuers chosen up front, XBRL parsed across eras). Coverage is the XBRL era
  (2009q2+); earlier counts are not reachable from any XBRL source.
- **Rows**: every ``EntityCommonStockSharesOutstanding`` fact of the ``dei``
  taxonomy in unit ``shares``, the undimensioned total and every dimensioned
  count alike, for every CIK and every form. A filing's whole cover page is
  there, so consumers see a total that counts one class (Berkshire 2011) and
  classes without a total (Alphabet).
- **Dates**: FSNDS rounds a fact's date (``ddate``) to the nearest month end and
  keeps the distance in ``datp`` days; ``end`` is the exact as-of date
  ``ddate - datp``. The rounded date can fall after ``filed``.
"""

from __future__ import annotations

import csv
import io
import re
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from pitedgar.dei import quality_flags
from pitedgar.store import _write_parquet_atomic
from pitedgar.util import normalize_cik

NOTES_INDEX_URL = "https://www.sec.gov/data-research/sec-markets-data/financial-statement-notes-data-sets"
NOTES_ARCHIVE_URL = "https://www.sec.gov/files/dera/data/financial-statement-notes-data-sets/{name}"
_ARCHIVE_LINK = re.compile(r'href="/files/dera/data/financial-statement-notes-data-sets/([^"/]+\.zip)"')
_ARCHIVE_NAME = re.compile(r"(\d{4})(?:q(\d)|_(\d{2}))_notes")
TAG = "EntityCommonStockSharesOutstanding"
COLUMNS = ["accession", "cik", "form", "filed", "period", "end", "axis", "member", "segments", "val"]
NUM_COLUMNS = ["adsh", "tag", "version", "ddate", "uom", "dimh", "dimn", "value", "datp"]
SUB_COLUMNS = ["adsh", "cik", "form", "period", "filed"]
DIM_COLUMNS = ["dimhash", "segments"]
NO_DIMENSIONS = "0x00000000"


class DeiClassError(RuntimeError):
    """The class-dimensioned share counts cannot be built as requested."""


def _read_tsv(raw: bytes, name: str, columns: list[str]) -> pd.DataFrame:
    """FSNDS tables are tab-separated and unquoted: every value is text, empty is ``""``."""
    df = pd.read_csv(
        io.BytesIO(raw),
        sep="\t",
        dtype=str,
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
        usecols=lambda c: c in columns,
    )
    missing = set(columns) - set(df.columns)
    if missing:
        raise DeiClassError(f"{name} layout changed: missing columns {sorted(missing)}")
    return df[columns]


def _cover_lines(zf: zipfile.ZipFile) -> bytes:
    """The header and the lines of ``num.tsv`` naming the cover-page tag, streamed.

    A quarter's ``num.tsv`` runs to gigabytes; the tag's rows are a few thousand.
    """
    needle = f"\t{TAG}\t".encode()
    with zf.open("num.tsv") as f:
        kept = [f.readline()]
        kept.extend(line for line in f if needle in line)
    return b"".join(kept)


def extract_cover_shares(archive: str | Path) -> pd.DataFrame:
    """Every cover-page share count of one FSNDS archive, one row per fact.

    Columns :data:`COLUMNS`: ``cik`` 10-digit, ``filed``/``period``/``end`` as
    datetimes (``end`` the exact as-of date), ``axis``/``member`` the dimension
    of a fact with exactly one (``None`` otherwise), ``segments`` FSNDS's
    dimension text (``""`` without one), ``val`` a float.
    """
    with zipfile.ZipFile(archive) as zf:
        num = _read_tsv(_cover_lines(zf), "num.tsv", NUM_COLUMNS)
        sub = _read_tsv(zf.read("sub.tsv"), "sub.tsv", SUB_COLUMNS)
        dim = _read_tsv(zf.read("dim.tsv"), "dim.tsv", DIM_COLUMNS)

    num = num[
        (num["tag"] == TAG)
        & num["version"].str.startswith("dei/")
        & (num["uom"] == "shares")
        & (num["value"] != "")  # a nil fact is no count
    ]
    df = num.merge(sub, on="adsh", how="inner").merge(
        dim.drop_duplicates("dimhash"), left_on="dimh", right_on="dimhash", how="left"
    )
    df["segments"] = df["segments"].fillna("").where(df["dimh"] != NO_DIMENSIONS, "")
    single = df["dimn"].astype(int) == 1
    pairs = df["segments"].str.rstrip(";").str.split("=", n=1)
    ddate = pd.to_datetime(df["ddate"], format="%Y%m%d")
    out = pd.DataFrame(
        {
            "accession": df["adsh"],
            "cik": df["cik"].map(normalize_cik),
            "form": df["form"],
            "filed": pd.to_datetime(df["filed"], format="%Y%m%d"),
            "period": pd.to_datetime(df["period"], format="%Y%m%d", errors="coerce"),
            "end": ddate - pd.to_timedelta(df["datp"].astype(float).round(), unit="D"),
            "axis": pairs.str[0].where(single, None),
            "member": pairs.str[1].where(single, None),
            "segments": df["segments"],
            "val": df["value"].astype(float),
        }
    )
    return out[COLUMNS].reset_index(drop=True)


def _archive_order(name: str) -> tuple[int, int, str]:
    """Year and first month an archive covers: quarterly through 2025q3, monthly after."""
    m = _ARCHIVE_NAME.match(name)
    if m is None:
        raise DeiClassError(f"unexpected FSNDS archive name {name!r}")
    year, quarter, month = m.groups()
    return int(year), (int(quarter) - 1) * 3 + 1 if quarter else int(month), name


def list_notes_archives(index_html: str) -> list[str]:
    """The archive file names the FSNDS index page links to, oldest first.

    Read from the page rather than computed: the names are irregular
    (``2010q1_notes_1.zip``; quarterly archives, then monthly ones).
    """
    names = set(_ARCHIVE_LINK.findall(index_html))
    if not names:
        raise DeiClassError(f"no archive linked from the FSNDS index ({NOTES_INDEX_URL}): its layout changed")
    return sorted(names, key=_archive_order)


def _get(url: str, identity: str, **kwargs: Any) -> requests.Response:
    resp = requests.get(url, headers={"User-Agent": identity}, timeout=600, **kwargs)
    if resp.status_code != 200:
        raise DeiClassError(f"FSNDS download failed ({resp.status_code}): {url}")
    return resp


def download_notes_archives(
    cache_dir: str | Path,
    identity: str,
    *,
    archives: list[str] | None = None,
    force: bool = False,
    progress: bool = False,
) -> list[Path]:
    """Ensure a slice (``dei_<archive>.parquet``) exists for every FSNDS archive.

    ``archives`` defaults to every archive the index page lists. A published
    archive is taken as immutable, so only archives without a slice are
    downloaded (all of them with ``force``); each zip is deleted once its slice
    is written. Returns the slice paths, oldest archive first.
    """
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    if archives is None:
        archives = list_notes_archives(_get(NOTES_INDEX_URL, identity).text)
    paths = []
    for name in sorted(archives, key=_archive_order):
        path = cache / f"dei_{Path(name).stem}.parquet"
        if force or not path.exists():
            part = cache / f"{name}.part"
            try:
                with (
                    _get(NOTES_ARCHIVE_URL.format(name=name), identity, stream=True) as resp,
                    part.open("wb") as f,
                ):
                    for chunk in resp.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
                df = extract_cover_shares(part)
            finally:
                part.unlink(missing_ok=True)
            _write_parquet_atomic(df, path, index=False)
            if progress:
                print(f"  {name}: {len(df):,} cover share counts")
        paths.append(path)
    return paths


def build_dei_class_shares(slice_paths: list[Path]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assemble ``dei_class_shares`` from cached archive slices.

    Returns ``(df, report)``. ``df`` has :data:`COLUMNS` plus ``quality``, the
    ``dei_shares`` flags computed per ``(cik, segments)`` series in filed order
    (each class is its own series: a Class B of 2,542 shares is no outlier
    beside a Class A of 46 million). Rows are kept, not dropped, except exact
    duplicates (a filing published in two archives). The report counts what
    the series holds and what was dropped.
    """
    if not slice_paths:
        raise DeiClassError("no FSNDS archive slices supplied")
    df = pd.concat([pd.read_parquet(p) for p in slice_paths], ignore_index=True)
    report: dict[str, Any] = {"archives": len(slice_paths)}
    n = len(df)
    df = df.drop_duplicates(subset=COLUMNS)
    report["duplicate_rows_dropped"] = n - len(df)

    df = df.sort_values(["cik", "segments", "filed", "end", "accession"], kind="stable")
    df["quality"] = (
        df.groupby(["cik", "segments"], sort=False)["val"].transform(lambda v: quality_flags(v.tolist()))
        if len(df)
        else pd.Series(dtype=str)
    )
    df = df.sort_values(["cik", "filed", "accession", "segments"], kind="stable").reset_index(drop=True)

    report["rows"] = len(df)
    report["filings"] = int(df["accession"].nunique())
    report["ciks"] = int(df["cik"].nunique())
    report["filed_span"] = [str(df["filed"].min().date()), str(df["filed"].max().date())] if len(df) else []
    axes = df["axis"].where(df["segments"] != "", "none").fillna("several")
    report["rows_by_axis"] = {str(k): int(v) for k, v in axes.value_counts().items()}
    values = df.groupby(["accession", "end", "segments"])["val"].nunique()
    report["conflicting_counts"] = int((values > 1).sum())
    report["quality"] = {str(k): int(v) for k, v in df["quality"].value_counts().items()}
    return df, report


__all__ = [
    "COLUMNS",
    "NOTES_ARCHIVE_URL",
    "NOTES_INDEX_URL",
    "TAG",
    "DeiClassError",
    "build_dei_class_shares",
    "download_notes_archives",
    "extract_cover_shares",
    "list_notes_archives",
]
