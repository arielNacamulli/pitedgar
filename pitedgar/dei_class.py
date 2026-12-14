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


def _rejoin_quoted(values: list[bytes]) -> list[bytes]:
    """Values with a quoted run spanning tabs (``"a<TAB>b"``) put back together."""
    out: list[bytes] = []
    i = 0
    while i < len(values):
        j = i
        if values[i].startswith(b'"') and not (len(values[i]) > 1 and values[i].endswith(b'"')):
            j = next((j for j in range(i + 1, len(values)) if values[j].endswith(b'"')), i)
        out.append(b"\t".join(values[i : j + 1]))
        i = j + 1
    return out


def _text(value: bytes) -> str:
    """A value as text, a quoted value (``"..."``, quotes doubled inside) unquoted."""
    if len(value) > 1 and value.startswith(b'"') and value.endswith(b'"'):
        value = value[1:-1].replace(b'""', b'"')
    return value.decode("utf-8", errors="replace")


def _scan_tsv(zf: zipfile.ZipFile, name: str, columns: list[str], key: str, keys: set[str]) -> pd.DataFrame:
    """The ``columns`` of the records of one FSNDS table whose ``key`` value is in ``keys``.

    The table is streamed line by line (a quarter's ``num.tsv`` runs to
    gigabytes, the rows kept are a few thousand). FSNDS quotes loosely: a value
    holding a tab is double-quoted (2024_10 ``dim.tsv``, an ``InvestmentIdentifier``
    member), yet a footnote can open a quote it never closes (2016q2 ``num.tsv``,
    cut short), which would swallow thousands of lines read as CSV. So a line
    is a record: it is split on tabs and, only when that gives too many values,
    quoted runs are rejoined. Every value is text, empty is ``""``. A kept
    record whose values still don't match the header fails loud, as they cannot
    be told apart; such a record not kept is skipped.
    """
    wanted = {k.encode() for k in keys}
    with zf.open(name) as f:
        header = f.readline().rstrip(b"\r\n").decode().split("\t")
        missing = set(columns) - set(header)
        if missing:
            raise DeiClassError(f"{name} layout changed: missing columns {sorted(missing)}")
        at = [header.index(c) for c in columns]
        k = header.index(key)
        rows = []
        for n, line in enumerate(f, start=2):
            head = line.split(b"\t", k + 1)
            if len(head) <= k or head[k] not in wanted:
                continue
            values = line.rstrip(b"\r\n").split(b"\t")
            if len(values) > len(header):
                values = _rejoin_quoted(values)
            if len(values) != len(header):
                raise DeiClassError(
                    f"{Path(str(zf.filename)).name} {name} record {n}: {len(values)} values, {len(header)} expected"
                )
            rows.append([_text(values[i]) for i in at])
    return pd.DataFrame(rows, columns=columns, dtype=str)


def extract_cover_shares(archive: str | Path) -> pd.DataFrame:
    """Every cover-page share count of one FSNDS archive, one row per fact.

    Columns :data:`COLUMNS`: ``cik`` 10-digit, ``filed``/``period``/``end`` as
    datetimes (``end`` the exact as-of date), ``axis``/``member`` the dimension
    of a fact with exactly one (``None`` otherwise), ``segments`` FSNDS's
    dimension text (``""`` without one), ``val`` a float.
    """
    with zipfile.ZipFile(archive) as zf:
        num = _scan_tsv(zf, "num.tsv", NUM_COLUMNS, "tag", {TAG})
        num = num[
            num["version"].str.startswith("dei/")
            & (num["uom"] == "shares")
            & (num["value"] != "")  # a nil fact is no count
        ]
        sub = _scan_tsv(zf, "sub.tsv", SUB_COLUMNS, "adsh", set(num["adsh"]))
        dim = _scan_tsv(zf, "dim.tsv", DIM_COLUMNS, "dimhash", set(num["dimh"]))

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
            # None, not NaN, outside a single dimension; pandas-stubs takes no None as `other`.
            "axis": pairs.str[0].where(single, None),  # type: ignore[call-overload]
            "member": pairs.str[1].where(single, None),  # type: ignore[call-overload]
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
                print(f"  {name}: {len(df):,} cover share counts", flush=True)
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
