"""The data directory: where each pitedgar artefact lives, how it is read and written.

Every stage reads and writes its artefacts through :class:`ArtefactStore`, so
the file names below appear nowhere else in the package::

    <data_dir>/
        ticker_cik_map.parquet    issuer map                  pitedgar map    (build_cik_map or read_issuer_file)
        companyfacts.zip          SEC bulk ZIP, plus its      pitedgar fetch  (download_bulk)
          .sha256, .meta.json     integrity sidecars
        companyfacts/             per-company JSON            pitedgar fetch  (download_bulk)
        pit_financials.parquet    PIT master                  pitedgar build  (parse_all)
        dei_shares.parquet        dei share counts            pitedgar dei
        fsds/                     FSDS quarterly slices       pitedgar sic
        pit_sic.parquet           PIT SIC series, plus        pitedgar sic
          pit_sic.report.json     its defect report
        fsnds/                    FSNDS archive slices        pitedgar dei-class
        dei_class_shares.parquet  cover share counts per      pitedgar dei-class
          .report.json            class, plus its report

The layout is a contract: downstream readers (pitdata, users' scripts) open
these paths directly.

**The issuer map has one shape.** Wherever a ticker → CIK mapping enters or
leaves the store, it is a DataFrame indexed by ``ticker`` with a ``cik`` column
of 10-digit zero-padded strings (:func:`pitedgar.util.normalize_cik`); other
columns ride along. :func:`normalize_issuer_map` turns the shapes in
circulation (ticker as index or column, integer or unpadded CIKs) into it.

**Derived artefacts record what they were derived from**, and the store alone
decides whether a cached one is still current. ``pit_financials.parquet``
carries, in its parquet footer (key ``pitedgar.provenance``), the issuers it
was parsed for, the parse settings, the parser version (:data:`PARSER_VERSION`)
and the SHA-256 of the bulk ZIP its companyfacts came from. It is current for a
request when the settings, the parser version and the ZIP match and its issuers
cover the requested ones. A file without that record (pitedgar <= 0.4, or
written by hand) is reused as before, with a warning.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger

from pitedgar.util import normalize_cik

if TYPE_CHECKING:  # config takes its facts_dir default from the store
    from pitedgar.config import PitEdgarConfig


class ArtefactMissingError(FileNotFoundError):
    """A required artefact is not in the data directory. The message names the step that makes it."""

    def __init__(self, path: Path, hint: str) -> None:
        super().__init__(f"Required file not found: {path}\n{hint}")
        self.path = path


# --- the issuer map --------------------------------------------------------


def normalize_issuer_map(issuers: pd.DataFrame) -> pd.DataFrame:
    """The issuer map in its one shape, from any shape in circulation.

    Tickers come from a ``ticker`` column if there is one, else from the index
    (whatever its name; an unnamed ``RangeIndex`` is not tickers and is
    rejected with ``ValueError``). CIKs are padded with
    :func:`~pitedgar.util.normalize_cik`; rows whose CIK cannot be one are
    dropped with a warning. Repeated ``(ticker, cik)`` pairs keep the first row.
    Ticker spelling is kept as given.
    """
    if "ticker" in issuers.columns:
        frame = issuers.reset_index(drop=True)
    elif isinstance(issuers.index, pd.RangeIndex) and issuers.index.name is None:
        raise ValueError("issuer map needs tickers: a 'ticker' column or a ticker index")
    else:
        frame = issuers.rename_axis("ticker").reset_index()
    if "cik" not in frame.columns:
        raise ValueError("issuer map needs a 'cik' column")

    frame["ticker"] = frame["ticker"].astype(str)
    frame = frame.drop_duplicates(subset=["ticker", "cik"])
    padded: dict[object, str | None] = {}
    for raw in frame["cik"].dropna().unique():
        try:
            padded[raw] = normalize_cik(raw)
        except ValueError:
            padded[raw] = None
    ciks = frame["cik"].map(lambda c: padded.get(c) if pd.notna(c) else None)
    unusable = frame.loc[ciks.isna(), "ticker"].tolist()
    if unusable:
        logger.warning(
            f"Issuer map: dropping {len(unusable)} ticker(s) without a usable CIK: {unusable[:10]}"
        )
    frame = frame.assign(cik=ciks)[ciks.notna()]
    return frame.drop_duplicates(subset=["ticker", "cik"]).set_index("ticker")


def load_issuer_map(path: str | Path) -> pd.DataFrame:
    """Issuers from any parquet holding tickers and CIKs, in the one shape.

    Reads only the ticker and CIK columns (plus a stored index), so it is cheap
    on ``pit_financials.parquet`` too. Columns other than ``cik`` are dropped.
    """
    path = Path(path)
    stored = pq.read_schema(path).names
    columns = ["ticker", "cik"] if "ticker" in stored else ["cik"]
    return normalize_issuer_map(pd.read_parquet(path, columns=columns))[["cik"]]


def cik_to_ticker(issuers: pd.DataFrame) -> dict[str, str]:
    """``{cik: ticker}`` for an issuer map of any shape; the first ticker of a CIK wins."""
    canonical = normalize_issuer_map(issuers)
    out: dict[str, str] = {}
    for ticker, cik in zip(canonical.index, canonical["cik"], strict=True):
        out.setdefault(cik, str(ticker))
    return out


# --- writing ---------------------------------------------------------------


_PROVENANCE_KEY = b"pitedgar.provenance"

# Which rows ``pitedgar.parser.parse_company`` keeps from a companyfacts file. Bump it when
# a change to the parser keeps different rows for the same input, so that every master
# built before the change is stale. A record without it was written by version 1.
#   1: one fact per (concept, end) and filing, a quarter beating any other duration;
#      aliases unioned on (end, filed, form), the first-listed (longer) period winning.
#   2: the period kind is part of every dedup key: a 10-K's fiscal year and its Q4,
#      ending the same day, are both kept, and an aliased concept keeps a 10-Q's
#      discrete quarter over its year-to-date figure (#44).
#   3: a period of 106-112 days is a quarter, so a 16-week quarter is keyed and deduplicated
#      as one; the fallback aliases (config.FALLBACK_CONCEPT_ALIASES) fill operating cash flow
#      from its continuing-operations tag where a filing has no total (#47).
#   4: per-share amounts filed under the unit "USD/shares" are read, EPS first among its
#      units (#49); IncomeLossFromContinuingOperations is a fallback alias of NetIncomeLoss.
PARSER_VERSION = 4


def _write_parquet_atomic(
    df: pd.DataFrame | pa.Table, dest: Path, *, index: bool | None, provenance: dict[str, Any] | None = None
) -> None:
    """Write via a ``.tmp`` sidecar and an atomic rename: a crash never leaves a truncated file.

    ``provenance`` goes into the parquet footer, so it can never drift from the data it describes.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    table = df if isinstance(df, pa.Table) else pa.Table.from_pandas(df, preserve_index=index)
    if provenance is not None:
        metadata = {**(table.schema.metadata or {}), _PROVENANCE_KEY: json.dumps(provenance).encode()}
        table = table.replace_schema_metadata(metadata)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    try:
        pq.write_table(table, tmp)
        tmp.replace(dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _write_frame_and_report(
    df: pd.DataFrame, report: dict[str, Any], dest: Path, report_dest: Path | None = None
) -> None:
    """A series and its JSON report; the report defaults to ``<stem>.report.json`` beside it."""
    _write_parquet_atomic(df, dest, index=False)
    report_dest = report_dest or dest.with_suffix(".report.json")
    tmp = report_dest.with_suffix(report_dest.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    tmp.replace(report_dest)


def _read_provenance(path: Path) -> dict[str, Any] | None:
    raw = (pq.read_schema(path).metadata or {}).get(_PROVENANCE_KEY)
    return json.loads(raw) if raw else None


def _pitedgar_version() -> str:
    try:
        return _pkg_version("pitedgar")
    except PackageNotFoundError:  # pragma: no cover - only in a source tree that was never installed
        return "0.0.0+unknown"


def _stale_reasons(recorded: dict[str, Any], wanted: dict[str, Any]) -> list[str]:
    """Why an artefact derived from ``recorded`` cannot serve a request for ``wanted``; empty if it can."""
    reasons = []
    if recorded.get("parse_settings") != wanted["parse_settings"]:
        reasons.append("the parse settings changed")
    if recorded.get("parser_version", 1) != wanted["parser_version"]:
        reasons.append(
            f"it was parsed by parser version {recorded.get('parser_version', 1)}, "
            f"this pitedgar's is {wanted['parser_version']}"
        )
    if recorded.get("companyfacts_sha256") != wanted["companyfacts_sha256"]:
        reasons.append("companyfacts.zip changed")
    missing = {tuple(p) for p in wanted["issuers"]} - {tuple(p) for p in recorded.get("issuers", [])}
    if missing:
        reasons.append(f"{len(missing)} requested issuer(s) are not in it, e.g. {sorted(missing)[:3]}")
    return reasons


# --- the store -------------------------------------------------------------


class ArtefactStore:
    """Everything pitedgar keeps in one data directory.

    Built from a data directory (and, optionally, a companyfacts directory that
    lives elsewhere). Reads raise :class:`ArtefactMissingError` naming the
    pipeline step that produces the missing artefact; writes are atomic.
    """

    def __init__(self, data_dir: str | Path, facts_dir: str | Path | None = None) -> None:
        self.data_dir = Path(data_dir)
        self.facts_dir = Path(facts_dir) if facts_dir is not None else self.data_dir / "companyfacts"

    @classmethod
    def from_config(cls, config: PitEdgarConfig) -> ArtefactStore:
        return cls(config.data_dir, config.facts_dir)

    # layout -----------------------------------------------------------------

    @property
    def issuer_map_path(self) -> Path:
        return self.data_dir / "ticker_cik_map.parquet"

    @property
    def bulk_zip_path(self) -> Path:
        return self.data_dir / "companyfacts.zip"

    @property
    def bulk_zip_sha256_path(self) -> Path:
        return self.data_dir / "companyfacts.zip.sha256"

    @property
    def bulk_zip_meta_path(self) -> Path:
        return self.data_dir / "companyfacts.zip.meta.json"

    @property
    def financials_path(self) -> Path:
        return self.data_dir / "pit_financials.parquet"

    @property
    def dei_shares_path(self) -> Path:
        return self.data_dir / "dei_shares.parquet"

    @property
    def fsds_dir(self) -> Path:
        return self.data_dir / "fsds"

    @property
    def pit_sic_path(self) -> Path:
        return self.data_dir / "pit_sic.parquet"

    @property
    def fsnds_dir(self) -> Path:
        return self.data_dir / "fsnds"

    @property
    def dei_class_shares_path(self) -> Path:
        return self.data_dir / "dei_class_shares.parquet"

    def require(self, path: Path) -> Path:
        """``path`` if it exists, else :class:`ArtefactMissingError` naming the step that makes it."""
        if Path(path).exists():
            return Path(path)
        made_by = {
            self.issuer_map_path: "Run `pitedgar map` first to create it.",
            self.bulk_zip_path: "Run `pitedgar fetch` first to download it.",
            self.facts_dir: "Run `pitedgar fetch` first to download companyfacts.",
            self.financials_path: "Run `pitedgar build` first to create it.",
            self.dei_shares_path: "Run `pitedgar dei` first to create it.",
            self.pit_sic_path: "Run `pitedgar sic` first to create it.",
            self.dei_class_shares_path: "Run `pitedgar dei-class` first to create it.",
        }
        raise ArtefactMissingError(Path(path), made_by.get(Path(path), ""))

    # issuer map -------------------------------------------------------------

    def read_issuer_map(self) -> pd.DataFrame:
        """The issuer map, every column, in the one shape."""
        return normalize_issuer_map(pd.read_parquet(self.require(self.issuer_map_path)))

    def write_issuer_map(self, issuers: pd.DataFrame) -> pd.DataFrame:
        """Store ``issuers`` (any shape) as the issuer map; return it in the one shape."""
        canonical = normalize_issuer_map(issuers)
        _write_parquet_atomic(canonical, self.issuer_map_path, index=True)
        return canonical

    def known_issuers(self) -> pd.DataFrame:
        """The issuer map if there is one, else the issuers present in ``pit_financials.parquet``."""
        if self.issuer_map_path.exists():
            return self.read_issuer_map()
        if self.financials_path.exists():
            return load_issuer_map(self.financials_path)
        raise ArtefactMissingError(
            self.issuer_map_path,
            f"Need {self.issuer_map_path.name} (`pitedgar map`) or "
            f"{self.financials_path.name} (`pitedgar build`) for tickers.",
        )

    # pit_financials ---------------------------------------------------------

    def read_financials(self) -> pd.DataFrame:
        return pd.read_parquet(self.require(self.financials_path))

    def current_financials(self, issuers: pd.DataFrame, config: PitEdgarConfig) -> pd.DataFrame | None:
        """The stored PIT master if it is current for these issuers and parse settings, else ``None``.

        Current means: parsed with the same settings by the same parser version,
        from companyfacts of the same bulk ZIP, for issuers that include every
        requested one (a subset request is served by the whole master, as it
        always was).
        """
        if not self.financials_path.exists():
            return None
        recorded = _read_provenance(self.financials_path)
        if recorded is None:
            logger.warning(
                f"{self.financials_path} has no record of what it was derived from (written before "
                "pitedgar tracked it); reusing it. Rebuild with force=True / --force to be sure it is current."
            )
            return self.read_financials()
        reasons = _stale_reasons(recorded["derived_from"], self._financials_inputs(issuers, config))
        if reasons:
            logger.info(f"{self.financials_path} is stale: {'; '.join(reasons)}. Re-parsing.")
            return None
        logger.info(f"{self.financials_path} is current, skipping parse (use force=True to override).")
        return self.read_financials()

    def write_financials(
        self, master: pd.DataFrame | pa.Table, issuers: pd.DataFrame, config: PitEdgarConfig
    ) -> None:
        """Store the PIT master (a frame, or an Arrow table that spares a copy) with what it was derived from."""
        provenance = {
            "pitedgar_version": _pitedgar_version(),
            "derived_from": self._financials_inputs(issuers, config),
        }
        _write_parquet_atomic(master, self.financials_path, index=False, provenance=provenance)

    def write_financials_batches(
        self, schema: pa.Schema, batches: Iterable[pa.Table], issuers: pd.DataFrame, config: PitEdgarConfig
    ) -> None:
        """:meth:`write_financials`, from tables written one row group at a time (the master is never whole)."""
        provenance = {
            "pitedgar_version": _pitedgar_version(),
            "derived_from": self._financials_inputs(issuers, config),
        }
        metadata = {**(schema.metadata or {}), _PROVENANCE_KEY: json.dumps(provenance).encode()}
        dest = self.financials_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        try:
            with pq.ParquetWriter(tmp, schema.with_metadata(metadata)) as writer:
                for batch in batches:
                    writer.write_table(batch)
            tmp.replace(dest)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    # dei_shares, pit_sic and dei_class_shares ---------------------------------

    def read_dei_shares(self) -> pd.DataFrame:
        return pd.read_parquet(self.require(self.dei_shares_path))

    def write_dei_shares(self, shares: pd.DataFrame, dest: str | Path | None = None) -> Path:
        """Store dei share counts (at ``dest`` instead, if given); return where they went."""
        path = Path(dest) if dest is not None else self.dei_shares_path
        _write_parquet_atomic(shares, path, index=False)
        return path

    def read_pit_sic(self) -> pd.DataFrame:
        return pd.read_parquet(self.require(self.pit_sic_path))

    def write_pit_sic(
        self, series: pd.DataFrame, report: dict[str, Any], dest: str | Path | None = None
    ) -> Path:
        """Store the PIT SIC series and its report (at ``dest`` instead, if given); return the series path."""
        path = Path(dest) if dest is not None else self.pit_sic_path
        _write_frame_and_report(series, report, path)
        return path

    def read_dei_class_shares(self) -> pd.DataFrame:
        return pd.read_parquet(self.require(self.dei_class_shares_path))

    def write_dei_class_shares(
        self, shares: pd.DataFrame, report: dict[str, Any], dest: str | Path | None = None
    ) -> Path:
        """Store the per-class cover share counts and their report (at ``dest`` instead, if given)."""
        path = Path(dest) if dest is not None else self.dei_class_shares_path
        _write_frame_and_report(shares, report, path)
        return path

    def _financials_inputs(self, issuers: pd.DataFrame, config: PitEdgarConfig) -> dict[str, Any]:
        canonical = normalize_issuer_map(issuers)
        sha = self.bulk_zip_sha256_path
        return {
            "issuers": sorted([str(t), c] for t, c in zip(canonical.index, canonical["cik"], strict=True)),
            "companyfacts_sha256": sha.read_text().strip() if sha.exists() else None,
            "parser_version": PARSER_VERSION,
            "parse_settings": {
                "concepts": sorted(config.concepts) if config.concepts else None,
                "forms": sorted(config.forms),
                "scale_correction": config.scale_correction,
                "scale_correction_threshold": config.scale_correction_threshold,
                "lossy_aliases_enabled": config.lossy_aliases_enabled,
            },
        }


__all__ = [
    "ArtefactMissingError",
    "ArtefactStore",
    "cik_to_ticker",
    "load_issuer_map",
    "normalize_issuer_map",
]
