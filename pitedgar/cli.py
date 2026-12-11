"""CLI entry points for pitedgar."""

from pathlib import Path

import click
import pandas as pd
from pydantic import ValidationError

from pitedgar.config import PitEdgarConfig
from pitedgar.downloader import download_bulk
from pitedgar.mapping import build_cik_map, read_issuer_file
from pitedgar.parser import build_financials
from pitedgar.query import PitQuery
from pitedgar.store import ArtefactMissingError, ArtefactStore, cik_to_ticker, load_issuer_map
from pitedgar.util import normalize_ticker

# `build` never contacts SEC, but PitEdgarConfig requires an identity; this one is never sent.
_OFFLINE_IDENTITY = "pitedgar offline@localhost.invalid"


def _build_config(identity: str, data_dir: str) -> PitEdgarConfig:
    """Build a PitEdgarConfig, translating validation errors into a Click usage error.

    Every command that talks to SEC goes through here, so the identity is
    checked by one rule (``PitEdgarConfig``'s) before any request.
    """
    try:
        return PitEdgarConfig(edgar_identity=identity, data_dir=Path(data_dir))
    except ValidationError as exc:
        raise click.UsageError(f"Invalid configuration: {exc}") from exc


class _Cli(click.Group):
    """Turns a missing artefact into a one-line error that names the step to run."""

    def invoke(self, ctx: click.Context) -> object:
        try:
            return super().invoke(ctx)
        except ArtefactMissingError as exc:
            raise click.ClickException(str(exc)) from exc


@click.group(cls=_Cli)
def cli() -> None:
    """pitedgar — SEC EDGAR point-in-time financial data pipeline."""


@cli.command("map")
@click.option(
    "--tickers",
    "tickers_file",
    default=None,
    type=click.Path(exists=True),
    help="Text file with one ticker per line, each resolved on EDGAR to today's holder of the ticker.",
)
@click.option(
    "--issuers",
    "issuers_file",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="CSV with ticker,cik columns: taken as the issuer map, replacing it, with no EDGAR lookup.",
)
@click.option(
    "--identity",
    default=None,
    help='SEC identity string, e.g. "Name name@email.com". Required with --tickers.',
)
@click.option("--data-dir", default="./data", show_default=True, help="Directory where outputs are saved.")
@click.option(
    "--force",
    is_flag=True,
    default=False,
    help="With --tickers: re-resolve all tickers, ignoring the existing cache.",
)
def cmd_map(
    tickers_file: str | None, issuers_file: str | None, identity: str | None, data_dir: str, force: bool
) -> None:
    """Write the issuer map: tickers resolved on EDGAR (--tickers) or ticker,cik rows from a file (--issuers)."""
    if issuers_file is not None and tickers_file is None:
        _map_from_issuer_file(issuers_file, data_dir)
    elif tickers_file is not None and issuers_file is None:
        _map_from_tickers(tickers_file, identity, data_dir, force)
    else:
        raise click.UsageError("Give exactly one of --tickers or --issuers.")


def _map_from_tickers(tickers_file: str, identity: str | None, data_dir: str, force: bool) -> None:
    try:
        raw = Path(tickers_file).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise click.ClickException(f"Cannot read tickers file {tickers_file!r}: {exc}") from exc
    tickers = [normalize_ticker(t) for t in raw.splitlines() if t.strip()]
    if not tickers:
        raise click.ClickException(f"Tickers file {tickers_file!r} is empty.")
    if identity is None:
        raise click.UsageError("--identity is required with --tickers: each ticker is looked up on EDGAR.")
    config = _build_config(identity, data_dir)
    cik_map = build_cik_map(tickers, config, force=force)
    click.echo(f"Mapped {len(cik_map)} tickers → {ArtefactStore.from_config(config).issuer_map_path}")


def _map_from_issuer_file(issuers_file: str, data_dir: str) -> None:
    try:
        issuers = read_issuer_file(issuers_file)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise click.ClickException(f"Cannot read issuers file {issuers_file!r}: {exc}") from exc
    if issuers.empty:
        raise click.ClickException(f"Issuers file {issuers_file!r} has no row with a usable CIK.")
    store = ArtefactStore(data_dir)
    stored = store.write_issuer_map(issuers)
    click.echo(
        f"Mapped {len(stored)} issuers ({stored['cik'].nunique()} CIKs) from {issuers_file} "
        f"→ {store.issuer_map_path}"
    )


@cli.command("fetch")
@click.option("--force", is_flag=True, default=False, help="Re-extract even if facts_dir already populated.")
@click.option("--identity", required=True, help='SEC identity string, e.g. "Name name@email.com".')
@click.option("--data-dir", default="./data", show_default=True)
def cmd_fetch(force: bool, identity: str, data_dir: str) -> None:
    """Download and extract the SEC companyfacts bulk ZIP."""
    config = _build_config(identity, data_dir)
    facts_dir = download_bulk(config, force=force)
    click.echo(f"Facts extracted to {facts_dir}")


@cli.command("build")
@click.option(
    "--identity",
    default=None,
    help="Not needed: build runs offline. Still accepted (and checked) for existing scripts.",
)
@click.option("--data-dir", default="./data", show_default=True)
@click.option(
    "--force",
    is_flag=True,
    default=False,
    help="Re-parse even if pit_financials.parquet is current for the map and settings.",
)
@click.option(
    "--workers",
    "-j",
    "workers",
    type=int,
    default=None,
    help="Number of worker processes for parallel parsing. Default: all CPU cores. Use 1 for serial.",
)
def cmd_build(identity: str | None, data_dir: str, force: bool, workers: int | None) -> None:
    """Parse all local JSON facts into the master PIT parquet."""
    config = _build_config(identity or _OFFLINE_IDENTITY, data_dir)
    cik_map = ArtefactStore.from_config(config).read_issuer_map()
    n_rows = build_financials(config, cik_map, force=force, n_workers=workers)
    click.echo(f"Built master parquet: {n_rows:,} rows")


@cli.command("dei")
@click.option("--data-dir", default="./data", show_default=True)
@click.option("--facts-dir", default=None, help="companyfacts dir (default: <data-dir>/companyfacts).")
@click.option(
    "--map-parquet",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Parquet with tickers (column or index) and CIKs for the issuer map "
    "(default: <data-dir>/ticker_cik_map.parquet, else pit_financials.parquet).",
)
@click.option("--out", default=None, help="Output path (default: <data-dir>/dei_shares.parquet).")
def cmd_dei(data_dir: str, facts_dir: str | None, map_parquet: str | None, out: str | None) -> None:
    """Extract dei cover-page share counts with per-fact quality flags."""
    from pitedgar.dei import extract_dei_shares  # noqa: PLC0415

    store = ArtefactStore(data_dir, facts_dir=facts_dir)
    facts = store.require(store.facts_dir)
    issuers = load_issuer_map(map_parquet) if map_parquet else store.known_issuers()
    df = extract_dei_shares(facts, cik_to_ticker(issuers))
    out_path = store.write_dei_shares(df, dest=out)
    by_q = df["quality"].value_counts().to_dict() if len(df) else {}
    n_issuers = df["cticker"].nunique() if len(df) else 0
    click.echo(f"dei_shares: {len(df):,} rows for {n_issuers} issuers")
    click.echo(f"quality: {by_q}")
    click.echo(f"written: {out_path}")


@cli.command("sic")
@click.option("--identity", required=True, help='SEC identity string, e.g. "Name name@email.com".')
@click.option("--data-dir", default="./data", show_default=True)
@click.option("--out", default=None, help="Output path (default: <data-dir>/pit_sic.parquet).")
@click.option("--force", is_flag=True, default=False, help="Re-download all FSDS quarters.")
def cmd_sic(identity: str, data_dir: str, out: str | None, force: bool) -> None:
    """Build the PIT SIC series from the SEC Financial Statement Data Sets."""
    from pitedgar.sic import build_pit_sic, download_fsds_quarters  # noqa: PLC0415

    config = _build_config(identity, data_dir)
    store = ArtefactStore.from_config(config)
    click.echo("Ensuring FSDS quarterly slices (immutable once published)...")
    paths = download_fsds_quarters(store.fsds_dir, config.edgar_identity, force=force, progress=True)
    df, report = build_pit_sic(paths)
    out_path = store.write_pit_sic(df, report, dest=out)
    click.echo(
        f"pit_sic: {report['rows']:,} rows, {report['ciks']:,} CIKs, "
        f"filed {report['filed_span'][0]} -> {report['filed_span'][1]}"
    )
    click.echo(
        f"dropped invalid sic: {report['dropped_missing_or_invalid_sic']:,}; "
        f"same-day conflicts: {report['same_day_conflicting_sic']:,}; "
        f"CIKs with SIC changes: {report['ciks_with_sic_changes']:,}"
    )
    click.echo(f"written: {out_path}")


@cli.command("dei-class")
@click.option("--identity", required=True, help='SEC identity string, e.g. "Name name@email.com".')
@click.option("--data-dir", default="./data", show_default=True)
@click.option("--out", default=None, help="Output path (default: <data-dir>/dei_class_shares.parquet).")
@click.option("--force", is_flag=True, default=False, help="Re-download every FSNDS archive.")
def cmd_dei_class(identity: str, data_dir: str, out: str | None, force: bool) -> None:
    """Build cover-page share counts per share class from the SEC Financial Statement and Notes data sets."""
    from pitedgar.dei_class import build_dei_class_shares, download_notes_archives  # noqa: PLC0415

    config = _build_config(identity, data_dir)
    store = ArtefactStore.from_config(config)
    click.echo("Ensuring FSNDS archive slices (immutable once published; the first run downloads ~28 GB)...")
    paths = download_notes_archives(store.fsnds_dir, config.edgar_identity, force=force, progress=True)
    df, report = build_dei_class_shares(paths)
    out_path = store.write_dei_class_shares(df, report, dest=out)
    click.echo(
        f"dei_class_shares: {report['rows']:,} rows, {report['filings']:,} filings, {report['ciks']:,} CIKs, "
        f"filed {report['filed_span'][0]} -> {report['filed_span'][1]}"
    )
    click.echo(f"rows by axis: {report['rows_by_axis']}; quality: {report['quality']}")
    click.echo(f"written: {out_path}")


@cli.command("query")
@click.option("--ticker", required=True)
@click.option("--concept", required=True, help='e.g. "us-gaap:Revenues"')
@click.option("--as-of", "as_of", required=True, help="ISO date, e.g. 2023-06-30")
@click.option("--data-dir", default="./data", show_default=True)
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["table", "json", "csv"], case_sensitive=False),
    default="table",
    show_default=True,
    help="Output format.",
)
def cmd_query(ticker: str, concept: str, as_of: str, data_dir: str, fmt: str) -> None:
    """Query the latest PIT value for a ticker/concept as of a date."""
    store = ArtefactStore(data_dir)
    parquet_path = store.require(store.financials_path)
    try:
        as_of_ts = pd.Timestamp(as_of)
    except ValueError as exc:
        raise click.UsageError(f"Invalid --as-of date {as_of!r}: {exc}") from exc
    q = PitQuery(parquet_path)
    result = q.as_of([normalize_ticker(ticker)], concept, as_of_ts)
    if fmt == "json":
        click.echo(result.to_json(orient="records", date_format="iso", indent=2))
    elif fmt == "csv":
        click.echo(result.to_csv(index=False))
    else:
        click.echo(result.to_string(index=False))
