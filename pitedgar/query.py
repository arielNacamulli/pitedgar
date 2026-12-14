"""PIT query API over the master parquet."""

import difflib
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from pitedgar.periods import Q_MAX, Q_MIN, is_annual, is_quarterly

# Balance-sheet concepts that carry instant (point-in-time) values.
# Used by the legacy-parquet fallback: these should get duration_days=-1
# (not the form-derived 365) so they are excluded from is_annual / TTM filters.
_BALANCE_SHEET_CONCEPTS: frozenset[str] = frozenset(
    {
        "us-gaap:Assets",
        "us-gaap:Liabilities",
        "us-gaap:StockholdersEquity",
        "us-gaap:CashAndCashEquivalentsAtCarryingValue",
        "us-gaap:LongTermDebt",
        "us-gaap:CommonStockSharesOutstanding",
    }
)

# Flow concepts whose values can't be negative. A derived Q4 below zero beyond twice
# the annual is then a mis-tagged annual, not a loss (see _derive_q4_rows).
_NON_NEGATIVE_FLOW_CONCEPTS: frozenset[str] = frozenset(
    {
        "us-gaap:Revenues",
        "us-gaap:PaymentsToAcquirePropertyPlantAndEquipment",
        "us-gaap:ResearchAndDevelopmentExpense",
    }
)

# ---------------------------------------------------------------------------
# Future-date warning helper
# ---------------------------------------------------------------------------

_FUTURE_WARNED: set = set()  # module-level dedup across calls


def _warn_if_future(dates: "pd.DatetimeIndex | list[pd.Timestamp]") -> None:
    """Emit a one-time warning when any of *dates* lies in the future."""
    today = pd.Timestamp.today().normalize()
    future = [d for d in pd.DatetimeIndex(dates) if d > today + pd.Timedelta(days=1)]
    if not future:
        return
    key = (min(future), max(future))
    if key in _FUTURE_WARNED:
        return
    _FUTURE_WARNED.add(key)
    logger.warning(
        f"{len(future)} as_of_date(s) are in the future "
        f"(e.g. {future[0].date()} … {future[-1].date()}). "
        f"Most likely a typo; the query will still return the latest known filing."
    )


def _snapshot_events(grp: pd.DataFrame) -> pd.DataFrame:
    """Compute point-in-time snapshot events for one ticker/concept.

    At each filing date, records the current best value: the latest period end
    whose most-recently-filed value is known as of that date. When both a
    quarterly fact and another duration with that end are known (a 10-K tagging
    the fiscal year and its Q4), the quarterly one is the value, as in
    ``_latest_per_end``.
    Used to build the step function consumed by cross_section.

    Args:
        grp: DataFrame with columns end, filed, val, form, duration_days, sorted
             by filed ascending.

    Returns DataFrame with columns: filed, end, val, form.
    """
    state: dict = {}  # {end_timestamp: (val, form, is_quarterly)}
    rows = []
    filed_arr = grp["filed"].to_numpy()
    end_arr = grp["end"].to_numpy()
    val_arr = grp["val"].to_numpy()
    form_arr = grp["form"].to_numpy()
    quarterly_arr = is_quarterly(grp["duration_days"]).to_numpy()

    i, n_total = 0, len(filed_arr)
    while i < n_total:
        current_filed = filed_arr[i]
        while i < n_total and filed_arr[i] == current_filed:
            held = state.get(end_arr[i])
            if held is None or quarterly_arr[i] or not held[2]:
                state[end_arr[i]] = (val_arr[i], form_arr[i], quarterly_arr[i])
            i += 1
        latest_end = max(state.keys())
        val, form, _ = state[latest_end]
        rows.append({"filed": current_filed, "end": latest_end, "val": val, "form": form})

    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["filed", "end", "val", "form"])


def _latest_per_end(sub: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """One row per ``keys`` (with ``end``): the latest-filed quarterly fact, else the latest-filed one.

    A 10-K may tag both the fiscal year and its Q4, ending the same day (#44); a
    method that keeps one value per period end keeps the quarter, whichever was
    filed last, so a series of ends does not switch duration. The annual value
    is in ``history(freq="A")`` and feeds TTM. The sort is stable: ties keep the
    later row of ``sub``.
    """
    return (
        sub.assign(_quarterly=is_quarterly(sub["duration_days"]))
        .sort_values(["_quarterly", "filed"], kind="stable")
        .drop_duplicates(subset=keys, keep="last")
        .drop(columns="_quarterly")
    )


def _with_derived_q4(quarters: pd.DataFrame, annuals: pd.DataFrame, concept: str) -> pd.DataFrame:
    """``quarters`` plus the Q4s ``_derive_q4_rows`` derives from ``annuals``, sorted by filed.

    A derived Q4 is dropped where ``quarters`` already has a row at the same
    ``(end, filed)``: a 10-K tagging its own Q4 beside the year (#44) is taken at
    its word, not recomputed as annual − Q1 − Q2 − Q3.
    """
    q4 = _derive_q4_rows(quarters, annuals, non_negative=concept in _NON_NEGATIVE_FLOW_CONCEPTS)
    if not q4.empty:
        tagged = pd.MultiIndex.from_frame(quarters[["end", "filed"]])
        q4 = q4[~pd.MultiIndex.from_frame(q4[["end", "filed"]]).isin(tagged)]
        quarters = pd.concat([quarters, q4], ignore_index=True)
    return quarters.sort_values("filed", kind="stable")


def _derive_q4_rows(df_q: pd.DataFrame, df_k: pd.DataFrame, non_negative: bool = False) -> pd.DataFrame:
    """Derive synthetic Q4 rows from 10-K annual filings for one ticker.

    For each 10-K (end = FY_end, filed = K_filed, val = Annual), takes the
    quarters within that fiscal year (end strictly in (FY_start, FY_end)). The
    Q4 is derived on the first date by which the annual and three quarters are
    all filed: K_filed, or the later date a quarter is first filed after the
    10-K (#46: Q1 of a first XBRL year arrives as next year's comparative).
    On that date, if exactly 3 quarterly periods are known (Q1, Q2, Q3), latest
    filing of each, it computes:

        Q4_val = Annual_val − Q1_val − Q2_val − Q3_val

    and returns a row with end=FY_end, filed=that date, val=Q4_val. The row is
    never dated before any of its inputs was filed, and a late derivation is
    skipped where a Q4 is already tagged by then (#44: the tagged Q4 is the Q4).

    Rows where fewer than 3 quarters are found are skipped: returning
    Annual − Q1 − Q2 would silently absorb multiple missing quarters into
    a single synthetic value, producing a wrong TTM.

    Because the rows carry the 10-K's filing date (or the later date), the
    staleness check in ttm / ttm_cross_section uses it, not the last 10-Q date.

    A Q4 within twice the annual is kept. Beyond that (#46) it is kept only when
    it is within twice the largest of Q1–Q3 (the annual can be near zero when net
    income crosses zero, so it is no scale on its own), when the annual is at
    least 1/250 of that largest quarter (an annual tagged a thousand times too
    small, or zero, sits below it), and, for a concept that can't be negative,
    when it is not below zero (a quarter's value tagged as the year).

    Args:
        df_q: All 10-Q rows for one ticker (any sort order).
        df_k: All 10-K rows for one ticker (any sort order).
        non_negative: the concept can't be negative (revenue, capex, R&D).

    Returns DataFrame with columns: end, filed, val.
    """
    empty = pd.DataFrame(columns=["end", "filed", "val"])
    if df_k.empty or df_q.empty:
        return empty

    # Detect whether the 10-K rows carry a `start` column (parser may have
    # written it; older fixtures / legacy parquets may not).
    k_has_start = "start" in df_k.columns

    rows = []
    # Oldest annual filing first: where two give a Q4 on one (late) date, the later one wins.
    for _, k_row in df_k.sort_values("filed", kind="stable").iterrows():
        fy_end = k_row["end"]
        k_filed = k_row["filed"]
        annual_val = k_row["val"]

        # Prefer the 10-K's own fiscal-year start when available.  This is the
        # critical fix for 52/53-week fiscal calendars (Target, Walmart, Costco):
        # adjacent fiscal years can otherwise have Q4 end-dates that fall within
        # a 366-day window of the following fiscal year, inflating the count.
        # Fall back to a conservative 355-day window (less than 366 to avoid the
        # cross-year bleed) when the start column is missing or NaT.
        if k_has_start and pd.notna(k_row["start"]):
            fy_start = k_row["start"]
        else:
            fy_start = fy_end - pd.Timedelta(days=355)

        # The quarters of this fiscal year, and the date the third of them is first filed.
        in_year = df_q[(df_q["end"] > fy_start) & (df_q["end"] < fy_end)]
        first_filed = in_year.groupby("end")["filed"].min().sort_values()
        if len(first_filed) < 3:
            continue
        derive_on = max(k_filed, first_filed.iloc[2])
        if derive_on > k_filed and ((df_q["end"] == fy_end) & (df_q["filed"] <= derive_on)).any():
            continue

        # PIT dedup: keep latest-filed version of each period end known by then.
        q_in_year = (
            in_year[in_year["filed"] <= derive_on]
            .sort_values("filed")
            .drop_duplicates(subset=["end"], keep="last")
        )

        if len(q_in_year) != 3:
            # Require all three quarters present to safely isolate Q4.
            continue

        # --- Structural validation of the 3 matched quarters ---
        q_ends = q_in_year.sort_values("end")["end"].tolist()

        # 1. Ends must be strictly monotonically increasing.
        if q_ends[0] >= q_ends[1] or q_ends[1] >= q_ends[2]:
            logger.debug(
                "_derive_q4_rows: skipping fy_end={} — quarter ends not monotonically increasing: {}",
                fy_end.date(),
                [e.date() for e in q_ends],
            )
            continue

        # 2. Cumulative span (Q1_end → Q3_end) must fall in [150, 280] days.
        span = (q_ends[2] - q_ends[0]).days
        if not (150 <= span <= 280):
            logger.debug(
                "_derive_q4_rows: skipping fy_end={} — Q1→Q3 span {} days outside [150, 280]",
                fy_end.date(),
                span,
            )
            continue

        # 3. Each successive gap must be within the quarterly range [Q_MIN, Q_MAX].
        gap_01 = (q_ends[1] - q_ends[0]).days
        gap_12 = (q_ends[2] - q_ends[1]).days
        if not (Q_MIN <= gap_01 <= Q_MAX) or not (Q_MIN <= gap_12 <= Q_MAX):
            logger.debug(
                "_derive_q4_rows: skipping fy_end={} — quarter gaps {}/{} outside [{}, {}]",
                fy_end.date(),
                gap_01,
                gap_12,
                Q_MIN,
                Q_MAX,
            )
            continue

        q4_val = annual_val - q_in_year["val"].sum()

        # 4. Sanity check (see the docstring): beyond twice the annual, the Q4 must be on
        #    the quarters' scale, with an annual on that scale too, and not below zero
        #    for a concept that can't be.
        largest_q = q_in_year["val"].abs().max()
        if abs(q4_val) > 2 * abs(annual_val) and (
            abs(q4_val) > 2 * largest_q or abs(annual_val) < largest_q / 250 or (non_negative and q4_val < 0)
        ):
            logger.warning(
                "_derive_q4_rows: skipping fy_end={} — synthetic Q4 value {:g} seems absurd "
                "(annual={:g}, largest of Q1-Q3={:g}); likely mismatched inputs",
                fy_end.date(),
                q4_val,
                annual_val,
                largest_q,
            )
            continue

        rows.append({"end": fy_end, "filed": derive_on, "val": q4_val})

    if not rows:
        return empty
    return pd.DataFrame(rows).drop_duplicates(subset=["end", "filed"], keep="last")


_SYNTH_COLS = ["end", "filed", "val", "duration_days", "form", "accn", "start"]


def _derive_quarterly_from_ytd(df: pd.DataFrame) -> pd.DataFrame:
    """Synthesize 3-month rows from consecutive YTD records sharing a `start`.

    Some filers (notably AAPL post-2021 for NetIncomeLoss/Revenues) tag their
    quarterly disclosures only as year-to-date cumulative values: Q1 is a 90-day
    record, Q2 a 181-day record, Q3 a 272-day record, and the 10-K a 363-day
    record — all sharing the same fiscal-year start. Without discrete 3-month
    rows, ``_ttm_events`` has nothing to sum and ``ttm()`` falls back to summing
    four Q1s from different years, producing an inflated TTM.

    For each ``start`` group, this walks the sorted-by-end records and emits
    a synthetic 3-month row for every consecutive YTD pair whose end-to-end
    delta lands in the quarterly range:

        Q2_3m = YTD_6m − YTD_3m     (quarters 181d, 90d → 91d synthetic)
        Q3_3m = YTD_9m − YTD_6m     (quarters 272d, 181d → 91d synthetic)
        Q4_3m = FY − YTD_9m         (quarters 363d, 272d → 91d synthetic)

    Restatement handling: if either YTD end has multiple filings (different
    `filed`/`val`), this emits one synthesized row per (prev_record, curr_record)
    combination. The TTM state dict keyed by ``end`` absorbs duplicates at the
    same (end, filed).

    No look-ahead: synthesized `filed` = max(prev.filed, curr.filed), so the
    row is only "known" after both YTD disclosures were filed.

    Args:
        df: rows for a single (ticker, concept). Must contain the columns
            ``start``, ``end``, ``filed``, ``val``; ``form`` and ``accn`` are
            used only for audit metadata on the emitted rows. Rows with a
            missing ``start`` (e.g. balance-sheet instants) are ignored.

    Returns DataFrame with columns: end, filed, val, duration_days, form,
    accn, start. Empty when no YTD chain can be synthesized — including when
    ``start`` is not present on the input.
    """
    empty = pd.DataFrame(columns=_SYNTH_COLS)
    if df.empty or "start" not in df.columns:
        return empty

    ytd = df[df["start"].notna()]
    if ytd.empty:
        return empty

    rows: list[dict] = []
    for _, grp in ytd.groupby("start", sort=True):
        ends = sorted(grp["end"].unique())
        if len(ends) < 2:
            continue
        for i in range(1, len(ends)):
            prev_end, curr_end = ends[i - 1], ends[i]
            duration = (curr_end - prev_end).days
            if duration < Q_MIN or duration > Q_MAX:
                continue
            prev_rows = grp[grp["end"] == prev_end].sort_values("filed").reset_index(drop=True)
            curr_rows = grp[grp["end"] == curr_end].sort_values("filed").reset_index(drop=True)

            # O(N+M) sweep: merge the two sorted-by-filed streams and emit one
            # synthetic row per "event" using the current latest-of-both.
            # Each event is either a new curr filing or a new prev filing.
            # At every event the synthetic filed = max(latest_prev.filed, curr.filed)
            # (or max(prev.filed, latest_curr.filed) for a prev-only event).
            pi = 0  # index into prev_rows
            ci = 0  # index into curr_rows
            latest_prev_idx: int | None = None
            latest_curr_idx: int | None = None
            n_prev = len(prev_rows)
            n_curr = len(curr_rows)

            while pi < n_prev or ci < n_curr:
                # Determine which stream has the next (earliest) event.
                prev_filed = prev_rows.iloc[pi]["filed"] if pi < n_prev else None
                curr_filed = curr_rows.iloc[ci]["filed"] if ci < n_curr else None

                # Advance the stream with the smaller filed date (ties: advance both).
                advance_prev = prev_filed is not None and (curr_filed is None or prev_filed <= curr_filed)
                advance_curr = curr_filed is not None and (prev_filed is None or curr_filed <= prev_filed)

                if advance_prev:
                    latest_prev_idx = pi
                    pi += 1
                if advance_curr:
                    latest_curr_idx = ci
                    ci += 1

                # Emit a row only when both streams have contributed at least one filing.
                if latest_prev_idx is None or latest_curr_idx is None:
                    continue

                p = prev_rows.iloc[latest_prev_idx]
                c = curr_rows.iloc[latest_curr_idx]
                filed = p["filed"] if p["filed"] >= c["filed"] else c["filed"]
                src_accn = c.get("accn", "")
                src_form = c.get("form", "")
                rows.append(
                    {
                        "end": curr_end,
                        "filed": filed,
                        "val": c["val"] - p["val"],
                        "duration_days": duration,
                        "form": src_form,
                        "accn": f"{src_accn}:DERIVED_YTD_DIFF",
                        "start": prev_end,
                    }
                )

    result = pd.DataFrame(rows, columns=_SYNTH_COLS) if rows else empty
    # Collapse any duplicate (end, filed) pairs that the sweep may emit when both
    # streams advance on the same date — keep last (latest val, consistent with PIT).
    if not result.empty:
        result = result.drop_duplicates(subset=["end", "filed"], keep="last")
    return result


def _combine_quarterly_sources(
    sub_all: pd.DataFrame,
    quarterly_mask: pd.Series,
) -> pd.DataFrame:
    """Return the full 3-month row set for a (ticker, concept): explicit ∪ synthesized.

    Explicit quarterly rows (those with ``is_quarterly(duration_days)``) take
    precedence over synthesized ones at the same ``(end, filed)``. Returned
    DataFrame has columns ``end, filed, val`` — the minimum needed by
    ``_ttm_events`` and ``_derive_q4_rows``.
    """
    explicit = sub_all.loc[quarterly_mask]
    synth = _derive_quarterly_from_ytd(sub_all)

    if synth.empty:
        return explicit[["end", "filed", "val"]].copy()

    # Concat synthesized first, explicit second → drop_duplicates keep='last'
    # so explicit wins when both are present for the same (end, filed).
    synth_keep = synth[["end", "filed", "val"]]
    explicit_keep = explicit[["end", "filed", "val"]]
    combined = pd.concat([synth_keep, explicit_keep], ignore_index=True)
    combined = combined.drop_duplicates(subset=["end", "filed"], keep="last")
    return combined


def _consecutive_quarters(ends: list, max_span_days: int) -> bool:
    """True when the period ``ends`` (latest first) are consecutive quarters (#46).

    Adjacent ends must lie ``Q_MIN``–``Q_MAX`` days apart, the bounds of a quarter's
    own duration, and the first to last at most ``max_span_days``. A missing quarter
    (Q1–Q3 with the next Q1: a six-month gap) fails, and so does a second end inside
    one quarter, which would count that quarter twice.
    """
    gaps = -np.diff(np.asarray(ends, dtype="datetime64[D]")).astype(int)
    return bool(((gaps >= Q_MIN) & (gaps <= Q_MAX)).all()) and int(gaps.sum()) <= max_span_days


def _ttm_events(
    grp: pd.DataFrame,
    min_periods: int = 4,
    max_span_days: int | None = 400,
) -> pd.DataFrame:
    """Compute TTM step-function events for one ticker from sorted 10-Q rows.

    Uses a running-state dict: each filing date updates the current value for
    that period end, then emits a TTM row if the TTM differs from the last one
    emitted, in value or in the quarters it covers (#47). A filing that only
    restates a quarter outside the window gives no row, so ``filed`` stays the
    date the TTM was first known instead of looking fresher than it is.
    Complexity: O(n log n) — dominated by the top-4 sort, not a DataFrame scan.

    Args:
        grp:           DataFrame with columns end, filed, val, sorted by filed ascending.
        min_periods:   minimum distinct quarters required before emitting a row.
        max_span_days: the top-4 quarter ends must be consecutive quarters
                       (``_consecutive_quarters``) spanning at most this many days;
                       otherwise no row is emitted at that filing date. Pass ``None``
                       to sum the latest four ends whatever their spacing.

    Returns DataFrame with columns: filed, ttm_val, n_periods, ttm_end_min, ttm_end_max.
    """
    state: dict = {}  # {end_timestamp: val}
    rows: list[dict] = []
    filed_arr = grp["filed"].to_numpy()
    end_arr = grp["end"].to_numpy()
    val_arr = grp["val"].to_numpy()

    i, n_total = 0, len(filed_arr)
    while i < n_total:
        current_filed = filed_arr[i]
        # Absorb all rows sharing this filed date (same-day filings / restatements)
        while i < n_total and filed_arr[i] == current_filed:
            state[end_arr[i]] = val_arr[i]
            i += 1
        top = sorted(state.keys(), reverse=True)[:4]
        n = len(top)
        if n < min_periods:
            continue
        if max_span_days is not None and not _consecutive_quarters(top, max_span_days):
            continue
        event = {
            "ttm_val": sum(state[k] for k in top),
            "n_periods": n,
            "ttm_end_min": top[-1],
            "ttm_end_max": top[0],
        }
        if rows and all(rows[-1][k] == v for k, v in event.items()):
            continue
        rows.append({"filed": current_filed, **event})

    empty_cols = ["filed", "ttm_val", "n_periods", "ttm_end_min", "ttm_end_max"]
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=empty_cols)


class PitQuery:
    """Query point-in-time financial data from a master parquet file."""

    def __init__(
        self,
        parquet_path: Path,
        tickers: list[str] | None = None,
        concepts: list[str] | None = None,
        since: str | pd.Timestamp | None = None,
        strict_concepts: bool = False,
    ) -> None:
        filters: list[tuple] = []
        if tickers:
            filters.append(("ticker", "in", [t.upper() for t in tickers]))
        if concepts:
            filters.append(("concept", "in", concepts))
        if since is not None:
            since_str = pd.Timestamp(since).strftime("%Y-%m-%d")
            filters.append(("filed", ">=", since_str))
        self.data = pd.read_parquet(parquet_path, filters=filters or None)
        self.strict_concepts = strict_concepts
        self._warned_concepts: set[str] = set()
        self.data["filed"] = pd.to_datetime(self.data["filed"], errors="coerce")
        self.data["end"] = pd.to_datetime(self.data["end"], errors="coerce")
        if "start" in self.data.columns:
            self.data["start"] = pd.to_datetime(self.data["start"], errors="coerce")
        # Ensure duration_days exists for period classification. The parser always
        # writes this column; for legacy parquets without it, infer heuristically.
        if "duration_days" not in self.data.columns:
            has_start = "start" in self.data.columns and self.data["start"].notna().any()
            if has_start:
                self.data["duration_days"] = (
                    (self.data["end"] - self.data["start"]).dt.days.fillna(-1).astype(int)
                )
            else:
                # Heuristic fallback: assign -1 (instant) to known balance-sheet
                # concepts so they are not misclassified as annual flow rows.
                form_map = self.data["form"].map({"10-Q": 91, "10-K": 365}).fillna(-1)
                bs_mask = self.data["concept"].isin(_BALANCE_SHEET_CONCEPTS)
                self.data["duration_days"] = form_map.where(~bs_mask, -1).astype(int)
            logger.warning(
                "Parquet lacks `duration_days` — inferred heuristically. "
                "Re-run `pitedgar build --force` with v0.4+ to get precise values."
            )
        self._known_concepts: set[str] = set(self.data["concept"].unique())

    # ------------------------------------------------------------------
    # Concept validation
    # ------------------------------------------------------------------

    def known_concepts(self) -> list[str]:
        """Return a sorted list of all concept strings present in the loaded parquet."""
        return sorted(self._known_concepts)

    def _check_concept(self, concept: str) -> None:
        """Validate *concept* against the loaded data; warn or raise on unknown concepts."""
        if concept in self._known_concepts:
            return
        suggestions = difflib.get_close_matches(concept, self._known_concepts, n=3, cutoff=0.6)
        if self.strict_concepts:
            raise KeyError(
                f"Unknown concept {concept!r}. Nearest: {suggestions}. See q.known_concepts() for available."
            )
        if concept not in self._warned_concepts:
            self._warned_concepts.add(concept)
            logger.warning(
                "Unknown concept {!r}. Nearest: {}. See q.known_concepts() for full list.",
                concept,
                suggestions,
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def as_of(
        self,
        tickers: list[str] | str,
        concept: str,
        as_of_date: str | pd.Timestamp,
        max_staleness_days: int | None = None,
    ) -> pd.DataFrame:
        """Last known value of a concept for one or a few tickers at a single date.

        Use this for ad-hoc, interactive queries on a small number of tickers.
        For bulk use across many tickers or many dates, use cross_section() (balance
        sheet concepts) or ttm_cross_section() (flow concepts) instead — they are
        significantly faster due to vectorized merge_asof with a single pre-filter pass.

        Only filings with filed <= as_of_date are considered (no look-ahead bias).
        The result always includes an ``age_days`` column (as_of_date − filed in
        days) so callers can decide what to do with stale values themselves. When
        ``max_staleness_days`` is set to an int, values whose most recent filing
        predates ``as_of_date`` by more than that many days are nullified.

        Where a 10-K tags both the fiscal year and its fourth quarter (same period
        end), the quarter is returned; the annual value is in ``history(freq="A")``.

        v0.2.x changed the default from 100 to None to surface signal; pass an
        int to restore the previous behavior.

        Args:
            tickers:            one ticker string or a list of ticker strings.
            concept:            XBRL concept, e.g. "us-gaap:Assets".
            as_of_date:         the observation date (ISO string or Timestamp).
            max_staleness_days: maximum age (in days) of the last filing before
                                the value is considered stale and set to NaN.
                                Default ``None`` keeps every value; ``age_days``
                                is always returned regardless.

        Returns DataFrame with columns: ticker, val, filed, end, form, age_days
        """
        self._check_concept(concept)
        if isinstance(tickers, str):
            tickers = [tickers]
        as_of_ts = pd.Timestamp(as_of_date)
        _warn_if_future([as_of_ts])

        mask = (
            self.data["ticker"].isin(tickers)
            & (self.data["concept"] == concept)
            & (self.data["filed"] <= as_of_ts)
        )
        sub = self.data.loc[mask].copy()

        if sub.empty:
            return self._empty_result(tickers)

        # PIT dedup: for each (ticker, end) keep the latest-filed version as of as_of_ts.
        # This makes restatements filed after their original date correctly supersede the original.
        # Where a 10-K tags both the fiscal year and its Q4, the quarter is the value.
        sub = _latest_per_end(sub, ["ticker", "end"])

        # Among all periods available, take the most recent period end per ticker.
        idx = sub.groupby("ticker")["end"].idxmax()
        result = sub.loc[idx, ["ticker", "val", "filed", "end", "form"]].copy()

        # Always surface age_days so callers can decide what to do with stale rows.
        result["age_days"] = (as_of_ts - result["filed"]).dt.days.astype("Int64")

        # Only nullify when the caller opts in by passing an int.
        if max_staleness_days is not None:
            stale = result["age_days"] > max_staleness_days
            result.loc[stale, "val"] = float("nan")

        # Add tickers with no data at all
        missing = set(tickers) - set(result["ticker"])
        if missing:
            filler = pd.DataFrame(
                {
                    "ticker": list(missing),
                    "val": float("nan"),
                    "filed": pd.NaT,
                    "end": pd.NaT,
                    "form": None,
                    "age_days": pd.array([pd.NA] * len(missing), dtype="Int64"),
                }
            )
            result = pd.concat([result, filler], ignore_index=True)

        return result[["ticker", "val", "filed", "end", "form", "age_days"]].reset_index(drop=True)

    def history(
        self,
        ticker: str,
        concept: str,
        start_date: str | None = None,
        end_date: str | None = None,
        as_of: str | pd.Timestamp | None = None,
        freq: str = "Q",
    ) -> pd.DataFrame:
        """Point-in-time history of a concept for a single ticker.

        WARNING — default ``as_of=None`` is NON-PIT:
            When ``as_of`` is not supplied, this method returns the
            *latest-filed* (most-restated) value for every period end,
            regardless of when those filings occurred. Future filings that
            would not have been available at the time are silently included.
            Do NOT use the default in any backtest feature pipeline. Pass an
            explicit ``as_of`` date to get a proper point-in-time series.

        PIT usage (``as_of`` is provided):
            Only filings with ``filed <= as_of`` are considered. For each
            period end, the most-recently-filed value *as of that date* is
            returned. This gives the correct restated-as-of view and prevents
            look-ahead bias.

        Args:
            ticker:     company ticker symbol.
            concept:    XBRL concept, e.g. "us-gaap:Revenues".
            start_date: filter end >= start_date (ISO string). Filters on
                        period-end date, not filing date.
            end_date:   filter end <= end_date (ISO string). Filters on
                        period-end date, not filing date.
            as_of:      observation date (ISO string or Timestamp). When
                        provided, restricts to filings with filed <= as_of
                        before deduplicating. Default ``None`` keeps all
                        filings (non-PIT — see warning above).
            freq:       "Q" → quarterly periods (60-112 days, `periods.Q_MIN`-`Q_MAX`),
                        "A" → annual filings (10-K/A/20-F with 340-380 day duration),
                        anything else → all.

        Returns DataFrame with columns: ticker, concept, end, filed, val, form, accn.
        For each period end, shows the latest-filed (restated) value as of
        ``as_of`` (if provided) or the globally latest-filed value (if not). With
        every duration (``freq`` neither "Q" nor "A"), a period end that has both
        a quarterly fact and another duration (a 10-K tagging the fiscal year and
        its Q4) shows the quarterly one.
        """
        self._check_concept(concept)
        mask = (self.data["ticker"] == ticker) & (self.data["concept"] == concept)

        # Classify by duration_days, not form: some filers (notably Apple for
        # us-gaap:Revenues) report quarterly breakdowns inside the annual 10-K
        # as comparative disclosures. A form-based filter would miss them.
        # Annual still requires an annual form so non-annual filings with
        # coincidentally long durations aren't misclassified.
        if freq == "Q":
            mask &= is_quarterly(self.data["duration_days"])
        elif freq == "A":
            mask &= is_annual(self.data["duration_days"], self.data["form"])

        sub = self.data.loc[mask].copy()

        # PIT filter: restrict to filings known as of the observation date.
        # This must happen BEFORE the end-date dedup so we get the correct
        # restated value for each period end as of that date.
        if as_of is not None:
            as_of_ts = pd.Timestamp(as_of)
            sub = sub[sub["filed"] <= as_of_ts]

        if start_date is not None:
            sub = sub[sub["end"] >= pd.Timestamp(start_date)]
        if end_date is not None:
            sub = sub[sub["end"] <= pd.Timestamp(end_date)]

        # Return one row per period end using the latest-filed (restated) value;
        # with every duration, the quarter where a 10-K also tags the year.
        sub = _latest_per_end(sub, ["end"])
        return sub.sort_values("end").reset_index(drop=True)

    def ttm(
        self,
        ticker: str,
        concept: str,
        start_date: str | None = None,
        end_date: str | None = None,
        min_periods: int = 4,
        max_ttm_span_days: int | None = 400,
    ) -> pd.DataFrame:
        """Point-in-time trailing-twelve-month series from quarterly filings.

        For each 10-Q filing date, sums the 4 most recently available discrete
        quarters as of that date (no look-ahead bias). A filing date gives a row
        only when the TTM changes, in value or in the quarters it covers (#47): a
        filing restating a quarter outside the window does not re-date the TTM.
        Rows with fewer than min_periods available quarters are dropped, and so
        are rows whose quarters are not consecutive (#46): a fiscal year whose Q4
        is neither tagged nor derivable gives no TTM until four consecutive
        quarters are known again.

        Args:
            ticker:              company ticker symbol.
            concept:             XBRL concept, e.g. "us-gaap:Revenues".
            start_date:          include only rows with filed >= start_date.
            end_date:            include only rows with filed <= end_date.
            min_periods:         minimum quarters required to emit a TTM row (default 4).
            max_ttm_span_days:   the guard on non-contiguous quarters (fiscal-year
                                 changes, mergers, delistings, a missing Q4). The top-4
                                 quarter ends must be consecutive, adjacent ends
                                 ``Q_MIN``–``Q_MAX`` days apart (so at most 336 days
                                 first to last), and span at most this many days;
                                 other rows are silently dropped. Default 400. Pass
                                 ``None`` to disable the guard and sum the latest four
                                 ends whatever their spacing.

        Returns DataFrame with columns: ticker, concept, filed, ttm_val, n_periods,
            ttm_end_min, ttm_end_max
        """
        self._check_concept(concept)
        _empty_cols = ["ticker", "concept", "filed", "ttm_val", "n_periods", "ttm_end_min", "ttm_end_max"]
        base_mask = (self.data["ticker"] == ticker) & (self.data["concept"] == concept)
        sub_all = self.data.loc[base_mask]
        sub_k = sub_all.loc[is_annual(sub_all["duration_days"], sub_all["form"])]

        # Union explicit quarterly rows (duration_days 60–112, regardless of form —
        # some companies like JNJ report quarterly breakdowns inside 10-K filings)
        # with synthesized 3-month rows from consecutive YTD pairs (AAPL post-2021
        # pattern: Q2/Q3 tagged only as YTD, no discrete 3-month disclosure).
        sub = _combine_quarterly_sources(sub_all, is_quarterly(sub_all["duration_days"])).sort_values("filed")

        if sub.empty:
            return pd.DataFrame(columns=_empty_cols)

        # Inject synthetic Q4 rows derived from 10-K annual filings so that
        # December-FY companies (and others whose Q4 only appears in a 10-K)
        # are not falsely nullified by the staleness check.
        sub = _with_derived_q4(sub, sub_k, concept)

        result = _ttm_events(sub, min_periods=min_periods, max_span_days=max_ttm_span_days)
        if result.empty:
            return pd.DataFrame(columns=_empty_cols)

        result.insert(0, "ticker", ticker)
        result.insert(1, "concept", concept)

        if start_date is not None:
            result = result[result["filed"] >= pd.Timestamp(start_date)]
        if end_date is not None:
            result = result[result["filed"] <= pd.Timestamp(end_date)]

        return result.reset_index(drop=True)

    def ttm_cross_section(
        self,
        concept: str,
        as_of_dates: str | list[str] | pd.DatetimeIndex,
        tickers: list[str] | None = None,
        min_periods: int = 4,
        max_staleness_days: int | None = None,
        max_ttm_span_days: int | None = 400,
    ) -> pd.DataFrame:
        """Trailing-twelve-month values for a full universe across one or more dates.

        This is the bulk API for flow concepts (Revenues, NetIncomeLoss,
        NetCashProvidedByUsedInOperatingActivities, PaymentsToAcquirePropertyPlantAndEquipment,
        ResearchAndDevelopmentExpense, GrossProfit, OperatingIncomeLoss). TTM is the
        sum of the four most recent discrete 10-Q quarters available as of each date,
        enforcing strict point-in-time correctness (no look-ahead bias). Where those
        four are not consecutive quarters (#46), that filing gives no TTM and the
        date keeps the ticker's previous TTM, older ``filed`` and larger ``age_days``
        included, or NaN if it has none. So does a filing that leaves the TTM
        unchanged (#47), such as one restating only a quarter outside the window.

        For balance sheet concepts (Assets, Liabilities, Equity, Cash, Debt) use
        cross_section() instead — those are point-in-time snapshots, not period sums.

        For quick ad-hoc TTM lookups on a single ticker use ttm().

        Optimized for large universes (S&P 500 / Russell 3000 + many rebalance dates):
        - Computes TTM step-functions for all tickers in one grouped O(n log n) pass
        - Resolves all as_of_dates in a single vectorized merge_asof (no per-date loop)

        The result always includes an ``age_days`` column (as_of_date − filed in
        days) so callers can decide what to do with stale values themselves. When
        ``max_staleness_days`` is set to an int, TTM values whose underlying
        filing is older than that many days are nullified.

        v0.2.x changed the default from 100 to None to surface signal; pass an
        int to restore the previous behavior.

        Args:
            concept:            XBRL concept, e.g. "us-gaap:Revenues".
            as_of_dates:        one date string or a list/DatetimeIndex of dates.
            tickers:            subset of tickers; defaults to full universe.
            min_periods:        minimum distinct quarters required before emitting a
                                TTM value (default 4). Set to 3 for companies with
                                less than one year of quarterly history.
            max_staleness_days: nullify TTM if the most recent quarterly filing
                                predates the as_of_date by more than this many days.
                                Default ``None`` keeps every value; ``age_days``
                                is always returned regardless.
            max_ttm_span_days:  the guard on non-contiguous quarters, as in ``ttm()``:
                                the top-4 quarter ends must be consecutive and span at
                                most this many days. Default 400. Pass ``None`` to
                                disable.

        Returns DataFrame with columns:
            as_of_date, ticker, ttm_val, n_periods, filed, age_days,
            ttm_end_min, ttm_end_max
        """
        self._check_concept(concept)
        if isinstance(as_of_dates, str):
            as_of_dates = [as_of_dates]
        dates = pd.DatetimeIndex(pd.to_datetime(as_of_dates)).sort_values()
        _warn_if_future(dates)

        universe = tickers if tickers is not None else self.data["ticker"].unique().tolist()

        # Pre-filter once — avoid redundant scans inside the per-ticker loop.
        # Use duration_days to classify periods, not form: some companies (e.g. JNJ)
        # only report discrete quarterly values as comparative data inside 10-K filings.
        concept_mask = self.data["concept"] == concept
        if tickers is not None:
            concept_mask &= self.data["ticker"].isin(universe)
        df_all = self.data.loc[concept_mask].sort_values(["ticker", "filed"])

        # Compute TTM events for all tickers in one grouped pass.
        # Per ticker: build the unified 3-month row set (explicit ∪ YTD-synthesized),
        # then inject a synthetic Q4 from 10-K when needed. The YTD step covers
        # AAPL post-2021 (Q2/Q3 tagged only as YTD); the 10-K step covers December-FY
        # companies whose Q4 never appears in a 10-Q.
        ttm_frames: list[pd.DataFrame] = []
        tickers_with_data: set = set()
        q_mask = is_quarterly(df_all["duration_days"])
        k_mask = is_annual(df_all["duration_days"], df_all["form"])
        for ticker, grp_all in df_all.groupby("ticker", sort=False):
            grp_q_mask = q_mask.loc[grp_all.index]
            grp_k = grp_all.loc[k_mask.loc[grp_all.index]]
            combined = _combine_quarterly_sources(grp_all, grp_q_mask).sort_values("filed")
            if combined.empty:
                continue
            combined = _with_derived_q4(combined, grp_k, concept)
            events = _ttm_events(combined, min_periods=min_periods, max_span_days=max_ttm_span_days)
            if not events.empty:
                events["ticker"] = ticker
                ttm_frames.append(events)
                tickers_with_data.add(ticker)

        # Build cross-product (universe × dates).
        # merge_asof requires the key column to be globally monotonic, so sort by
        # as_of_date only (not ticker first); by="ticker" handles per-group matching.
        cross = (
            pd.DataFrame(
                [(t, d) for t in universe for d in dates],
                columns=["ticker", "as_of_date"],
            )
            .sort_values("as_of_date")
            .reset_index(drop=True)
        )

        if not ttm_frames:
            cross[["ttm_val", "n_periods", "filed"]] = [float("nan"), 0, pd.NaT]  # type: ignore[list-item,assignment]
            cross["age_days"] = pd.array([pd.NA] * len(cross), dtype="Int64")
            cross["ttm_end_min"] = pd.NaT
            cross["ttm_end_max"] = pd.NaT
            return (
                cross[
                    [
                        "as_of_date",
                        "ticker",
                        "ttm_val",
                        "n_periods",
                        "filed",
                        "age_days",
                        "ttm_end_min",
                        "ttm_end_max",
                    ]
                ]
                .sort_values(["as_of_date", "ticker"])
                .reset_index(drop=True)
            )

        # Sort by filed globally so the key column is monotonic for merge_asof.
        all_events = pd.concat(ttm_frames, ignore_index=True).sort_values("filed")

        # Single vectorized lookup: merge_asof groups by ticker in one C-level pass.
        result = pd.merge_asof(
            cross,
            all_events[["ticker", "filed", "ttm_val", "n_periods", "ttm_end_min", "ttm_end_max"]],
            left_on="as_of_date",
            right_on="filed",
            by="ticker",
            direction="backward",
        )

        # Always surface age_days so callers can decide what to do with stale rows.
        result["age_days"] = (result["as_of_date"] - result["filed"]).dt.days.astype("Int64")

        # Normalize n_periods: merge_asof leaves NaN for tickers present in the data
        # but with no filing on or before as_of_date. Unify with the missing-ticker
        # filler (which uses 0) so downstream filters on n_periods behave consistently.
        result["n_periods"] = result["n_periods"].fillna(0).astype("int64")

        # Only nullify when the caller opts in by passing an int.
        if max_staleness_days is not None:
            stale = result["filed"].isna() | (result["age_days"] > max_staleness_days)
            result.loc[stale, "ttm_val"] = float("nan")
            result.loc[stale, "n_periods"] = 0

        # Add tickers that had no 10-Q data at all.
        missing = [t for t in universe if t not in tickers_with_data]
        if missing:
            filler = pd.DataFrame(
                [(t, d) for t in missing for d in dates],
                columns=["ticker", "as_of_date"],
            )
            filler[["ttm_val", "n_periods", "filed"]] = [float("nan"), 0, pd.NaT]  # type: ignore[list-item,assignment]
            filler["age_days"] = pd.array([pd.NA] * len(filler), dtype="Int64")
            filler["ttm_end_min"] = pd.NaT
            filler["ttm_end_max"] = pd.NaT
            result = pd.concat([result, filler], ignore_index=True)

        return (
            result[
                [
                    "as_of_date",
                    "ticker",
                    "ttm_val",
                    "n_periods",
                    "filed",
                    "age_days",
                    "ttm_end_min",
                    "ttm_end_max",
                ]
            ]
            .sort_values(["as_of_date", "ticker"])
            .reset_index(drop=True)
        )

    def cross_section(
        self,
        concept: str,
        as_of_dates: str | list[str] | pd.DatetimeIndex,
        tickers: list[str] | None = None,
        max_staleness_days: int | None = None,
    ) -> pd.DataFrame:
        """Snapshot values for a full universe of tickers across one or more dates.

        This is the bulk API for balance sheet concepts (Assets, Liabilities, Equity,
        Cash, LongTermDebt). It pre-filters the data once and resolves all tickers and
        dates with a single vectorized merge_asof — suitable for S&P 500 / Russell 3000
        scale and multiple rebalance dates.

        For flow concepts (Revenues, NetIncome, OperatingCashFlow, CapEx, R&D) use
        ttm_cross_section() instead, which sums the four most recent quarters to give
        a trailing-twelve-month value rather than a single-period snapshot.

        For quick ad-hoc lookups on one or a few tickers at a single date, as_of()
        is more ergonomic (no as_of_date column in the result).

        The result always includes an ``age_days`` column (as_of_date − filed in
        days) so callers can decide what to do with stale values themselves. When
        ``max_staleness_days`` is set to an int, values whose underlying filing
        is older than that many days are nullified.

        Where a 10-K tags both the fiscal year and its fourth quarter (same period
        end), the value is the quarter's, as in as_of().

        v0.2.x changed the default from 100 to None to surface signal; pass an
        int to restore the previous behavior.

        Args:
            concept:            XBRL concept, e.g. "us-gaap:Assets".
            as_of_dates:        one date string or a list/DatetimeIndex of dates.
            tickers:            subset of tickers; defaults to full universe.
            max_staleness_days: nullify value if the last filing predates the
                                as_of_date by more than this many days. Default
                                ``None`` keeps every value; ``age_days`` is always
                                returned regardless.

        Returns DataFrame with columns:
            as_of_date, ticker, val, filed, end, form, age_days
        """
        self._check_concept(concept)
        if isinstance(as_of_dates, str):
            as_of_dates = [as_of_dates]
        dates = pd.DatetimeIndex(pd.to_datetime(as_of_dates)).sort_values()
        _warn_if_future(dates)

        universe = tickers if tickers is not None else self.data["ticker"].unique().tolist()

        # Pre-filter once.
        mask = self.data["concept"] == concept
        if tickers is not None:
            mask &= self.data["ticker"].isin(universe)
        df_c = self.data.loc[mask].sort_values(["ticker", "filed"])

        # Compute snapshot step-functions for all tickers in one grouped pass.
        snap_frames: list[pd.DataFrame] = []
        tickers_with_data: set = set()
        for ticker, grp in df_c.groupby("ticker", sort=False):
            events = _snapshot_events(grp)
            if not events.empty:
                events["ticker"] = ticker
                snap_frames.append(events)
                tickers_with_data.add(ticker)

        # Build cross-product (universe × dates).
        # merge_asof requires the key column to be globally monotonic, so sort by
        # as_of_date only (not ticker first); by="ticker" handles per-group matching.
        cross = (
            pd.DataFrame(
                [(t, d) for t in universe for d in dates],
                columns=["ticker", "as_of_date"],
            )
            .sort_values("as_of_date")
            .reset_index(drop=True)
        )

        if not snap_frames:
            cross[["val", "filed", "end", "form"]] = [float("nan"), pd.NaT, pd.NaT, None]
            cross["age_days"] = pd.array([pd.NA] * len(cross), dtype="Int64")
            return (
                cross[["as_of_date", "ticker", "val", "filed", "end", "form", "age_days"]]
                .sort_values(["as_of_date", "ticker"])
                .reset_index(drop=True)
            )

        # Sort by filed globally (not ticker-first) so the key column is monotonic.
        all_events = pd.concat(snap_frames, ignore_index=True).sort_values("filed")

        # Single vectorized lookup.
        result = pd.merge_asof(
            cross,
            all_events[["ticker", "filed", "end", "val", "form"]],
            left_on="as_of_date",
            right_on="filed",
            by="ticker",
            direction="backward",
        )

        # Always surface age_days so callers can decide what to do with stale rows.
        result["age_days"] = (result["as_of_date"] - result["filed"]).dt.days.astype("Int64")

        # Only nullify when the caller opts in by passing an int.
        if max_staleness_days is not None:
            stale = result["filed"].isna() | (result["age_days"] > max_staleness_days)
            result.loc[stale, "val"] = float("nan")

        # Add tickers with no data at all.
        missing = [t for t in universe if t not in tickers_with_data]
        if missing:
            filler = pd.DataFrame(
                [(t, d) for t in missing for d in dates],
                columns=["ticker", "as_of_date"],
            )
            filler[["val", "filed", "end", "form"]] = [float("nan"), pd.NaT, pd.NaT, None]
            filler["age_days"] = pd.array([pd.NA] * len(filler), dtype="Int64")
            result = pd.concat([result, filler], ignore_index=True)

        return (
            result[["as_of_date", "ticker", "val", "filed", "end", "form", "age_days"]]
            .sort_values(["as_of_date", "ticker"])
            .reset_index(drop=True)
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _empty_result(tickers: list[str]) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "ticker": tickers,
                "val": float("nan"),
                "filed": pd.NaT,
                "end": pd.NaT,
                "form": None,
                "age_days": pd.array([pd.NA] * len(tickers), dtype="Int64"),
            }
        )
