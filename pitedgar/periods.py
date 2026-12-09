"""Period classification for SEC filing durations.

Single source of truth for the day-count thresholds that distinguish
quarterly from annual periods. Both the parser (its dedup keys facts by
period kind) and the query layer (Q4 derivation, TTM, snapshots) classify
periods using these bounds.

Quarterly: 60-105 days covers standard 3-month periods including
fiscal-calendar quirks (e.g. JNJ Q4 spans Oct-Jan = ~97 days).
Annual: 340-380 days covers 12-month fiscal years including 52/53-week
calendars.
"""

import numpy as np
import pandas as pd

Q_MIN, Q_MAX = 60, 105
A_MIN, A_MAX = 340, 380

# Form sets used both here and by the query layer for form-based filtering.
# Annual reports include 10-K, its amendment 10-K/A, and the foreign private issuer
# equivalents 20-F and 20-F/A. Quarterly reports are 10-Q and its amendment 10-Q/A.
_ANNUAL_FORMS: set[str] = {"10-K", "10-K/A", "20-F", "20-F/A"}
_QUARTERLY_FORMS: set[str] = {"10-Q", "10-Q/A"}


def is_quarterly(duration_days: pd.Series) -> pd.Series:
    """Boolean mask: True where duration_days falls in the quarterly range."""
    return (duration_days >= Q_MIN) & (duration_days <= Q_MAX)


def is_annual(duration_days: pd.Series, form: pd.Series | None = None) -> pd.Series:
    """Boolean mask: True where duration_days falls in the annual range.

    If `form` is provided, additionally requires the form to be a recognised
    annual filing (10-K, 10-K/A, 20-F, or 20-F/A).
    """
    mask = (duration_days >= A_MIN) & (duration_days <= A_MAX)
    if form is not None:
        mask = mask & form.isin(_ANNUAL_FORMS)
    return mask


# Period kinds, as returned by period_kind.
INSTANT = "instant"
QUARTERLY = "quarterly"
ANNUAL = "annual"
OTHER = "other"


def period_kind(duration_days: pd.Series) -> pd.Series:
    """The kind of period each fact covers, from its ``duration_days``.

    ``"instant"`` for a point in time (no start: ``duration_days`` -1),
    ``"quarterly"`` and ``"annual"`` by the bounds above (whatever the form),
    ``"other"`` for any other duration (a 6- or 9-month year-to-date, a stub).
    """
    kind = np.select(
        [duration_days < 0, is_quarterly(duration_days), is_annual(duration_days)],
        [INSTANT, QUARTERLY, ANNUAL],
        default=OTHER,
    )
    return pd.Series(kind, index=duration_days.index)
