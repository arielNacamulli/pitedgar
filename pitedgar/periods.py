"""Period classification for SEC filing durations.

Single source of truth for the day-count thresholds that distinguish
quarterly from annual periods. Both the parser (its dedup keys facts by
period kind) and the query layer (Q4 derivation, TTM, snapshots) classify
periods using these bounds.

Quarterly: 60-112 days covers standard 3-month periods including
fiscal-calendar quirks (e.g. JNJ Q4 spans Oct-Jan = ~97 days), and the 16-week
quarter of a 52-week calendar of 4-week periods (#47: the Q1 of AAP, ACI, KR,
JACK; the Q4 of COST). A 16-week quarter is 112 days: ``end - start`` is 111, and
its end lies 112 days after the previous quarter's. The bound is 112, not 111,
because the query layer applies it to that gap too (``query._consecutive_quarters``);
a missing quarter still fails it, since two quarters together are at least
2 x 12 weeks = 168 days. The bound stops short of the 17-week quarter of a 53-week
year (118 days, almost always a 10-K's Q4; such a year still loses the TTMs whose
four quarters include it): 113-121 days is mostly stub periods around a merger or
an emergence from bankruptcy (CBB, CIVI, ESV, FTR), which would count as quarters.
Durations 106-112 are, apart from the 16-week quarters, a handful of stubs (DO's
predecessor period to 2021-04-23, 112 days), now quarterly too.
Annual: 340-380 days covers 12-month fiscal years including 52/53-week
calendars.
"""

import numpy as np
import pandas as pd

Q_MIN, Q_MAX = 60, 112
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
