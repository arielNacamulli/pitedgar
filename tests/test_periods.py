"""Boundary tests for pitedgar.periods."""

import pandas as pd

from pitedgar.periods import A_MAX, A_MIN, Q_MAX, Q_MIN, is_annual, is_quarterly, period_kind


def test_is_quarterly_inclusive_bounds():
    s = pd.Series([Q_MIN - 1, Q_MIN, 91, Q_MAX, Q_MAX + 1])
    result = is_quarterly(s).tolist()
    assert result == [False, True, True, True, False]


def test_is_quarterly_handles_negative_and_zero():
    s = pd.Series([-1, 0, 30])
    assert is_quarterly(s).tolist() == [False, False, False]


def test_is_annual_inclusive_bounds_no_form():
    s = pd.Series([A_MIN - 1, A_MIN, 365, A_MAX, A_MAX + 1])
    result = is_annual(s).tolist()
    assert result == [False, True, True, True, False]


def test_is_annual_with_form_requires_annual_form():
    duration = pd.Series([365, 365, 365])
    form = pd.Series(["10-K", "10-Q", "8-K"])
    assert is_annual(duration, form).tolist() == [True, False, False]


def test_is_annual_accepts_amendments_and_20f():
    """10-K/A, 20-F, and 20-F/A are all valid annual filings."""
    duration = pd.Series([365, 365, 365, 365])
    form = pd.Series(["10-K/A", "20-F", "20-F/A", "10-Q/A"])
    # 10-K/A, 20-F, 20-F/A → annual; 10-Q/A → not annual
    assert is_annual(duration, form).tolist() == [True, True, True, False]


def test_is_annual_with_form_still_checks_duration():
    duration = pd.Series([100, 365, 400])
    form = pd.Series(["10-K", "10-K", "10-K"])
    assert is_annual(duration, form).tolist() == [False, True, False]


def test_jnj_q4_at_upper_quarterly_bound():
    """Regression: JNJ Q4 spans ~97-105 days. Must classify as quarterly."""
    s = pd.Series([97, 101, 105])
    assert is_quarterly(s).all()


def test_a_16_week_quarter_is_quarterly():
    """A 16-week quarter (#47: AAP, ACI, KR) is 112 days, end − start 111."""
    assert is_quarterly(pd.Series([111, 112])).all()


def test_the_parser_keys_a_16_week_quarter_as_a_quarter():
    """AAP's 10-Qs: the 16-week Q1, a 12-week Q2 and its 28-week year to date; then the year."""
    kinds = period_kind(pd.Series([-1, 111, 83, 195, 363])).tolist()
    assert kinds == ["instant", "quarterly", "quarterly", "other", "annual"]


def test_17_week_quarters_and_four_month_stubs_are_not_quarterly():
    """118: a 53-week year's 17-week Q4; 114-121: stubs around a merger or an emergence."""
    assert not is_quarterly(pd.Series([113, 114, 117, 118, 119, 121])).any()
