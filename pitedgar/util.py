"""Shared utilities."""

import numbers

_MAX_CIK = 9_999_999_999


def normalize_ticker(t: str) -> str:
    """Canonicalise a user-supplied ticker symbol: strip + upper.

    This is the single source of truth for ticker canonicalisation; both
    CLI input and library-level mapping should route through it to
    guarantee identical treatment.
    """
    return t.strip().upper()


def normalize_cik(cik: object) -> str:
    """Canonicalise a CIK to the 10-digit zero-padded string SEC uses in file names.

    The single source of truth for CIK padding. Accepts integers and digit
    strings, padded or not, and integral floats (what pandas makes of a
    numeric column with gaps). Raises ``ValueError`` for anything else,
    including negative values and values longer than ten digits.
    """
    if isinstance(cik, bool):
        raise ValueError(f"not a CIK: {cik!r}")
    if isinstance(cik, numbers.Integral) or (isinstance(cik, float) and cik.is_integer()):
        n = int(cik)
    elif isinstance(cik, str) and cik.strip().isascii() and cik.strip().isdigit():
        n = int(cik.strip())
    else:
        raise ValueError(f"not a CIK: {cik!r}")
    if not 0 <= n <= _MAX_CIK:
        raise ValueError(f"CIK out of range: {cik!r}")
    return f"{n:010d}"
