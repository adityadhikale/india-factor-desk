"""Inputs other than the subject are audited before use (review WP1c, WP1d).

A macro or energy leg with price audit errors on days of the analysis window is left out with a
stated reason; a converted benchmark is audited in its own currency.
"""

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import cast

import numpy as np
import pandas as pd

from factordesk.data.prices import PriceHistory
from factordesk.section_hooks.context import SectionContext, WorldBenchmarkInput
from factordesk.section_hooks.macro import LEG_AUDIT_FAILED, audited_levels, unavailable_text

NOW = datetime(2026, 3, 10, 21, 0, tzinfo=UTC)
IDX = pd.bdate_range("2024-01-01", periods=300, name="date")


def history(ticker: str, close: np.ndarray, adj: np.ndarray | None = None) -> PriceHistory:
    frame = pd.DataFrame(
        {
            "close": close,
            "adj_close": close if adj is None else adj,
            "dividends": np.zeros(len(close)),
            "splits": np.zeros(len(close)),
        },
        index=IDX,
    )
    return PriceHistory(ticker, frame, NOW, "yfinance")


def ctx() -> SectionContext:
    sample = SimpleNamespace(xret=pd.Series(0.0, index=IDX[1:]))
    return cast(SectionContext, SimpleNamespace(sample=sample))


def healthy() -> np.ndarray:
    rng = np.random.default_rng(7)
    return 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, len(IDX))))


def test_a_clean_leg_is_used() -> None:
    rejected: dict[str, str] = {}
    levels = audited_levels(WorldBenchmarkInput(history("GOLDBEES.NS", healthy())), ctx(), rejected)
    assert levels is not None and len(levels) == len(IDX)
    assert rejected == {}


def test_a_leg_with_audit_errors_is_left_out_with_the_reason() -> None:
    close = healthy()
    adj = close.copy()
    adj[150:152] /= 10.0  # a misdated split pattern without a recorded split: a broken series
    adj[200] = np.nan
    rejected: dict[str, str] = {}
    levels = audited_levels(
        WorldBenchmarkInput(history("GOLDBEES.NS", close, adj)), ctx(), rejected
    )
    assert levels is None
    assert "GOLDBEES.NS" in rejected
    text = unavailable_text(["GOLDBEES.NS"], rejected)
    assert text == LEG_AUDIT_FAILED.format(ticker="GOLDBEES.NS", codes=rejected["GOLDBEES.NS"])


def test_a_converted_leg_is_audited_in_its_own_currency() -> None:
    # Converting Close and Adj Close by the same FX path keeps their ratio, but rescales each
    # dividend's day differently; the audit of the converted frame must not be what decides.
    native = history("ACWI", healthy())
    broken = history("ACWI", healthy(), np.full(len(IDX), np.nan))
    rejected: dict[str, str] = {}
    levels = audited_levels(
        WorldBenchmarkInput(history=broken, audit_history=native), ctx(), rejected
    )
    assert levels is not None
    assert rejected == {}


def test_a_missing_leg_gives_none_without_a_rejection() -> None:
    rejected: dict[str, str] = {}
    assert audited_levels(WorldBenchmarkInput(None, "offline"), ctx(), rejected) is None
    assert rejected == {}
