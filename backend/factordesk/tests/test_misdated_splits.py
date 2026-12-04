"""Misdated split adjustments: realigned at ingestion, reported by the audit (review WP1).

Yahoo's histories of some Indian ETFs (a 1:10 split on 2019-12-19) apply the split two sessions
early: the adjusted price falls by the split ratio on the split row and jumps back two rows later.
"""

from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factordesk.data.audit import (
    AuditFinding,
    AuditReport,
    audit_history,
    audit_prices,
    errors_in_window,
)
from factordesk.data.prices import (
    PriceHistory,
    YFinanceProvider,
    find_misdated_splits,
    realign_misdated_splits,
)

NOW = datetime(2026, 3, 10, 21, 0, tzinfo=UTC)


def canonical(close: list[float], splits: dict[int, float] | None = None) -> pd.DataFrame:
    idx = pd.date_range("2019-12-16", periods=len(close), freq="B", name="date")
    values = np.asarray(close, dtype="float64")
    split_col = np.zeros(len(close))
    for row, ratio in (splits or {}).items():
        split_col[row] = ratio
    return pd.DataFrame(
        {
            "close": values,
            "adj_close": values,
            "dividends": np.zeros(len(close)),
            "splits": split_col,
        },
        index=idx,
    )


MISDATED = [127.5, 128.6, 129.3, 13.02, 13.03, 129.9, 129.4, 128.7]
"""NIFTYBEES around its 1:10 split: rows 3 and 4 are divided by 10 once too often."""


def test_misdated_split_is_found_and_realigned() -> None:
    frame = canonical(MISDATED, {3: 10.0})
    found = find_misdated_splits(frame)
    assert [(m.start, m.stop, m.ratio) for m in found] == [(3, 5, 10.0)]
    fixed, dates = realign_misdated_splits(frame)
    assert dates == (date(2019, 12, 19),)
    np.testing.assert_allclose(fixed["adj_close"].iloc[3:5], [130.2, 130.3])
    np.testing.assert_allclose(fixed["close"].iloc[3:5], [130.2, 130.3])
    assert float(fixed["adj_close"].pct_change(fill_method=None).abs().max()) < 0.02
    pd.testing.assert_frame_equal(fixed.iloc[:3], frame.iloc[:3])  # other rows unchanged
    assert frame["adj_close"].iloc[3] == 13.02  # the input is not mutated


def test_realignment_is_idempotent() -> None:
    fixed, _ = realign_misdated_splits(canonical(MISDATED, {3: 10.0}))
    again, dates = realign_misdated_splits(fixed)
    assert dates == ()
    pd.testing.assert_frame_equal(again, fixed)


def test_correctly_adjusted_split_is_left_alone() -> None:
    frame = canonical([100.0, 101.0, 102.0, 103.0, 102.5, 104.0], {3: 10.0})
    assert find_misdated_splits(frame) == []
    fixed, dates = realign_misdated_splits(frame)
    assert dates == ()
    assert fixed is frame


def test_fall_without_rise_is_not_realigned() -> None:
    # A real 90% crash on a split row with no inverse jump is never "repaired".
    frame = canonical([100.0, 101.0, 102.0, 10.2, 10.3, 10.1, 10.4], {3: 10.0})
    assert find_misdated_splits(frame) == []


def test_rise_too_late_is_not_realigned() -> None:
    late = [127.5, 128.6, 129.3, 13.0, 13.0, 13.1, 13.0, 129.9]  # back after 4 rows
    assert find_misdated_splits(canonical(late, {3: 10.0})) == []


def test_small_ratio_splits_are_never_matched() -> None:
    # A 5:4 bonus (ln 1.25 = 0.22) is too close to a normal day to tell apart.
    frame = canonical([100.0, 100.0, 80.0, 100.0, 100.0], {2: 1.25})
    assert find_misdated_splits(frame) == []


def test_audit_reports_realigned_dates_as_info() -> None:
    fixed, dates = realign_misdated_splits(canonical(MISDATED, {3: 10.0}))
    report = audit_prices(fixed, realigned_splits=dates)
    codes = {f.code: f for f in report.findings}
    assert codes["split_realigned"].severity == "info"
    assert codes["split_realigned"].dates == (date(2019, 12, 19),)
    assert "misdated_split_adjustment" not in codes


def test_audit_flags_an_unrepaired_misdated_split_as_error() -> None:
    report = audit_prices(canonical(MISDATED, {3: 10.0}))
    errors = {f.code for f in report.findings if f.severity == "error"}
    assert "misdated_split_adjustment" in errors
    assert not report.ok


def test_audit_history_passes_the_ingestion_notes() -> None:
    fixed, dates = realign_misdated_splits(canonical(MISDATED, {3: 10.0}))
    history = PriceHistory("NIFTYBEES.NS", fixed, NOW, "yfinance", realigned_splits=dates)
    report = audit_history(history)
    assert any(f.code == "split_realigned" for f in report.findings)


def test_errors_in_window_keeps_only_errors_touching_the_window() -> None:
    inside = AuditFinding("distribution_mismatch", "error", "x", (date(2020, 5, 1),))
    outside = AuditFinding("distribution_mismatch", "error", "x", (date(1997, 5, 1),))
    undated = AuditFinding("nan_price", "error", "x", ())
    warn = AuditFinding("large_return", "warn", "x", (date(2020, 5, 1),))
    report = AuditReport(
        (inside, outside, undated, warn), 10, date(1990, 1, 1), date(2026, 1, 1), False
    )
    window = (date(2016, 1, 1), date(2025, 12, 31))
    assert errors_in_window(report, window) == [inside, undated]


# ------------------------------------------------------------------------- provider round trip
class _FakeTicker:
    frame: pd.DataFrame = pd.DataFrame()

    def __init__(self, ticker: str, *args: object, **kwargs: object) -> None:
        self.ticker = ticker

    def history(self, **kwargs: object) -> pd.DataFrame:
        return _FakeTicker.frame.copy()


@pytest.fixture
def fake_yf(monkeypatch: pytest.MonkeyPatch) -> type[_FakeTicker]:
    import yfinance  # pyright: ignore[reportMissingTypeStubs]

    monkeypatch.setattr(yfinance, "Ticker", _FakeTicker)
    return _FakeTicker


def _raw(close: list[float], split_row: int, ratio: float) -> pd.DataFrame:
    idx = pd.date_range("2026-02-23", periods=len(close), freq="B", tz="Asia/Kolkata", name="Date")
    splits = np.zeros(len(close))
    splits[split_row] = ratio
    return pd.DataFrame(
        {
            "Close": close,
            "Adj Close": close,
            "Dividends": np.zeros(len(close)),
            "Stock Splits": splits,
            "Volume": np.full(len(close), 1000),
        },
        index=idx,
    )


def test_provider_realigns_and_caches_the_dates(fake_yf: type[_FakeTicker], tmp_path: Path) -> None:
    fake_yf.frame = _raw(MISDATED, 3, 10.0)
    p = YFinanceProvider(cache_dir=tmp_path / "prices", now=lambda: NOW)
    first = p.fetch("NIFTYBEES.NS")
    assert first.realigned_splits == (date(2026, 2, 26),)
    assert float(first.frame["adj_close"].pct_change(fill_method=None).abs().max()) < 0.02
    second = YFinanceProvider(cache_dir=tmp_path / "prices", now=lambda: NOW).fetch("NIFTYBEES.NS")
    assert second.realigned_splits == first.realigned_splits  # read back from the cache
    pd.testing.assert_frame_equal(second.frame, first.frame, check_freq=False)


def test_old_cache_is_realigned_on_read(tmp_path: Path) -> None:
    # A parquet file written before the realignment existed holds the raw misdated rows.
    frame = canonical(MISDATED, {3: 10.0})
    cache = tmp_path / "prices"
    cache.mkdir()
    frame.attrs["fetched_at"] = NOW.isoformat()
    frame.to_parquet(cache / "NIFTYBEES.NS_2026-03-10.parquet")
    history = YFinanceProvider(cache_dir=cache, now=lambda: NOW).fetch("NIFTYBEES.NS")
    assert history.realigned_splits == (date(2019, 12, 19),)
    np.testing.assert_allclose(history.frame["adj_close"].iloc[3], 130.2)
