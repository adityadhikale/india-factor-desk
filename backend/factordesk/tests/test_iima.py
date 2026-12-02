"""IIM Ahmedabad four-factor loader (Phase 2): discovery, parser, reconciliation, cache.

Offline tests use invented excerpts in ``fixtures/iima_excerpt.py``; no real IIMA data is
committed. One ``@pytest.mark.live`` test downloads the real files.
"""

from __future__ import annotations

import dataclasses
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factordesk import config
from factordesk.analytics.sample import align_returns
from factordesk.data import iima
from factordesk.data.factors import FactorDataError, FactorDownloadError
from factordesk.data.iima import (
    DATASETS,
    INDEX_URL,
    OUTPUT_COLUMNS,
    discover_release,
    iima_status,
    load_india,
    parse_iima_csv,
    reconcile_daily_monthly,
)
from factordesk.tests.fixtures.iima_excerpt import (
    IIMA_DAILY_EXCERPT,
    IIMA_INDEX_HTML,
    IIMA_MONTHLY_EXCERPT,
)

NOW = datetime(2026, 1, 20, 12, 0, tzinfo=UTC)


def _parse_daily(text: str = IIMA_DAILY_EXCERPT, *, min_rows: int = 1) -> pd.DataFrame:
    return parse_iima_csv(text.encode("utf-8"), DATASETS["daily"], min_rows=min_rows)


def _parse_monthly(text: str = IIMA_MONTHLY_EXCERPT, *, min_rows: int = 1) -> pd.DataFrame:
    return parse_iima_csv(text.encode("utf-8"), DATASETS["monthly"], min_rows=min_rows)


def test_dataset_metadata_and_urls() -> None:
    daily = DATASETS["daily"]
    monthly = DATASETS["monthly"]
    assert daily.key == "four_daily"
    assert monthly.key == "four_monthly"
    assert daily.min_rows == 7_500
    assert monthly.min_rows == 360
    assert daily.rf_bounds == (0.0, 0.004)
    assert monthly.rf_bounds == (0.0, 0.02)
    assert (
        daily.url_for("2025-12") == "https://faculty.iima.ac.in/iffm/Indian-Fama-French-Momentum/"
        "DATA/2025-12_FourFactors_and_Market_Returns_Daily_SurvivorshipBiasAdjusted.csv"
    )
    assert (
        monthly.url_for("2025-12") == "https://faculty.iima.ac.in/iffm/Indian-Fama-French-Momentum/"
        "DATA/2025-12_FourFactors_and_Market_Returns_Monthly_SurvivorshipBiasAdjusted.csv"
    )


def test_parse_daily_percent_to_decimal_aliases_weekend_and_na() -> None:
    frame = _parse_daily()
    assert list(frame.columns) == list(OUTPUT_COLUMNS)
    assert isinstance(frame.index, pd.DatetimeIndex)
    assert frame.index.name == "date"
    assert frame.index.tz is None
    assert len(frame) == 10
    assert frame.to_numpy().dtype == np.float64

    # First row is all NA -> NaN, never filled
    assert bool(frame.loc["2025-10-01"].isna().all())
    # Mid-month NA for spreads, MF and RF present
    assert bool(frame.loc["2025-11-10", ["SMB", "HML", "Mom"]].isna().all())
    assert frame.loc["2025-11-10", "Mkt-RF"] == pytest.approx(-0.0025, abs=1e-15)
    assert frame.loc["2025-11-10", "RF"] == pytest.approx(0.00036, abs=1e-15)

    # MF -> Mkt-RF (already excess, RF not subtracted), WML -> Mom, RF unscaled
    assert frame.loc["2025-10-02", "Mkt-RF"] == pytest.approx(0.0080, abs=1e-15)
    assert frame.loc["2025-10-02", "SMB"] == pytest.approx(0.0035, abs=1e-15)
    assert frame.loc["2025-10-02", "HML"] == pytest.approx(-0.0020, abs=1e-15)
    assert frame.loc["2025-10-02", "Mom"] == pytest.approx(0.0045, abs=1e-15)
    assert frame.loc["2025-10-02", "RF"] == pytest.approx(0.00020, abs=1e-15)

    # Weekend row (2025-11-01 is a Saturday) is kept
    sat = pd.Timestamp("2025-11-01")
    assert sat.day_name() == "Saturday"
    assert sat in frame.index


def test_parse_monthly_stamps_calendar_month_end() -> None:
    frame = _parse_monthly()
    assert list(frame.columns) == list(OUTPUT_COLUMNS)
    assert list(frame.index) == [
        pd.Timestamp("2025-10-31"),
        pd.Timestamp("2025-11-30"),
        pd.Timestamp("2025-12-31"),
    ]


def test_header_refusal_and_structural_errors() -> None:
    bad_header = IIMA_DAILY_EXCERPT.replace("Date,SMB,HML,WML,MF,RF", "Date,Mkt-RF,SMB,HML,WML,RF")
    with pytest.raises(FactorDataError, match="unexpected header"):
        _parse_daily(bad_header)

    with pytest.raises(FactorDataError, match="empty"):
        _parse_daily("")

    non_numeric = IIMA_DAILY_EXCERPT.replace("0.35", "bad", 1)
    with pytest.raises(FactorDataError, match="non-numeric"):
        _parse_daily(non_numeric)

    with pytest.raises(FactorDataError, match="only 10 data rows; at least 7500"):
        parse_iima_csv(IIMA_DAILY_EXCERPT.encode("utf-8"), DATASETS["daily"])


def test_monthly_non_consecutive_and_bounds_refused() -> None:
    gap_monthly = "\n".join(
        [
            "Date,SMB,HML,WML,MF,RF",
            "2025-10,0.1,0.1,0.1,0.1,0.5",
            "2025-12,0.1,0.1,0.1,0.1,0.5",
        ]
    )
    with pytest.raises(FactorDataError, match="consecutive"):
        _parse_monthly(gap_monthly)

    extreme_factor = "Date,SMB,HML,WML,MF,RF\n2025-10-02,60.0,0.1,0.1,0.1,0.02\n"
    with pytest.raises(FactorDataError, match="outside"):
        _parse_daily(extreme_factor)

    bad_rf = "Date,SMB,HML,WML,MF,RF\n2025-10-02,0.1,0.1,0.1,0.1,0.5\n"
    with pytest.raises(FactorDataError, match="RF outside"):
        _parse_daily(bad_rf)

    with pytest.raises(FactorDataError, match="in the future"):
        parse_iima_csv(
            IIMA_DAILY_EXCERPT.encode("utf-8"),
            DATASETS["daily"],
            min_rows=1,
            today=datetime(2025, 11, 1, tzinfo=UTC).date(),
        )


def test_reconcile_daily_monthly_passes_and_fails() -> None:
    daily = _parse_daily()
    monthly = _parse_monthly()
    reconcile_daily_monthly(daily, monthly)

    # Perturb one monthly cell beyond 1e-9
    bad_monthly = monthly.copy()
    smb_nov = float(bad_monthly["SMB"].to_numpy(dtype=np.float64)[1])
    bad_monthly.loc[pd.Timestamp("2025-11-30"), "SMB"] = smb_nov + 1e-6
    with pytest.raises(FactorDataError, match="reconciliation failed"):
        reconcile_daily_monthly(daily, bad_monthly)

    # Missing month coverage
    with pytest.raises(FactorDataError, match="coverage mismatch"):
        reconcile_daily_monthly(daily, monthly.iloc[:-1])


def test_discover_release() -> None:
    assert discover_release(IIMA_INDEX_HTML) == "2025-12"
    with pytest.raises(FactorDataError, match="did not link"):
        discover_release("<html><body>no csv links</body></html>")


# --------------------------------------------------------------------------- cached loader
class _Fetch:
    def __init__(self, payloads: dict[str, bytes], *, fail: bool = False) -> None:
        self.payloads = payloads
        self.fail = fail
        self.calls: list[str] = []

    def __call__(self, url: str) -> tuple[bytes, str | None]:
        self.calls.append(url)
        if self.fail:
            raise FactorDownloadError("network down")
        if url not in self.payloads:
            raise FactorDownloadError(f"unexpected URL {url}")
        return self.payloads[url], "Wed, 07 Jan 2026 00:00:00 GMT"


@pytest.fixture
def short_floors(monkeypatch: pytest.MonkeyPatch) -> None:
    for freq in ("daily", "monthly"):
        monkeypatch.setitem(DATASETS, freq, dataclasses.replace(DATASETS[freq], min_rows=1))
    monkeypatch.setattr(iima, "_LAST_ATTEMPT", {})
    config.get_settings.cache_clear()


def _iima_fetch(release: str = "2025-12") -> _Fetch:
    return _Fetch(
        {
            INDEX_URL: IIMA_INDEX_HTML.encode("utf-8"),
            DATASETS["daily"].url_for(release): IIMA_DAILY_EXCERPT.encode("utf-8"),
            DATASETS["monthly"].url_for(release): IIMA_MONTHLY_EXCERPT.encode("utf-8"),
        }
    )


@pytest.mark.usefixtures("short_floors")
def test_load_india_discovers_caches_and_serves_both_frequencies(tmp_path: Path) -> None:
    fetch = _iima_fetch("2025-12")
    daily = load_india("daily", data_dir=tmp_path, now=NOW, fetch=fetch)
    assert fetch.calls == [
        INDEX_URL,
        DATASETS["daily"].url_for("2025-12"),
        DATASETS["monthly"].url_for("2025-12"),
    ]
    assert daily.attrs["factor_set"] == "india"
    assert daily.attrs["currency"] == "INR"
    assert daily.attrs["vintage"] == "2025-12"
    assert daily.attrs["source_url"] == DATASETS["daily"].url_for("2025-12")
    assert (tmp_path / "factors" / "iima" / "four_daily.parquet").exists()
    assert (tmp_path / "factors" / "iima" / "four_monthly.parquet").exists()

    # Monthly was cached alongside daily, so loading monthly hits cache with zero fetches.
    monthly = load_india("monthly", data_dir=tmp_path, now=NOW, fetch=_Fetch({}))
    assert len(monthly) == 3
    assert monthly.attrs["vintage"] == "2025-12"

    status = iima_status("daily", data_dir=tmp_path, now=NOW)
    assert status is not None
    assert not status.stale
    assert status.last_date.isoformat() == "2025-12-31"


@pytest.mark.usefixtures("short_floors")
def test_iima_release_override_skips_index_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IIMA_RELEASE", "2025-09")
    config.get_settings.cache_clear()
    fetch = _iima_fetch("2025-09")
    frame = load_india("daily", data_dir=tmp_path, now=NOW, fetch=fetch)
    assert INDEX_URL not in fetch.calls
    assert frame.attrs["vintage"] == "2025-09"


@pytest.mark.usefixtures("short_floors")
def test_stale_retry_gate_and_cache_fallback(tmp_path: Path) -> None:
    load_india("daily", data_dir=tmp_path, now=NOW, fetch=_iima_fetch("2025-12"))

    # 151 days after 2025-12-31 -> stale; failed auto-refresh serves cache and arms 12 h gate.
    stale_now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    failing = _Fetch({}, fail=True)
    cached = load_india("daily", data_dir=tmp_path, now=stale_now, fetch=failing)
    assert len(cached) == 10
    assert len(failing.calls) == 1

    # Within 12 hours, no retry attempt is made.
    load_india("daily", data_dir=tmp_path, now=stale_now + timedelta(hours=2), fetch=failing)
    assert len(failing.calls) == 1

    # Forced refresh raises on download error.
    with pytest.raises(FactorDownloadError):
        load_india("daily", data_dir=tmp_path, now=stale_now, fetch=failing, refresh=True)


@pytest.mark.usefixtures("short_floors")
def test_iima_frame_builds_india_analysis_sample(tmp_path: Path) -> None:
    # Build a 520-day synthetic IIMA CSV (over the 504-row daily sample floor) and load it.
    calendar = pd.bdate_range("2024-01-01", periods=521, name="date")
    dates = calendar[1:]
    rng = np.random.default_rng(7)
    rows = ["Date,SMB,HML,WML,MF,RF"]
    for d in dates:
        smb, hml, wml, mf = rng.normal(0.02, 0.5, size=4)
        rows.append(f"{d.date().isoformat()},{smb:.4f},{hml:.4f},{wml:.4f},{mf:.4f},0.0180")
    daily_csv = "\n".join(rows) + "\n"

    # Build matching monthly CSV by compounding each month.
    daily_df = _parse_daily(daily_csv)
    m_rows = ["Date,SMB,HML,WML,MF,RF"]
    for period, grp in daily_df.groupby(pd.DatetimeIndex(daily_df.index).to_period("M")):
        vals = [
            f"{(math.prod(1.0 + v for v in grp[col]) - 1.0) * 100.0:.12f}"
            for col in ("SMB", "HML", "Mom", "Mkt-RF", "RF")
        ]
        m_rows.append(f"{period},{','.join(vals)}")
    monthly_csv = "\n".join(m_rows) + "\n"

    fetch = _Fetch(
        {
            INDEX_URL: IIMA_INDEX_HTML.encode("utf-8"),
            DATASETS["daily"].url_for("2025-12"): daily_csv.encode("utf-8"),
            DATASETS["monthly"].url_for("2025-12"): monthly_csv.encode("utf-8"),
        }
    )
    factors = load_india("daily", data_dir=tmp_path, now=NOW, fetch=fetch)
    subj = pd.Series(rng.normal(0.0005, 0.01, size=len(dates)), index=dates, name="ret")
    sample = align_returns(
        subj,
        calendar,
        factors,
        dates[0].date(),
        dates[-1].date(),
        frequency="daily",
    )
    assert sample.base_codes == ("mkt_rf", "smb", "hml")
    assert sample.extra_factors is not None
    assert tuple(sample.extra_factors.columns) == ("mom",)


@pytest.mark.live
def test_live_iima_download_and_reconcile(tmp_path: Path) -> None:
    daily = load_india("daily", data_dir=tmp_path)
    monthly = load_india("monthly", data_dir=tmp_path)
    assert list(daily.columns) == list(OUTPUT_COLUMNS)
    assert list(monthly.columns) == list(OUTPUT_COLUMNS)
    assert len(daily) >= 7_500
    assert len(monthly) >= 360
    assert daily.attrs["factor_set"] == "india"
    assert daily.attrs["currency"] == "INR"
    assert daily.attrs["vintage"] == monthly.attrs["vintage"]
    reconcile_daily_monthly(daily, monthly)
