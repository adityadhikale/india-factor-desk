"""India factor nowcast (Phase 8): sort, rate, calibration, holdout, assembly, loader, report.

Offline. The sort is checked against a slow reference implementation and for look-ahead; the
calibration and the assembled frame against exact synthetic relations (an oracle: the nowcast must
reproduce the true continuation); the report against the gating chosen for the set (CAPM and FF3
run to the nowcast's last date, Carhart stops at the library's last date).
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterator, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from factordesk.analytics.nowcast import (
    NowcastInputs,
    NowcastSettings,
    SortSettings,
    build_nowcast,
    daily_rate_accrual,
    fit_calibration,
    holdout_check,
    monthly_extension,
    predict,
    sort_factors,
)
from factordesk.api.main import create_app
from factordesk.data import india_nowcast as nc
from factordesk.data.prices import BatchResult, PriceHistory, Security, TickerOutcome
from factordesk.factor_sets import factor_set_spec
from factordesk.report.schema import FactorReport
from factordesk.tests.test_api_factor_set_india import (
    _india_price_history,  # pyright: ignore[reportPrivateUsage]
    _MultiTickerProvider,  # pyright: ignore[reportPrivateUsage]
    india_of,
)
from factordesk.tests.test_api_report import (
    ApiClient,
    _no_network,  # noqa: F401  # pyright: ignore[reportUnusedImport, reportPrivateUsage]
    make_world,
    serve,
)

NOW = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)


# --------------------------------------------------------------------------- fixtures
def _months(index: pd.Index) -> pd.PeriodIndex:
    return pd.DatetimeIndex(index).to_period("M")


def _compound_monthly(frame: pd.DataFrame) -> pd.DataFrame:
    """Calendar-month compounding, stamped at month-ends (the IIMA monthly convention)."""
    grouped = pd.DataFrame((1.0 + frame).groupby(_months(frame.index)).prod() - 1.0)
    ends = pd.PeriodIndex(grouped.index).to_timestamp(how="end")
    grouped.index = pd.DatetimeIndex(ends).normalize().rename("date")
    return grouped


def _universe(n_days: int, n_stocks: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2019-01-01", periods=n_days, name="date")
    rets = rng.normal(0.0004, 0.02, size=(n_days, n_stocks))
    rets[0] = 0.0
    levels = 100.0 * np.cumprod(1.0 + rets, axis=0)
    names = [f"S{i:03d}.NS" for i in range(n_stocks)]
    prices = pd.DataFrame(levels, index=cal, columns=names)
    shares = {n: float(s) for n, s in zip(names, rng.uniform(1e6, 1e8, n_stocks), strict=True)}
    return prices, shares


def _reference_sort(
    prices: pd.DataFrame, shares: dict[str, float], cfg: SortSettings
) -> pd.DataFrame:
    """Slow, literal 2x3 sort: one stock and one day at a time."""
    idx = pd.DatetimeIndex(prices.index)
    ret = prices / prices.shift(1) - 1.0
    months = idx.to_period("M")
    ends = [i for i in range(len(idx) - 1) if months[i] != months[i + 1]]
    smb = pd.Series(np.nan, index=idx)
    wml = pd.Series(np.nan, index=idx)
    share = pd.Series(shares)
    for k in range(cfg.lookback_months, len(ends)):
        pos = ends[k]
        hold_end = ends[k + 1] if k + 1 < len(ends) else len(idx) - 1
        cap = prices.iloc[pos] * share[prices.columns]
        sig = prices.iloc[ends[k - cfg.skip_months]] / prices.iloc[ends[k - cfg.lookback_months]]
        sig = sig - 1.0
        ok = cap.notna() & sig.notna() & (cap > 0)
        cap, sig = cap[ok], sig[ok]
        big = cap >= float(np.quantile(cap.to_numpy(), cfg.size_quantile))
        lo, hi = np.quantile(sig.to_numpy(), [cfg.low_quantile, cfg.high_quantile])
        legs = {"L": sig <= lo, "M": (sig > lo) & (sig < hi), "W": sig >= hi}
        port: dict[str, list[float]] = {}
        for sname, smask in (("S", ~big), ("B", big)):
            for lname, lmask in legs.items():
                values = {s: float(cap[s]) for s in cap.index[smask & lmask]}
                daily: list[float] = []
                for d in range(pos + 1, hold_end + 1):
                    num = den = 0.0
                    for s in list(values):
                        r = ret.iloc[d][s]
                        if not np.isfinite(r):
                            del values[s]
                            continue
                        num += values[s] * r
                        den += values[s]
                    live = len(values)
                    daily.append(num / den if live >= cfg.min_stocks and den > 0 else np.nan)
                    for s in values:
                        values[s] *= 1.0 + float(ret.iloc[d][s])
                port[sname + lname] = daily
        days = idx[pos + 1 : hold_end + 1]
        p = {key: np.array(v) for key, v in port.items()}
        smb.loc[days] = (p["SL"] + p["SM"] + p["SW"]) / 3 - (p["BL"] + p["BM"] + p["BW"]) / 3
        wml.loc[days] = (p["SW"] + p["BW"]) / 2 - (p["SL"] + p["BL"]) / 2
    return pd.DataFrame({"smb": smb, "wml": wml})


# --------------------------------------------------------------------------- sort
def test_sort_matches_reference_implementation() -> None:
    prices, shares = _universe(420, 120, seed=3)
    prices.iloc[300:, 5] = np.nan  # a delisting mid-holding: the stock exits
    prices.iloc[350, 7] = np.nan  # a one-day gap: exits until the next rebalance
    cfg = SortSettings()
    got = sort_factors(prices, shares, cfg)
    want = _reference_sort(prices, shares, cfg).reindex(got.frame.index)
    np.testing.assert_allclose(got.frame["smb"], want["smb"], rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(got.frame["wml"], want["wml"], rtol=1e-10, atol=1e-13)
    assert got.frame["smb"].notna().sum() > 120
    assert sum(f.exits for f in got.formations) >= 2


def test_sort_has_no_look_ahead() -> None:
    prices, shares = _universe(420, 60, seed=5)
    cut = 330
    before = sort_factors(prices, shares).frame
    shocked = prices.copy()
    shocked.iloc[cut + 1 :] *= np.random.default_rng(9).uniform(
        0.5, 1.5, shocked.iloc[cut + 1 :].shape
    )
    after = sort_factors(shocked, shares).frame
    cut_date = pd.DatetimeIndex(prices.index)[cut]
    early_before = before.loc[before.index <= cut_date]
    early_after = after.loc[after.index <= cut_date]
    pd.testing.assert_frame_equal(early_before, early_after)
    late_before = before.loc[before.index > cut_date]
    late_after = after.loc[after.index > cut_date]
    assert not np.allclose(late_before.to_numpy(), late_after.to_numpy(), equal_nan=True)


def test_sort_ignores_stocks_without_shares_and_scale_of_shares() -> None:
    prices, shares = _universe(420, 60, seed=8)
    base = sort_factors(prices, shares).frame
    scaled = sort_factors(prices, {k: 7.0 * v for k, v in shares.items()}).frame
    pd.testing.assert_frame_equal(base, scaled)
    fewer = dict(shares)
    fewer.pop("S000.NS")
    fewer["S001.NS"] = 0.0
    out = sort_factors(prices, fewer)
    assert max(f.eligible for f in out.formations) == 58


def test_sort_settings_are_validated() -> None:
    with pytest.raises(ValueError):
        SortSettings(low_quantile=0.7, high_quantile=0.3)
    with pytest.raises(ValueError):
        SortSettings(skip_months=12, lookback_months=12)


# --------------------------------------------------------------------------- rate
def test_daily_rate_accrual_uses_only_ended_months() -> None:
    rate = pd.Series(
        [3.65, 7.30],
        index=pd.DatetimeIndex(["2025-01-01", "2025-02-01"], name="date"),
    )
    cal = pd.DatetimeIndex(
        ["2025-01-30", "2025-01-31", "2025-02-03", "2025-02-28", "2025-03-03", "2025-05-05"],
        name="date",
    )
    out = daily_rate_accrual(rate, cal, max_age_days=62)
    assert np.isnan(out.iloc[0])  # first row
    assert np.isnan(out.iloc[1])  # January is not over on 31 Jan
    assert out.iloc[2] == pytest.approx(0.0365 * 3 / 365)  # January's rate, Fri -> Mon
    assert out.iloc[3] == pytest.approx(0.0365 * 25 / 365)  # still January (Feb not over)
    assert out.iloc[4] == pytest.approx(0.0730 * 3 / 365)  # February, known from 1 March
    assert np.isnan(out.iloc[5])  # February ended 66 days earlier: too old


# --------------------------------------------------------------------------- calibration
def _cal(n: int) -> pd.DatetimeIndex:
    return pd.bdate_range("2015-01-01", periods=n, name="date")


def test_fit_calibration_recovers_exact_map_and_predict() -> None:
    rng = np.random.default_rng(1)
    idx = _cal(300)
    x = pd.DataFrame(rng.normal(size=(300, 2)), index=idx, columns=["a", "b"])
    y = (0.1 + 2.0 * x["a"] - 1.0 * x["b"]).rename("y")
    y.iloc[10] = np.nan
    cal = fit_calibration(y, x)
    assert cal is not None
    assert cal.intercept == pytest.approx(0.1)
    assert cal.coefficients == pytest.approx((2.0, -1.0))
    assert cal.n == 299
    pred = predict(cal, x)
    np.testing.assert_allclose(pred.drop(idx[10]), y.drop(idx[10]))
    assert fit_calibration(y.iloc[:3], x.iloc[:3], min_rows=10) is None


def test_holdout_check_statuses() -> None:
    rng = np.random.default_rng(2)
    idx = _cal(1000)
    x = pd.DataFrame({"a": rng.normal(size=1000)}, index=idx)
    exact = (0.5 * x["a"]).rename("exact")
    noisy = (0.5 * x["a"] + rng.normal(scale=1.0, size=1000)).rename("noisy")
    good = holdout_check(exact, x)
    assert good.status == "pass"
    assert good.daily_corr == pytest.approx(1.0)
    assert good.monthly_corr == pytest.approx(1.0)
    assert good.n_test == 252
    assert good.test_end == idx[-1].date()
    weak = holdout_check(noisy, x)
    assert weak.status == "low_confidence"
    assert weak.daily_corr is not None and weak.daily_corr < 0.9
    assert weak.reason is not None
    short = holdout_check(exact.iloc[:300], x.iloc[:300])
    assert short.status == "insufficient_data"
    assert short.daily_corr is None


# --------------------------------------------------------------------------- assembly
def _synthetic_inputs(n: int = 1300, lib_n: int = 1000) -> tuple[NowcastInputs, pd.DataFrame]:
    """Library factors that are exact maps of the inputs (so the nowcast is the truth)."""
    rng = np.random.default_rng(11)
    cal = _cal(n)
    market = pd.Series(rng.normal(0.0005, 0.01, n), index=cal, name="market")
    smb = pd.Series(rng.normal(0.0, 0.005, n), index=cal)
    spreads = pd.DataFrame(rng.normal(0.0, 0.006, (n, 2)), index=cal, columns=["p1", "p2"])
    months = pd.date_range("2014-12-01", cal[-1], freq="MS")
    rate_pct = pd.Series(np.linspace(6.0, 7.0, len(months)), index=months)
    rate = daily_rate_accrual(rate_pct, cal)
    rf = 0.9 * rate + 1e-6
    mkt_rf = 0.0001 + 1.0 * (market - rf)
    smb_lib = 0.8 * smb
    hml = 0.3 * spreads["p1"] - 0.2 * spreads["p2"] + 0.1 * smb + 0.05 * (market - rf)
    truth = pd.DataFrame(
        {"Mkt-RF": mkt_rf, "SMB": smb_lib, "HML": hml, "RF": rf, "Mom": rng.normal(0, 0.01, n)}
    )
    library = truth.iloc[1:lib_n].copy()
    sorted_smb = pd.DataFrame({"smb": smb, "wml": np.nan}, index=cal)
    sorted_smb.iloc[-5:, 0] = np.nan  # the last sort is not available yet: trimmed
    sorted_smb.iloc[lib_n + 10, 0] = np.nan  # one missing day inside the nowcast: excluded
    return (
        NowcastInputs(
            library=library,
            market=market,
            sorted_factors=sorted_smb,
            hml_spreads=spreads,
            rate=rate,
        ),
        truth,
    )


def test_build_nowcast_reproduces_true_continuation() -> None:
    inputs, truth = _synthetic_inputs()
    res = build_nowcast(inputs, NowcastSettings())
    cal = pd.DatetimeIndex(inputs.market.index)
    assert res.library_last_date == cal[999].date()
    assert res.nowcast_first_date == cal[1000].date()
    assert res.nowcast_last_date == cal[-6].date()
    assert res.excluded_rows == (cal[1010].date(),)
    tail = res.frame.loc[res.frame.index > cal[999]]
    expected = truth.loc[tail.index, ["Mkt-RF", "SMB", "HML", "RF"]].drop(cal[1010])
    got = tail.loc[:, ["Mkt-RF", "SMB", "HML", "RF"]].drop(cal[1010])
    np.testing.assert_allclose(got.to_numpy(), expected.to_numpy(), atol=1e-12)
    assert bool(tail["Mom"].isna().all())
    assert np.isnan(tail.loc[cal[1010], ["SMB", "HML"]].to_numpy(dtype=np.float64)).all()
    lib_part = res.frame.loc[res.frame.index <= cal[999]]
    pd.testing.assert_frame_equal(lib_part, inputs.library, check_freq=False)
    status = {c.target: c.status for c in res.checks}
    assert status == {
        "Mkt-RF": "pass",
        "SMB": "pass",
        "HML": "pass",
        "RF": "pass",
        "Mom": "not_nowcast",
    }
    assert [c.target for c in res.calibrations] == ["Mkt-RF", "SMB", "HML", "RF"]


def test_build_nowcast_refuses_too_little_overlap() -> None:
    inputs, _ = _synthetic_inputs()
    short = dataclasses.replace(inputs, library=inputs.library.iloc[:100])
    with pytest.raises(ValueError, match="cannot calibrate"):
        build_nowcast(short, NowcastSettings())


def test_monthly_extension_compounds_complete_months_only() -> None:
    inputs, _ = _synthetic_inputs()
    res = build_nowcast(inputs, NowcastSettings())
    assert res.nowcast_last_date is not None
    monthly_all = _compound_monthly(inputs.library)
    last_lib_month = pd.Timestamp(res.library_last_date).to_period("M")
    monthly_lib = monthly_all.loc[_months(monthly_all.index) < last_lib_month]
    out = monthly_extension(res.frame, monthly_lib, res.nowcast_last_date)
    lib_end = pd.DatetimeIndex(monthly_lib.index)[-1]
    added = out.loc[out.index > lib_end]
    added_months = _months(added.index)
    assert len(added) >= 3
    assert added_months[-1] < pd.Timestamp(res.nowcast_last_date).to_period("M")
    daily_months = _months(res.frame.index)
    in_month = np.asarray(daily_months == added_months[1], dtype=bool)
    mkt: NDArray[np.float64] = np.asarray(res.frame["Mkt-RF"], dtype=np.float64)
    want = float(np.prod(1.0 + mkt[in_month])) - 1.0
    assert float(added["Mkt-RF"].iloc[1]) == pytest.approx(want)
    assert bool(added["Mom"].isna().all())
    month_with_gap = pd.Timestamp(res.excluded_rows[0]).to_period("M")
    gap_rows = added.loc[added_months == month_with_gap]
    assert bool(gap_rows["SMB"].isna().all())  # the sample reports it as excluded; never filled


# --------------------------------------------------------------------------- data layer
def test_parse_universe_csv() -> None:
    raw = (
        b"Company Name,Industry,Symbol,Series,ISIN Code\n"
        b"Alpha Ltd.,IT,ALPHA,EQ,INE000A01010\n"
        b"M&M Ltd.,Auto,M&M,EQ,INE101A01026\n"
        b"Bond,Debt,BONDX,BE,INE000B01010\n"
        b"Alpha Ltd.,IT,ALPHA,EQ,INE000A01010\n"
        b"Bad,IT,BAD SYM,EQ,INE000C01010\n"
    )
    assert nc.parse_universe_csv(raw) == ("ALPHA.NS", "M&M.NS")
    with pytest.raises(nc.NowcastBuildError):
        nc.parse_universe_csv(b"Name,Industry\nx,y\n")


def _history(ticker: str, levels: pd.Series) -> PriceHistory:
    frame = pd.DataFrame(
        {"close": levels, "adj_close": levels, "dividends": 0.0, "splits": 0.0},
        index=pd.DatetimeIndex(levels.index, name="date"),
    )
    return PriceHistory(ticker=ticker, frame=frame, fetched_at=NOW, source="synthetic")


class _FakeBatch:
    def __init__(self, histories: dict[str, PriceHistory]) -> None:
        self.histories = histories
        self.calls = 0
        self.builds = 0  # a build's first batch always holds the market proxy

    def fetch_many(self, tickers: Sequence[str]) -> BatchResult:
        self.calls += 1
        self.builds += nc.MARKET_TICKER in tickers
        outcomes = tuple(
            TickerOutcome(ticker=t, history=self.histories[t])
            for t in dict.fromkeys(tickers)
            if t in self.histories
        )
        return BatchResult(outcomes=outcomes, duplicates=(), elapsed_seconds=0.0)


def _fake_world(n_stocks: int = 210) -> tuple[pd.DataFrame, _FakeBatch, bytes, dict[str, float]]:
    rng = np.random.default_rng(21)
    cal = pd.bdate_range("2016-01-01", "2026-12-02", name="date")
    n = len(cal)

    def levels(scale: float) -> pd.Series:
        r = rng.normal(0.0003, scale, n)
        r[0] = 0.0
        return pd.Series(100.0 * np.cumprod(1.0 + r), index=cal)

    histories = {t: _history(t, levels(0.01)) for t in (nc.MARKET_TICKER, nc.LARGE_CAP_TICKER)}
    for t in nc.HML_PROXY_TICKERS[:3]:
        histories[t] = _history(t, levels(0.012))
    names = [f"STK{i:03d}" for i in range(n_stocks)]
    for name in names:
        histories[f"{name}.NS"] = _history(f"{name}.NS", levels(0.02))
    shares = {
        f"{name}.NS": float(v)
        for name, v in zip(names, rng.uniform(1e6, 1e8, n_stocks), strict=True)
    }
    csv = "Company Name,Industry,Symbol,Series,ISIN Code\n" + "".join(
        f"{n} Ltd.,X,{n},EQ,INE{i:06d}\n" for i, n in enumerate(names)
    )
    # A library that is an exact map of the market input to its last date (end of 2025).
    mkt = histories[nc.MARKET_TICKER].total_returns
    lib_idx = cal[(cal > cal[0]) & (cal <= pd.Timestamp("2025-12-31"))]
    library = pd.DataFrame(
        {
            "Mkt-RF": mkt.reindex(lib_idx) - 0.0002,
            "SMB": rng.normal(0, 0.005, len(lib_idx)),
            "HML": rng.normal(0, 0.005, len(lib_idx)),
            "RF": 0.0002,
            "Mom": rng.normal(0, 0.008, len(lib_idx)),
        },
        index=lib_idx,
    )
    library.attrs = {"vintage": "2025-12", "source_url": "https://example.invalid/iima"}
    return library, _FakeBatch(histories), csv.encode(), shares


def _rate_csv(_series: str) -> str:
    months = pd.date_range("2015-01-01", "2026-10-01", freq="MS")
    body = "".join(f"{m.date().isoformat()},6.5\n" for m in months)
    return "observation_date,INDIR3TIB01STM\n" + body


def test_load_india_nowcast_builds_caches_and_serves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library, batch, csv, shares = _fake_world()
    monthly = _compound_monthly(library)

    def fake_load_india(frequency: str, **_: Any) -> pd.DataFrame:
        frame = library.copy() if frequency == "daily" else monthly.copy()
        frame.attrs = dict(library.attrs)
        return frame

    monkeypatch.setattr(nc, "load_india", fake_load_india)
    fetches: list[str] = []

    def fetch(url: str) -> tuple[bytes, str | None]:
        fetches.append(url)
        return csv, None

    kwargs: dict[str, Any] = {
        "provider": batch,
        "data_dir": tmp_path,
        "now": NOW,
        "fetch": fetch,
        "shares_fetcher": shares.get,
        "rate_fetch": _rate_csv,
    }
    frame = nc.load_india_nowcast("daily", **kwargs)
    meta = frame.attrs["nowcast"]
    assert meta["library_last_date"] == "2025-12-31"
    assert meta["nowcast_last_date"] is not None
    assert date.fromisoformat(meta["nowcast_last_date"]) > date(2026, 11, 1)
    assert frame.loc[frame.index > pd.Timestamp("2025-12-31"), "Mom"].isna().all()
    assert frame.attrs["currency"] == "INR"
    assert meta["universe"]["with_shares"] == 210
    assert [c["target"] for c in meta["checks"]] == ["Mkt-RF", "SMB", "HML", "RF", "Mom"]
    assert meta["checks"][0]["status"] == "pass"
    assert fetches == [nc.UNIVERSE_URL]
    assert (tmp_path / "factors" / "india_nowcast" / "meta.json").is_file()

    # Same session: served from the cache, nothing downloaded again.
    again = nc.load_india_nowcast("monthly", **kwargs)
    assert batch.builds == 1
    assert again.index[-1] > pd.Timestamp("2025-12-31")
    assert again.attrs["nowcast"]["nowcast_last_date"] == meta["nowcast_last_date"]
    status = nc.nowcast_status("daily", data_dir=tmp_path, now=NOW)
    assert status is not None
    assert status.last_date == date.fromisoformat(meta["nowcast_last_date"])
    assert not status.stale


def test_a_first_build_tells_the_report_how_far_its_download_has_come(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first build takes minutes on the real universe; the report said nothing meanwhile.
    from factordesk import progress
    from factordesk.report.schema import ProgressStep

    kwargs = _fake_kwargs(tmp_path, monkeypatch)
    events: list[ProgressStep] = []
    reporter = progress.StepReporter(progress.plan_of(), events.append)
    with progress.reporting(reporter):
        nc.load_india_nowcast("daily", now=NOW, **kwargs)
    details = [e.detail for e in events if e.detail is not None]
    total = 2 + len(nc.HML_PROXY_TICKERS) + 210
    assert details[0] == nc.build_progress_text(nc.FETCH_CHUNK, total)
    assert details[-1] == nc.build_progress_text(total, total)
    assert len(details) == -(-total // nc.FETCH_CHUNK)  # one line per download batch
    assert {e.step for e in events if e.detail} == {"factors"}
    assert [e.step for e in events if e.detail is None] == ["prices", "factors"]
    assert not nc._PROGRESS  # pyright: ignore[reportPrivateUsage]


def test_a_detail_after_a_later_step_is_dropped() -> None:
    from factordesk import progress
    from factordesk.report.schema import ProgressStep

    events: list[ProgressStep] = []
    reporter = progress.StepReporter(progress.plan_of(), events.append)
    reporter.step("models")
    reporter.detail("factors", "late")
    assert all(e.detail is None for e in events)
    reporter.detail("fx", "not in the plan")
    assert [e.step for e in events] == ["prices", "factors", "models"]


def test_load_india_nowcast_refuses_a_thin_universe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library, batch, csv, shares = _fake_world(n_stocks=50)

    def fake_load_india(frequency: str, **_: Any) -> pd.DataFrame:
        return library.copy()

    monkeypatch.setattr(nc, "load_india", fake_load_india)
    with pytest.raises(nc.NowcastBuildError, match="share count"):
        nc.load_india_nowcast(
            "daily",
            provider=batch,
            data_dir=tmp_path,
            now=NOW,
            fetch=lambda _url: (csv, None),
            shares_fetcher=shares.get,
            rate_fetch=_rate_csv,
        )


# --------------------------------------------------------------------------- spec and report
def test_spec_defaults() -> None:
    spec = factor_set_spec("india_nowcast")
    assert spec.nowcast and spec.region == "india" and spec.currency == "INR"
    assert spec.default_model == "ff3"
    assert factor_set_spec("india").default_model == "carhart"
    assert factor_set_spec("us").default_model == "ff5"


def _nowcast_frame(base: pd.DataFrame, n_tail: int) -> pd.DataFrame:
    frame = base.copy()
    lib_last = frame.index[-n_tail - 1]
    frame.loc[frame.index > lib_last, "Mom"] = np.nan
    meta = {
        "library_last_date": lib_last.date().isoformat(),
        "nowcast_first_date": frame.index[-n_tail].date().isoformat(),
        "nowcast_last_date": frame.index[-1].date().isoformat(),
        "pass_correlation": 0.9,
        "universe": {"label": nc.UNIVERSE_LABEL, "as_of": "2026-12-03", "with_shares": 747},
        "checks": [
            {
                "target": t,
                "status": s,
                "reason": None if s == "pass" else "why",
                "daily_corr": c,
                "monthly_corr": c,
                "n_train": 100 if c is not None else 0,
                "n_test": 50 if c is not None else 0,
                "test_start": None,
                "test_end": None,
            }
            for t, s, c in (
                ("Mkt-RF", "pass", 0.98),
                ("SMB", "low_confidence", 0.86),
                ("HML", "low_confidence", 0.65),
                ("RF", "pass", 0.99),
                ("Mom", "not_nowcast", None),
            )
        ],
    }
    frame.attrs = {
        **base.attrs,
        "factor_set": "india_nowcast",
        "nowcast": json.loads(json.dumps(meta)),
    }
    return frame


@pytest.fixture
def nowcast_client(tmp_path: Path) -> Iterator[tuple[ApiClient, pd.DataFrame]]:
    world = make_world(tmp_path)
    frame = _nowcast_frame(india_of(world.factors.frame), n_tail=60)
    reliance = _india_price_history(india_of(world.factors.frame), "RELIANCE.NS")
    provider = _MultiTickerProvider(
        histories={"RELIANCE.NS": reliance},
        securities={"RELIANCE.NS": Security(name="Reliance", currency="INR", exchange="NSI")},
    )
    deps = dataclasses.replace(
        world.service.deps,
        price_provider=provider,
        load_set_frame={"india_nowcast": lambda _now: frame},  # pyright: ignore[reportUnknownLambdaType]
    )
    with serve(create_app(deps)) as client:
        yield client, frame


def test_nowcast_report_extends_ff3_and_stops_carhart(
    nowcast_client: tuple[ApiClient, pd.DataFrame],
) -> None:
    client, frame = nowcast_client
    lib_last = date.fromisoformat(frame.attrs["nowcast"]["library_last_date"])

    res = client.get("/api/report/RELIANCE.NS?factor_set=india_nowcast")
    assert res.status_code == 200, res.text
    ff3 = FactorReport.model_validate_json(res.text)
    assert ff3.factor_set == "india_nowcast"
    assert ff3.model is None  # the base model (FF3) is the default of the nowcast set
    assert [f.name for f in ff3.regression.factors] == ["Mkt-RF", "SMB", "HML"]
    assert ff3.data.actual_end > lib_last
    assert ff3.nowcast is not None
    assert ff3.nowcast.library_last_date == lib_last
    assert ff3.nowcast.rows_in_sample > 0
    assert [c.status for c in ff3.nowcast.checks][-1] == "not_nowcast"
    assert any("nowcast" in n for n in ff3.notes)
    assert ff3.shrunk_betas is None and ff3.energy is None

    res = client.get("/api/report/RELIANCE.NS?factor_set=india_nowcast&model=carhart")
    assert res.status_code == 200, res.text
    carhart = FactorReport.model_validate_json(res.text)
    assert carhart.model == "carhart"
    assert carhart.data.actual_end <= lib_last
    assert carhart.data.uncovered.n > 0
    assert carhart.nowcast is not None
    assert carhart.nowcast.rows_in_sample == 0


def test_india_report_has_no_nowcast_block(tmp_path: Path) -> None:
    world = make_world(tmp_path)
    frame = india_of(world.factors.frame)
    reliance = _india_price_history(frame, "RELIANCE.NS")
    provider = _MultiTickerProvider(
        histories={"RELIANCE.NS": reliance},
        securities={"RELIANCE.NS": Security(name="Reliance", currency="INR", exchange="NSI")},
    )
    deps = dataclasses.replace(
        world.service.deps,
        price_provider=provider,
        load_set_frame={"india": lambda _now: frame},  # pyright: ignore[reportUnknownLambdaType]
    )
    with serve(create_app(deps)) as client:
        res = client.get("/api/report/RELIANCE.NS?factor_set=india")
        assert res.status_code == 200, res.text
        assert "nowcast" not in res.json()
        notes = res.json()["notes"]
        assert any("IIM Ahmedabad factor release" in n for n in notes)
        assert not any("Fama-French data vintage" in n for n in notes)
        assert not any("US-only sections" in n for n in notes)


def _fake_kwargs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    library, batch, csv, shares = _fake_world()
    monthly = _compound_monthly(library)

    def fake_load_india(frequency: str, **_: Any) -> pd.DataFrame:
        frame = library.copy() if frequency == "daily" else monthly.copy()
        frame.attrs = dict(library.attrs)
        return frame

    monkeypatch.setattr(nc, "load_india", fake_load_india)
    return {
        "provider": batch,
        "data_dir": tmp_path,
        "fetch": lambda _url: (csv, None),  # pyright: ignore[reportUnknownLambdaType]
        "shares_fetcher": shares.get,
        "rate_fetch": _rate_csv,
    }


def test_background_load_serves_the_stale_build_and_rebuilds_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kwargs = _fake_kwargs(tmp_path, monkeypatch)
    batch = kwargs["provider"]
    nc.load_india_nowcast("daily", now=NOW, **kwargs)
    first_stamp = nc.nowcast_stamp(tmp_path)
    assert first_stamp is not None and batch.builds == 1

    later = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)  # a newer NSE session: the cache is due
    served = nc.load_india_nowcast("daily", now=later, background=True, **kwargs)
    # The stale build comes back at once; the rebuild runs in its own thread.
    assert served.attrs["nowcast"]["nowcast_last_date"] is not None
    thread = nc._BUILDS.get(tmp_path / "factors" / "india_nowcast")  # pyright: ignore[reportPrivateUsage]
    if thread is not None:
        # A second call while it runs starts nothing new.
        nc.load_india_nowcast("daily", now=later, background=True, **kwargs)
        thread.join(timeout=60)
    assert not nc.nowcast_building(tmp_path)
    assert batch.builds == 2
    assert nc.nowcast_stamp(tmp_path) != first_stamp

    # Same session again: the new build is current, nothing is started.
    nc.load_india_nowcast("daily", now=later, background=True, **kwargs)
    assert batch.builds == 2


def test_background_build_failure_keeps_serving_the_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kwargs = _fake_kwargs(tmp_path, monkeypatch)
    nc.load_india_nowcast("daily", now=NOW, **kwargs)
    stamp = nc.nowcast_stamp(tmp_path)

    def broken(_url: str) -> tuple[bytes, str | None]:
        raise OSError("offline")

    later = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)
    kwargs["provider"] = _FakeBatch({})  # no prices at all: the rebuild fails
    kwargs["fetch"] = broken
    served = nc.load_india_nowcast("daily", now=later, background=True, **kwargs)
    assert served.attrs["nowcast"] is not None
    thread = nc._BUILDS.get(tmp_path / "factors" / "india_nowcast")  # pyright: ignore[reportPrivateUsage]
    if thread is not None:
        thread.join(timeout=60)
    assert nc.nowcast_stamp(tmp_path) == stamp
    # The failed attempt counts: no second start within the retry window.
    nc.load_india_nowcast("daily", now=later, background=True, **kwargs)
    assert not nc.nowcast_building(tmp_path)


def test_warm_nowcast_skips_a_current_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kwargs = _fake_kwargs(tmp_path, monkeypatch)
    nc.load_india_nowcast("daily", now=NOW, **kwargs)
    assert nc.warm_nowcast(provider=kwargs["provider"], data_dir=tmp_path, now=NOW) is None


def test_service_drops_reports_of_an_older_nowcast_build(tmp_path: Path) -> None:
    world = make_world(tmp_path)
    base = india_of(world.factors.frame)
    builds = {"frame": _nowcast_frame(base.iloc[:-20], n_tail=40), "stamp": "a"}
    reliance = _india_price_history(base, "RELIANCE.NS")
    provider = _MultiTickerProvider(
        histories={"RELIANCE.NS": reliance},
        securities={"RELIANCE.NS": Security(name="Reliance", currency="INR", exchange="NSI")},
    )
    deps = dataclasses.replace(
        world.service.deps,
        price_provider=provider,
        load_set_frame={"india_nowcast": lambda _now: builds["frame"]},  # pyright: ignore[reportUnknownLambdaType]
        set_stamp=lambda _set: str(builds["stamp"]),  # pyright: ignore[reportUnknownLambdaType]
    )
    with serve(create_app(deps)) as client:
        url = "/api/report/RELIANCE.NS?factor_set=india_nowcast"
        first = FactorReport.model_validate_json(client.get(url).text)
        assert first.nowcast is not None

        builds["frame"] = _nowcast_frame(base, n_tail=30)  # the background build finished
        builds["stamp"] = "b"
        second = FactorReport.model_validate_json(client.get(url).text)
        assert second.nowcast is not None
        assert second.nowcast.library_last_date != first.nowcast.library_last_date


def test_nowcast_html_export_shows_the_nowcast_block(
    nowcast_client: tuple[ApiClient, pd.DataFrame],
) -> None:
    client, _ = nowcast_client
    res = client.get("/api/report/RELIANCE.NS/html?factor_set=india_nowcast")
    assert res.status_code == 200, res.text
    assert "<h3>Nowcast</h3>" in res.text
    assert "Nowcast as of" in res.text
    assert "0.98 daily, 0.98 monthly (passes)" in res.text
    assert "Not nowcast" in res.text
