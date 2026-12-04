"""Monthly mode for tickers (WP7): one total return per complete calendar month."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from factordesk.analytics.subject import subject_from_history_monthly
from factordesk.data.prices import PriceHistory

NOW = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)


def _history(days: pd.DatetimeIndex, seed: int = 1) -> PriceHistory:
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0004, 0.01, len(days))
    r[0] = 0.0
    levels = pd.Series(100.0 * np.cumprod(1.0 + r), index=days)
    frame = pd.DataFrame(
        {"close": levels, "adj_close": levels, "dividends": 0.0, "splits": 0.0},
        index=pd.DatetimeIndex(days, name="date"),
    )
    return PriceHistory(ticker="TEST.NS", frame=frame, fetched_at=NOW, source="synthetic")


def test_months_compound_the_daily_total_returns() -> None:
    days = pd.bdate_range("2024-01-10", "2024-06-28")  # 28 Jun 2024 is the last business day
    history = _history(days)
    subject = subject_from_history_monthly(history)
    assert subject.frequency == "monthly" and subject.kind == "ticker"
    # January starts mid-month: it gives the origin only. February to June are returns.
    assert [d.strftime("%Y-%m-%d") for d in subject.returns.index] == [
        "2024-02-29",
        "2024-03-31",
        "2024-04-30",
        "2024-05-31",
        "2024-06-30",
    ]
    adj = history.frame["adj_close"]
    feb = adj.loc["2024-02"].iloc[-1] / adj.loc["2024-01"].iloc[-1] - 1.0
    assert subject.returns.iloc[0] == pytest.approx(feb)
    march_days = pd.Series(history.total_returns).loc["2024-03"]
    daily = np.asarray(march_days.to_numpy(), dtype=np.float64)
    march = float(subject.returns.loc[pd.Timestamp("2024-03-31")])
    expected = float(np.prod(np.add(daily, 1.0))) - 1.0
    assert march == pytest.approx(expected)
    assert subject.history is history  # the audit reads the daily prices


def test_a_month_still_running_is_left_out() -> None:
    days = pd.bdate_range("2024-01-02", "2024-06-19")
    subject = subject_from_history_monthly(_history(days))
    assert subject.returns.index[-1] == pd.Timestamp("2024-05-31")


def test_a_month_without_prices_is_refused() -> None:
    days = pd.bdate_range("2024-01-02", "2024-06-28")
    days = days[(days.month != 3)]
    with pytest.raises(ValueError, match="no price in 2024-03"):
        subject_from_history_monthly(_history(days))


def test_monthly_ticker_report_runs_on_the_monthly_factors(tmp_path: object) -> None:
    from pathlib import Path

    from factordesk.data.prices import Security
    from factordesk.pipeline import assemble_report
    from factordesk.tests.test_api_factor_set_india import (
        _india_price_history,  # pyright: ignore[reportPrivateUsage]
        india_of,
    )
    from factordesk.tests.test_api_report import make_world
    from factordesk.tests.test_india_nowcast import (
        _compound_monthly,  # pyright: ignore[reportPrivateUsage]
    )

    world = make_world(Path(str(tmp_path)))
    daily = india_of(world.factors.frame)
    monthly = _compound_monthly(daily)
    monthly.attrs = dict(daily.attrs)
    history = _india_price_history(daily, "RELIANCE.NS")
    report = assemble_report(
        "RELIANCE.NS",
        history,
        monthly,
        now=NOW,
        factors_downloaded_at=None,
        security=Security(name="Reliance", currency="INR", exchange="NSI"),
        model="carhart",
        reference_currency="INR",
        factor_set="india",
        frequency="monthly",
    )
    assert report.subject is None or report.subject.kind == "ticker"
    assert report.regression.status == "ok"
    assert report.data.n_obs >= 36
    assert [f.name for f in report.regression.factors] == ["Mkt-RF", "SMB", "HML", "Mom"]
    assert any("Monthly data" in n for n in report.notes)


def test_api_monthly_report_for_an_india_ticker(
    tmp_path: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dataclasses
    from pathlib import Path
    from typing import Any

    from factordesk.api import routes_upload
    from factordesk.api.main import create_app
    from factordesk.data.prices import Security
    from factordesk.report.schema import FactorReport
    from factordesk.tests.test_api_factor_set_india import (
        _india_price_history,  # pyright: ignore[reportPrivateUsage]
        _MultiTickerProvider,  # pyright: ignore[reportPrivateUsage]
        india_of,
    )
    from factordesk.tests.test_api_report import make_world, serve
    from factordesk.tests.test_india_nowcast import (
        _compound_monthly,  # pyright: ignore[reportPrivateUsage]
    )

    world = make_world(Path(str(tmp_path)))
    daily = india_of(world.factors.frame)
    monthly = _compound_monthly(daily)
    monthly.attrs = dict(daily.attrs)

    def fake_load_india(frequency: str, **_: Any) -> pd.DataFrame:
        return monthly.copy() if frequency == "monthly" else daily.copy()

    monkeypatch.setattr(routes_upload, "load_india", fake_load_india)
    stock = _india_price_history(daily, "RELIANCE.NS")
    provider = _MultiTickerProvider(
        histories={"RELIANCE.NS": stock},
        securities={"RELIANCE.NS": Security(name="Reliance", currency="INR", exchange="NSI")},
    )
    deps = dataclasses.replace(
        world.service.deps,
        price_provider=provider,
        load_set_frame={"india": lambda _now: daily},  # pyright: ignore[reportUnknownLambdaType]
    )
    with serve(create_app(deps)) as client:
        res = client.get("/api/report/RELIANCE.NS?factor_set=india&frequency=monthly")
        assert res.status_code == 200, res.text
        rep = FactorReport.model_validate_json(res.text)
        daily_res = client.get("/api/report/RELIANCE.NS?factor_set=india")
        assert daily_res.status_code == 200, daily_res.text
        html = client.get("/api/report/RELIANCE.NS/html?factor_set=india&frequency=monthly")
        assert html.status_code == 200, html.text
    assert rep.regression.status == "ok"
    assert 36 <= rep.data.n_obs < 200  # months, not days
    assert FactorReport.model_validate_json(daily_res.text).data.n_obs > 500
    assert any("Monthly data" in n for n in rep.notes)


def test_monthly_report_carries_global_exposure(tmp_path: object) -> None:
    # The section ran on daily reports only; monthly India reports now fit it on month-ends.
    from pathlib import Path

    from factordesk.data.prices import Security
    from factordesk.pipeline import assemble_report
    from factordesk.section_hooks.context import SectionInputs, WorldBenchmarkInput
    from factordesk.tests.test_api_factor_set_india import india_of
    from factordesk.tests.test_api_report import make_world
    from factordesk.tests.test_india_nowcast import (
        _compound_monthly,  # pyright: ignore[reportPrivateUsage]
    )

    world = make_world(Path(str(tmp_path)))
    daily = india_of(world.factors.frame)
    monthly = _compound_monthly(daily)
    monthly.attrs = dict(daily.attrs)
    dates = pd.DatetimeIndex(daily.index)
    calendar = pd.DatetimeIndex([dates[0] - pd.offsets.BDay(1), *dates], name="date")
    rng = np.random.default_rng(5)
    acwi_r = rng.normal(0.0003, 0.01, len(dates))
    rf = daily["RF"].to_numpy(dtype=np.float64)
    f_mat = daily.loc[:, ["Mkt-RF", "SMB", "HML", "Mom"]].to_numpy(dtype=np.float64)
    stock_r = rf + f_mat @ np.array([0.9, 0.2, 0.0, 0.1]) + 0.3 * (acwi_r - rf)
    stock_r = stock_r + rng.normal(0.0, 0.002, len(dates))

    def history(ticker: str, r: np.ndarray) -> PriceHistory:
        levels = 100.0 * np.concatenate([[1.0], np.cumprod(1.0 + r)])
        frame = pd.DataFrame(
            {"close": levels, "adj_close": levels, "dividends": 0.0, "splits": 0.0},
            index=calendar,
        )
        return PriceHistory(ticker=ticker, frame=frame, fetched_at=NOW, source="synthetic")

    report = assemble_report(
        "TEST.NS",
        history("TEST.NS", stock_r),
        monthly,
        now=NOW,
        factors_downloaded_at=None,
        security=Security(name="Test", currency="INR", exchange="NSI"),
        model="carhart",
        reference_currency="INR",
        factor_set="india",
        frequency="monthly",
        section_inputs=SectionInputs(
            world_benchmark=WorldBenchmarkInput(history=history("ACWI", acwi_r))
        ),
    )
    g = report.global_exposure
    assert g is not None
    assert g.status == "ok", g.reason
    assert not g.lagged and g.beta_next_day is None
    assert 36 <= g.n_days == report.data.n_obs
    assert g.beta is not None and 0.2 < g.beta < 0.4
    assert g.r2_with is not None and g.r2_without is not None and g.r2_with > g.r2_without
