"""Phase 7 India extras tests: Indian world beta (^NSEI, EEM) and Indian macro panel."""

from __future__ import annotations

import dataclasses
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factordesk.analytics.macro import run_india_macro
from factordesk.analytics.sample import build_subject_sample
from factordesk.analytics.subject import subject_from_monthly_returns
from factordesk.analytics.world_beta import BENCHMARK_TICKER, EM_TICKER, NIFTY50_TICKER
from factordesk.api.currency_ctx import CurrencySources
from factordesk.api.main import create_app
from factordesk.data import rates
from factordesk.data.fx import SOURCE_ECB, FxResult
from factordesk.data.prices import PriceHistory, Security
from factordesk.report.schema import FactorReport
from factordesk.section_hooks.context import DollarInput, IndiaMacroInput, WorldBenchmarkInput
from factordesk.tests.test_api_factor_set_india import (
    IN_DOWNLOADED,
    _india_price_history,  # pyright: ignore[reportPrivateUsage]
    _MultiTickerProvider,  # pyright: ignore[reportPrivateUsage]
    india_of,
)
from factordesk.tests.test_api_report import (
    _no_network,  # noqa: F401  # pyright: ignore[reportUnusedImport, reportPrivateUsage]
    make_world,
    serve,
)

_ = _no_network


def _synthetic_history(
    calendar: pd.DatetimeIndex, ticker: str, *, seed: int, mean: float = 0.0004, sd: float = 0.01
) -> PriceHistory:
    rng = np.random.default_rng(seed)
    rets = rng.normal(mean, sd, size=len(calendar) - 1)
    levels = 100.0 * np.concatenate([[1.0], np.cumprod(1.0 + rets)])
    frame = pd.DataFrame(
        {
            "close": levels,
            "adj_close": levels,
            "dividends": 0.0,
            "splits": 0.0,
            "volume": 100_000.0,
        },
        index=calendar,
    )
    return PriceHistory(ticker=ticker, frame=frame, fetched_at=IN_DOWNLOADED, source="synthetic")


def _series_from_calendar(
    calendar: pd.DatetimeIndex, *, seed: int, start: float = 80.0, sd: float = 0.005
) -> pd.Series:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0001, sd, size=len(calendar) - 1)
    levels = start * np.concatenate([[1.0], np.cumprod(1.0 + rets)])
    return pd.Series(levels, index=calendar, dtype="float64")


def test_india_world_beta_and_daily_macro_via_api(tmp_path: Path) -> None:
    world = make_world(tmp_path)
    india_frame = india_of(world.factors.frame)
    stock = _india_price_history(india_frame, "RELIANCE.NS")
    cal = pd.DatetimeIndex(stock.frame.index)

    acwi = _synthetic_history(cal, BENCHMARK_TICKER, seed=101)
    nifty = _synthetic_history(cal, NIFTY50_TICKER, seed=102)
    eem = _synthetic_history(cal, EM_TICKER, seed=103)
    gold = _synthetic_history(cal, "GOLDBEES.NS", seed=104)

    brent_s = _series_from_calendar(cal, seed=105, start=75.0, sd=0.015)
    fx_s = _series_from_calendar(cal, seed=106, start=83.0, sd=0.003)
    gsec_dates = pd.date_range(cal[0], cal[-1], freq="ME")
    gsec_s = pd.Series(
        7.0 + np.random.default_rng(107).normal(0.0, 0.15, size=len(gsec_dates)),
        index=gsec_dates,
        dtype="float64",
    )

    def fake_fx_prices(ccy: str, ref: str, dates: pd.DatetimeIndex) -> FxResult:
        days = np.asarray(dates.to_numpy().astype("datetime64[D]").astype(np.int64), dtype=float)
        levels = {
            "EUR": np.ones(len(days)),
            "USD": 0.9 + 0.02 * np.sin(days / 50.0),
            "INR": 0.011 + 0.0005 * np.cos(days / 60.0),
        }
        return FxResult(
            pd.Series(levels[ccy] / levels[ref], index=dates, name="fx"), None, SOURCE_ECB
        )

    def fake_fx_returns(ccy: str, ref: str, dates: pd.DatetimeIndex) -> FxResult:
        p = fake_fx_prices(ccy, ref, dates).series
        assert p is not None
        return FxResult((p / p.shift(1) - 1.0).iloc[1:].rename("fx"), None, SOURCE_ECB)

    def fake_rate() -> rates.RateResult:
        days = pd.bdate_range("1980-01-01", "2035-01-01")
        return rates.RateResult(pd.Series(0.0001, index=days, name="rate"), None, rates.ECB_CREDIT)

    in_sources = CurrencySources(
        fx_prices=fake_fx_prices,
        fx_returns=fake_fx_returns,
        eur_rate=fake_rate,
        usd_rate=fake_rate,
        inr_rate=fake_rate,
    )

    provider = _MultiTickerProvider(
        {"RELIANCE.NS": stock, "GOLDBEES.NS": gold},
        {
            "RELIANCE.NS": Security(name="Reliance Industries", exchange="NSI", currency="INR"),
            "GOLDBEES.NS": Security(name="Nippon Gold BeES", exchange="NSI", currency="INR"),
        },
    )

    def load_india(_now: datetime) -> pd.DataFrame:
        return india_frame

    deps = dataclasses.replace(
        world.service.deps,
        price_provider=provider,
        currency=in_sources,
        load_set_frame={"india": load_india},
        load_world_benchmark=lambda: WorldBenchmarkInput(history=acwi),
        load_india_benchmark=lambda: WorldBenchmarkInput(history=nifty),
        load_em_benchmark=lambda: WorldBenchmarkInput(history=eem),
        load_india_macro=lambda: IndiaMacroInput(
            gold=WorldBenchmarkInput(history=gold),
            brent=DollarInput(levels=brent_s),
            inr_usd=DollarInput(levels=fx_s),
            gsec=DollarInput(levels=gsec_s),
        ),
    )

    with serve(create_app(deps)) as client:
        res = client.get("/api/report/RELIANCE.NS?factor_set=india")
        gold_res = client.get("/api/report/GOLDBEES.NS?factor_set=india")
    assert res.status_code == 200, res.text
    # The gold ETF is the gold leg itself: a beta of 1 with t in the quadrillions was shown.
    assert gold_res.status_code == 200, gold_res.text
    gold_macro = FactorReport.model_validate_json(gold_res.text).macro
    assert gold_macro is not None and gold_macro.status == "not_applicable"
    assert gold_macro.reason is not None and "GOLDBEES.NS is itself a leg" in gold_macro.reason
    assert gold_macro.rows == []
    rep = FactorReport.model_validate_json(res.text)

    assert rep.world_beta is not None
    assert rep.world_beta.status == "ok"
    assert rep.world_beta.europe is None
    assert rep.world_beta.india is not None
    assert rep.world_beta.india.status == "ok"
    assert rep.world_beta.india.proxy == NIFTY50_TICKER
    assert rep.world_beta.india.label == "Nifty 50 (price index)"
    assert rep.world_beta.em is not None
    assert rep.world_beta.em.status == "ok"
    assert rep.world_beta.em.proxy == EM_TICKER

    assert rep.macro is not None
    assert rep.macro.status == "ok"
    assert [r.code for r in rep.macro.rows] == ["mkt_rf", "brent", "gold", "fx"]
    assert rep.macro.usd_included is True
    assert rep.shrunk_betas is None
    assert rep.energy is None

    # WP6: the world factor next to the India model; a random ACWI barely moves alpha.
    g = rep.global_exposure
    assert g is not None
    assert g.status == "ok", g.reason
    assert g.lagged and g.n_days > 252
    assert g.beta is not None and g.beta_next_day is not None
    assert g.r2_with is not None and g.r2_without is not None and g.r2_with >= g.r2_without
    assert g.warning is None


def test_india_monthly_macro_includes_gsec_yield_change() -> None:
    rng = np.random.default_rng(42)
    months = pd.date_range("2018-01-31", periods=60, freq="ME")
    factors = pd.DataFrame(
        {
            "Mkt-RF": rng.normal(0.008, 0.04, size=len(months)),
            "SMB": rng.normal(0.002, 0.02, size=len(months)),
            "HML": rng.normal(0.002, 0.02, size=len(months)),
            "RF": np.full(len(months), 0.005),
            "Mom": rng.normal(0.004, 0.03, size=len(months)),
        },
        index=months,
    )
    factors.index.name = "date"
    factors.attrs = {"factor_set": "india", "currency": "INR", "vintage": "2025-12"}

    cal = pd.DatetimeIndex([months[0] - pd.offsets.MonthEnd(1), *months], name="date")
    stock_rets = pd.Series(rng.normal(0.01, 0.05, size=len(months)), index=months)
    subject = subject_from_monthly_returns(stock_rets, label="RELIANCE.NS", currency="INR")
    sample = build_subject_sample(subject, factors)

    gold = _series_from_calendar(cal, seed=202, start=50.0, sd=0.03)
    brent = _series_from_calendar(cal, seed=203, start=70.0, sd=0.06)
    fx = _series_from_calendar(cal, seed=204, start=75.0, sd=0.015)
    gsec = pd.Series(7.0 + rng.normal(0.0, 0.25, size=len(cal)), index=cal, dtype="float64")

    design, fit = run_india_macro(sample, subject.calendar, gold, brent, fx, gsec)
    assert design.frequency == "monthly"
    assert fit.t_df is not None
    assert fit.codes == ("mkt_rf", "gsec", "brent", "gold", "fx")
    assert len(fit.rows) == 5
    assert fit.nobs == pytest.approx(59, abs=1)
