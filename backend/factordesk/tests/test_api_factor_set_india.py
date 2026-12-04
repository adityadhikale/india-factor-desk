"""India factor set over the pipeline, API and CLI (Phase 4).

Offline. Uses a synthetic 4-factor DGP (Mkt-RF, SMB, HML, Mom, RF) in INR so Carhart betas,
alpha-strip rows, section gating (US-only sections hidden), 400 on invalid models, 503 on
loader failure, INR default / USD conversion, cache separation, uploads, portfolios, streams and
CLI flags are all verified deterministically.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from factordesk import cli
from factordesk.api.main import create_app
from factordesk.data import rates
from factordesk.data.factors import FactorDownloadError
from factordesk.data.iima import INDEX_URL
from factordesk.data.prices import PriceHistory, Security
from factordesk.report.schema import SCHEMA_VERSION, FactorReport
from factordesk.tests.test_api_factor_set import europe_of
from factordesk.tests.test_api_report import (
    ApiClient,
    World,
    _no_network,  # noqa: F401  # pyright: ignore[reportUnusedImport, reportPrivateUsage]
    assert_api_error,
    make_world,
    serve,
)
from factordesk.tests.test_currency_view import FAKE, with_sources
from factordesk.tests.test_ff6_report import with_mom

IN_DOWNLOADED = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
INDIA_BETA = np.array([1.05, 0.35, -0.25, 0.20])


def _beta(report: FactorReport, name: str) -> float:
    beta = next(f for f in report.regression.factors if f.name == name).beta
    assert beta is not None
    return beta


def india_of(us: pd.DataFrame) -> pd.DataFrame:
    """Build an India-shaped (FF3 + Mom + RF, INR) frame on the test calendar."""
    base = with_mom(us.drop(columns=["Mom"], errors="ignore"), seed=211)
    out = base.loc[:, ["Mkt-RF", "SMB", "HML", "RF", "Mom"]].copy()
    out.attrs = {
        "factor_set": "india",
        "currency": "INR",
        "vintage": "2025-12",
        "source_url": INDEX_URL,
        "downloaded_at": IN_DOWNLOADED.isoformat(),
    }
    return out


def _india_price_history(factors: pd.DataFrame, ticker: str = "RELIANCE.NS") -> PriceHistory:
    rng = np.random.default_rng(77)
    dates = pd.DatetimeIndex(factors.index)
    origin = dates[0] - pd.offsets.BDay(1)
    calendar = pd.DatetimeIndex([origin, *dates], name="date")
    f_mat = factors.loc[:, ["Mkt-RF", "SMB", "HML", "Mom"]].to_numpy(dtype=np.float64)
    rf = factors["RF"].to_numpy(dtype=np.float64)
    eps = rng.normal(0.0, 0.004, size=len(dates))
    rets = rf + 0.0001 + f_mat @ INDIA_BETA + eps
    levels = 100.0 * np.concatenate([[1.0], np.cumprod(1.0 + rets)])
    frame = pd.DataFrame(
        {
            "close": levels,
            "adj_close": levels,
            "dividends": 0.0,
            "splits": 0.0,
            "volume": 1_000_000.0,
        },
        index=calendar,
    )
    return PriceHistory(ticker=ticker, frame=frame, fetched_at=IN_DOWNLOADED, source="synthetic")


class _MultiTickerProvider:
    def __init__(self, histories: dict[str, PriceHistory], securities: dict[str, Security]) -> None:
        self.histories = histories
        self.securities = securities

    def fetch(self, ticker: str) -> PriceHistory:
        h = self.histories[ticker]
        return PriceHistory(
            ticker=ticker, frame=h.frame.copy(), fetched_at=h.fetched_at, source=h.source
        )

    def fetch_security(self, ticker: str) -> Security | None:
        return self.securities.get(ticker)


class FakeIndia:
    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame
        self.calls = 0
        self.error: Exception | None = None

    def load(self, now: datetime) -> pd.DataFrame:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.frame


@pytest.fixture
def in_world(tmp_path: Path) -> tuple[World, FakeIndia, _MultiTickerProvider]:
    world = make_world(tmp_path)
    india_frame = india_of(world.factors.frame)
    fake_in = FakeIndia(india_frame)
    us = with_mom(world.factors.frame, 91)
    eu = europe_of(world.factors.frame)

    reliance = _india_price_history(india_frame, "RELIANCE.NS")
    provider = _MultiTickerProvider(
        histories={"SPY": world.history, "RELIANCE.NS": reliance},
        securities={
            "RELIANCE.NS": Security(name="Reliance Industries", currency="INR", exchange="NSI"),
            "SPY": Security(name="SPDR S&P 500", currency="USD", exchange="PCX"),
        },
    )

    def load_us(_now: datetime) -> pd.DataFrame:
        return us

    def load_eu(_now: datetime) -> pd.DataFrame:
        return eu

    deps = dataclasses.replace(
        world.service.deps,
        price_provider=provider,
        load_ff6=load_us,
        load_set_frame={"europe": load_eu, "india": fake_in.load},
    )
    app = create_app(deps)
    return (
        dataclasses.replace(world, app=app, service=app.state.report_service),
        fake_in,
        provider,
    )


@pytest.fixture
def client(in_world: tuple[World, FakeIndia, _MultiTickerProvider]) -> Iterator[ApiClient]:
    with serve(in_world[0].app) as test_client:
        yield test_client


def test_india_report_shape_carhart_betas_alpha_strip_and_hidden_us_sections(
    client: ApiClient, in_world: tuple[World, FakeIndia, _MultiTickerProvider]
) -> None:
    _, fake_in, _ = in_world
    res = client.get("/api/report/RELIANCE.NS?factor_set=india")
    assert res.status_code == 200, res.text
    rep = FactorReport.model_validate_json(res.text)
    assert rep.schema_version == SCHEMA_VERSION == "5"
    assert rep.factor_set == "india"
    assert rep.model == "carhart"
    assert rep.currency is not None
    assert rep.currency.reference == "INR"
    assert rep.currency.fx_source is None
    assert str(rep.data.factors_source_url) == INDEX_URL

    names = [f.name for f in rep.regression.factors]
    assert names == ["Mkt-RF", "SMB", "HML", "Mom"]
    assert _beta(rep, "Mkt-RF") == pytest.approx(INDIA_BETA[0], abs=0.05)
    assert _beta(rep, "SMB") == pytest.approx(INDIA_BETA[1], abs=0.05)
    assert _beta(rep, "HML") == pytest.approx(INDIA_BETA[2], abs=0.05)
    assert _beta(rep, "Mom") == pytest.approx(INDIA_BETA[3], abs=0.05)

    assert rep.alpha_strip is not None
    assert [r.model for r in rep.alpha_strip.rows] == ["capm", "ff3", "carhart"]

    assert rep.performance is not None
    assert rep.tail_risk is not None
    assert rep.shrunk_betas is None
    assert rep.world_beta is None
    assert rep.macro is None
    assert rep.energy is None
    assert fake_in.calls == 1


def test_india_ff3_builds_kalman_and_residual(client: ApiClient) -> None:
    res = client.get("/api/report/RELIANCE.NS?factor_set=india&model=ff3")
    assert res.status_code == 200, res.text
    rep = FactorReport.model_validate_json(res.text)
    assert rep.factor_set == "india"
    assert rep.model is None
    assert [f.name for f in rep.regression.factors] == ["Mkt-RF", "SMB", "HML"]
    assert rep.kalman_betas is not None
    assert rep.residual is not None
    assert rep.shrunk_betas is None


def test_india_rejects_ff5_and_ff6_with_400(client: ApiClient) -> None:
    for bad_model in ("ff5", "ff6"):
        err = assert_api_error(
            client.get(f"/api/report/RELIANCE.NS?factor_set=india&model={bad_model}"),
            400,
            "bad_request",
        )
        assert bad_model in err.message


def test_india_loader_failure_returns_503(
    client: ApiClient, in_world: tuple[World, FakeIndia, _MultiTickerProvider]
) -> None:
    _, fake_in, _ = in_world
    fake_in.error = FactorDownloadError("IIMA unreachable")
    assert_api_error(
        client.get("/api/report/RELIANCE.NS?factor_set=india"),
        503,
        "network",
    )


def _inr_eur_level(ccy: str, dates: pd.DatetimeIndex) -> pd.Series:
    days = np.asarray(dates.to_numpy().astype("datetime64[D]").astype(np.int64), dtype=float)
    level = {
        "EUR": np.ones(len(days)),
        "USD": 0.9 + 0.05 * np.sin(days / 50.0),
        "INR": 0.011 + 0.0005 * np.cos(days / 60.0),
    }[ccy]
    return pd.Series(level, index=dates)


def _fx_prices(ccy: str, ref: str, dates: pd.DatetimeIndex) -> Any:
    from factordesk.data import fx

    if ccy == ref:
        return fx.FxResult(pd.Series(1.0, index=dates, name="fx"))
    price = (_inr_eur_level(ccy, dates) / _inr_eur_level(ref, dates)).rename("fx")
    return fx.FxResult(price, None, fx.SOURCE_ECB)


def _fx_returns(ccy: str, ref: str, dates: pd.DatetimeIndex) -> Any:
    from factordesk.data import fx

    if ccy == ref:
        return fx.FxResult(pd.Series(0.0, index=dates[1:], name="fx"))
    p = _inr_eur_level(ccy, dates) / _inr_eur_level(ref, dates)
    ret = (p.iloc[1:].to_numpy() / p.iloc[:-1].to_numpy()) - 1.0
    return fx.FxResult(pd.Series(ret, index=dates[1:], name="fx"), None, fx.SOURCE_ECB)


def test_india_usd_view_converts_and_caches_separately(
    in_world: tuple[World, FakeIndia, _MultiTickerProvider],
) -> None:
    world, fake_in, _ = in_world
    sources = dataclasses.replace(
        FAKE,
        fx_prices=_fx_prices,
        fx_returns=_fx_returns,
        usd_rate=lambda: rates.RateResult(
            pd.Series(0.0001, index=fake_in.frame.index, name="RF"), None, "French"
        ),
        inr_rate=lambda: rates.RateResult(fake_in.frame["RF"], None, "IIMA"),
    )
    with_sources(cast(Any, world), sources)
    with serve(world.app) as client:
        r_inr = FactorReport.model_validate_json(
            client.get("/api/report/RELIANCE.NS?factor_set=india").text
        )
        r_usd = FactorReport.model_validate_json(
            client.get("/api/report/RELIANCE.NS?factor_set=india&ccy=USD").text
        )
        r_us = FactorReport.model_validate_json(client.get("/api/report/SPY").text)
    assert r_inr.currency is not None and r_inr.currency.reference == "INR"
    assert r_inr.currency.fx_source is None
    assert r_usd.currency is not None and r_usd.currency.reference == "USD"
    assert r_us.factor_set is None and r_us.model is None


def _india_sources(fake_in: FakeIndia) -> Any:
    return dataclasses.replace(
        FAKE,
        fx_prices=_fx_prices,
        fx_returns=_fx_returns,
        usd_rate=lambda: rates.RateResult(
            pd.Series(0.0001, index=fake_in.frame.index, name="RF"), None, "French"
        ),
        inr_rate=lambda: rates.RateResult(fake_in.frame["RF"], None, "IIMA"),
    )


def _india_tree(reference_currency: str) -> dict[str, Any]:
    """RELIANCE 70%, INR Cash 20% (the IIMA T-bill rate), USD Cash 5%, 5% left unallocated."""

    def line(i: int, library_id: str, item: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": f"s{i}",
            "kind": "group",
            "label": f"Line {i}",
            "library_id": library_id,
            "children": [item],
        }

    reliance = {
        "id": "h0",
        "kind": "holding",
        "ticker": "RELIANCE.NS",
        "label": "Reliance",
        "weight": 0.7,
    }
    inr_cash = {"id": "h1", "kind": "cash", "ticker": None, "label": "INR Cash", "weight": 0.2}
    usd_cash = {"id": "h2", "kind": "cash", "ticker": None, "label": "USD Cash", "weight": 0.05}
    return {
        "version": 1,
        "name": "India mix",
        "cost_bps": 0.0,
        "reference_currency": reference_currency,
        "factor_set": "india",
        "root": {
            "id": "root",
            "kind": "group",
            "label": "Portfolio",
            "children": [
                {
                    "id": "ac0",
                    "kind": "group",
                    "label": "Mixed",
                    "children": [
                        line(0, "eq_india_large", reliance),
                        line(1, "cash_inr", inr_cash),
                        line(2, "cash_usd", usd_cash),
                    ],
                },
            ],
        },
    }


def test_an_inr_portfolio_is_in_rupees_and_inr_cash_earns_the_iima_rate(
    in_world: tuple[World, FakeIndia, _MultiTickerProvider],
) -> None:
    # Review WP3: the portfolio was always built and labelled in USD, and INR cash was an ETF
    # (LIQUIDBEES) that earned well below the T-bill rate.
    world, fake_in, _ = in_world
    with_sources(cast(Any, world), _india_sources(fake_in))
    with serve(world.app) as client:
        response = cast(Any, client).post("/api/report/portfolio", json=_india_tree("INR"))
    assert response.status_code == 200, response.text
    report = FactorReport.model_validate_json(response.text)
    assert report.model == "carhart"  # the India default, with no model asked for
    assert report.currency is not None and report.currency.reference == "INR"
    assert report.subject is not None and report.subject.currency == "INR"
    backtest = report.portfolio_backtest
    assert backtest is not None and backtest.unallocated_currency == "INR"
    holdings = report.holdings
    assert holdings is not None
    cash_rows = {r.label: r.target_weight for r in holdings.rows if r.kind == "cash"}
    # INR cash joins the rupee cash leaf with the unallocated 5%; USD cash is held apart
    assert cash_rows == pytest.approx({"USD cash (converted to INR)": 0.05, "INR cash": 0.25})


def test_a_portfolio_can_hold_an_amfi_fund(
    in_world: tuple[World, FakeIndia, _MultiTickerProvider], tmp_path: Path
) -> None:
    # WP8: an MF:<scheme code> holding takes its NAV from AMFI, not Yahoo.
    from factordesk.data.amfi import (
        MFAPI_NAV_URL_TEMPLATE,
        NAV_ALL_URL,
        AmfiFundHistory,
        load_fund_nav,
    )
    from factordesk.tests.fixtures.amfi_excerpt import NAV_ALL_EXCERPT, make_mfapi_json

    world, fake_in, _ = in_world
    with_sources(cast(Any, world), _india_sources(fake_in))
    dates = pd.DatetimeIndex(fake_in.frame.index)
    rng = np.random.default_rng(7)
    navs = (100.0 * np.cumprod(1.0 + rng.normal(0.0004, 0.009, len(dates)))).tolist()
    payloads = {
        NAV_ALL_URL: NAV_ALL_EXCERPT.encode("utf-8"),
        MFAPI_NAV_URL_TEMPLATE.format(scheme_code="120505"): make_mfapi_json(dates, navs),
    }
    asked: list[str] = []

    def load_fund(code: str, now: datetime) -> AmfiFundHistory:
        asked.append(code)
        return load_fund_nav(code, data_dir=tmp_path, now=now, fetch=lambda u: payloads[u])

    object.__setattr__(world.app.state.report_service.deps, "load_fund", load_fund)
    tree = _india_tree("INR")
    group = tree["root"]["children"][0]["children"][0]
    group["children"][0] = {
        "id": "h0",
        "kind": "holding",
        "ticker": "MF:120505",
        "label": "Axis Midcap",
        "weight": 0.7,
    }
    with serve(world.app) as client:
        response = cast(Any, client).post("/api/report/portfolio", json=tree)
        bad = cast(Any, client).post(
            "/api/report/portfolio",
            json=_with_ticker(tree, "MF:12"),
        )
    assert response.status_code == 200, response.text
    assert asked and set(asked) == {"120505"}
    report = FactorReport.model_validate_json(response.text)
    assert report.currency is not None and report.currency.reference == "INR"
    holdings = report.holdings
    assert holdings is not None
    assert any(r.ticker == "MF:120505" for r in holdings.rows)
    assert bad.status_code == 422


def _with_ticker(tree: dict[str, Any], ticker: str) -> dict[str, Any]:
    """A copy of an ``_india_tree`` with its first holding's ticker replaced."""
    import copy

    out = copy.deepcopy(tree)
    out["root"]["children"][0]["children"][0]["children"][0]["ticker"] = ticker
    return out


def test_inr_cash_outside_the_inr_view_is_converted(
    in_world: tuple[World, FakeIndia, _MultiTickerProvider],
) -> None:
    world, fake_in, _ = in_world
    with_sources(cast(Any, world), _india_sources(fake_in))
    with serve(world.app) as client:
        response = cast(Any, client).post("/api/report/portfolio", json=_india_tree("USD"))
    assert response.status_code == 200, response.text
    report = FactorReport.model_validate_json(response.text)
    holdings = report.holdings
    assert holdings is not None
    cash_rows = {r.label: r.target_weight for r in holdings.rows if r.kind == "cash"}
    assert cash_rows == pytest.approx({"INR cash (converted to USD)": 0.2, "USD cash": 0.1})


def test_inr_cash_compounds_the_iima_rate_over_a_gap() -> None:
    days = pd.bdate_range("2026-01-05", periods=5, name="date")
    daily = pd.Series(0.0002, index=days)
    calendar = days[[0, 2, 3, 4]]  # the second day is a holiday on the exchange
    out = rates.compounded_returns(daily, calendar)
    assert out.iloc[0] == pytest.approx(1.0002**2 - 1.0)  # both days' interest, once each
    assert out.iloc[1:].tolist() == pytest.approx([0.0002, 0.0002])


def test_india_stream_endpoint(client: ApiClient) -> None:
    res = client.get("/api/report/RELIANCE.NS/stream?factor_set=india")
    assert res.status_code == 200
    assert '"factor_set":"india"' in res.text


def test_india_cli_report(
    in_world: tuple[World, FakeIndia, _MultiTickerProvider], tmp_path: Path
) -> None:
    _, fake_in, provider = in_world
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    code = cli.main(
        [
            "report",
            "RELIANCE.NS",
            "--factor-set",
            "india",
            "--model",
            "carhart",
            "--ccy",
            "INR",
            "--json",
            "--out",
            str(out_dir),
        ],
        price_provider=provider,
        factors=fake_in.frame,
        now=IN_DOWNLOADED,
    )
    assert code == 0
    rep = FactorReport.model_validate_json((out_dir / "RELIANCE.NS_report.json").read_text())
    assert rep.factor_set == "india"
    assert rep.model == "carhart"
    assert rep.shrunk_betas is None
