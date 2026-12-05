"""The validation page: its checks (``analytics.validation``), its API and the rows download."""

from __future__ import annotations

import dataclasses
import io
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from factordesk.analytics import validation as v
from factordesk.analytics.regression import (
    EXCESS_COLUMN,
    RETURN_COLUMN,
    RF_COLUMN,
    FloatArray,
    OLSHACFit,
)
from factordesk.api import validation_checks as api_validation
from factordesk.report.schema import ValidationReport
from factordesk.tests.test_api_report import ApiClient, World, make_world, report_of, serve


def _rows(n: int = 1500, seed: int = 7) -> pd.DataFrame:
    """A ``regression_rows`` table with known betas and some autocorrelated noise."""
    rng = np.random.default_rng(seed)
    f = rng.normal(0.0, 0.01, size=(n, 3))
    e = rng.normal(0.0, 0.008, size=n)
    e[1:] += 0.3 * e[:-1]
    rf = np.full(n, 0.0002)
    y = 0.0001 + f @ np.array([1.1, 0.4, -0.3]) + e
    index = pd.bdate_range("2015-01-01", periods=n, name="date")
    return pd.DataFrame(
        {
            RETURN_COLUMN: y + rf,
            RF_COLUMN: rf,
            EXCESS_COLUMN: y,
            "Mkt-RF": f[:, 0],
            "SMB": f[:, 1],
            "HML": f[:, 2],
        },
        index=index,
    )


# ----------------------------------------------------------------------------- pure checks


def test_the_engine_agrees_with_statsmodels_on_the_same_rows() -> None:
    rows = _rows()
    a = v.statsmodels_agreement(rows)
    assert a.agrees and a.n == len(rows)
    assert a.params < 1e-9 and a.std_errors < 1e-9
    small = v.statsmodels_agreement(rows.iloc[:120], small_sample=True)
    assert small.agrees


def test_a_wrong_engine_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    real = v.ols_hac

    def biased(y: FloatArray, factors: FloatArray, **kwargs: Any) -> OLSHACFit:
        fit = real(y, factors, **kwargs)
        return dataclasses.replace(fit, params=fit.params * 1.001)

    monkeypatch.setattr(v, "ols_hac", biased)
    assert not v.statsmodels_agreement(_rows()).agrees


def test_report_agreement_needs_the_same_rows_and_figures() -> None:
    rows = _rows()
    fit = v.ols_hac(rows[EXCESS_COLUMN].to_numpy(), rows[["Mkt-RF", "SMB", "HML"]].to_numpy())
    shown = v.ShownFigures(
        n_obs=len(rows),
        alpha_annual=252 * float(fit.params[0]),
        betas=[float(b) for b in fit.params[1:]],
        r2=fit.rsquared,
    )
    assert v.report_agreement(rows, shown, periods=252).agrees
    assert not v.report_agreement(rows.iloc[1:], shown, periods=252).agrees
    off = v.ShownFigures(shown.n_obs, shown.alpha_annual, [b + 0.01 for b in shown.betas], shown.r2)
    assert not v.report_agreement(rows, off, periods=252).agrees


def test_the_simulation_recovers_planted_values_with_honest_intervals() -> None:
    factors = _rows(n=1200)[["Mkt-RF", "SMB", "HML"]]
    cov = v.coverage_simulation(factors, periods=252, runs=200)
    assert cov.names == ("Alpha", "Mkt-RF", "SMB", "HML")
    assert cov.truth == (v.SIM_ALPHA_ANNUAL, 1.0, 0.3, -0.2)
    assert cov.within_band, cov.coverage
    for truth, est in zip(cov.truth[1:], cov.mean_estimate[1:], strict=True):
        assert est == pytest.approx(truth, abs=0.02)
    # A fixed seed gives the same answer twice
    assert v.coverage_simulation(factors, periods=252, runs=200) == cov


def test_index_sanity_flags_each_expectation() -> None:
    e = v.IndexExpectation(beta_low=0.9, beta_high=1.1, min_r2=0.9, max_abs_alpha=0.02)
    assert v.index_fund_sanity(1.0, 0.95, 0.0, e).passes
    low = v.index_fund_sanity(0.85, 0.95, 0.0, e)
    assert not low.passes and not low.beta_ok and low.r2_ok and low.alpha_ok
    assert not v.index_fund_sanity(1.0, 0.8, 0.0, e).r2_ok
    assert not v.index_fund_sanity(1.0, 0.95, -0.03, e).alpha_ok


# ----------------------------------------------------------------------------- rows download


@pytest.fixture
def world(tmp_path: Path) -> World:
    return make_world(tmp_path)


@pytest.fixture
def client(world: World) -> Iterator[ApiClient]:
    with serve(world.app) as test_client:
        yield test_client


def test_the_rows_download_reproduces_the_report(client: ApiClient) -> None:
    report = report_of(client.get("/api/report/SPY?model=ff5"))
    response = client.get("/api/report/SPY/rows.csv?model=ff5")
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/csv")
    assert 'filename="SPY_us_ff5_rows.csv"' in response.headers["content-disposition"]
    rows = pd.read_csv(io.StringIO(response.text), index_col="date", parse_dates=True)
    names = [f.name for f in report.regression.factors]
    assert list(rows.columns) == [RETURN_COLUMN, RF_COLUMN, EXCESS_COLUMN, *names]
    assert len(rows) == report.data.n_obs
    assert rows.index[0].date() == report.data.actual_start
    assert rows.index[-1].date() == report.data.actual_end
    assert np.allclose(rows[RETURN_COLUMN] - rows[RF_COLUMN], rows[EXCESS_COLUMN], atol=1e-12)
    fit = v.ols_hac(rows[EXCESS_COLUMN].to_numpy(), rows[names].to_numpy())
    betas = [f.beta for f in report.regression.factors]
    assert np.allclose(fit.params[1:], np.asarray(betas, dtype=float), atol=1e-8)
    assert report.regression.alpha_annual == pytest.approx(252 * fit.params[0], abs=1e-7)


def test_the_rows_download_follows_the_range_and_refuses_as_the_report_does(
    client: ApiClient,
) -> None:
    report = report_of(client.get("/api/report/SPY?range=3Y&model=ff5"))
    rows = pd.read_csv(
        io.StringIO(client.get("/api/report/SPY/rows.csv?range=3Y&model=ff5").text),
        index_col="date",
    )
    assert len(rows) == report.data.n_obs
    assert str(rows.index[0]) == report.data.actual_start.isoformat()
    # A model the server cannot fit is refused with the report's own error
    refused = client.get("/api/report/SPY/rows.csv?model=ff6")
    same = client.get("/api/report/SPY?model=ff6")
    assert refused.status_code == same.status_code == 400
    assert refused.json() == same.json()


# ----------------------------------------------------------------------------- the endpoint


def _cases(*cases: api_validation.IndexCase) -> tuple[api_validation.IndexCase, ...]:
    return cases


LOOSE = v.IndexExpectation(beta_low=-10.0, beta_high=10.0, min_r2=0.0, max_abs_alpha=10.0)
GOOD = api_validation.IndexCase(
    ticker="SPY",
    name="test fund",
    factor_set="us",
    factors_label="US factors",
    model="ff5",
    model_label="FF5",
    ccy="USD",
    expect=LOOSE,
    why="A test.",
    preset="FULL",
)


def test_the_validation_endpoint_runs_every_check_and_keeps_the_answer(
    world: World, client: ApiClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api_validation, "CASES", _cases(GOOD))
    first = ValidationReport.model_validate_json(client.get("/api/validation").text)
    by_id = {c.id: c for c in first.checks}
    assert set(by_id) == {"engine-statsmodels", "engine-simulation", "reproduce-SPY", "reality-SPY"}
    assert all(c.status == "pass" for c in first.checks), [(c.id, c.outcome) for c in first.checks]
    assert (first.n_pass, first.n_fail, first.n_unavailable) == (4, 0, 0)
    assert (
        by_id["reproduce-SPY"].rows_path
        == "/api/report/SPY/rows.csv?range=FULL&model=ff5&ccy=USD&factor_set=us"
    )
    assert by_id["reality-SPY"].report_query == "t=SPY&fs=us&range=FULL"
    # The rows path the page links to is a working download
    assert client.get(by_id["reproduce-SPY"].rows_path or "").status_code == 200
    # Kept for the day: the same answer, not a new run
    again = ValidationReport.model_validate_json(client.get("/api/validation").text)
    assert again.generated_at == first.generated_at


def test_a_case_that_cannot_run_is_unavailable_with_its_reason(
    client: ApiClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = dataclasses.replace(GOOD, ticker="QQQ", model="carhart")
    monkeypatch.setattr(api_validation, "CASES", _cases(GOOD, broken))
    report = ValidationReport.model_validate_json(client.get("/api/validation").text)
    by_id = {c.id: c for c in report.checks}
    assert by_id["reproduce-QQQ"].status == "unavailable"
    assert by_id["reality-QQQ"].outcome.startswith("Could not run today: ")
    assert by_id["engine-statsmodels"].status == "pass"  # the case that ran still counts
    assert report.n_unavailable == 2


def test_an_index_outside_its_expectation_fails(
    client: ApiClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    strict = dataclasses.replace(GOOD, expect=v.IndexExpectation(5.0, 6.0, 0.999, 0.0))
    monkeypatch.setattr(api_validation, "CASES", _cases(strict))
    report = ValidationReport.model_validate_json(client.get("/api/validation").text)
    reality = next(c for c in report.checks if c.id == "reality-SPY")
    assert reality.status == "fail"
    assert [r.ok for r in reality.rows[:3]] == [False, False, False]


def test_the_shipped_cases_are_broad_indices_with_stated_reasons() -> None:
    tickers = [c.ticker for c in api_validation.CASES]
    assert tickers == ["^CRSLDX", "SPY"]
    india = api_validation.CASES[0]
    assert india.factor_set == "india" and india.model == "carhart" and india.ccy == "INR"
    assert india.rows_path.startswith("/api/report/%5ECRSLDX/rows.csv?")
    assert "NIFTYBEES" in india.why  # the page says why a Nifty 50 fund is not the test


def test_the_rows_download_uses_unix_line_endings_on_every_host(client: ApiClient) -> None:
    body = client.get("/api/report/SPY/rows.csv?model=ff5").content
    assert b"\r\n" not in body and body.count(b"\n") > 100
