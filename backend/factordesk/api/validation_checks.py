"""The checks of the public validation page, run live through the report service (statsmodels).

The checks run on two broad market indices, one per market, through the same service as any
report, so they test what users see: the prices, the conversion, the factor files and the
regression. The answer is kept until the next UTC day; an answer with a check that could not
run (a data source down, say) is kept for ``RETRY_MINUTES`` only, so it is soon tried again.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from urllib.parse import quote, urlencode

import pandas as pd

from factordesk.analytics.validation import (
    AGREEMENT_REL_TOL,
    COVERAGE_BAND,
    COVERAGE_TARGET,
    SIM_NOISE_ANNUAL,
    SIM_RUNS,
    IndexExpectation,
    ShownFigures,
    coverage_simulation,
    factor_columns,
    index_fund_sanity,
    report_agreement,
    statsmodels_agreement,
)
from factordesk.api.errors import to_api_exception
from factordesk.api.routes_factors import package_version
from factordesk.api.service import ReportService
from factordesk.data.french import FactorSet
from factordesk.report.schema import (
    FactorModel,
    FactorReport,
    RangePreset,
    ReferenceCurrency,
    ValidationCheck,
    ValidationReport,
    ValidationRow,
    ValidationStatus,
)

logger = logging.getLogger(__name__)

RETRY_MINUTES = 10
"""How long an answer with an unavailable check is kept before the checks run again."""
DAILY = 252
"""Daily observations a year (the index cases are daily reports)."""
MARKET = "Mkt-RF"


@dataclass(frozen=True)
class IndexCase:
    """A broad market index (or index fund) the checks run on, with what it implies."""

    ticker: str
    name: str
    factor_set: FactorSet
    factors_label: str
    model: FactorModel
    model_label: str
    ccy: ReferenceCurrency
    expect: IndexExpectation
    why: str
    preset: RangePreset = "10Y"

    @property
    def subject(self) -> str:
        return (
            f"{self.ticker} ({self.name}), {self.factors_label}, {self.model_label}, last 10 "
            f"years, in {self.ccy}"
        )

    @property
    def report_query(self) -> str:
        return urlencode({"t": self.ticker, "fs": self.factor_set, "range": self.preset})

    @property
    def rows_path(self) -> str:
        query = urlencode(
            {
                "range": self.preset,
                "model": self.model,
                "ccy": self.ccy,
                "factor_set": self.factor_set,
            }
        )
        return f"/api/report/{quote(self.ticker, safe='')}/rows.csv?{query}"


CASES: tuple[IndexCase, ...] = (
    IndexCase(
        ticker="^CRSLDX",
        name="Nifty 500 index",
        factor_set="india",
        factors_label="IIM Ahmedabad Indian factors",
        model="carhart",
        model_label="Carhart four-factor model",
        ccy="INR",
        expect=IndexExpectation(beta_low=0.9, beta_high=1.1, min_r2=0.9, max_abs_alpha=0.02),
        why=(
            "The Nifty 500 holds the 500 largest listed Indian companies, most of the market's "
            "value, so it should move almost one for one with IIMA's market factor. It is a "
            "price index (dividends are not added back), so its alpha should be slightly "
            "negative, by about the market's dividend yield. A Nifty 50 fund such as "
            "NIFTYBEES.NS is not the right test: IIMA's market factor includes mid and small "
            "caps, and on the same ten years the Nifty 50 explains only about 83% of its daily "
            "movement."
        ),
    ),
    IndexCase(
        ticker="SPY",
        name="SPDR S&P 500 ETF Trust",
        factor_set="us",
        factors_label="Kenneth R. French US factors",
        model="ff5",
        model_label="Fama-French five-factor model",
        ccy="USD",
        expect=IndexExpectation(beta_low=0.95, beta_high=1.05, min_r2=0.97, max_abs_alpha=0.01),
        why=(
            "SPY is a fund that holds the 500 largest US companies, most of the value of the US "
            "market that the French market factor measures, with dividends paid out, so its beta "
            "should be very close to 1 and its alpha close to 0 after a fee of 0.09% a year."
        ),
    ),
)


def _rel(x: float) -> str:
    return "0" if x == 0 else f"{x:.1e}"


def _beta(x: float) -> str:
    return f"{x:+.3f}"


def _pct(x: float) -> str:
    return f"{x * 100:+.2f}%"


def _r2(x: float) -> str:
    return f"{x:.3f}"


@dataclass
class _CaseRun:
    case: IndexCase
    report: FactorReport | None = None
    rows: pd.DataFrame | None = None
    error: str | None = None


def _unavailable(
    id_: str, group: str, title: str, question: str, reason: str, case: IndexCase | None
) -> ValidationCheck:
    return ValidationCheck(
        id=id_,
        group=group,  # pyright: ignore[reportArgumentType]
        title=title,
        question=question,
        status="unavailable",
        outcome=f"Could not run today: {reason}",
        subject=None if case is None else case.subject,
        rows=[],
        detail=None,
        report_query=None if case is None else case.report_query,
        rows_path=None,
    )


def _status(ok: bool) -> ValidationStatus:
    return "pass" if ok else "fail"


def _shown(report: FactorReport) -> ShownFigures | None:
    reg = report.regression
    betas = [f.beta for f in reg.factors]
    if reg.alpha_annual is None or reg.r2 is None or any(b is None for b in betas):
        return None
    return ShownFigures(
        n_obs=report.data.n_obs,
        alpha_annual=reg.alpha_annual,
        betas=[b for b in betas if b is not None],
        r2=reg.r2,
    )


ENGINE_TITLE = "Same answer as statsmodels"
ENGINE_QUESTION = (
    "Does our regression code give the same numbers as statsmodels, the standard statistics "
    "library, on the same data?"
)


def engine_check(runs: list[_CaseRun]) -> ValidationCheck:
    """``statsmodels_agreement`` on the rows of every case that has them."""
    done = [r for r in runs if r.rows is not None]
    if not done:
        reason = next((r.error for r in runs if r.error), "no rows were available.")
        return _unavailable(
            "engine-statsmodels", "engine", ENGINE_TITLE, ENGINE_QUESTION, reason, None
        )
    rows: list[ValidationRow] = []
    ok_all = True
    for run in done:
        assert run.rows is not None
        a = statsmodels_agreement(run.rows)
        ok_all &= a.agrees
        tol = f"below {AGREEMENT_REL_TOL:.0e}"
        rows += [
            ValidationRow(
                label=f"{run.case.ticker}: largest difference in a coefficient (relative)",
                expected=tol,
                actual=_rel(a.params),
                ok=a.params <= AGREEMENT_REL_TOL,
            ),
            ValidationRow(
                label=f"{run.case.ticker}: largest difference in a standard error (relative)",
                expected=tol,
                actual=_rel(a.std_errors),
                ok=a.std_errors <= AGREEMENT_REL_TOL,
            ),
            ValidationRow(
                label=f"{run.case.ticker}: difference in R²",
                expected="below 1e-09",
                actual=_rel(a.r2),
                ok=a.r2 <= 1e-9,
            ),
        ]
    names = " and ".join(r.case.ticker for r in done)
    return ValidationCheck(
        id="engine-statsmodels",
        group="engine",
        title=ENGINE_TITLE,
        question=ENGINE_QUESTION,
        status=_status(ok_all),
        outcome=(
            f"On today's data for {names}, both give the same alpha, betas, Newey-West standard "
            "errors and R²."
            if ok_all
            else f"On today's data for {names}, the two disagree beyond rounding."
        ),
        subject="; ".join(r.case.subject for r in done),
        rows=rows,
        detail=(
            "Our code solves the least-squares problem with its own linear algebra (a QR "
            "decomposition) and computes the Newey-West covariance itself. statsmodels is an "
            "independent, widely used implementation. Both fit the exact rows of the report, "
            "with the same lag length, and every coefficient and standard error must agree to "
            f"{AGREEMENT_REL_TOL:.0e} of its size."
        ),
        report_query=done[0].case.report_query,
        rows_path=done[0].case.rows_path,
    )


SIM_TITLE = "Known answers are recovered"
SIM_QUESTION = (
    "When we build returns with betas and alpha chosen in advance, does the tool find them, and "
    "are its 95% ranges right 95% of the time?"
)


def simulation_check(runs: list[_CaseRun]) -> ValidationCheck:
    """``coverage_simulation`` on the factor rows of the first case that has rows."""
    run = next((r for r in runs if r.rows is not None), None)
    if run is None or run.rows is None:
        reason = next((r.error for r in runs if r.error), "no factor rows were available.")
        return _unavailable("engine-simulation", "engine", SIM_TITLE, SIM_QUESTION, reason, None)
    cov = coverage_simulation(run.rows[factor_columns(run.rows)], periods=DAILY)
    rows = [
        ValidationRow(
            label=f"{name}: average estimate",
            expected=_pct(truth) if name == "Alpha" else _beta(truth),
            actual=_pct(est) if name == "Alpha" else _beta(est),
            ok=None,
        )
        for name, truth, est in zip(cov.names, cov.truth, cov.mean_estimate, strict=True)
    ]
    rows += [
        ValidationRow(
            label=f"{name}: 95% range contained the true value",
            expected=f"about {COVERAGE_TARGET:.0%}",
            actual=f"{share:.1%}",
            ok=None,
        )
        for name, share in zip(cov.names, cov.coverage, strict=True)
    ]
    low, high = COVERAGE_BAND
    rows.append(
        ValidationRow(
            label="All ranges together",
            expected=f"{low:.0%} to {high:.0%}",
            actual=f"{cov.pooled:.1%}",
            ok=cov.within_band,
        )
    )
    return ValidationCheck(
        id="engine-simulation",
        group="engine",
        title=SIM_TITLE,
        question=SIM_QUESTION,
        status=_status(cov.within_band),
        outcome=(
            f"In {cov.runs} simulated funds, the 95% ranges contained the true value "
            f"{cov.pooled:.1%} of the time."
        ),
        subject=f"The factor rows of {run.case.subject}",
        rows=rows,
        detail=(
            f"Each of {SIM_RUNS} runs takes the real daily factor returns, builds a fund return "
            "from betas and an alpha we chose, adds random noise of "
            f"{SIM_NOISE_ANNUAL:.0%} a year, and fits the model as a report would. If the "
            "method is right, the estimates average out at the true values and each 95% range "
            "misses the truth about 1 time in 20. The random draws use a fixed seed, so the "
            "result can be reproduced."
        ),
        report_query=None,
        rows_path=run.case.rows_path,
    )


def reproduce_check(run: _CaseRun) -> ValidationCheck:
    """``report_agreement``: the report's figures against a fresh fit of its rows."""
    case = run.case
    title = f"{case.ticker}: the report matches its downloadable rows"
    question = (
        "Do the betas, alpha and R² on the report come exactly from the rows anyone can "
        "download and refit?"
    )
    id_ = f"reproduce-{case.ticker}"
    if run.report is None or run.rows is None:
        return _unavailable(id_, "reproduce", title, question, run.error or "no report.", case)
    shown = _shown(run.report)
    if shown is None:
        return _unavailable(
            id_, "reproduce", title, question, "the report shows no regression figures.", case
        )
    a = report_agreement(run.rows, shown, periods=DAILY)
    rows = [
        ValidationRow(
            label="Rows in the report and in the file",
            expected=f"{a.shown_n:,}",
            actual=f"{a.rows_n:,}",
            ok=a.rows_n == a.shown_n,
        ),
        ValidationRow(
            label="Largest difference in a beta",
            expected="below 1e-09",
            actual=_rel(a.betas),
            ok=a.betas <= 1e-9,
        ),
        ValidationRow(
            label="Difference in alpha a year",
            expected="below 1e-09",
            actual=_rel(a.alpha),
            ok=a.alpha <= 1e-9,
        ),
        ValidationRow(
            label="Difference in R²",
            expected="below 1e-09",
            actual=_rel(a.r2),
            ok=a.r2 <= 1e-9,
        ),
    ]
    return ValidationCheck(
        id=id_,
        group="reproduce",
        title=title,
        question=question,
        status=_status(a.agrees),
        outcome=(
            f"Refitting the {a.rows_n:,} downloadable rows gives exactly the report's figures."
            if a.agrees
            else "Refitting the downloadable rows does not give the report's figures."
        ),
        subject=case.subject,
        rows=rows,
        detail=(
            "Every report can be downloaded as a CSV of the rows its regression used: the "
            "date, the return, the risk-free rate, the excess return and each factor. Regress "
            "the excess return on the factor columns, with an intercept, in Excel (LINEST), "
            "Python or R: the slopes are the betas and 252 times the intercept is the alpha a "
            "year."
        ),
        report_query=case.report_query,
        rows_path=case.rows_path,
    )


def reality_check(run: _CaseRun) -> ValidationCheck:
    """``index_fund_sanity``: an index ETF must look like the market it tracks."""
    case = run.case
    e = case.expect
    title = f"{case.ticker}: a broad index looks like the market"
    question = (
        f"Does the {case.name} come out as the whole market should: market beta near 1, alpha "
        "near 0 and most of its movement explained?"
    )
    id_ = f"reality-{case.ticker}"
    if run.report is None:
        return _unavailable(id_, "reality", title, question, run.error or "no report.", case)
    reg = run.report.regression
    market = next((f.beta for f in reg.factors if f.name == MARKET), None)
    if market is None or reg.r2 is None or reg.alpha_annual is None:
        return _unavailable(
            id_, "reality", title, question, "the report shows no market beta.", case
        )
    s = index_fund_sanity(market, reg.r2, reg.alpha_annual, e)
    rows = [
        ValidationRow(
            label="Market beta",
            expected=f"{e.beta_low:.2f} to {e.beta_high:.2f}",
            actual=_beta(s.market_beta),
            ok=s.beta_ok,
        ),
        ValidationRow(
            label="R² (share of daily movement explained)",
            expected=f"at least {e.min_r2:.2f}",
            actual=_r2(s.r2),
            ok=s.r2_ok,
        ),
        ValidationRow(
            label="Alpha a year",
            expected=f"within ±{e.max_abs_alpha:.0%}",
            actual=_pct(s.alpha_annual),
            ok=s.alpha_ok,
        ),
    ]
    rows += [
        ValidationRow(label=f"{f.name} beta", expected="shown only", actual=_beta(f.beta), ok=None)
        for f in reg.factors
        if f.name != MARKET and f.beta is not None
    ]
    data = run.report.data
    return ValidationCheck(
        id=id_,
        group="reality",
        title=title,
        question=question,
        status=_status(s.passes),
        outcome=(
            f"Market beta {_beta(s.market_beta)}, alpha {_pct(s.alpha_annual)} a year, R² "
            f"{_r2(s.r2)}: as expected of the broad market."
            if s.passes
            else f"Market beta {_beta(s.market_beta)}, alpha {_pct(s.alpha_annual)} a year, R² "
            f"{_r2(s.r2)}: outside what the broad market should show."
        ),
        subject=case.subject,
        rows=rows,
        detail=(
            f"{case.why} The report covers {data.actual_start:%d %b %Y} to "
            f"{data.actual_end:%d %b %Y} ({data.n_obs:,} days); the factor data ends on "
            f"{data.factors_last_date:%d %b %Y}."
        ),
        report_query=case.report_query,
        rows_path=case.rows_path,
    )


class ValidationService:
    """Runs the checks through a ``ReportService`` and keeps the answer (see module docstring)."""

    def __init__(self, reports: ReportService) -> None:
        self.reports = reports
        self._lock = asyncio.Lock()
        self._kept: tuple[ValidationReport, datetime] | None = None

    async def report(self) -> ValidationReport:
        async with self._lock:
            now = self.reports.now()
            if self._kept is not None and now < self._kept[1]:
                return self._kept[0]
            answer = await self._run(now)
            if answer.n_unavailable:
                until = now + timedelta(minutes=RETRY_MINUTES)
            else:
                until = datetime.combine(
                    now.date() + timedelta(days=1), datetime.min.time(), tzinfo=now.tzinfo
                )
            self._kept = (answer, until)
            return answer

    async def _case(self, case: IndexCase) -> _CaseRun:
        run = _CaseRun(case)
        args = (case.ticker, case.preset, None, None, case.model, case.ccy, case.factor_set)
        try:
            run.report = await self.reports.report(*args)
            run.rows = await self.reports.regression_rows(*args)
        except Exception as exc:  # each check says why it could not run; the page stays up
            run.error = to_api_exception(exc, case.ticker).message
            logger.info("Validation case %s could not run: %s", case.ticker, run.error)
        return run

    async def _run(self, now: datetime) -> ValidationReport:
        runs = [await self._case(case) for case in CASES]
        run = self.reports.runtime.run
        checks = [
            await run(engine_check, runs),
            await run(simulation_check, runs),
            *[reproduce_check(r) for r in runs],
            *[reality_check(r) for r in runs],
        ]
        return ValidationReport(
            generated_at=now,
            version=package_version(),
            checks=checks,
            n_pass=sum(c.status == "pass" for c in checks),
            n_fail=sum(c.status == "fail" for c in checks),
            n_unavailable=sum(c.status == "unavailable" for c in checks),
        )
