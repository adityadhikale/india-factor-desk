"""The checks behind the public validation page: is the arithmetic right, and does it fit reality?

Three kinds of evidence, each against something independent of this code base:

* ``statsmodels_agreement``: the report's regression engine (``analytics.regression.ols_hac``,
  plain linear algebra) and the statsmodels library fit the same rows; their coefficients,
  standard errors and R² must agree to rounding.
* ``report_agreement``: the figures a report shows equal a fresh fit on the rows it can be
  downloaded with, so anyone can reproduce them in a spreadsheet or another program.
* ``coverage_simulation``: returns built from real factor rows with betas and alpha chosen in
  advance; the 95% intervals must contain the true values about 95% of the time.

``index_fund_sanity`` adds a check against the market itself: an index ETF must look like the
market (beta near 1, alpha near 0, most of the variance explained).

Pure: no I/O and no clock. The simulation's randomness comes from a fixed seed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm  # pyright: ignore[reportMissingTypeStubs]
from numpy.typing import NDArray

from factordesk.analytics.regression import (
    EXCESS_COLUMN,
    RETURN_COLUMN,
    RF_COLUMN,
    hac_lags,
    ols_hac,
)

FloatArray = NDArray[np.float64]

_sm: Any = sm

AGREEMENT_REL_TOL = 1e-6
"""Largest relative difference between two fits of the same rows still read as the same answer.
Two correct implementations agree to about 1e-12; 1e-6 leaves room for summation order only."""

SIM_RUNS = 400
"""Simulated return series in ``coverage_simulation``."""
SIM_SEED = 20261205
"""Fixed seed of the simulation, so the page shows the same draws for the same factor rows."""
SIM_ALPHA_ANNUAL = 0.02
"""True alpha of every simulated series, decimal a year."""
SIM_BETAS: tuple[float, ...] = (1.0, 0.3, -0.2, 0.1, 0.0)
"""True betas, in the order of the factor columns (the market first); cut to their number."""
SIM_NOISE_ANNUAL = 0.16
"""Volatility of the simulated idiosyncratic return, decimal a year (16%, a typical stock)."""
COVERAGE_TARGET = 0.95
COVERAGE_BAND = (0.93, 0.97)
"""Pooled coverage of every interval read as correct. With 400 runs and 5 or so intervals each,
the standard error of the pooled share is about 0.5 points, so the band is about 4 of them."""


def factor_columns(rows: pd.DataFrame) -> list[str]:
    """The factor columns of a ``regression_rows`` table (everything after the excess return)."""
    skip = {RETURN_COLUMN, RF_COLUMN, EXCESS_COLUMN}
    return [c for c in rows.columns if c not in skip]


def _design(rows: pd.DataFrame) -> tuple[FloatArray, FloatArray]:
    y = rows[EXCESS_COLUMN].to_numpy(dtype=np.float64)
    f = rows[factor_columns(rows)].to_numpy(dtype=np.float64)
    return y, f


def _rel(a: FloatArray, b: FloatArray) -> float:
    scale = np.maximum(np.abs(b), np.finfo(np.float64).tiny)
    return float(np.max(np.abs(a - b) / scale))


@dataclass(frozen=True)
class Agreement:
    """Largest relative differences between this engine and statsmodels on the same rows."""

    n: int
    lags: int
    params: float
    std_errors: float
    r2: float
    """Absolute difference of R²."""

    @property
    def agrees(self) -> bool:
        return max(self.params, self.std_errors) <= AGREEMENT_REL_TOL and self.r2 <= 1e-9


def statsmodels_agreement(rows: pd.DataFrame, *, small_sample: bool = False) -> Agreement:
    """Fit ``rows`` with ``ols_hac`` and with statsmodels' OLS and HAC call (same lag length).

    ``small_sample`` (monthly rows) compares the corrected covariance and Student-t variant.
    """
    y, f = _design(rows)
    ours = ols_hac(y, f, names=factor_columns(rows), small_sample=small_sample)
    lags = hac_lags(len(y))
    x = _sm.add_constant(f, has_constant="add")
    ref = _sm.OLS(y, x).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": lags, "use_correction": small_sample},
        use_t=small_sample,
    )
    return Agreement(
        n=len(y),
        lags=lags,
        params=_rel(ours.params, np.asarray(ref.params, dtype=np.float64)),
        std_errors=_rel(ours.bse, np.asarray(ref.bse, dtype=np.float64)),
        r2=abs(ours.rsquared - float(ref.rsquared)),
    )


@dataclass(frozen=True)
class ShownFigures:
    """What a report shows of its main regression (``FactorReport.regression`` and ``data``)."""

    n_obs: int
    alpha_annual: float
    betas: Sequence[float]
    r2: float


@dataclass(frozen=True)
class ReportAgreement:
    """A fresh fit of the downloadable rows against the figures the report shows."""

    rows_n: int
    shown_n: int
    alpha: float
    """Absolute difference of the annual alpha (decimal a year)."""
    betas: float
    """Largest absolute difference of a beta."""
    r2: float

    @property
    def agrees(self) -> bool:
        return self.rows_n == self.shown_n and max(self.alpha, self.betas, self.r2) <= 1e-9


def report_agreement(
    rows: pd.DataFrame, shown: ShownFigures, *, periods: int, small_sample: bool = False
) -> ReportAgreement:
    """Refit the downloadable rows and compare with the report's own figures."""
    y, f = _design(rows)
    fit = ols_hac(y, f, names=factor_columns(rows), small_sample=small_sample)
    betas = np.asarray(fit.params[1:], dtype=np.float64)
    shown_betas = np.asarray(list(shown.betas), dtype=np.float64)
    beta_gap = (
        float(np.max(np.abs(betas - shown_betas))) if betas.shape == shown_betas.shape else math.inf
    )
    return ReportAgreement(
        rows_n=len(y),
        shown_n=shown.n_obs,
        alpha=abs(periods * float(fit.params[0]) - shown.alpha_annual),
        betas=beta_gap,
        r2=abs(fit.rsquared - shown.r2),
    )


@dataclass(frozen=True)
class Coverage:
    """How often the 95% intervals of the simulated fits contained the true values."""

    runs: int
    names: tuple[str, ...]
    """"Alpha" then the factor names."""
    truth: tuple[float, ...]
    """True alpha (decimal a year) then the true betas."""
    mean_estimate: tuple[float, ...]
    """Average estimate over the runs, alpha annualised."""
    coverage: tuple[float, ...]
    """Share of runs whose 95% interval contained the true value, per coefficient."""

    @property
    def pooled(self) -> float:
        return float(np.mean(self.coverage))

    @property
    def within_band(self) -> bool:
        return COVERAGE_BAND[0] <= self.pooled <= COVERAGE_BAND[1]


def coverage_simulation(
    factors: pd.DataFrame,
    *,
    periods: int,
    runs: int = SIM_RUNS,
    seed: int = SIM_SEED,
) -> Coverage:
    """Planted-answer test on real factor rows (``factors``: one column per factor).

    Each run builds ``y = alpha + f beta + e`` with the true values ``SIM_ALPHA_ANNUAL`` and
    ``SIM_BETAS`` and normal noise of ``SIM_NOISE_ANNUAL`` a year, fits it with ``ols_hac`` and
    records whether each 95% interval contains the true value.
    """
    f = factors.to_numpy(dtype=np.float64)
    k = f.shape[1]
    if k > len(SIM_BETAS):
        raise ValueError(f"the simulation plants at most {len(SIM_BETAS)} betas, got {k} factors")
    betas = np.asarray(SIM_BETAS[:k], dtype=np.float64)
    alpha = SIM_ALPHA_ANNUAL / periods
    truth = np.concatenate([[alpha], betas])
    noise_sd = SIM_NOISE_ANNUAL / math.sqrt(periods)
    rng = np.random.default_rng(seed)
    names = [str(c) for c in factors.columns]
    hits = np.zeros(k + 1)
    total = np.zeros(k + 1)
    signal = alpha + f @ betas
    for _ in range(runs):
        y = signal + rng.normal(0.0, noise_sd, size=len(f))
        fit = ols_hac(y, f, names=names)
        hits += (fit.ci_low <= truth) & (truth <= fit.ci_high)
        total += fit.params
    mean = total / runs
    mean[0] *= periods
    return Coverage(
        runs=runs,
        names=("Alpha", *names),
        truth=(SIM_ALPHA_ANNUAL, *(float(b) for b in betas)),
        mean_estimate=tuple(float(m) for m in mean),
        coverage=tuple(float(h) / runs for h in hits),
    )


@dataclass(frozen=True)
class IndexExpectation:
    """What an index ETF's report must show to look like the market it tracks."""

    beta_low: float
    beta_high: float
    min_r2: float
    max_abs_alpha: float
    """Largest |alpha| a year, decimal."""


@dataclass(frozen=True)
class IndexSanity:
    market_beta: float
    r2: float
    alpha_annual: float
    beta_ok: bool
    r2_ok: bool
    alpha_ok: bool

    @property
    def passes(self) -> bool:
        return self.beta_ok and self.r2_ok and self.alpha_ok


def index_fund_sanity(
    market_beta: float, r2: float, alpha_annual: float, expect: IndexExpectation
) -> IndexSanity:
    """Compare an index ETF's market beta, R² and alpha with what tracking an index implies."""
    return IndexSanity(
        market_beta=market_beta,
        r2=r2,
        alpha_annual=alpha_annual,
        beta_ok=expect.beta_low <= market_beta <= expect.beta_high,
        r2_ok=r2 >= expect.min_r2,
        alpha_ok=abs(alpha_annual) <= expect.max_abs_alpha,
    )
