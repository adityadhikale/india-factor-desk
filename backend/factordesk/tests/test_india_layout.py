"""The FF3 factor layout of the India set (Phase 1): registry, sample, Carhart, k-generic code.

Synthetic data with known coefficients on a frame shaped like the India factor frame
(``Mkt-RF, SMB, HML, RF, Mom``: no RMW or CMA), built into a sample by the real ``align_returns``.
The Ken French five-factor path is covered by the existing suites and must not change.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from factordesk.analytics.kalman import kalman_betas
from factordesk.analytics.model_comparison import compare_models
from factordesk.analytics.models import (
    MODEL_ORDER,
    MODELS,
    available_models,
    model_codes,
    strip_models,
)
from factordesk.analytics.regression import hac_lags, ols_hac, run_regression
from factordesk.analytics.residual_stability import split_half_alpha
from factordesk.analytics.sample import (
    FACTOR_CODES,
    SAMPLE_FLOORS,
    AnalysisSample,
    Frequency,
    align_returns,
)
from factordesk.factor_sets import (
    FACTOR_SET_SPECS,
    FF3_LAYOUT,
    FF5_LAYOUT,
    factor_set_spec,
    layout_of_codes,
    layout_of_columns,
)
from factordesk.report.base import FactorVintage, SampleInfo
from factordesk.section_hooks.kalman import section_from_result
from factordesk.tests.fixtures import reference

FloatArray = NDArray[np.float64]

FF3_CODES = ("mkt_rf", "smb", "hml")
CARHART_CODES = (*FF3_CODES, "mom")
# Daily moments roughly the size of the IIMA series (Phase 0 findings): Mkt-RF, SMB, HML, Mom.
MEAN_D = np.array([0.0002, -0.0001, 0.0002, 0.0005])
SD_D = np.array([0.013, 0.006, 0.006, 0.008])
CORR = np.array(
    [
        [1.0, -0.2, 0.1, -0.1],
        [-0.2, 1.0, 0.1, -0.1],
        [0.1, 0.1, 1.0, -0.3],
        [-0.1, -0.1, -0.3, 1.0],
    ]
)
BETA = np.array([0.95, -0.35, 0.20, 0.30])
"""True loadings on Mkt-RF, SMB, HML and Mom (a large-cap, value, momentum-tilted subject)."""
RF_D = 0.00018
"""About 6.6% a year, an Indian 91-day T-bill level."""
ALPHA_D = 0.0001
SIGMA_E_D = 0.007
MONTH_DAYS = 21


def _india_case(
    n: int, seed: int, frequency: Frequency = "daily"
) -> tuple[pd.Series, pd.DatetimeIndex, pd.DataFrame]:
    """Returns, the subject's calendar (origin first) and an India-shaped factor frame."""
    rng = np.random.default_rng(seed)
    scale = 1 if frequency == "daily" else MONTH_DAYS
    mean, sd = MEAN_D * scale, SD_D * math.sqrt(scale)
    f = rng.multivariate_normal(mean, np.outer(sd, sd) * CORR, size=n)
    e = rng.normal(0.0, SIGMA_E_D * math.sqrt(scale), size=n)
    rf = RF_D * scale
    y = ALPHA_D * scale + f @ BETA + e
    if frequency == "daily":
        calendar = pd.bdate_range("2000-01-03", periods=n + 1, name="date")
    else:
        calendar = pd.date_range("1993-10-31", periods=n + 1, freq="ME", name="date")
    dates = calendar[1:]
    frame = pd.DataFrame(f[:, :3], index=dates, columns=["Mkt-RF", "SMB", "HML"])
    frame["RF"] = rf
    frame["Mom"] = f[:, 3]
    frame.attrs["currency"] = "INR"
    returns = pd.Series(y + rf, index=dates, name="ret")
    return returns, pd.DatetimeIndex(calendar), frame


def _sample(n: int, seed: int, frequency: Frequency = "daily") -> AnalysisSample:
    returns, calendar, frame = _india_case(n, seed, frequency)
    lo, warn = SAMPLE_FLOORS[frequency]
    return align_returns(returns, calendar, frame, min_obs=lo, warn_obs=warn, frequency=frequency)


# ---------------------------------------------------------------------------- registry


def test_registry_declares_four_sets_and_two_layouts() -> None:
    assert list(FACTOR_SET_SPECS) == ["us", "europe", "india", "india_nowcast"]
    nowcast = factor_set_spec("india_nowcast")
    assert nowcast.layout is FF3_LAYOUT and nowcast.currency == "INR" and nowcast.nowcast
    india = factor_set_spec("india")
    assert india.layout is FF3_LAYOUT
    assert india.currency == "INR"
    assert india.layout.report_models == ("ff3", "carhart")
    assert india.layout.strip_models == ("capm", "ff3", "carhart")
    assert india.citation is not None and "Agarwalla" in india.citation
    assert not india.us_sections and not india.shrinkage
    for key in ("us", "europe"):
        spec = factor_set_spec(key)
        assert spec.layout is FF5_LAYOUT and spec.currency == "USD"
        assert spec.layout.report_models == ("ff5", "ff6")
    assert FF5_LAYOUT.base_codes == FACTOR_CODES
    assert FF3_LAYOUT.base_codes == FF3_CODES
    with pytest.raises(ValueError, match="unknown factor set"):
        factor_set_spec("japan")


@pytest.mark.parametrize(
    ("columns", "layout"),
    [
        (["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"], FF5_LAYOUT),
        (["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF", "Mom"], FF5_LAYOUT),
        (["Mkt-RF", "SMB", "HML", "RF"], FF3_LAYOUT),
        (["Mkt-RF", "SMB", "HML", "RF", "Mom"], FF3_LAYOUT),
    ],
)
def test_a_frame_matches_its_layout(columns: list[str], layout: object) -> None:
    assert layout_of_columns(columns) is layout


@pytest.mark.parametrize(
    ("columns", "message"),
    [
        (["Mkt-RF", "SMB", "HML", "RMW", "RF"], "missing columns \\['CMA'\\]"),
        (["Mkt-RF", "SMB", "HML", "CMA", "RF"], "missing columns \\['RMW'\\]"),
        (["Mkt-RF", "SMB", "HML"], "missing columns \\['RF'\\]"),
        (["Mkt-RF", "SMB", "RF"], "missing columns"),
    ],
)
def test_a_malformed_frame_is_refused(columns: list[str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        layout_of_columns(columns)


def test_layout_of_codes() -> None:
    assert layout_of_codes(FACTOR_CODES) is FF5_LAYOUT
    assert layout_of_codes(FF3_CODES) is FF3_LAYOUT
    with pytest.raises(ValueError, match="no factor layout"):
        layout_of_codes(("mkt_rf", "smb"))


# ---------------------------------------------------------------------------- sample


def test_the_india_sample_has_three_base_factors_and_carries_mom() -> None:
    s = _sample(800, 1)
    assert s.base_codes == FF3_CODES
    assert tuple(s.factors.columns) == FF3_CODES
    assert s.factor_codes == CARHART_CODES
    assert s.extra_factors is not None and tuple(s.extra_factors.columns) == ("mom",)
    assert s.n == 800
    assert bool(s.complete_rows(CARHART_CODES).all())
    with pytest.raises(ValueError, match="no factor \\['rmw'\\]"):
        s.factor_columns(("mkt_rf", "rmw"))


def test_a_missing_mom_value_never_removes_a_base_row() -> None:
    returns, calendar, frame = _india_case(800, 2)
    frame.loc[frame.index[10], "Mom"] = np.nan
    lo, warn = SAMPLE_FLOORS["daily"]
    s = align_returns(returns, calendar, frame, min_obs=lo, warn_obs=warn)
    assert s.n == 800
    assert int((~s.complete_rows(CARHART_CODES)).sum()) == 1


def test_a_missing_base_factor_value_is_a_reported_exclusion() -> None:
    returns, calendar, frame = _india_case(800, 3)
    frame.loc[frame.index[5], "HML"] = np.nan
    lo, warn = SAMPLE_FLOORS["daily"]
    s = align_returns(returns, calendar, frame, min_obs=lo, warn_obs=warn)
    assert s.n == 799
    assert [e.reason for e in s.excluded] == ["factor_missing"]


# ---------------------------------------------------------------------------- models


def test_carhart_is_ff3_plus_momentum() -> None:
    assert MODELS["carhart"] == model_codes("carhart") == CARHART_CODES
    assert MODEL_ORDER == ("capm", "ff3", "ff5", "ff6")  # the Ken French strip is unchanged


def test_models_follow_the_layout() -> None:
    s = _sample(800, 4)
    assert strip_models(s) == ("capm", "ff3", "carhart")
    assert available_models(s) == ("capm", "ff3", "carhart")


@pytest.mark.parametrize(("frequency", "n"), [("daily", 5000), ("monthly", 360)])
def test_known_carhart_betas_are_recovered(frequency: Frequency, n: int) -> None:
    s = _sample(n, 5, frequency)
    reg = run_regression(s, codes=CARHART_CODES, small_sample=frequency == "monthly")
    assert reg.codes == CARHART_CODES
    betas = np.asarray(reg.betas, dtype=np.float64)
    se = np.asarray(reg.fit.bse[1:], dtype=np.float64)
    assert bool((np.abs(betas - BETA) < 4.0 * se).all()), (betas, se)


def test_carhart_fit_equals_the_statsmodels_hac_reference() -> None:
    s = _sample(1500, 6)
    y = s.xret.to_numpy(dtype=np.float64)
    f = s.factor_columns(CARHART_CODES).to_numpy(dtype=np.float64)
    lags = hac_lags(len(y))
    fit = ols_hac(y, f, lags=lags, names=["Mkt-RF", "SMB", "HML", "Mom"])
    ref = reference.hac_fit(y, f, lags)
    np.testing.assert_allclose(fit.params, ref.params, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(fit.bse, ref.bse, rtol=1e-10, atol=1e-14)


def test_the_india_alpha_strip_is_capm_ff3_carhart_on_common_rows() -> None:
    s = _sample(2000, 7)
    strip = compare_models(s)
    assert [r.model for r in strip.models] == ["capm", "ff3", "carhart"]
    assert [r.label for r in strip.models] == ["CAPM", "FF3", "Carhart"]
    assert strip.nobs == s.n
    r2 = [r.rsquared for r in strip.models]
    assert r2 == sorted(r2)  # nested models: R² never falls as factors are added


def test_a_five_factor_model_is_refused_on_the_india_sample() -> None:
    s = _sample(800, 8)
    with pytest.raises(ValueError, match="no factor"):
        compare_models(s, models=("capm", "ff5"))


# ---------------------------------------------------------------------------- k-generic code


@pytest.mark.parametrize("codes", [FF3_CODES, CARHART_CODES])
def test_kalman_runs_on_three_and_four_factors(codes: tuple[str, ...]) -> None:
    s = _sample(1500, 9)
    y = s.xret.to_numpy(dtype=np.float64)
    f = s.factor_columns(codes).to_numpy(dtype=np.float64)
    res = kalman_betas(y, f)
    assert res.status == "ok"
    assert res.betas.shape == (1500, len(codes))
    assert res.latest_sd.shape == (len(codes),)
    stamped = res.vintage_index >= 0
    assert bool(np.isfinite(res.betas[stamped]).all())
    # constant true betas: the filtered market beta ends near the truth
    assert abs(float(res.betas[-1, 0]) - BETA[0]) < 0.2


def test_the_kalman_section_is_keyed_by_the_india_factors() -> None:
    s = _sample(1500, 10)
    y = s.xret.to_numpy(dtype=np.float64)
    f = s.factors.to_numpy(dtype=np.float64)
    res = kalman_betas(y, f)
    info = SampleInfo(
        n=s.n,
        start=s.start,
        end=s.end,
        requested_start=s.requested_start,
        requested_end=s.requested_end,
        window=None,
        n_excluded=0,
        excluded=[],
        factor_vintage=FactorVintage(last_date=s.factor_last_date, downloaded_at=None),
    )
    section = section_from_result(
        res, pd.DatetimeIndex(s.xret.index), info, gate_fired=False, codes=s.base_codes
    )
    assert section.status == "ok"
    assert tuple(section.latest) == ("Mkt-RF", "SMB", "HML")
    assert tuple(section.betas) == ("Mkt-RF", "SMB", "HML")


def test_split_half_alpha_uses_the_sample_base_factors() -> None:
    s = _sample(1500, 11)
    out = split_half_alpha(s)
    assert out.status == "ok", out.reason
