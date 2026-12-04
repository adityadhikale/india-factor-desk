"""Global exposure (WP6): a fund of Indian factors plus a quarter in world equities."""

from __future__ import annotations

import numpy as np
import pytest

from factordesk.analytics.global_exposure import (
    GLOBAL_ALPHA_SHIFT,
    MIN_GLOBAL_ROWS,
    TooFewRows,
    fit_global_exposure,
)

PERIODS = 252


def _world(n: int, seed: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    factors = rng.normal(0.0003, 0.01, (n, 3))
    # The world market: partly Indian market, partly its own; a positive drift the Indian
    # factors do not span (the source of the biased plain alpha).
    world = 0.3 * factors[:, 0] + rng.normal(0.0006, 0.009, n)
    return factors, world, rng.normal(0.0, 0.001, n)


def test_recovers_the_world_beta_and_the_true_alpha() -> None:
    n = 2500
    factors, world, noise = _world(n)
    true_alpha = 0.0001  # 2.52% a year
    prev = np.r_[np.nan, world[:-1]]
    # ACWI closes after the NSE: 0.15 of the 0.25 shows up the same day, 0.10 the next day.
    y = true_alpha + factors @ np.array([0.7, 0.2, 0.1]) + 0.15 * world + 0.10 * prev + noise
    y[0] = np.nan
    fit = fit_global_exposure(y, factors, world, PERIODS, lagged=True)
    assert fit.beta == pytest.approx(0.25, abs=0.03)
    assert fit.beta_next_day == pytest.approx(0.10, abs=0.03)
    assert fit.alpha_with == pytest.approx(true_alpha * PERIODS, abs=0.012)
    assert fit.alpha_without > fit.alpha_with + GLOBAL_ALPHA_SHIFT  # the plain alpha is biased up
    assert fit.r2_with > fit.r2_without
    assert fit.material
    assert fit.n == n - 1


def test_no_world_exposure_gives_no_warning() -> None:
    n = 1500
    factors, world, noise = _world(n, seed=5)
    y = 0.0001 + factors @ np.array([0.9, 0.1, 0.0]) + noise
    fit = fit_global_exposure(y, factors, world, PERIODS, lagged=True)
    assert abs(fit.beta) < 0.05
    assert not fit.material


def test_the_lag_is_the_previous_row_only() -> None:
    n = 600
    factors, world, noise = _world(n, seed=7)
    world_gaps = world.copy()
    world_gaps[100] = np.nan  # rows 100 and 101 drop out (same day and its lag)
    y = factors @ np.array([1.0, 0.0, 0.0]) + 0.2 * world + noise
    fit = fit_global_exposure(y, factors, world_gaps, PERIODS, lagged=True)
    assert fit.n == n - 3  # row 0 (no lag), row 100, row 101


def test_too_few_rows() -> None:
    factors, world, noise = _world(MIN_GLOBAL_ROWS - 1)
    with pytest.raises(TooFewRows):
        fit_global_exposure(noise, factors, world, PERIODS, lagged=False)


def test_the_section_warning_becomes_a_report_warning() -> None:
    import json

    from factordesk.pipeline import _global_warning  # pyright: ignore[reportPrivateUsage]
    from factordesk.report.sections.global_exposure import GlobalExposure
    from factordesk.tests.fixtures.sections import section_payload

    section = GlobalExposure.model_validate_json(json.dumps(section_payload("global_exposure")))
    (warning,) = _global_warning(section)
    assert warning.code == "global_exposure"
    assert "foreign-equity exposure" in warning.message
    assert _global_warning(section.model_copy(update={"warning": None})) == []
    assert _global_warning(None) == []


def test_the_html_export_draws_the_section() -> None:
    # Global exposure was on the dashboard only; the downloaded report now carries it too.
    from pathlib import Path

    from factordesk.report import load_report, render_report_html
    from factordesk.tests.fixtures.sections import report_with_section

    mock = Path(__file__).parent / "fixtures" / "mock_report.json"
    report = report_with_section(load_report(mock), "global_exposure")
    section = report.global_exposure
    assert section is not None and section.status == "ok"
    page = render_report_html(report)
    assert 'id="global-exposure"' in page
    assert "Alpha a year, with the world" in page
    assert f"{section.n_days:,} days" in page and "Next day" in page
    if section.warning:
        assert section.warning in page

    monthly = report.model_copy(
        update={
            "global_exposure": section.model_copy(
                update={"lagged": False, "beta_next_day": None, "n_days": 151}
            )
        }
    )
    page = render_report_html(monthly)
    assert "151 months" in page and "Next day" not in page
    assert "same-month value" in page

    failed = report.model_copy(
        update={
            "global_exposure": section.model_copy(
                update={"status": "failed", "reason": "The ACWI prices could not be fetched."}
            )
        }
    )
    assert "The ACWI prices could not be fetched." in render_report_html(failed)
