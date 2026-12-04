"""The "Material" cue: |beta| x the factor's annual volatility against 1% a year."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from factordesk.analytics.regression import MATERIAL_EXPOSURE_ANNUAL, exposure_size, is_material

NOW = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)


def test_size_is_beta_times_factor_volatility() -> None:
    assert exposure_size(-0.2, 0.08) == pytest.approx(0.016)
    assert is_material(-0.2, 0.08)
    assert not is_material(0.1, 0.05)  # 0.5% a year: clear or not, it moves little
    assert is_material(MATERIAL_EXPOSURE_ANNUAL / 0.1, 0.1)  # the threshold itself counts


def test_report_betas_carry_volatility_size_and_the_cue(tmp_path: Path) -> None:
    from factordesk.data.prices import Security
    from factordesk.pipeline import assemble_report
    from factordesk.tests.test_api_factor_set_india import (
        _india_price_history,  # pyright: ignore[reportPrivateUsage]
        india_of,
    )
    from factordesk.tests.test_api_report import make_world

    world = make_world(tmp_path)
    daily = india_of(world.factors.frame)
    report = assemble_report(
        "RELIANCE.NS",
        _india_price_history(daily, "RELIANCE.NS"),
        daily,
        now=NOW,
        factors_downloaded_at=None,
        security=Security(name="Reliance", currency="INR", exchange="NSI"),
        model="carhart",
        reference_currency="INR",
        factor_set="india",
    )
    risk = {d.name: d.sigma_annual for d in report.risk_contribution.details}
    for f in report.regression.factors:
        assert f.beta is not None and f.factor_vol_annual is not None
        # The same volatility as the risk panel's, on the same rows
        assert f.factor_vol_annual == pytest.approx(risk[f.name])
        assert f.exposure_annual is not None
        assert f.exposure_annual == pytest.approx(abs(f.beta) * f.factor_vol_annual)
        assert f.material is (f.exposure_annual >= MATERIAL_EXPOSURE_ANNUAL)
    assert any(f.material for f in report.regression.factors)
    # The downloaded report shows the same cue, once per material beta
    from factordesk.report import render_report_html

    page = render_report_html(report)
    n_material = sum(1 for f in report.regression.factors if f.material)
    assert page.count('<span class="cue-material"') == n_material
    assert "about size, not significance" in page
