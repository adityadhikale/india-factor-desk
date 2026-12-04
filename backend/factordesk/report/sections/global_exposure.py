"""Global exposure section (WP6): the report's model plus the world market (ACWI), India sets only.

``GlobalExposure`` is the optional ``FactorReport.global_exposure`` field, left out of the JSON when
``None``. It shows the world beta (on daily data the sum of the same-day and next-day betas, since
ACWI closes after the NSE), the alpha without and with the world factor on the same rows, and the
R² of both fits. ``warning`` is set when a clear world beta takes a material part of alpha: part of
the alpha is then foreign-equity exposure. Definitions: ``analytics/global_exposure.py``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from factordesk.report.base import SectionModel, SectionSpec

GLOBAL_WARNING = (
    "Part of the alpha is foreign-equity exposure: with the world market added, alpha falls from "
    "{without} to {with_} a year. See Global exposure."
)
"""The summary warning, with the two annual alphas as percent text."""


class GlobalExposure(SectionModel):
    """World beta and the alpha with and without it, on the same rows."""

    proxy: Literal["ACWI"] = Field(description="Yahoo ticker of the world proxy.")
    n_days: int = Field(ge=0, description="Rows both fits use.")
    lagged: bool = Field(
        description="True when the world factor also enters with the previous row's return "
        "(daily data: ACWI closes after the NSE)."
    )
    hac_lags: int | None = Field(description="Newey-West lags of both fits; null when not run.")
    beta: float | None = Field(
        description="World beta (sum of same-day and next-day betas when lagged)."
    )
    beta_se: float | None = Field(description="Newey-West standard error of ``beta``.")
    beta_t: float | None = Field(description="beta / beta_se; null when the error is 0.")
    beta_same_day: float | None = Field(description="Beta on the same row's world return.")
    beta_next_day: float | None = Field(
        description="Beta on the previous row's world return; null when not lagged."
    )
    alpha_without_annual: float | None = Field(description="Alpha of the model alone, a year.")
    alpha_without_t: float | None = Field(description="HAC t of that alpha.")
    alpha_with_annual: float | None = Field(description="Alpha with the world factor, a year.")
    alpha_with_t: float | None = Field(description="HAC t of that alpha.")
    r2_without: float | None = Field(description="R² of the model alone.")
    r2_with: float | None = Field(description="R² with the world factor.")
    warning: str | None = Field(
        description="Set when a clear world beta takes at least 1 point a year out of alpha."
    )

    @model_validator(mode="after")
    def _ok_has_numbers(self) -> GlobalExposure:
        if self.status == "ok" and (self.beta is None or self.alpha_with_annual is None):
            raise ValueError("an ok global exposure section needs its beta and alpha")
        return self


GLOBAL_EXPOSURE_SECTION = SectionSpec(report_field="global_exposure", model=GlobalExposure)
