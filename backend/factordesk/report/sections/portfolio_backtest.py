"""Portfolio backtest section: how the portfolio's return series was made (spec S2-5).

``PortfolioBacktestSection`` is the optional ``FactorReport.portfolio_backtest`` field. It is
written only for a portfolio subject (``POST /api/report/portfolio``) and left out of the JSON
when ``None``, so a ticker or upload report is byte-identical to one written before it existed.

It describes the backtest, not a regression: the window it ran on, the instruments that limit
that window, the rebalances, what trading cost, the survivorship warning and the target weights.
The factor regression of the report runs on the portfolio's net daily returns over the part of
this window the factor data and the requested range cover (see ``sample``).

Weights are decimal fractions. ``weights`` lists every instrument with a target above 0, as the
user entered it; with ``unallocated_weight`` (held in USD cash) they add up to 1. The section has
no footnote keys of its own and no nested ``StatisticModel``.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import ConfigDict, Field, model_validator
from pydantic.config import JsonDict

from factordesk.report.base import FrozenModel, SectionModel, SectionSpec


class TargetWeightRow(FrozenModel):
    """One instrument and its target weight."""

    label: str = Field(description="Display name of the instrument (a sub-asset class line).")
    ticker: str | None = Field(description="Yahoo ticker; None for a USD cash instrument.")
    weight: float = Field(gt=0.0, le=1.0, description="Target weight as a decimal fraction.")


def _currency_not_required(schema: JsonDict) -> None:
    """``unallocated_currency`` is left out of the JSON when ``None``, so never required."""
    required = schema.get("required")
    if isinstance(required, list):
        schema["required"] = [n for n in required if n != "unallocated_currency"]


class PortfolioBacktestSection(SectionModel):
    """The backtest behind a portfolio report. Status is always ``ok`` when the section exists."""

    model_config = ConfigDict(json_schema_extra=_currency_not_required)

    window_start: date = Field(description="First day with a portfolio return.")
    window_end: date = Field(description="Last day with a portfolio return.")
    start_limited_by: list[str] = Field(
        description="Instruments whose history starts latest and so set the window start "
        "(several on a tie)."
    )
    end_limited_by: list[str] = Field(
        description="Instruments whose history ends earliest and so set the window end. USD cash "
        "ends with the factor file, so it can set the end."
    )
    n_instruments: int = Field(ge=1, description="Instruments with a target weight above 0.")
    n_rebalances: int = Field(
        ge=0, description="Month-end closes at which the weights were reset to target."
    )
    n_dates_dropped: int = Field(
        ge=0,
        description="Trading days inside the window on which at least one instrument had no "
        "price. They are skipped for all instruments.",
    )
    data_note: str | None = Field(
        description="Plain-words note on those skipped days; None when there were none."
    )
    cost_bps: float = Field(ge=0.0, description="Cost per unit of turnover, basis points.")
    total_cost: float = Field(
        ge=0.0,
        description="Sum over the window of the cost paid at each rebalance, as a fraction of "
        "the portfolio value at that close.",
    )
    average_turnover: float = Field(
        ge=0.0,
        description="Mean one-way turnover of a rebalance, as a fraction of the portfolio; 0 "
        "when there was no rebalance.",
    )
    unallocated_weight: float = Field(
        ge=0.0,
        le=1.0,
        description="Weight left over by the targets; held in USD cash, or in the cash of the "
        "currency unallocated_currency names.",
    )
    unallocated_currency: Literal["EUR", "INR"] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="EUR or INR when the unallocated weight is held as that currency's cash (the "
        "EUR or INR view); absent (not null) in the USD view, where it is held in USD cash.",
    )
    survivorship_note: str = Field(description="Fixed warning carried by every backtest.")
    weights: list[TargetWeightRow] = Field(description="Target weights, in tree order.")

    @model_validator(mode="after")
    def _window_ordered(self) -> PortfolioBacktestSection:
        if self.window_start > self.window_end:
            raise ValueError("window_start is after window_end")
        return self


PORTFOLIO_BACKTEST_SECTION = SectionSpec(
    report_field="portfolio_backtest", model=PortfolioBacktestSection
)
