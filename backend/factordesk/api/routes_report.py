"""Report, range options and HTML download for one ticker (dashboard spec DB2.1).

The ticker is checked with ``validate_ticker`` before any provider, cache or file is touched;
the upper-cased result is used everywhere after that. ``range`` and dates are exclusive;
neither means Full history.
"""

from __future__ import annotations

from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from fastapi.responses import HTMLResponse, Response

from factordesk.api.errors import check_ticker
from factordesk.api.service import (
    ReportService,
    default_ccy_for_set,
    default_model_for_set,
    get_report_service,
)
from factordesk.data.french import FactorSet, Frequency
from factordesk.report.schema import (
    ApiError,
    FactorModel,
    FactorReport,
    RangeOptions,
    RangePreset,
    ReferenceCurrency,
)

router = APIRouter(prefix="/api/report")

_ERRORS: dict[int | str, dict[str, object]] = {
    400: {"model": ApiError, "description": "The range or the dates are not valid."},
    404: {"model": ApiError, "description": "No prices were returned for the ticker."},
    422: {
        "model": ApiError,
        "description": "Invalid ticker, too little history, or inputs that cannot be analysed.",
    },
    500: {"model": ApiError, "description": "The report could not be computed."},
    502: {"model": ApiError, "description": "The downloaded factor file failed validation."},
    503: {"model": ApiError, "description": "A data source could not be reached or refused."},
}

Service = Annotated[ReportService, Depends(get_report_service)]
Preset = Annotated[
    RangePreset | None,
    Query(alias="range", description="Range preset; not together with start or end."),
]
Start = Annotated[date | None, Query(description="First requested date, YYYY-MM-DD.")]
End = Annotated[date | None, Query(description="Last requested date, YYYY-MM-DD.")]
Model = Annotated[
    FactorModel,
    Query(
        description="Factor model: ff5 or ff6 (US, Europe), ff3 or carhart (India); default: the "
        "factor set's default model."
    ),
]


Ccy = Annotated[
    ReferenceCurrency,
    Query(
        description="Reference currency of every figure: USD, EUR or INR; default: the factor "
        "set's currency."
    ),
]
Factors = Annotated[
    FactorSet,
    Query(
        description="Factor set: us (default), europe (Developed Europe, in US dollars), india "
        "(IIMA, in rupees) or india_nowcast (IIMA extended by the nowcast)."
    ),
]

Freq = Annotated[
    Frequency,
    Query(
        description="daily (default) or monthly: one total return per complete calendar month, "
        "fitted on the monthly factor files."
    ),
]


@router.get("/{ticker}/ranges", responses=_ERRORS)
async def get_ranges(
    ticker: str,
    service: Service,
    ccy: Ccy | None = None,
    factor_set: Factors = "us",
) -> RangeOptions:
    """Availability of every range preset for this ticker, with the reason when one is short.

    A ``ccy`` other than USD counts the days of that currency's report: a rate series that
    starts after the prices leaves fewer days. 503 when the exchange rates cannot be reached.
    The presets follow the dates of the chosen factor set (the Europe files start in 1990).
    """
    resolved_ccy = ccy if ccy is not None else default_ccy_for_set(factor_set)
    return await service.range_options(check_ticker(ticker), resolved_ccy, factor_set)


@router.get("/{ticker}", responses=_ERRORS)
async def get_report(
    ticker: str,
    service: Service,
    preset: Preset = None,
    start: Start = None,
    end: End = None,
    model: Model | None = None,
    ccy: Ccy | None = None,
    factor_set: Factors = "us",
    frequency: Freq = "daily",
) -> FactorReport:
    """The factor report for a range preset or custom dates (neither: Full history).

    A ``ccy`` other than USD shows it in that currency: returns converted with the exchange
    rate, cash at that currency's rate, factors converted when they are not already in it. The
    report then carries a ``currency`` block. 503 when the exchange rates or the cash rate cannot
    be reached. ``factor_set`` picks the factors (US, Developed Europe, IIMA India or its
    nowcast); a non-US set is named in the report's ``factor_set`` field.
    """
    resolved_model = model if model is not None else default_model_for_set(factor_set)
    resolved_ccy = ccy if ccy is not None else default_ccy_for_set(factor_set)
    return await service.report(
        check_ticker(ticker),
        preset,
        start,
        end,
        resolved_model,
        resolved_ccy,
        factor_set,
        frequency,
    )


ROWS_CSV_FLOAT_FORMAT = "%.10g"
"""Ten significant digits: enough to reproduce the report's figures to well below rounding."""


@router.get(
    "/{ticker}/rows.csv",
    response_class=Response,
    responses={**_ERRORS, 200: {"content": {"text/csv": {}}, "description": "The rows."}},
)
async def get_report_rows(
    ticker: str,
    service: Service,
    preset: Preset = None,
    start: Start = None,
    end: End = None,
    model: Model | None = None,
    ccy: Ccy | None = None,
    factor_set: Factors = "us",
    frequency: Freq = "daily",
) -> Response:
    """The rows the report's regression is fitted on, as CSV, for the same arguments as the report.

    Columns: date, the return, the risk-free rate, the excess return and one column per factor
    of the model, all decimals per day (or month). OLS of the excess return on the factor columns
    with an intercept reproduces the report's betas; the intercept times 252 (12 on monthly data)
    is its alpha a year.
    """
    symbol = check_ticker(ticker)
    resolved_model = model if model is not None else default_model_for_set(factor_set)
    resolved_ccy = ccy if ccy is not None else default_ccy_for_set(factor_set)
    rows = await service.regression_rows(
        symbol, preset, start, end, resolved_model, resolved_ccy, factor_set, frequency
    )
    text = rows.to_csv(
        float_format=ROWS_CSV_FLOAT_FORMAT, date_format="%Y-%m-%d", lineterminator="\n"
    )
    name = f"{symbol}_{factor_set}_{resolved_model}_rows.csv".replace(":", "_")
    return Response(
        content=text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )


@router.get(
    "/{ticker}/html",
    response_class=HTMLResponse,
    responses={**_ERRORS, 200: {"content": {"text/html": {}}, "description": "The report."}},
)
async def get_report_html(
    ticker: str,
    service: Service,
    preset: Preset = None,
    start: Start = None,
    end: End = None,
    model: Model | None = None,
    ccy: Ccy | None = None,
    factor_set: Factors = "us",
    frequency: Freq = "daily",
) -> HTMLResponse:
    """The offline HTML report for the same ticker, range, currency and factor set as the
    dashboard view, as a file download."""
    symbol = check_ticker(ticker)
    resolved_model = model if model is not None else default_model_for_set(factor_set)
    resolved_ccy = ccy if ccy is not None else default_ccy_for_set(factor_set)
    page = await service.report_html(
        symbol, preset, start, end, resolved_model, factor_set, resolved_ccy, frequency
    )
    return HTMLResponse(
        content=page,
        headers={"Content-Disposition": f'attachment; filename="{symbol}_report.html"'},
    )
