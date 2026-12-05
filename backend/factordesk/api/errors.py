"""One error model for the local API (dashboard spec DB2.3).

Every error body is an ``ApiError``: ``message`` says what went wrong and ``action`` says what
to do, both plain sentences with no stack trace and no exception class name. Domain exceptions
are translated here, in one place, so a route only has to let them propagate.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable, Sequence
from typing import Any, cast

import httpx
from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exception_handlers import http_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from factordesk.analytics.sample import DegenerateInputError, InsufficientHistoryError
from factordesk.data.amfi import AmfiError
from factordesk.data.factors import FactorDataError, FactorDownloadError
from factordesk.data.prices import PriceDataError, UnsupportedCurrencyError, validate_ticker
from factordesk.report.schema import ApiError, ErrorCode

logger = logging.getLogger(__name__)

API_PREFIX = "/api"

_STATUS: dict[ErrorCode, int] = {
    "invalid_ticker": 422,
    "unknown_ticker": 404,
    "bad_range": 400,
    "insufficient_history": 422,
    "degenerate_input": 422,
    "unsupported_currency": 422,
    "factor_data_invalid": 502,
    "network": 503,
    "upstream_refused": 503,
    "not_found": 404,
    "internal": 500,
    "bad_request": 400,
    "invalid_upload": 422,
    "upload_too_large": 413,
    "invalid_portfolio": 422,
}

BSE_SHORT_HISTORY_ACTION = (
    "Yahoo's history for BSE (.BO) listings is often short; try the NSE listing (.NS) of the "
    "same company, or a longer range."
)
_MAX_ECHO = 120
"""Longest request text echoed back in a message."""


def unavailable_set(factor_set: str) -> ApiException:
    """The refusal of a factor set this server does not offer (not wired, or ``FREE_HOST``)."""
    from factordesk.factor_sets import factor_set_spec

    spec = factor_set_spec(factor_set)
    action = (
        "Use the India factor set (IIM Ahmedabad), which ends at the latest IIMA release."
        if spec.region == "india"
        else "Use the US factor set."
    )
    return ApiException(
        "network", f"The {spec.long_label} factor set is not available on this server.", action
    )


class ApiException(Exception):
    """An error that is already in API form; handlers answer it with an ``ApiError`` body."""

    def __init__(self, code: ErrorCode, message: str, action: str, status: int | None = None):
        super().__init__(message)
        self.code: ErrorCode = code
        self.message = message
        self.action = action
        self.status = _STATUS[code] if status is None else status

    def body(self) -> ApiError:
        return ApiError(code=self.code, message=self.message, action=self.action)


def one_line(text: str, limit: int = _MAX_ECHO) -> str:
    """First non-empty line of ``text``, trimmed, without a trailing full stop, capped."""
    for line in text.splitlines():
        stripped = line.strip().rstrip(".")
        if stripped:
            return stripped if len(stripped) <= limit else stripped[: limit - 1] + "…"
    return "no detail was given"


def check_ticker(raw: str) -> str:
    """Return the upper-cased ticker (or ``MF:<code>``), or raise ``invalid_ticker``."""
    cleaned = raw.strip()
    if cleaned.upper().startswith("MF:"):
        from factordesk.data.amfi import AmfiDataError, validate_scheme_code

        try:
            return f"MF:{validate_scheme_code(cleaned)}"
        except AmfiDataError as exc:
            raise ApiException(
                "invalid_ticker",
                f"{one_line(raw)} is not a valid AMFI fund identifier.",
                "Use MF:<scheme_code> with 4-10 digits (for example MF:120505).",
            ) from exc
    try:
        return validate_ticker(raw)
    except PriceDataError as exc:
        raise ApiException(
            "invalid_ticker",
            f"{one_line(raw)} is not a valid ticker.",
            "Use 1 to 20 letters, digits or . ^ = & - (for example SPY, BRK-B, or M&M.NS).",
        ) from exc


def _ticker_of(request: Request) -> str | None:
    raw: object = request.path_params.get("ticker")
    if not isinstance(raw, str):
        return None
    try:
        return validate_ticker(raw)
    except PriceDataError:
        return None


def to_api_exception(exc: BaseException, ticker: str | None = None) -> ApiException:
    """Translate a domain exception into its ``ApiException`` (DB2.3 table).

    ``ticker`` names the symbol in messages that mention one. Exceptions with no row in the
    table become ``internal``.
    """
    if isinstance(exc, ApiException):
        return exc
    who = ticker or "this ticker"
    if isinstance(exc, InsufficientHistoryError) and exc.frequency == "monthly":
        return ApiException(
            "insufficient_history",
            f"{who} has {exc.n} months that line up with the factor data; at least "
            f"{exc.required} (three years) are needed"
            + (f": {exc.detail}." if exc.detail else "."),
            "Upload a longer track record: monthly returns that overlap the factor data.",
        )
    if isinstance(exc, InsufficientHistoryError) and exc.detail and exc.detail.startswith("its "):
        return ApiException(  # the whole history misses the factor data: no range can help
            "insufficient_history",
            f"{who} cannot be analysed: {exc.detail}.",
            BSE_SHORT_HISTORY_ACTION
            if who.upper().endswith(".BO")
            else "Choose another ticker, or wait for newer factor data.",
        )
    if isinstance(exc, InsufficientHistoryError):
        return ApiException(
            "insufficient_history",
            f"{who} has {exc.n} trading days in this range that line up with the factor "
            f"data; at least {exc.required} (about two years) are needed"
            + (f": {exc.detail}." if exc.detail else "."),
            BSE_SHORT_HISTORY_ACTION
            if who.upper().endswith(".BO")
            else "Choose a longer range or Full history.",
        )
    if isinstance(exc, DegenerateInputError):
        return ApiException(
            "degenerate_input",
            f"Cannot analyse {who}: {one_line(exc.reason)}.",
            "Choose another ticker or range.",
        )
    if isinstance(exc, UnsupportedCurrencyError):
        return ApiException(
            "unsupported_currency",
            str(exc),
            "Choose a ticker quoted in US dollars, euros or another major currency.",
        )
    if isinstance(exc, PriceDataError):
        return ApiException(
            "unknown_ticker",
            f"No prices were returned for {who}.",
            "Check the ticker symbol.",
        )
    if isinstance(exc, FactorDataError):
        return ApiException(
            "factor_data_invalid",
            "The downloaded factor file failed validation; the previous copy was kept.",
            "Try again later.",
        )
    if isinstance(exc, FactorDownloadError | httpx.HTTPError | OSError):
        return ApiException(
            "network",
            "factordesk could not reach the data source.",
            "Check your network connection, then try again.",
        )
    if _is_yahoo_refusal(exc):
        return ApiException(
            "upstream_refused",
            "Yahoo Finance refused the request.",
            "Wait a minute, then try again.",
        )
    from factordesk.data.amfi import AmfiDataError, AmfiDownloadError, AmfiPlanError

    if isinstance(exc, AmfiDownloadError):
        return ApiException(
            "network",
            f"Could not download AMFI mutual-fund data: {one_line(str(exc))}.",
            "Check your network connection and try again.",
        )
    if isinstance(exc, AmfiPlanError):
        return ApiException(
            "unsupported_currency",
            one_line(str(exc)),
            "Choose a Growth plan of the scheme.",
        )
    if isinstance(exc, AmfiDataError):
        return ApiException(
            "unknown_ticker",
            one_line(str(exc)),
            "Check the AMFI scheme code and try again.",
        )
    return ApiException(
        "internal",
        f"The report for {who} could not be computed: {one_line(str(exc))}.",
        "Try another range. If it happens again, report it with this page's address.",
    )


def _is_yahoo_refusal(exc: BaseException) -> bool:
    """True for a yfinance error. yfinance is not imported here: it takes seconds to load, and
    an exception of its own can only exist once something has imported it."""
    module = sys.modules.get("yfinance.exceptions")
    refusal: object = getattr(module, "YFException", None)
    return isinstance(refusal, type) and isinstance(exc, refusal)


def _respond(error: ApiException) -> JSONResponse:
    return JSONResponse(status_code=error.status, content=error.body().model_dump(mode="json"))


async def _api_exception_handler(request: Request, exc: Exception) -> Response:
    assert isinstance(exc, ApiException)
    return _respond(exc)


async def _domain_exception_handler(request: Request, exc: Exception) -> Response:
    translated = to_api_exception(exc, _ticker_of(request))
    if translated.code == "internal":
        logger.error("Unhandled %s on %s", type(exc).__name__, request.url.path, exc_info=exc)
    else:
        logger.info("%s on %s: %s", translated.code, request.url.path, translated.message)
    return _respond(translated)


def _locations(errors: Sequence[object]) -> list[tuple[str, ...]]:
    """The parameter path of every validation error, without the leading source word."""
    out: list[tuple[str, ...]] = []
    for item in errors:
        if not isinstance(item, dict):
            continue
        loc = cast(dict[str, object], item).get("loc", ())
        if isinstance(loc, list | tuple):
            parts = cast(Sequence[object], loc)
            out.append(tuple(str(part) for part in parts[1:]))
    return out


def validation_error(errors: Sequence[object], ticker: str | None) -> ApiException:
    """Turn FastAPI's validation errors into one ``ApiException`` (never the default body)."""
    names = [loc[0] for loc in _locations(errors) if loc]
    if "ticker" in names:
        shown = ticker or "that ticker"
        return ApiException(
            "invalid_ticker",
            f"{shown} is not a valid ticker.",
            "Use 1 to 12 letters, digits or . ^ = - (for example SPY or BRK-B).",
        )
    for name in ("start", "end"):
        if name in names:
            return ApiException(
                "bad_range",
                f"The {name} date is not a valid date.",
                "Write dates as YYYY-MM-DD, for example 2026-01-31.",
            )
    if "range" in names:
        return ApiException(
            "bad_range",
            "The range is not one of 3Y, 5Y, 10Y or FULL.",
            "Choose one of the listed ranges, or pass start and end dates.",
        )
    shown_names = ", ".join(sorted(set(names))) or "the request"
    return ApiException(
        "bad_request",
        f"The value for {shown_names} is not valid.",
        "Check the query parameters against the API description at /docs.",
    )


PORTFOLIO_REPORT_PATH = "/api/report/portfolio"
UPLOAD_REPORT_PATH = "/api/report/upload"
PORTFOLIO_PATHS = (PORTFOLIO_REPORT_PATH, PORTFOLIO_REPORT_PATH + "/stream")
UPLOAD_PATHS = (UPLOAD_REPORT_PATH, UPLOAD_REPORT_PATH + "/stream")


def _in_body(errors: Sequence[object]) -> bool:
    """True when a validation error is about the request body (not a query parameter)."""
    for item in errors:
        if isinstance(item, dict):
            loc: object = cast(dict[str, object], item).get("loc")
            if isinstance(loc, list) and cast(list[object], loc)[:1] == ["body"]:
                return True
    return False


def portfolio_validation_error(errors: Sequence[object]) -> ApiException:
    """The 422 for a portfolio tree that fails validation: the first problem, in plain words.

    A rule of the tree model (a total over 100%, more than 50 instruments, a weight on a line
    with no proxy) already names the problem in its message; any other error names where it is.
    """
    first: dict[str, object] = {}
    for item in errors:
        if isinstance(item, dict):
            first = cast(dict[str, object], item)
            break
    text = str(first.get("msg", "")).strip()
    where = ""
    if text.startswith("Value error, "):
        text = text.removeprefix("Value error, ")
    else:
        loc: object = first.get("loc")
        parts = [str(p) for p in cast(list[object], loc)][1:] if isinstance(loc, list) else []
        where = ".".join(parts)
    detail = one_line(text) if text else "it could not be read"
    message = f"The portfolio is not valid: {f'{where}: ' if where else ''}{detail}."
    return ApiException(
        "invalid_portfolio",
        message,
        "Correct the portfolio, then run it again.",
    )


async def _validation_handler(request: Request, exc: Exception) -> Response:
    assert isinstance(exc, RequestValidationError)
    errors = jsonable_encoder(exc.errors(), exclude={"input", "ctx", "url"})
    if request.url.path in PORTFOLIO_PATHS and _in_body(errors):
        return _respond(portfolio_validation_error(errors))
    if request.url.path in UPLOAD_PATHS and "file" in {loc[0] for loc in _locations(errors) if loc}:
        return _respond(
            ApiException(
                "bad_request",
                "No file was sent.",
                "Choose a CSV file with a date and a return column, then send it again.",
            )
        )
    return _respond(validation_error(errors, _ticker_of(request)))


async def _http_exception_handler(request: Request, exc: Exception) -> Response:
    assert isinstance(exc, StarletteHTTPException)
    path = request.url.path
    if path != API_PREFIX and not path.startswith(API_PREFIX + "/"):
        return await http_exception_handler(request, exc)
    shown = one_line(path)
    if exc.status_code == 404:
        return _respond(
            ApiException(
                "not_found",
                f"There is no API endpoint at {shown}.",
                "Check the address.",
            )
        )
    if exc.status_code == 405:
        return _respond(
            ApiException(
                "not_found",
                f"{shown} does not accept {request.method} requests.",
                "Check the address and the request method.",
                status=405,
            )
        )
    return _respond(
        ApiException(
            "bad_request",
            "The request could not be handled.",
            "Check the request against the API description at /docs.",
            status=exc.status_code,
        )
    )


_DOMAIN_EXCEPTIONS: tuple[type[Exception], ...] = (
    InsufficientHistoryError,
    DegenerateInputError,
    UnsupportedCurrencyError,
    PriceDataError,
    FactorDataError,
    FactorDownloadError,
    AmfiError,
    httpx.HTTPError,
    OSError,
    ValueError,
    ArithmeticError,
)


class _YahooRefusalMiddleware:
    """Answers a yfinance error with its ``ApiError``, in place of a per-class handler.

    A handler is registered by class, which would mean importing yfinance when the app is
    built. This sits outside the exception handlers, so it sees only what they did not take.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def tracked_send(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, tracked_send)
        except Exception as exc:
            if started or not _is_yahoo_refusal(exc):
                raise
            translated = to_api_exception(exc)
            logger.info("%s on %s: %s", translated.code, scope.get("path"), translated.message)
            await _respond(translated)(scope, receive, send)


def install_error_handlers(app: FastAPI) -> None:
    """Register the handlers that make every error body an ``ApiError``."""
    handler: Callable[[Request, Exception], Any] = _domain_exception_handler
    app.add_exception_handler(ApiException, _api_exception_handler)
    app.add_exception_handler(RequestValidationError, _validation_handler)
    app.add_exception_handler(StarletteHTTPException, _http_exception_handler)
    for cls in _DOMAIN_EXCEPTIONS:
        app.add_exception_handler(cls, handler)
    app.add_middleware(_YahooRefusalMiddleware)
