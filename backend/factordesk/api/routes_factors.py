"""Health, factor data status and refresh, and ticker suggestions (dashboard spec DB2.1)."""

from __future__ import annotations

import re
import tomllib
from datetime import date
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Annotated, cast

from fastapi import APIRouter, Depends, Query

from factordesk.api.errors import ApiException
from factordesk.api.runtime import Runtime, get_runtime
from factordesk.data.amfi import search_schemes
from factordesk.data.french import DEFAULT_FACTOR_SET, FactorSet
from factordesk.data.prices import PriceDataError, read_cached_security, validate_ticker
from factordesk.report.schema import (
    SCHEMA_VERSION,
    AmfiFundItem,
    AmfiFundSearch,
    ApiError,
    FactorDataStatus,
    Health,
    TickerSuggestion,
    TickerSuggestions,
)

router = APIRouter(prefix="/api")

_ERRORS: dict[int | str, dict[str, object]] = {
    503: {"model": ApiError, "description": "The data source could not be reached."},
    502: {"model": ApiError, "description": "The downloaded factor file failed validation."},
}

_PRICE_CACHE_NAME = re.compile(r"^(?P<ticker>.+)_(?P<day>\d{4}-\d{2}-\d{2})\.parquet$")


PYPROJECT = Path(__file__).resolve().parents[3] / "pyproject.toml"
"""The repository's ``pyproject.toml``; the Docker image has it at ``/app`` beside ``backend``."""


def package_version(pyproject: Path = PYPROJECT) -> str:
    """The installed factordesk version; else the version in ``pyproject.toml`` (a source tree,
    or the Docker image, which installs the dependencies only); else ``0+unknown``."""
    try:
        return version("factordesk")
    except PackageNotFoundError:
        pass
    try:
        data: dict[str, object] = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return "0+unknown"
    project = data.get("project")
    found = cast(dict[str, object], project).get("version") if isinstance(project, dict) else None
    return found if isinstance(found, str) and found else "0+unknown"


@router.get("/health")
async def get_health(runtime: Annotated[Runtime, Depends(get_runtime)]) -> Health:
    """Liveness, and the factor sets this server offers. Reads no disk and no network."""
    return Health(
        status="ok",
        version=package_version(),
        schema_version=SCHEMA_VERSION,
        factor_sets=list(runtime.deps.offered_factor_sets),
    )


@router.get("/factors/status")
async def get_factor_status(
    runtime: Annotated[Runtime, Depends(get_runtime)],
    factor_set: Annotated[
        FactorSet, Query(description="Regional factor set: us, europe, or india.")
    ] = DEFAULT_FACTOR_SET,
) -> FactorDataStatus:
    """Coverage and age of the cached factor file; ``available`` is false when none."""
    return await runtime.factor_status(factor_set)


@router.post("/factors/refresh", responses=_ERRORS)
async def refresh_factors(
    runtime: Annotated[Runtime, Depends(get_runtime)],
    factor_set: Annotated[
        FactorSet, Query(description="Regional factor set: us, europe, or india.")
    ] = DEFAULT_FACTOR_SET,
) -> FactorDataStatus:
    """Force a factor download. Calls made while one runs join it; a failure keeps the cache."""
    return await runtime.refresh_factors(factor_set)


def cached_tickers(price_dir: Path) -> dict[str, date]:
    """Tickers with a price cache file, each with its most recent fetch date.

    Files are named ``{TICKER}_{YYYY-MM-DD}.parquet``; anything else, and any name whose
    ticker part fails ``validate_ticker``, is ignored.
    """
    found: dict[str, date] = {}
    try:
        entries = list(price_dir.iterdir())
    except OSError:  # no cache directory yet: nothing was fetched
        return found
    for path in entries:
        match = _PRICE_CACHE_NAME.fullmatch(path.name)
        if match is None or not path.is_file():
            continue
        try:
            ticker = validate_ticker(match["ticker"])
            day = date.fromisoformat(match["day"])
        except (PriceDataError, ValueError):
            continue
        if ticker not in found or day > found[ticker]:
            found[ticker] = day
    return found


def _cached_name(price_dir: Path, ticker: str) -> str | None:
    """The company name from the security cache, or None. Reads one small file, no network."""
    found = read_cached_security(price_dir, ticker)
    return None if found is None else found.name


def suggest(price_dir: Path, q: str, limit: int) -> TickerSuggestions:
    prefix = q.upper()
    matches = [(t, d) for t, d in cached_tickers(price_dir).items() if t.startswith(prefix)]
    matches.sort(key=lambda item: (-item[1].toordinal(), item[0]))
    return TickerSuggestions(
        items=[
            TickerSuggestion(ticker=t, last_fetched=d, name=_cached_name(price_dir, t))
            for t, d in matches[:limit]
        ]
    )


@router.get("/funds", responses=_ERRORS)
async def search_funds(
    runtime: Annotated[Runtime, Depends(get_runtime)],
    q: Annotated[str, Query(description="Scheme name or code substring.")] = "",
    limit: Annotated[int, Query(ge=1, le=50, description="Maximum results.")] = 20,
) -> AmfiFundSearch:
    """Search AMFI growth mutual-fund schemes by name, AMC, or scheme code."""
    if not q.strip():
        return AmfiFundSearch(items=[])
    loader = runtime.deps.load_schemes
    if loader is None:
        raise ApiException(
            "network",
            "AMFI mutual-fund search is not available on this server.",
            "Try again later.",
        )
    schemes = await runtime.run(loader, runtime.deps.now())
    matches = search_schemes(q, schemes, limit=limit, growth_only=True)
    return AmfiFundSearch(
        items=[
            AmfiFundItem(
                scheme_code=s.scheme_code,
                scheme_name=s.display_label,
                plan=s.plan,
                amc=s.amc,
                category=s.category,
                isin=s.isin,
            )
            for s in matches
        ]
    )


@router.get("/tickers")
async def get_tickers(
    runtime: Annotated[Runtime, Depends(get_runtime)],
    q: Annotated[str, Query(max_length=12)] = "",
    limit: Annotated[int, Query(ge=1, le=20)] = 8,
) -> TickerSuggestions:
    """Tickers already fetched (prefix match, newest first), with the company name when its
    metadata is cached. Makes no network call."""
    return await runtime.run(suggest, runtime.deps.data_dir / "prices", q, limit)
