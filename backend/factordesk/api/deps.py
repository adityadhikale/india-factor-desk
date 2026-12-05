"""Everything the API needs from the outside world, injected (dashboard spec DB1).

``AppDeps`` holds the price provider, the factor loader and status reader, the clock and the
directories. Tests build it from fakes; ``default_deps`` wires the real data layer. Importing
this module reads no disk and no network.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal, get_args

import pandas as pd

from factordesk.api.currency_ctx import CurrencySources, default_sources
from factordesk.config import get_settings
from factordesk.data.factors import (
    FactorDownloadError,
    FactorStatus,
    factor_status,
    load_ff5_daily,
)
from factordesk.data.french import FactorSet
from factordesk.data.prices import PriceProvider, YFinanceProvider

if TYPE_CHECKING:
    from factordesk.data.amfi import AmfiFundHistory, AmfiScheme
    from factordesk.section_hooks.context import (
        EnergyInput,
        IndiaMacroInput,
        MacroInput,
        SectionInputs,
        WorldBenchmarkInput,
    )

logger = logging.getLogger(__name__)


FREE_HOST_REPORT_CACHE_SIZE = 6
"""Reports (and range answers, and portfolios) kept in memory with ``FREE_HOST``: enough for a
few visitors at once, small enough to stay well inside a 512 MB plan."""


def utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class AppDeps:
    """Injected collaborators of the API.

    ``load_factors(refresh, now)`` returns the factor frame (downloading when asked or
    needed). ``factor_status(now)`` describes the cached file, or None when nothing is cached.
    """

    price_provider: PriceProvider
    load_factors: Callable[[bool, datetime], pd.DataFrame]
    factor_status: Callable[[datetime], FactorStatus | None]
    now: Callable[[], datetime]
    data_dir: Path
    static_dir: Path | None
    max_workers: int = 2
    report_cache_size: int = 32
    refresh_portfolios: Callable[[datetime], None] | None = None
    """Checks the portfolio files against the site; runs after a factor refresh. Raises
    ``FactorDownloadError`` when they cannot be refreshed. ``None``: nothing to refresh."""
    load_section_inputs: Callable[[datetime], SectionInputs] | None = None
    """Extra data of the optional report sections (the portfolio files of the shrunk betas),
    loaded once per day and vintage. ``None``: none, so those sections are not computed."""
    load_world_benchmark: Callable[[], WorldBenchmarkInput] | None = None
    """The ACWI history of the world beta, refreshed by the new days on every report build (the
    refresh makes no network call while the cache holds the latest completed trading day).
    Never raises. ``None``: not wired, so the world beta is not computed."""
    load_europe_benchmark: Callable[[], WorldBenchmarkInput] | None = None
    """The IEUR history of the Europe block of the world beta, refreshed like the ACWI one.
    Never raises. ``None``: not wired, so the Europe block is null."""
    load_india_benchmark: Callable[[], WorldBenchmarkInput] | None = None
    """The Nifty 50 (^NSEI) history of the India block of the world beta. Never raises."""
    load_em_benchmark: Callable[[], WorldBenchmarkInput] | None = None
    """The MSCI EM (EEM) history of the EM block of the world beta. Never raises."""
    load_macro: Callable[[], MacroInput] | None = None
    """The fund histories and the dollar index of the macro section, refreshed like the world
    beta proxies (the dollar file is cached per day). Never raises. ``None``: not wired, so the
    macro section is not computed."""
    load_india_macro: Callable[[], IndiaMacroInput] | None = None
    """India macro legs (Gold ETF, Brent, INR/USD, 10Y G-Sec). Never raises."""
    load_energy: Callable[[], EnergyInput] | None = None
    """Brent, Henry Hub and KRBN of the energy section, refreshed like the macro funds (the FRED
    files are cached per day). Never raises. ``None``: not wired, so the energy section is not
    computed."""
    load_ff6: Callable[[datetime], pd.DataFrame] | None = None
    """The daily FF6 frame (FF5 + RF + ``Mom``, ``data.french.load_ff6("daily")``). It feeds the
    FF6 model and the alpha strip of every report. May raise ``FactorError``: an FF6 report then
    fails, an FF5 report falls back to ``load_factors`` without the strip. ``None``: not wired, so
    FF6 is refused and FF5 reports have no alpha strip."""
    load_set_frame: Mapping[FactorSet, Callable[[datetime], pd.DataFrame]] | None = None
    """Daily factor frames by regional set (e.g. ``"europe"``, ``"india"``). May raise
    ``FactorError``: the request then fails. ``None`` or missing key: that set is refused."""
    set_status: Callable[[FactorSet, datetime], FactorStatus | None] | None = None
    """Optional status lookup for non-US factor sets."""
    refresh_set: Callable[[FactorSet, datetime], None] | None = None
    """Optional forced refresh for non-US factor sets."""
    set_stamp: Callable[[FactorSet], str | None] | None = None
    """Cheap identity of a factor set's current build (the India nowcast, rebuilt in the
    background); a new value makes the service drop what it cached on the old build. ``None``
    or a ``None`` answer: the set is cached per vintage and day only."""
    load_nowcast_monthly: Callable[[datetime], pd.DataFrame] | None = None
    """The monthly India nowcast frame (``data.india_nowcast``) for uploaded track records.
    ``None``: not wired, so a monthly upload on the nowcast set is refused."""
    load_schemes: Callable[[datetime], list[AmfiScheme]] | None = None
    """AMFI scheme master loader for ``GET /api/funds``."""
    load_fund: Callable[[str, datetime], AmfiFundHistory] | None = None
    """AMFI fund NAV history loader for ``MF:<scheme_code>`` reports."""
    currency: CurrencySources | None = None
    """Exchange rates and the euro cash rate of the EUR view. ``None``: not wired, so the EUR view
    is refused with a 503 (and a listing in another currency cannot be converted)."""

    def __post_init__(self) -> None:
        if self.max_workers < 1:
            raise ValueError("max_workers must be at least 1")
        if self.report_cache_size < 1:
            raise ValueError("report_cache_size must be at least 1")

    @property
    def offered_factor_sets(self) -> tuple[FactorSet, ...]:
        """The factor sets this server can report on: US always, the others when wired."""
        wired = self.load_set_frame or {}
        return tuple(s for s in get_args(FactorSet) if s == "us" or s in wired)


def default_deps(static_dir: Path | None = None) -> AppDeps:
    """Wire the real providers, the UTC clock and the configured data directory."""
    settings = get_settings()
    data_dir = Path(settings.data_dir).resolve()
    logger.info("factordesk data directory: %s", data_dir)
    if settings.free_host:
        logger.info("FREE_HOST: the India nowcast is not offered and fewer reports are kept")

    def load_factors(refresh: bool, now: datetime) -> pd.DataFrame:
        return load_ff5_daily(refresh=refresh, data_dir=data_dir, now=now)

    def load_ff6_daily(now: datetime) -> pd.DataFrame:
        from factordesk.data.french import load_ff6

        return load_ff6("daily", data_dir=data_dir, now=now)

    def load_europe_ff6_daily(now: datetime) -> pd.DataFrame:
        from factordesk.data.french import load_ff6

        return load_ff6("daily", data_dir=data_dir, now=now, factor_set="europe")

    def load_india_daily(now: datetime) -> pd.DataFrame:
        from factordesk.data.iima import load_india

        return load_india("daily", data_dir=data_dir, now=now)

    def load_nowcast(frequency: Literal["daily", "monthly"], now: datetime) -> pd.DataFrame:
        from factordesk.data.india_nowcast import load_india_nowcast

        # A stale build is served while the new one is built in the background
        return load_india_nowcast(
            frequency, provider=price_provider, data_dir=data_dir, now=now, background=True
        )

    def set_stamp_fn(factor_set: FactorSet) -> str | None:
        if factor_set != "india_nowcast":
            return None
        from factordesk.data.india_nowcast import nowcast_stamp

        return nowcast_stamp(data_dir)

    def load_nowcast_daily(now: datetime) -> pd.DataFrame:
        return load_nowcast("daily", now)

    def set_status_fn(factor_set: FactorSet, now: datetime) -> FactorStatus | None:
        if factor_set == "india_nowcast":
            from factordesk.data.india_nowcast import nowcast_status

            return nowcast_status("daily", data_dir=data_dir, now=now)
        if factor_set == "us":
            return factor_status(data_dir=data_dir, now=now)
        if factor_set == "india":
            from factordesk.data.iima import iima_status

            return iima_status("daily", data_dir=data_dir, now=now)
        return None

    def refresh_set_fn(factor_set: FactorSet, now: datetime) -> None:
        if factor_set == "india_nowcast":
            from factordesk.data.india_nowcast import load_india_nowcast

            load_india_nowcast(
                "daily", provider=price_provider, refresh=True, data_dir=data_dir, now=now
            )
        elif factor_set == "india":
            from factordesk.data.iima import load_india

            load_india("daily", refresh=True, data_dir=data_dir, now=now)
        elif factor_set == "europe":
            from factordesk.data.french import load_ff6

            load_ff6("daily", refresh=True, data_dir=data_dir, now=now, factor_set="europe")
        else:
            load_ff5_daily(refresh=True, data_dir=data_dir, now=now)

    def status(now: datetime) -> FactorStatus | None:
        return factor_status(data_dir=data_dir, now=now)

    def section_inputs(now: datetime) -> SectionInputs:
        from factordesk.section_hooks.context import SectionInputs
        from factordesk.section_hooks.shrunk import load_shrinkage_inputs

        status = factor_status(data_dir=data_dir, now=now)
        return SectionInputs(
            shrinkage_portfolios=load_shrinkage_inputs(
                now,
                offline=False,
                data_dir=data_dir,
                factor_last_date=None if status is None else status.last_date,
            )
        )

    def refresh_portfolios(now: datetime) -> None:
        from factordesk.data.portfolios import PortfolioError
        from factordesk.section_hooks.shrunk import refresh_shrinkage_inputs

        try:
            refresh_shrinkage_inputs(now, data_dir=data_dir)
        except PortfolioError as exc:
            raise FactorDownloadError(str(exc)) from exc

    price_provider = YFinanceProvider(cache_dir=data_dir / "prices", now=utc_now)

    def world_benchmark() -> WorldBenchmarkInput:
        from factordesk.section_hooks.world_beta import load_world_benchmark

        return load_world_benchmark(price_provider)

    def europe_benchmark() -> WorldBenchmarkInput:
        from factordesk.analytics.world_beta import EUROPE_TICKER
        from factordesk.section_hooks.world_beta import load_world_benchmark

        return load_world_benchmark(price_provider, EUROPE_TICKER)

    def india_benchmark() -> WorldBenchmarkInput:
        from factordesk.analytics.world_beta import NIFTY50_TICKER
        from factordesk.section_hooks.world_beta import load_world_benchmark

        return load_world_benchmark(price_provider, NIFTY50_TICKER)

    def em_benchmark() -> WorldBenchmarkInput:
        from factordesk.analytics.world_beta import EM_TICKER
        from factordesk.section_hooks.world_beta import load_world_benchmark

        return load_world_benchmark(price_provider, EM_TICKER)

    def macro() -> MacroInput:
        from factordesk.section_hooks.macro import load_macro_input

        return load_macro_input(price_provider, data_dir=data_dir, now=utc_now())

    def india_macro() -> IndiaMacroInput:
        from factordesk.section_hooks.macro import load_india_macro_input

        return load_india_macro_input(price_provider, data_dir=data_dir, now=utc_now())

    def energy() -> EnergyInput:
        from factordesk.section_hooks.energy import load_energy_input

        return load_energy_input(price_provider, data_dir=data_dir, now=utc_now())

    def load_schemes_fn(now: datetime) -> list[AmfiScheme]:
        from factordesk.data.amfi import load_scheme_master

        return load_scheme_master(data_dir=data_dir, now=now)

    def load_fund_fn(code: str, now: datetime) -> AmfiFundHistory:
        from factordesk.data.amfi import load_fund_nav

        return load_fund_nav(code, data_dir=data_dir, now=now)

    return AppDeps(
        price_provider=price_provider,
        load_factors=load_factors,
        factor_status=status,
        now=utc_now,
        data_dir=data_dir,
        static_dir=static_dir,
        refresh_portfolios=refresh_portfolios,
        load_section_inputs=section_inputs,
        load_world_benchmark=world_benchmark,
        load_europe_benchmark=europe_benchmark,
        load_india_benchmark=india_benchmark,
        load_em_benchmark=em_benchmark,
        load_macro=macro,
        load_india_macro=india_macro,
        load_energy=energy,
        load_ff6=load_ff6_daily,
        report_cache_size=FREE_HOST_REPORT_CACHE_SIZE if settings.free_host else 32,
        load_set_frame={
            "europe": load_europe_ff6_daily,
            "india": load_india_daily,
            # The nowcast build needs more memory than a free host has (docs/hosting.md)
            **({} if settings.free_host else {"india_nowcast": load_nowcast_daily}),
        },
        load_nowcast_monthly=None
        if settings.free_host
        else lambda now: load_nowcast("monthly", now),
        set_status=set_status_fn,
        refresh_set=refresh_set_fn,
        set_stamp=set_stamp_fn,
        load_schemes=load_schemes_fn,
        load_fund=load_fund_fn,
        currency=default_sources(data_dir),
    )
