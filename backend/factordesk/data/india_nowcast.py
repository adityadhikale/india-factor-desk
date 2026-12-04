"""India factor nowcast set (``india_nowcast``): the IIMA library extended to the latest session.

Inputs, all downloaded at run time (never committed):

- the IIMA daily and monthly library (``data.iima``);
- the NSE Nifty Total Market constituent list (``UNIVERSE_URL``), with each stock's shares
  outstanding from Yahoo, refreshed every ``UNIVERSE_MAX_AGE_DAYS``;
- Yahoo adjusted closes of every constituent, of the Nifty 500 (``MARKET_TICKER``, the market
  proxy and the nowcast calendar), the Nifty 50 and the HML proxies (``HML_PROXY_TICKERS``);
- the FRED monthly 3-month interbank rate for India (``RATE_SERIES``).

``analytics.nowcast.build_nowcast`` calibrates each factor on the overlap with IIMA and extends
it; the result and its holdout checks are cached under ``<data_dir>/factors/india_nowcast/`` and
rebuilt at most once per NSE session (``latest_completed_session``).

Known limits, also stated in every report on this set: the universe is today's constituent list
(survivorship bias in the calibration history); market caps are adjusted closes times today's
share count; HML has no free book-value source, so it is a proxy (low confidence); momentum is not
nowcast, so Carhart and the alpha strip stop at the IIMA last date.
"""

from __future__ import annotations

import io
import json
import logging
import os
import tempfile
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, cast

import httpx
import pandas as pd

from factordesk.analytics.nowcast import (
    NowcastInputs,
    NowcastResult,
    NowcastSettings,
    SortSettings,
    build_nowcast,
    monthly_extension,
    sort_factors,
)
from factordesk.config import get_settings
from factordesk.data.audit import audit_history
from factordesk.data.factors import FactorDataError, FactorError, FactorStatus
from factordesk.data.fred import FredError, load_fred_series
from factordesk.data.french import http_get
from factordesk.data.iima import load_india
from factordesk.data.prices import (
    BatchPriceProvider,
    PriceDataError,
    PriceHistory,
    latest_completed_session,
    validate_ticker,
)
from factordesk.factor_sets import FACTOR_SET_SPECS

logger = logging.getLogger(__name__)

Frequency = Literal["daily", "monthly"]
Fetcher = Callable[[str], tuple[bytes, str | None]]
SharesFetcher = Callable[[str], float | None]
"""``shares(ticker) -> shares outstanding`` (``None`` when unknown)."""

UNIVERSE_URL = "https://nsearchives.nseindia.com/content/indices/ind_niftytotalmarket_list.csv"
UNIVERSE_LABEL = "NSE Nifty Total Market constituents"
UNIVERSE_SERIES = "EQ"
UNIVERSE_MAX_AGE_DAYS = 30
MIN_UNIVERSE = 200
"""Fewer usable constituents than this (list, shares or prices) and the build is refused."""
MARKET_TICKER = "^CRSLDX"
"""Nifty 500 (price index): the market proxy and the calendar of the nowcast rows."""
LARGE_CAP_TICKER = "^NSEI"
"""Nifty 50: the leg every HML spread is measured against."""
HML_PROXY_TICKERS: tuple[str, ...] = (
    "NV20BEES.NS",
    "PSUBNKBEES.NS",
    "CPSEETF.NS",
    "^CNXMETAL",
    "^CNXIT",
    "^CNXPSUBANK",
    "^CNXENERGY",
    "^NSEBANK",
    "^CNXFMCG",
    "^CNXPHARMA",
    "^CNXAUTO",
    "^CNXREALTY",
    "^CNXINFRA",
)
"""Value-leaning funds and sector indices; each enters HML as its return minus the Nifty 50's."""
RATE_SERIES = "INDIR3TIB01STM"
"""FRED (OECD): India 3-month interbank rate, monthly average, annual percent."""
RATE_MAX_AGE_DAYS = 62
CALIBRATION_START = date(2012, 1, 1)
REBUILD_RETRY_GAP = timedelta(hours=6)
SORT_SETTINGS = SortSettings()
NOWCAST_SETTINGS = NowcastSettings(calibration_start=CALIBRATION_START)
SOURCE_URL = FACTOR_SET_SPECS["india_nowcast"].source_url

FETCH_CHUNK = 50
"""Tickers downloaded per batch call, so a build can say how far its download has come."""
PROGRESS_POLL_SECONDS = 2.0
"""How often a request waiting on a running build re-reads its progress."""

type ProgressFn = Callable[[int, int], None]
"""Called with (prices fetched so far, prices to fetch) after each download batch."""

_LAST_ATTEMPT: dict[Path, datetime] = {}
_PROGRESS: dict[Path, tuple[int, int]] = {}
"""Prices fetched and to fetch of the build running for each cache directory."""
_BUILDS: dict[Path, threading.Thread] = {}
"""The background build running for each cache directory (at most one)."""
_BUILDS_LOCK = threading.Lock()


class NowcastBuildError(FactorDataError):
    """The nowcast could not be built (too few inputs, or a factor could not be calibrated)."""


# --------------------------------------------------------------------------- universe
def parse_universe_csv(raw: bytes) -> tuple[str, ...]:
    """Yahoo tickers (``<Symbol>.NS``) of the ``EQ`` series rows of an NSE index list CSV."""
    try:
        table = pd.read_csv(io.BytesIO(raw), dtype=str)
    except (ValueError, pd.errors.ParserError) as exc:
        raise NowcastBuildError(f"unreadable constituent list: {exc}") from exc
    table.columns = [str(c).strip() for c in table.columns]
    if "Symbol" not in table.columns:
        raise NowcastBuildError("the constituent list has no 'Symbol' column")
    if "Series" in table.columns:
        table = table.loc[table["Series"].str.strip() == UNIVERSE_SERIES]
    out: list[str] = []
    for symbol in table["Symbol"].dropna():
        try:
            ticker = validate_ticker(f"{str(symbol).strip()}.NS")
        except PriceDataError:
            logger.warning("Skipping constituent %r: not a valid ticker", symbol)
            continue
        if ticker not in out:
            out.append(ticker)
    return tuple(out)


def yahoo_shares(ticker: str) -> float | None:
    """Shares outstanding from Yahoo ``fast_info`` (``None`` when Yahoo has none)."""
    import yfinance as yf  # pyright: ignore[reportMissingTypeStubs]

    try:
        value = yf.Ticker(ticker).fast_info["shares"]
    except (KeyError, ValueError, TypeError, httpx.HTTPError, OSError) as exc:
        logger.info("No share count for %s: %s", ticker, exc)
        return None
    if value is None:
        return None
    shares = float(value)
    return shares if shares > 0 else None


def _dir(data_dir: Path | None) -> Path:
    base = data_dir if data_dir is not None else get_settings().data_dir
    return Path(base) / "factors" / "india_nowcast"


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return cast(dict[str, Any], data) if isinstance(data, dict) else None


def load_universe(
    fdir: Path,
    now: datetime,
    fetch: Fetcher,
    shares_fetcher: SharesFetcher,
    *,
    refresh: bool = False,
) -> tuple[dict[str, float], str]:
    """Constituents with a positive share count, and the list's download date (cached)."""
    path = fdir / "universe.json"
    cached = None if refresh else _read_json(path)
    if cached is not None:
        try:
            as_of = date.fromisoformat(str(cached["as_of"]))
            shares_raw = cast(dict[str, Any], cached["shares"])
            if (now.astimezone(UTC).date() - as_of).days <= UNIVERSE_MAX_AGE_DAYS:
                return {str(k): float(v) for k, v in shares_raw.items()}, as_of.isoformat()
        except (KeyError, ValueError, TypeError):
            logger.warning("Unreadable nowcast universe cache; downloading again")
    raw, _ = fetch(UNIVERSE_URL)
    tickers = parse_universe_csv(raw)
    shares: dict[str, float] = {}
    for ticker in tickers:
        value = shares_fetcher(ticker)
        if value is not None and value > 0:
            shares[ticker] = float(value)
    if len(shares) < MIN_UNIVERSE:
        raise NowcastBuildError(
            f"only {len(shares)} of {len(tickers)} constituents have a share count "
            f"(need {MIN_UNIVERSE})"
        )
    as_of = now.astimezone(UTC).date().isoformat()
    payload = {
        "as_of": as_of,
        "source_url": UNIVERSE_URL,
        "listed": len(tickers),
        "shares": shares,
    }
    _atomic_write(path, json.dumps(payload, indent=1).encode("utf-8"))
    return shares, as_of


# --------------------------------------------------------------------------- inputs
def _adj_close(history: PriceHistory) -> pd.Series:
    adj = history.frame["adj_close"].astype("float64")
    return adj.where(adj > 0)


def _returns_on(history: PriceHistory, calendar: pd.DatetimeIndex) -> pd.Series:
    adj = _adj_close(history).reindex(calendar)
    return adj / adj.shift(1) - 1.0


def _fetch_all(
    provider: BatchPriceProvider,
    tickers: Sequence[str],
    on_progress: ProgressFn | None = None,
) -> dict[str, PriceHistory]:
    """The histories of ``tickers``; a constituent whose prices fail the audit is left out.

    A history with audit errors would bend the size sort and the calibration, so it is dropped
    from the universe and logged, never used silently. The download runs in batches of
    ``FETCH_CHUNK``; ``on_progress`` hears the count after each one.
    """
    histories: dict[str, PriceHistory] = {}
    total = len(tickers)
    for start in range(0, total, FETCH_CHUNK):
        result = provider.fetch_many(list(tickers[start : start + FETCH_CHUNK]))
        for failure in result.failures:
            logger.info("Nowcast input %s unavailable: %s", failure.ticker, failure.message)
        histories.update(result.histories)
        if on_progress is not None:
            on_progress(min(start + FETCH_CHUNK, total), total)
    kept: dict[str, PriceHistory] = {}
    for ticker, history in histories.items():
        errors = [f for f in audit_history(history).findings if f.severity == "error"]
        if errors:
            codes = ", ".join(sorted({e.code for e in errors}))
            logger.info("Nowcast input %s left out: price audit errors (%s)", ticker, codes)
            continue
        kept[ticker] = history
    return kept


def gather_inputs(
    library: pd.DataFrame,
    shares: Mapping[str, float],
    histories: Mapping[str, PriceHistory],
    rate_pct: pd.Series,
) -> tuple[NowcastInputs, dict[str, Any]]:
    """The ``NowcastInputs`` from downloaded histories, plus counts for the metadata. Pure."""
    if MARKET_TICKER not in histories:
        raise NowcastBuildError(f"the market proxy {MARKET_TICKER} could not be loaded")
    if LARGE_CAP_TICKER not in histories:
        raise NowcastBuildError(f"the large-cap index {LARGE_CAP_TICKER} could not be loaded")
    market_adj = _adj_close(histories[MARKET_TICKER]).dropna()
    calendar = pd.DatetimeIndex(market_adj.index, name="date")
    market = (market_adj / market_adj.shift(1) - 1.0).rename("market")
    large = _returns_on(histories[LARGE_CAP_TICKER], calendar)
    spreads = {
        t: _returns_on(histories[t], calendar) - large for t in HML_PROXY_TICKERS if t in histories
    }
    if not spreads:
        raise NowcastBuildError("none of the HML proxies could be loaded")
    stocks = {t: _adj_close(histories[t]).reindex(calendar) for t in shares if t in histories}
    if len(stocks) < MIN_UNIVERSE:
        raise NowcastBuildError(
            f"prices of only {len(stocks)} constituents could be loaded (need {MIN_UNIVERSE})"
        )
    prices = pd.DataFrame(stocks, index=calendar)
    sorted_factors = sort_factors(prices, shares, SORT_SETTINGS)
    inputs = NowcastInputs(
        library=library,
        market=market,
        sorted_factors=sorted_factors.frame,
        hml_spreads=pd.DataFrame(spreads, index=calendar),
        rate=_rate_on(rate_pct, calendar),
    )
    last_formation = sorted_factors.formations[-1] if sorted_factors.formations else None
    counts: dict[str, Any] = {
        "universe_priced": len(stocks),
        "hml_proxies": sorted(spreads),
        "last_formation": None if last_formation is None else asdict(last_formation),
    }
    return inputs, counts


def _rate_on(rate_pct: pd.Series, calendar: pd.DatetimeIndex) -> pd.Series:
    from factordesk.analytics.nowcast import daily_rate_accrual

    return daily_rate_accrual(rate_pct.dropna(), calendar, max_age_days=RATE_MAX_AGE_DAYS)


# --------------------------------------------------------------------------- cache
def _meta_of(
    result: NowcastResult,
    library: pd.DataFrame,
    counts: Mapping[str, Any],
    universe_as_of: str,
    universe_size: int,
    session: date,
    now: datetime,
) -> dict[str, Any]:
    def _jsonable(obj: object) -> Any:
        if isinstance(obj, date):
            return obj.isoformat()
        raise TypeError(type(obj).__name__)

    base = dict(library.attrs)
    meta: dict[str, Any] = {
        "factor_set": "india_nowcast",
        "currency": "INR",
        "vintage": base.get("vintage"),
        "source_url": SOURCE_URL,
        "library_source_url": base.get("source_url"),
        "downloaded_at": now.astimezone(UTC).isoformat(),
        "session": session.isoformat(),
        "library_last_date": result.library_last_date.isoformat(),
        "nowcast_first_date": None
        if result.nowcast_first_date is None
        else result.nowcast_first_date.isoformat(),
        "nowcast_last_date": None
        if result.nowcast_last_date is None
        else result.nowcast_last_date.isoformat(),
        "excluded_rows": [d.isoformat() for d in result.excluded_rows],
        "universe": {
            "source_url": UNIVERSE_URL,
            "label": UNIVERSE_LABEL,
            "as_of": universe_as_of,
            "with_shares": universe_size,
            **counts,
        },
        "rate_series": RATE_SERIES,
        "market_ticker": MARKET_TICKER,
        "pass_correlation": NOWCAST_SETTINGS.pass_correlation,
        "checks": [asdict(c) for c in result.checks],
        "calibrations": [asdict(c) for c in result.calibrations],
    }
    return cast(dict[str, Any], json.loads(json.dumps(meta, default=_jsonable)))


def _write(fdir: Path, daily: pd.DataFrame, monthly: pd.DataFrame, meta: Mapping[str, Any]) -> None:
    for key, frame in (("daily", daily), ("monthly", monthly)):
        clean = frame.copy(deep=False)
        clean.attrs = {}
        buf = io.BytesIO()
        clean.to_parquet(buf)
        _atomic_write(fdir / f"{key}.parquet", buf.getvalue())
    _atomic_write(fdir / "meta.json", json.dumps(meta, indent=1).encode("utf-8"))


def _read(fdir: Path, frequency: Frequency) -> tuple[pd.DataFrame, dict[str, Any]] | None:
    meta = _read_json(fdir / "meta.json")
    if meta is None:
        return None
    try:
        frame = pd.read_parquet(fdir / f"{frequency}.parquet")
    except (OSError, ValueError) as exc:
        logger.warning("Could not read the nowcast cache: %s", exc)
        return None
    frame.index = pd.DatetimeIndex(frame.index, name="date")
    return frame, meta


def _stamped(frame: pd.DataFrame, meta: Mapping[str, Any], frequency: Frequency) -> pd.DataFrame:
    frame.attrs = {
        "key": f"india_nowcast_{frequency}",
        "factor_set": "india_nowcast",
        "currency": "INR",
        "vintage": meta.get("vintage"),
        "source_url": meta.get("source_url"),
        "downloaded_at": meta.get("downloaded_at"),
        "first_date": cast(pd.Timestamp, frame.index[0]).date().isoformat(),
        "last_date": cast(pd.Timestamp, frame.index[-1]).date().isoformat(),
        "nowcast": dict(meta),
    }
    return frame


def _build(
    fdir: Path,
    now: datetime,
    session: date,
    *,
    data_dir: Path | None,
    provider: BatchPriceProvider,
    fetch: Fetcher,
    shares_fetcher: SharesFetcher,
    rate_fetch: Callable[[str], str] | None,
    refresh_universe: bool,
    on_progress: ProgressFn | None = None,
) -> dict[Frequency, pd.DataFrame]:
    _LAST_ATTEMPT[fdir] = now
    library = load_india("daily", data_dir=data_dir, now=now)
    library_monthly = load_india("monthly", data_dir=data_dir, now=now)
    # The small downloads first, so a missing input fails before the long price batch.
    try:
        loaded = load_fred_series(RATE_SERIES, data_dir=data_dir, now=now, fetch=rate_fetch)
        rate = loaded.values  # noqa: PD011 (a field of FredSeries)
    except FredError as exc:
        raise NowcastBuildError(f"the short rate {RATE_SERIES} is unavailable: {exc}") from exc
    shares, as_of = load_universe(fdir, now, fetch, shares_fetcher, refresh=refresh_universe)
    tickers = [MARKET_TICKER, LARGE_CAP_TICKER, *HML_PROXY_TICKERS, *shares]

    def record(done: int, total: int) -> None:
        _PROGRESS[fdir] = (done, total)
        if on_progress is not None:
            on_progress(done, total)

    try:
        histories = _fetch_all(provider, tickers, record)
    finally:
        _PROGRESS.pop(fdir, None)
    inputs, counts = gather_inputs(library, shares, histories, rate)
    try:
        result = build_nowcast(inputs, NOWCAST_SETTINGS)
    except ValueError as exc:
        raise NowcastBuildError(str(exc)) from exc
    monthly = monthly_extension(result.frame, library_monthly, result.nowcast_last_date)
    meta = _meta_of(result, library, counts, as_of, len(shares), session, now)
    _write(fdir, result.frame, monthly, meta)
    logger.info(
        "India nowcast built: library to %s, nowcast %s to %s",
        result.library_last_date,
        result.nowcast_first_date,
        result.nowcast_last_date,
    )
    return {
        "daily": _stamped(result.frame, meta, "daily"),
        "monthly": _stamped(monthly, meta, "monthly"),
    }


def _due(meta: Mapping[str, Any], session: date) -> bool:
    try:
        return date.fromisoformat(str(meta["session"])) < session
    except (KeyError, ValueError):
        return True


def _retry_allowed(fdir: Path, now: datetime) -> bool:
    last = _LAST_ATTEMPT.get(fdir)
    return last is None or now - last > REBUILD_RETRY_GAP


def _start_background(fdir: Path, build: Callable[[], object]) -> threading.Thread:
    """Run ``build`` in a daemon thread unless one already runs for ``fdir``; the running one is
    returned either way. A failure is logged: the cache keeps serving."""
    with _BUILDS_LOCK:
        running = _BUILDS.get(fdir)
        if running is not None and running.is_alive():
            return running

        def work() -> None:
            try:
                build()
            except Exception as exc:  # a background build must never kill its thread silently
                logger.warning("Background nowcast build failed (%s); serving the cache", exc)
            finally:
                with _BUILDS_LOCK:
                    if _BUILDS.get(fdir) is threading.current_thread():
                        del _BUILDS[fdir]

        thread = threading.Thread(target=work, name="nowcast-build", daemon=True)
        _BUILDS[fdir] = thread
        thread.start()
        return thread


def nowcast_building(data_dir: Path | None = None) -> bool:
    """True while a background build runs for the cache in ``data_dir``."""
    with _BUILDS_LOCK:
        running = _BUILDS.get(_dir(data_dir))
    return running is not None and running.is_alive()


def build_progress_text(done: int, total: int) -> str:
    """The step detail a report shows while the first nowcast build downloads its prices."""
    return f"Building the India nowcast: {done} of {total} prices downloaded"


def _report_progress(done: int, total: int) -> None:
    from factordesk import progress

    progress.detail("factors", build_progress_text(done, total))


def _wait_for(fdir: Path, running: threading.Thread) -> None:
    """Wait for the running build, telling the report how far its download has come."""
    while running.is_alive():
        running.join(PROGRESS_POLL_SECONDS)
        state = _PROGRESS.get(fdir)
        if state is not None:
            _report_progress(*state)


def nowcast_stamp(data_dir: Path | None = None) -> str | None:
    """Identity of the cached build (its session and build time), or None when nothing is
    cached. Cheap: reads the metadata file only. A new build gives a new stamp."""
    meta = _read_json(_dir(data_dir) / "meta.json")
    if meta is None:
        return None
    return f"{meta.get('session')}|{meta.get('downloaded_at')}"


# --------------------------------------------------------------------------- public API
def load_india_nowcast(
    frequency: Frequency = "daily",
    *,
    provider: BatchPriceProvider,
    refresh: bool = False,
    data_dir: Path | None = None,
    now: datetime | None = None,
    fetch: Fetcher | None = None,
    shares_fetcher: SharesFetcher | None = None,
    rate_fetch: Callable[[str], str] | None = None,
    background: bool = False,
) -> pd.DataFrame:
    """The IIMA frame extended by the nowcast (``Mkt-RF, SMB, HML, RF, Mom``; ``Mom`` NaN after
    the IIMA last date), in INR, with the build metadata in ``attrs["nowcast"]``.

    Built when there is no cache, when ``refresh`` is True (which also re-downloads the
    constituent list), or when the cache predates the latest completed NSE session and the last
    attempt was over six hours ago. A failed forced or first build raises ``FactorError``; a
    failed automatic rebuild logs a warning and serves the cache.

    With ``background`` (the server), an automatic rebuild of a stale cache runs in a background
    thread (one at a time) and the cache is served at once; the next call after the build reads
    the new frame. With no cache at all the first build runs inline (it waits for a background
    build already running instead of starting a second one).
    """
    if frequency not in ("daily", "monthly"):
        raise ValueError(f"unknown frequency {frequency!r}; use 'daily' or 'monthly'")
    now = now or datetime.now(UTC)
    fdir = _dir(data_dir)
    session = latest_completed_session(now.astimezone(UTC), LARGE_CAP_TICKER)

    def build(on_progress: ProgressFn | None = None) -> pd.DataFrame:
        return _build(
            fdir,
            now,
            session,
            data_dir=data_dir,
            provider=provider,
            fetch=http_get if fetch is None else fetch,
            shares_fetcher=yahoo_shares if shares_fetcher is None else shares_fetcher,
            rate_fetch=rate_fetch,
            refresh_universe=refresh,
            on_progress=on_progress,
        )[frequency]

    cached = _read(fdir, frequency)
    if cached is None and not refresh and background:
        with _BUILDS_LOCK:
            running = _BUILDS.get(fdir)
        if running is not None and running.is_alive():
            _wait_for(fdir, running)  # the first build is already under way: wait for it
            cached = _read(fdir, frequency)
    if cached is None or refresh:
        return build(_report_progress)  # the report waits for it: say how far it has come
    frame, meta = cached
    if _due(meta, session) and _retry_allowed(fdir, now):
        if background:
            _LAST_ATTEMPT[fdir] = now  # no second start while this one runs or just failed
            _start_background(fdir, build)
            logger.info("Nowcast rebuild started in the background; serving the cached build")
            return _stamped(frame, meta, frequency)
        try:
            return build()
        except (FactorError, httpx.HTTPError, OSError) as exc:
            logger.warning("Automatic nowcast rebuild failed (%s); serving the cache", exc)
    return _stamped(frame, meta, frequency)


def warm_nowcast(
    *, provider: BatchPriceProvider, data_dir: Path | None = None, now: datetime | None = None
) -> threading.Thread | None:
    """Start a background build at server start when the cache is missing or stale, so the
    first nowcast report does not wait for it. Returns the build thread, or None when the cache
    is current. Never raises."""
    now = now or datetime.now(UTC)
    fdir = _dir(data_dir)
    cached = _read(fdir, "daily")
    session = latest_completed_session(now.astimezone(UTC), LARGE_CAP_TICKER)
    if cached is not None and not _due(cached[1], session):
        return None

    def build() -> object:
        _LAST_ATTEMPT[fdir] = now
        return _build(
            fdir,
            now,
            session,
            data_dir=data_dir,
            provider=provider,
            fetch=http_get,
            shares_fetcher=yahoo_shares,
            rate_fetch=None,
            refresh_universe=False,
        )

    logger.info("Nowcast cache is missing or stale: building it in the background")
    return _start_background(fdir, build)


def nowcast_status(
    frequency: Frequency = "daily",
    data_dir: Path | None = None,
    now: datetime | None = None,
) -> FactorStatus | None:
    """Freshness of the cached nowcast frame, or ``None`` when nothing is cached."""
    now = now or datetime.now(UTC)
    cached = _read(_dir(data_dir), frequency)
    if cached is None or cached[0].empty:
        return None
    frame, meta = cached
    first_d = cast(pd.Timestamp, frame.index[0]).date()
    last_d = cast(pd.Timestamp, frame.index[-1]).date()
    downloaded = meta.get("downloaded_at")
    try:
        dl_at = datetime.fromisoformat(str(downloaded)) if downloaded else None
    except ValueError:
        dl_at = None
    session = latest_completed_session(now.astimezone(UTC), LARGE_CAP_TICKER)
    return FactorStatus(
        last_date=last_d,
        first_date=first_d,
        days_behind=(now.astimezone(UTC).date() - last_d).days,
        last_download_at=dl_at,
        source_url=SOURCE_URL,
        stale=_due(meta, session),
    )
