"""Command-line interface.

Usage::

    factordesk report TICKER [--out DIR] [--open] [--json]
    factordesk factors refresh        (factor file and the portfolio files of the shrunk betas)
    factordesk factors status
    factordesk serve [--host HOST] [--port PORT] [--static DIR] [--dev] [--open]

Exit codes: 0 success; 1 data problem (unknown ticker, too little history, invalid factor
file, inputs that cannot support a regression); 2 usage error (for serve also: the dashboard
is not built, or the port is busy); 3 network failure; 4 output location refused or not
writable. Every failure prints exactly one line on stderr.
"""

from __future__ import annotations

import argparse
import importlib
import ipaddress
import logging
import socket
import sys
import threading
import time
import webbrowser
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pandas as pd

from factordesk.analytics.sample import DegenerateInputError, InsufficientHistoryError
from factordesk.config import get_settings
from factordesk.data.factors import (
    FactorDataError,
    FactorDownloadError,
    FactorStatus,
    factor_status,
    load_ff5_daily,
)
from factordesk.data.portfolios import PortfolioError, refresh_portfolio_frames
from factordesk.data.prices import (
    PriceDataError,
    PriceProvider,
    UnsupportedCurrencyError,
    validate_ticker,
)

EXIT_OK = 0
EXIT_DATA = 1
EXIT_USAGE = 2
EXIT_NETWORK = 3
EXIT_OUTPUT = 4

PROG = "factordesk"

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
_PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_STATIC_DIR = _PACKAGE_DIR.parents[1] / "frontend" / "dist"
"""The built page in a source checkout, found from the package location."""
PACKAGED_STATIC_DIR = _PACKAGE_DIR / "web"
"""The built page copied into the package; this is where a wheel carries it."""
_IN_CHECKOUT = (
    _PACKAGE_DIR.parent.name == "backend" and (_PACKAGE_DIR.parents[1] / "pyproject.toml").is_file()
)
"""True when running from the repository (``backend/factordesk`` beside ``pyproject.toml``)."""
_BUILD_COMMAND = "npm --prefix frontend run build"
_OPEN_WAIT_SECONDS = 15.0
_PRELOAD_MODULES = ("factordesk.pipeline", "yfinance")
"""Slow to import and needed only by the first report; loaded in the background by serve."""

logger = logging.getLogger(__name__)


def resolve_static_dir(checkout_dist: Path, packaged: Path) -> Path:
    """The folder ``serve`` uses when ``--static`` is not given.

    A built ``frontend/dist`` in a checkout wins (a developer's latest build). Otherwise the
    copy inside the package is used, which is the only one in a wheel. When neither holds an
    ``index.html`` the checkout path is returned, so the error names the folder to build.
    """
    for candidate in (checkout_dist, packaged):
        if (candidate / "index.html").is_file():
            return candidate
    return checkout_dist


def default_static_dir() -> Path:
    """``resolve_static_dir`` applied to this install's own folders."""
    return resolve_static_dir(DEFAULT_STATIC_DIR, PACKAGED_STATIC_DIR)


STALE_BUILD_WARNING = (
    "The dashboard page is older than its source. Run `make build` "
    "(or `make setup` after a package change), then restart."
)


def stale_build_warning(frontend_dir: Path) -> str | None:
    """The warning to print when the built page is older than its source, else ``None``.

    Compares the newest modification time under ``frontend/src`` and of ``frontend/package.json``
    with ``frontend/dist/index.html``. A folder without ``src`` (an installed wheel) has nothing to
    compare, so no warning. A missing ``index.html`` counts as older than any source.
    """
    source = frontend_dir / "src"
    if not source.is_dir():
        return None
    newest = 0.0
    for path in [*source.rglob("*"), frontend_dir / "package.json"]:
        try:
            if path.is_file():
                newest = max(newest, path.stat().st_mtime)
        except OSError:
            continue
    built = frontend_dir / "dist" / "index.html"
    try:
        built_at = built.stat().st_mtime
    except OSError:
        return STALE_BUILD_WARNING
    return STALE_BUILD_WARNING if built_at < newest else None


def _err(message: str) -> None:
    print(f"{PROG}: error: {message}", file=sys.stderr)


def _iso_date(text: str) -> date:
    """argparse type for ``--start`` and ``--end``: a calendar date written YYYY-MM-DD."""
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a date in the form YYYY-MM-DD") from None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Fama-French 5-factor analysis of one ticker's daily returns.",
        epilog="Exit codes: 0 ok, 1 data problem, 2 usage, 3 network, 4 output location.",
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    rep = sub.add_parser("report", help="build the factor report for a ticker")
    rep.add_argument("ticker", help="ticker symbol, e.g. RELIANCE.NS or SPY")
    rep.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output directory (default: current directory); never the data cache",
    )
    rep.add_argument("--open", action="store_true", help="open the HTML report in a browser")
    rep.add_argument("--json", action="store_true", help="also write the report as JSON")
    rep.add_argument(
        "--start",
        type=_iso_date,
        default=None,
        metavar="YYYY-MM-DD",
        help="first requested date (default: the start of the price history)",
    )
    rep.add_argument(
        "--end",
        type=_iso_date,
        default=None,
        metavar="YYYY-MM-DD",
        help="last requested date (default: the end of the price history)",
    )
    rep.add_argument(
        "--factor-set",
        choices=("us", "europe", "india", "india_nowcast"),
        default="us",
        help="regional factor set (default: us)",
    )
    rep.add_argument(
        "--model",
        choices=("ff3", "ff5", "ff6", "carhart"),
        default=None,
        help="regression model (default: ff5 for us/europe, carhart for india, ff3 for "
        "india_nowcast)",
    )
    rep.add_argument(
        "--ccy",
        choices=("USD", "EUR", "INR"),
        default=None,
        help="reference currency (default: factor set native currency)",
    )
    rep.add_argument(
        "--frequency",
        choices=("daily", "monthly"),
        default="daily",
        help="factor frequency (default: daily)",
    )

    fac = sub.add_parser("factors", help="manage the cached Fama-French factor file")
    fac_sub = fac.add_subparsers(dest="factors_command", required=True, metavar="ACTION")
    fac_ref = fac_sub.add_parser(
        "refresh", help="download the latest factor file and portfolio files now"
    )
    fac_ref.add_argument(
        "--set",
        dest="factor_set",
        choices=("us", "europe", "india", "india_nowcast"),
        default="us",
        help="factor set to refresh (default: us)",
    )
    fac_stat = fac_sub.add_parser("status", help="show the cached factor file's coverage and age")
    fac_stat.add_argument(
        "--set",
        dest="factor_set",
        choices=("us", "europe", "india", "india_nowcast"),
        default="us",
        help="factor set to inspect (default: us)",
    )

    srv = sub.add_parser("serve", help="serve the local dashboard (API and built web page)")
    srv.add_argument(
        "--host", default=DEFAULT_HOST, help=f"address to listen on (default: {DEFAULT_HOST})"
    )
    srv.add_argument(
        "--port", type=int, default=DEFAULT_PORT, help=f"port (default: {DEFAULT_PORT})"
    )
    srv.add_argument(
        "--static",
        type=Path,
        default=None,
        metavar="DIR",
        help="folder with the built page (default: frontend/dist in a checkout, else the page "
        "shipped in the package)",
    )
    srv.add_argument(
        "--dev",
        action="store_true",
        help="API only, restarting on code changes; the page comes from the Vite dev server",
    )
    srv.add_argument("--open", action="store_true", help="open the dashboard in a browser")
    return parser


def _inside(path: Path, parent: Path) -> bool:
    return path.resolve().is_relative_to(parent.resolve())


def _print_status(status: FactorStatus) -> None:
    downloaded = status.last_download_at.isoformat() if status.last_download_at else "unknown"
    print(f"Factors: Fama-French 5 factors, daily, {status.first_date} to {status.last_date}")
    print(
        f"Age: {status.days_behind} days behind today"
        + (" (stale: older than 40 days)" if status.stale else "")
    )
    print(f"Downloaded: {downloaded}")
    print(f"Source: {status.source_url}")


def _cmd_factors(action: str, now: datetime, factor_set: str = "us") -> int:
    if factor_set == "india_nowcast":
        from factordesk.data.india_nowcast import load_india_nowcast, nowcast_status
        from factordesk.data.prices import YFinanceProvider

        if action == "status":
            status = nowcast_status("daily", now=now)
            if status is None:
                _err(
                    "no India nowcast cached; run 'factordesk factors refresh --set india_nowcast'"
                )
                return EXIT_DATA
            _print_status(status)
            return EXIT_OK
        try:
            frame = load_india_nowcast(
                "daily",
                provider=YFinanceProvider(cache_dir=Path(get_settings().data_dir) / "prices"),
                refresh=True,
                now=now,
            )
        except (FactorDownloadError, httpx.HTTPError, OSError) as exc:
            _err(f"could not download the nowcast inputs ({exc}); check your network connection")
            return EXIT_NETWORK
        except FactorDataError as exc:
            _err(f"the India nowcast could not be built ({exc}); the cache was kept")
            return EXIT_DATA
        meta = frame.attrs.get("nowcast", {})
        print(
            f"India nowcast rebuilt: IIMA to {meta.get('library_last_date')}, "
            f"nowcast to {meta.get('nowcast_last_date')}."
        )
        for check in meta.get("checks", []):
            corr = check.get("daily_corr")
            shown = "n/a" if corr is None else f"{corr:.2f}"
            print(f"  {check['target']:<7} {check['status']:<17} holdout daily corr {shown}")
        status = nowcast_status("daily", now=now)
        if status is not None:
            _print_status(status)
        return EXIT_OK
    if factor_set == "india":
        from factordesk.data.iima import iima_status, load_india

        if action == "status":
            status = iima_status("daily", now=now)
            if status is None:
                _err("no India factor data cached; run 'factordesk factors refresh --set india'")
                return EXIT_DATA
            _print_status(status)
            return EXIT_OK
        try:
            load_india("daily", refresh=True, now=now)
        except (FactorDownloadError, httpx.HTTPError, OSError) as exc:
            _err(f"could not download the IIMA factor file ({exc}); check your network connection")
            return EXIT_NETWORK
        except FactorDataError as exc:
            _err(f"the downloaded IIMA factor file failed validation ({exc}); the cache was kept")
            return EXIT_DATA
        status = iima_status("daily", now=now)
        if status is None:  # pragma: no cover
            _err("refresh finished but no India factor data is cached")
            return EXIT_DATA
        print("India factor file refreshed.")
        _print_status(status)
        return EXIT_OK
    if factor_set == "europe":
        from factordesk.data.french import load_ff6

        if action == "status":
            _err(
                "status is not supported for europe; run 'factordesk factors refresh --set europe'"
            )
            return EXIT_USAGE
        try:
            load_ff6("daily", refresh=True, now=now, factor_set="europe")
        except (FactorDownloadError, httpx.HTTPError, OSError) as exc:
            _err(f"could not download the Europe factor file ({exc}); check your network")
            return EXIT_NETWORK
        except FactorDataError as exc:
            _err(f"the downloaded Europe factor file failed validation ({exc})")
            return EXIT_DATA
        print("Europe factor files refreshed.")
        return EXIT_OK
    if action == "status":
        status = factor_status(now=now)
        if status is None:
            _err("no factor data cached; run 'factordesk factors refresh'")
            return EXIT_DATA
        _print_status(status)
        return EXIT_OK
    try:
        load_ff5_daily(refresh=True, now=now)
    except (FactorDownloadError, httpx.HTTPError, OSError) as exc:
        _err(f"could not download the factor file ({exc}); check your network connection")
        return EXIT_NETWORK
    except FactorDataError as exc:
        _err(f"the downloaded factor file failed validation ({exc}); the cache was kept")
        return EXIT_DATA
    status = factor_status(now=now)
    if status is None:  # pragma: no cover - a successful refresh always writes the cache
        _err("refresh finished but no factor data is cached")
        return EXIT_DATA
    print("Factor file refreshed.")
    _print_status(status)
    try:  # the prior of the shrunk betas follows the factor data (one action refreshes both)
        refresh_portfolio_frames(Path(get_settings().data_dir), now)
    except PortfolioError as exc:
        _err(f"{exc} The factor file was refreshed.")
        return EXIT_NETWORK
    print("Portfolio files for the shrunk betas refreshed.")
    return EXIT_OK


def _cmd_report(
    args: argparse.Namespace,
    price_provider: PriceProvider | None,
    factors: pd.DataFrame | None,
    now: datetime,
) -> int:
    # Imported here: yfinance is heavy and only the report command needs it.
    from yfinance.exceptions import YFException  # pyright: ignore[reportMissingTypeStubs]

    from factordesk.pipeline import build_report
    from factordesk.report import dump_report, write_report

    try:
        symbol = validate_ticker(str(args.ticker))
    except PriceDataError:
        _err(
            f"invalid ticker {args.ticker!r}: use 1-12 letters, digits or . ^ = - "
            "(for example SPY or BRK-B)"
        )
        return EXIT_DATA
    start: date | None = args.start
    end: date | None = args.end
    if start is not None and end is not None and start > end:
        _err(f"--start {start} is after --end {end}")
        return EXIT_USAGE

    out_dir: Path = args.out if args.out is not None else Path.cwd()
    data_dir = Path(get_settings().data_dir)
    if _inside(out_dir, data_dir):
        _err(f"refusing to write into the data cache folder {data_dir}; choose another --out")
        return EXIT_OUTPUT

    try:
        report = build_report(
            symbol,
            price_provider=price_provider,
            factors=factors,
            now=now,
            start=start,
            end=end,
            factor_set=getattr(args, "factor_set", "us"),
            model=getattr(args, "model", None),
            reference_currency=getattr(args, "ccy", None),
            frequency=getattr(args, "frequency", "daily"),
        )
    except InsufficientHistoryError as exc:
        _err(
            f"{symbol} has {exc.n} daily returns that line up with the factor data; at least "
            f"{exc.required} (about two years) are required"
            + (f": {exc.detail}" if exc.detail else "")
        )
        return EXIT_DATA
    except DegenerateInputError as exc:
        _err(f"cannot analyse {symbol}: {exc.reason}")
        return EXIT_DATA
    except UnsupportedCurrencyError as exc:
        _err(str(exc))
        return EXIT_DATA
    except PriceDataError as exc:
        _err(f"{exc}. Check the symbol; if it is right, check your network connection")
        return EXIT_DATA
    except FactorDataError as exc:
        _err(f"the factor file failed validation ({exc})")
        return EXIT_DATA
    except (FactorDownloadError, httpx.HTTPError, OSError) as exc:
        _err(f"network problem while fetching data ({exc}); check your connection")
        return EXIT_NETWORK
    except YFException as exc:
        _err(f"Yahoo Finance refused the request ({exc}); try again later")
        return EXIT_NETWORK
    except (ValueError, ArithmeticError) as exc:
        # Last resort (D30): a numerical or validation error that no rule above anticipated
        # must still end as one line, never a traceback. The traceback goes to the debug log.
        logger.debug("report for %s failed", symbol, exc_info=True)
        message = " ".join(str(exc).split()) or type(exc).__name__
        _err(f"could not compute the report for {symbol}: {message}")
        return EXIT_DATA

    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        html_path = write_report(report, out_dir / f"{symbol}_report.html")
        written = [html_path]
        if args.json:
            json_path = out_dir / f"{symbol}_report.json"
            dump_report(report, json_path)
            written.append(json_path)
    except OSError as exc:
        _err(f"could not write the report to {out_dir} ({exc})")
        return EXIT_OUTPUT

    r2 = report.regression.r2
    print(
        f"{symbol}: n = {report.data.n_obs}, {report.data.actual_start} to "
        f"{report.data.actual_end} (factors through {report.data.factors_last_date}); "
        f"R2 = {'n/a' if r2 is None else f'{r2:.4f}'}"
    )
    for path in written:
        print(f"Wrote {path}")
    if args.open:
        webbrowser.open(html_path.resolve().as_uri())
    return EXIT_OK


def _is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def _reachable_host(host: str) -> str:
    """A host a client can connect to: a wildcard bind address is reached through loopback."""
    bare = host.strip("[]")
    if bare in ("0.0.0.0", ""):
        return "127.0.0.1"
    if bare in ("::", "0:0:0:0:0:0:0:0"):
        return "::1"
    return bare


def _browser_url(host: str, port: int) -> str:
    reachable = _reachable_host(host)
    return f"http://[{reachable}]:{port}/" if ":" in reachable else f"http://{reachable}:{port}/"


def _port_problem(host: str, port: int) -> str | None:
    """Why ``host:port`` cannot be listened on, or None when it can (bind, then release)."""
    bare = host.strip("[]")
    try:
        infos = socket.getaddrinfo(bare, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)
    except socket.gaierror:
        return f"cannot resolve the host {host!r}"
    family, kind, proto, _, address = infos[0]
    with socket.socket(family, kind, proto) as probe:
        if sys.platform != "win32":  # uvicorn sets this too; on Windows it would hide a busy port
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(address)
        except OSError:
            return f"port {port} on {host} is already in use; stop the other program or pass --port"
    return None


def _wait_until_listening(probe_host: str, port: int) -> bool:
    """Poll until ``probe_host:port`` accepts a connection; False after the wait limit."""
    deadline = time.monotonic() + _OPEN_WAIT_SECONDS
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((probe_host, port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.2)
    return False


def _open_when_ready(host: str, port: int) -> None:
    """Open the browser once the server accepts connections (in a daemon thread)."""
    url = _browser_url(host, port)
    probe_host = _reachable_host(host)

    def wait_then_open() -> None:
        _wait_until_listening(probe_host, port)
        webbrowser.open(url)

    threading.Thread(target=wait_then_open, name="open-browser", daemon=True).start()


def _preload_when_ready(host: str, port: int) -> None:
    """Load the report code once the server is listening (in a daemon thread).

    The statistics stack (statsmodels, scipy) and yfinance take seconds to import and are
    needed only by the first report, so the server starts without them. Importing them in the
    background means a first report does not wait for them. No network call is made.
    """
    probe_host = _reachable_host(host)

    def preload() -> None:
        if not _wait_until_listening(probe_host, port):
            return
        try:
            for name in _PRELOAD_MODULES:
                importlib.import_module(name)
        except Exception:  # a failed import surfaces on the first report instead
            logger.debug("background preload failed", exc_info=True)

    threading.Thread(target=preload, name="preload-report-code", daemon=True).start()


def _warm_nowcast_when_ready(host: str, port: int, deps: object) -> None:
    """Once the server listens, start the nowcast build in the background when its cache is
    missing or stale (daemon thread), so the first nowcast report does not wait ~15 minutes."""
    probe_host = _reachable_host(host)

    def warm() -> None:
        if not _wait_until_listening(probe_host, port):
            return
        try:
            from factordesk.data.india_nowcast import warm_nowcast

            warm_nowcast(
                provider=getattr(deps, "price_provider"),  # noqa: B009
                data_dir=getattr(deps, "data_dir"),  # noqa: B009
            )
        except Exception:  # a failed warm-up leaves the build to the first nowcast report
            logger.warning("nowcast warm-up failed", exc_info=True)

    threading.Thread(target=warm, name="warm-nowcast", daemon=True).start()


def _cmd_serve(args: argparse.Namespace) -> int:
    # Imported here: the web stack is heavy and only this command needs it.
    import uvicorn

    host = str(args.host)
    port = int(args.port)
    if not 1 <= port <= 65535:
        _err(f"invalid port {port}: use a number from 1 to 65535")
        return EXIT_USAGE
    static_dir: Path = args.static if args.static is not None else default_static_dir()
    if not args.dev and not (static_dir / "index.html").is_file():
        if args.static is None and not _IN_CHECKOUT:
            _err("this install has no dashboard files; reinstall factordesk, or use --static DIR")
        elif args.static is None:
            _err(
                f"the dashboard is not built; run '{_BUILD_COMMAND}' first, or use --dev (API only)"
            )
        else:
            _err(f"no built dashboard in {static_dir} (index.html is missing); check --static")
        return EXIT_USAGE
    problem = _port_problem(host, port)
    if problem is not None:
        _err(problem)
        return EXIT_USAGE
    if not _is_loopback(host):
        print(
            f"{PROG}: warning: {host} is not a loopback address and the dashboard has no "
            "login; anyone who can reach it can use it",
            file=sys.stderr,
        )

    if args.static is None and not args.dev:
        stale = stale_build_warning(DEFAULT_STATIC_DIR.parent)
        if stale is not None:
            print(f"{PROG}: warning: {stale}", file=sys.stderr)
    logging.getLogger("factordesk").setLevel(logging.INFO)  # the server logs one line per step

    print(f"Dashboard: {_browser_url(host, port)}" + (" (API only, dev)" if args.dev else ""))
    if args.open:
        _open_when_ready(host, port)
    if not args.dev:
        _preload_when_ready(host, port)
    if args.dev:
        uvicorn.run(
            "factordesk.api.main:create_dev_app",
            factory=True,
            reload=True,
            reload_dirs=[str(Path(__file__).resolve().parent)],
            host=host,
            port=port,
        )
    else:
        from factordesk.api.deps import default_deps
        from factordesk.api.main import create_app

        deps = default_deps(static_dir)
        _warm_nowcast_when_ready(host, port, deps)
        uvicorn.run(create_app(deps), host=host, port=port)
    return EXIT_OK


def main(
    argv: Sequence[str] | None = None,
    *,
    price_provider: PriceProvider | None = None,
    factors: pd.DataFrame | None = None,
    now: datetime | None = None,
) -> int:
    """Entry point. Providers, factors and the clock are injectable for offline tests."""
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    parser = _parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:  # argparse exits on --help (0) and on usage errors (2)
        return int(exc.code) if isinstance(exc.code, int) else EXIT_USAGE
    if args.command == "serve":
        return _cmd_serve(args)
    when = now if now is not None else datetime.now(UTC)
    if args.command == "factors":
        return _cmd_factors(str(args.factors_command), when, str(getattr(args, "factor_set", "us")))
    return _cmd_report(args, price_provider, factors, when)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
