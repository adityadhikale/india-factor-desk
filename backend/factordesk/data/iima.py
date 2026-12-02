"""IIM Ahmedabad Indian Fama-French-Momentum factor library: discover, parse, reconcile, cache.

The source is the IIM Ahmedabad four-factor library (Agarwalla, Jacob and Varma, 2013):
``Mkt-RF`` (published as ``MF``, already the market excess return), ``SMB``, ``HML``, ``RF`` and
``Mom`` (published as ``WML``), in INR. Values in the CSV files are percent; this module returns
decimals. Missing values are literal ``NA`` and become NaN, never filled.

Weekend rows (special and Muhurat trading sessions) are real sessions and are kept. ``RF`` is
the holding-period return since the previous trading date, accruing calendar days, and is used as
published without annualisation/rescaling.

Monthly rows are stamped at calendar month-ends and must cover consecutive months. On refresh,
both the daily and monthly files of the same release are downloaded and reconciled: compounding
each month's daily rows (skipping NaN) must match the monthly file within ``1e-9``.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import logging
import os
import re
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, cast

import httpx
import numpy as np
import pandas as pd

from factordesk.config import get_settings
from factordesk.data.factors import (
    FactorDataError,
    FactorError,
    FactorStatus,
)
from factordesk.data.french import http_get
from factordesk.factor_sets import FACTOR_SET_SPECS

logger = logging.getLogger(__name__)

Frequency = Literal["daily", "monthly"]
Fetcher = Callable[[str], tuple[bytes, str | None]]
"""``fetch(url) -> (content, Last-Modified header)``; raises ``FactorDownloadError``."""

INDEX_URL = FACTOR_SET_SPECS["india"].source_url
DATA_BASE_URL = f"{INDEX_URL}DATA/"
CSV_SUFFIX = "_FourFactors_and_Market_Returns_{kind}_SurvivorshipBiasAdjusted.csv"
_RELEASE_PATTERN = re.compile(
    r"(\d{4}-\d{2})_FourFactors_and_Market_Returns_Daily_SurvivorshipBiasAdjusted\.csv"
)
_RELEASE_FORMAT = re.compile(r"^\d{4}-\d{2}$")

RAW_HEADER: tuple[str, ...] = ("Date", "SMB", "HML", "WML", "MF", "RF")
COLUMN_ALIASES: dict[str, str] = {
    "MF": "Mkt-RF",
    "SMB": "SMB",
    "HML": "HML",
    "WML": "Mom",
    "RF": "RF",
}
OUTPUT_COLUMNS: tuple[str, ...] = ("Mkt-RF", "SMB", "HML", "RF", "Mom")

_DATE_FORMAT: dict[Frequency, str] = {"daily": "%Y-%m-%d", "monthly": "%Y-%m"}
_ROW_PATTERN: dict[Frequency, re.Pattern[str]] = {
    "daily": re.compile(r"^\d{4}-\d{2}-\d{2}$"),
    "monthly": re.compile(r"^\d{4}-\d{2}$"),
}
_UTF8_BOM = b"\xef\xbb\xbf"

RECONCILE_TOLERANCE = 1e-9
STALE_AFTER_DAYS = 150
RETRY_ATTEMPT_GAP = timedelta(hours=12)

_LAST_ATTEMPT: dict[Path, datetime] = {}


@dataclass(frozen=True)
class IimaDataset:
    """One IIMA factor file and its validation rules."""

    key: str
    frequency: Frequency
    kind: str
    min_rows: int
    max_abs_factor: float
    rf_bounds: tuple[float, float]

    def url_for(self, release: str) -> str:
        return DATA_BASE_URL + release + CSV_SUFFIX.format(kind=self.kind)


DATASETS: dict[Frequency, IimaDataset] = {
    "daily": IimaDataset(
        key="four_daily",
        frequency="daily",
        kind="Daily",
        min_rows=7_500,
        max_abs_factor=0.5,
        rf_bounds=(0.0, 0.004),
    ),
    "monthly": IimaDataset(
        key="four_monthly",
        frequency="monthly",
        kind="Monthly",
        min_rows=360,
        max_abs_factor=0.5,
        rf_bounds=(0.0, 0.02),
    ),
}


# --------------------------------------------------------------------------- discovery & parsing
def discover_release(html: str) -> str:
    """Return the latest ``YYYY-MM`` release tag linked from the IIMA index page."""
    matches = _RELEASE_PATTERN.findall(html)
    if not matches:
        raise FactorDataError("IIMA index page did not link any daily four-factor CSV release")
    return max(matches)


def _check_release(release: str) -> str:
    cleaned = release.strip()
    if not _RELEASE_FORMAT.match(cleaned):
        raise FactorDataError(
            f"invalid IIMA release {release!r}; expected YYYY-MM (e.g. '2025-12')"
        )
    return cleaned


def _period_index(stamps: list[str], frequency: Frequency) -> pd.DatetimeIndex:
    """Daily ``YYYY-MM-DD`` stamps as dates; monthly ``YYYY-MM`` as calendar month-ends."""
    parsed = pd.to_datetime(stamps, format=_DATE_FORMAT[frequency])
    if frequency == "monthly":
        parsed = parsed + pd.offsets.MonthEnd(0)
    return pd.DatetimeIndex(parsed.to_numpy(), name="date")


def parse_iima_csv(
    raw: bytes,
    dataset: IimaDataset,
    *,
    min_rows: int | None = None,
    today: date | None = None,
) -> pd.DataFrame:
    """Parse an IIMA four-factor CSV into decimal returns.

    Pure and offline. ``min_rows`` overrides the dataset's row floor for short test excerpts.
    Raises ``FactorDataError`` on any structural, date, unit or plausibility problem.
    """
    floor = dataset.min_rows if min_rows is None else min_rows
    raw = raw.removeprefix(_UTF8_BOM)
    try:
        lines = [ln for ln in raw.decode("utf-8").splitlines() if ln.strip()]
    except UnicodeDecodeError as exc:
        raise FactorDataError(f"{dataset.key}: file is not valid UTF-8/ASCII: {exc}") from exc
    if not lines:
        raise FactorDataError(f"{dataset.key}: factor CSV is empty")

    header = tuple(tok.strip() for tok in lines[0].split(","))
    if header != RAW_HEADER:
        raise FactorDataError(
            f"{dataset.key}: unexpected header {list(header)}; expected {list(RAW_HEADER)}"
        )

    date_pat = _ROW_PATTERN[dataset.frequency]
    raw_cols = RAW_HEADER[1:]
    n_cols = len(raw_cols)
    stamps: list[str] = []
    values = np.empty((len(lines) - 1, n_cols), dtype=np.float64)

    for row_idx, ln in enumerate(lines[1:]):
        line_no = row_idx + 2
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) != len(RAW_HEADER):
            raise FactorDataError(
                f"{dataset.key}: row on line {line_no} has {len(parts)} fields, "
                f"expected {len(RAW_HEADER)}"
            )
        stamp = parts[0]
        if not date_pat.match(stamp):
            raise FactorDataError(
                f"{dataset.key}: invalid {dataset.frequency} date {stamp!r} on line {line_no}"
            )
        try:
            _period_index([stamp], dataset.frequency)
        except ValueError as exc:
            raise FactorDataError(
                f"{dataset.key}: invalid date {stamp!r} on line {line_no}"
            ) from exc
        stamps.append(stamp)

        for col_idx, cell in enumerate(parts[1:]):
            if cell == "NA":
                values[row_idx, col_idx] = np.nan
            else:
                try:
                    values[row_idx, col_idx] = float(cell)
                except ValueError as exc:
                    raise FactorDataError(
                        f"{dataset.key}: non-numeric value {cell!r} on line {line_no}: {exc}"
                    ) from exc

    if len(stamps) < floor:
        raise FactorDataError(
            f"{dataset.key}: only {len(stamps)} data rows; at least {floor} required"
        )

    index = _period_index(stamps, dataset.frequency)
    mapped_cols = [COLUMN_ALIASES[c] for c in raw_cols]
    frame = pd.DataFrame(values / 100.0, index=index, columns=mapped_cols)
    frame = frame.loc[:, list(OUTPUT_COLUMNS)]
    _validate_frame(frame, dataset, today)
    return frame


def _validate_frame(frame: pd.DataFrame, dataset: IimaDataset, today: date | None) -> None:
    index = pd.DatetimeIndex(frame.index)
    if index.has_duplicates:
        raise FactorDataError(
            f"{dataset.key}: duplicate date {index[index.duplicated()][0].date()}"
        )
    if not index.is_monotonic_increasing:
        bad = index[1:][np.asarray(index[1:] < index[:-1])][0]
        raise FactorDataError(f"{dataset.key}: dates are not increasing (at {bad.date()})")
    if dataset.frequency == "monthly" and len(index) > 1:
        months = index.to_period("M").asi8
        gaps = np.flatnonzero(np.diff(months) != 1)
        if gaps.size:
            after = pd.Timestamp(index[int(gaps[0])]).date()
            raise FactorDataError(f"{dataset.key}: months are not consecutive (after {after})")

    factor_cols = [c for c in OUTPUT_COLUMNS if c != "RF"]
    factor_values = frame.loc[:, factor_cols].to_numpy(dtype=np.float64)
    finite = factor_values[np.isfinite(factor_values)]
    if finite.size and float(np.max(np.abs(finite))) > dataset.max_abs_factor:
        raise FactorDataError(
            f"{dataset.key}: factor value {float(np.max(np.abs(finite))):.4f} outside "
            f"[-{dataset.max_abs_factor}, {dataset.max_abs_factor}] (decimal)"
        )
    rf = frame["RF"].to_numpy(dtype=np.float64)
    lo, hi = dataset.rf_bounds
    if bool(((rf < lo) | (rf > hi)).any()):
        raise FactorDataError(f"{dataset.key}: RF outside [{lo}, {hi}] (decimal per period)")

    last = pd.Timestamp(index[-1]).date()
    if today is not None and last > today + timedelta(days=1):
        raise FactorDataError(f"{dataset.key}: last date {last} is in the future (today {today})")


def reconcile_daily_monthly(
    daily: pd.DataFrame,
    monthly: pd.DataFrame,
    *,
    tolerance: float = RECONCILE_TOLERANCE,
) -> None:
    """Verify that compounding each month's daily returns reproduces the monthly file.

    Missing daily values (NaN) are skipped when compounding; if the monthly cell is NaN (such as
    the library's first month ``1993-10``), at least one daily value in that month must also be
    NaN. Raises ``FactorDataError`` on any month mismatch or discrepancy exceeding ``tolerance``.
    """
    daily_periods = pd.DatetimeIndex(daily.index).to_period("M")
    monthly_periods = pd.DatetimeIndex(monthly.index).to_period("M")

    daily_months = set(daily_periods)
    monthly_months = set(monthly_periods)
    if daily_months != monthly_months:
        missing_in_daily = sorted(str(m) for m in monthly_months - daily_months)
        extra_in_daily = sorted(str(m) for m in daily_months - monthly_months)
        raise FactorDataError(
            "IIMA daily/monthly month coverage mismatch "
            f"(missing_in_daily={missing_in_daily[:5]}, extra_in_daily={extra_in_daily[:5]})"
        )

    for m_idx, period in enumerate(monthly_periods):
        d_month = daily.loc[daily_periods == period]
        for col in OUTPUT_COLUMNS:
            m_val = float(monthly[col].iloc[m_idx])
            d_vals = d_month[col].to_numpy(dtype=np.float64)
            finite = d_vals[np.isfinite(d_vals)]
            if finite.size == 0:
                if np.isfinite(m_val):
                    raise FactorDataError(
                        f"IIMA reconciliation failed for {period} {col}: "
                        f"no finite daily values, monthly is {m_val:.8f}"
                    )
                continue
            compounded = float(np.prod(1.0 + finite, dtype=np.float64)) - 1.0
            if not np.isfinite(m_val):
                if finite.size == d_vals.size:
                    raise FactorDataError(
                        f"IIMA reconciliation failed for {period} {col}: "
                        f"compounded daily is {compounded:.8f}, monthly is NaN"
                    )
                continue
            diff = abs(compounded - m_val)
            if diff > tolerance:
                raise FactorDataError(
                    f"IIMA reconciliation failed for {period} {col}: "
                    f"compounded daily {compounded:.12f} vs monthly {m_val:.12f} "
                    f"(diff {diff:.2e} > {tolerance:.2e})"
                )


# --------------------------------------------------------------------------- cache
def _dir(data_dir: Path | None) -> Path:
    base = data_dir if data_dir is not None else get_settings().data_dir
    return Path(base) / "factors" / "iima"


def _atomic_write(path: Path, payload: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _read_cache(fdir: Path, key: str) -> tuple[pd.DataFrame, dict[str, Any]] | None:
    try:
        meta: Any = json.loads((fdir / f"{key}.json").read_text(encoding="utf-8"))
        frame = pd.read_parquet(fdir / f"{key}.parquet")
    except (OSError, ValueError) as exc:
        if (fdir / f"{key}.parquet").exists():
            logger.warning("Could not read the %s cache: %s", key, exc)
        return None
    if not isinstance(meta, dict):
        return None
    frame.index = pd.DatetimeIndex(frame.index, name="date")
    return frame, cast(dict[str, Any], meta)


def _stamped(frame: pd.DataFrame, meta: Mapping[str, Any]) -> pd.DataFrame:
    """Return ``frame`` with its IIMA vintage metadata in ``attrs``."""
    frame.attrs = {
        k: meta.get(k)
        for k in (
            "key",
            "factor_set",
            "currency",
            "vintage",
            "source_url",
            "downloaded_at",
            "last_modified",
            "sha256",
            "first_date",
            "last_date",
        )
    }
    return frame


def _write_dataset_cache(
    fdir: Path,
    dataset: IimaDataset,
    frame: pd.DataFrame,
    raw: bytes,
    release: str,
    last_modified: str | None,
    now: datetime,
) -> pd.DataFrame:
    buf = io.BytesIO()
    clean = frame.copy(deep=False)
    clean.attrs = {}
    clean.to_parquet(buf)
    meta: dict[str, Any] = {
        "key": dataset.key,
        "factor_set": "india",
        "currency": "INR",
        "vintage": release,
        "source_url": dataset.url_for(release),
        "downloaded_at": now.astimezone(UTC).isoformat(),
        "last_modified": last_modified,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "rows": len(frame),
        "first_date": cast(pd.Timestamp, frame.index[0]).date().isoformat(),
        "last_date": cast(pd.Timestamp, frame.index[-1]).date().isoformat(),
    }
    _atomic_write(fdir / f"{dataset.key}.parquet", buf.getvalue())
    _atomic_write(fdir / f"{dataset.key}.json", json.dumps(meta, indent=2).encode("utf-8"))
    return _stamped(frame, meta)


def _resolve_release(fetch: Fetcher) -> str:
    configured = get_settings().iima_release
    if configured is not None and configured.strip():
        return _check_release(configured)
    raw_html, _ = fetch(INDEX_URL)
    try:
        html = raw_html.decode("utf-8", errors="replace")
    except Exception as exc:  # pragma: no cover - bytes.decode with errors="replace" never fails
        raise FactorDataError(f"could not decode IIMA index page: {exc}") from exc
    return discover_release(html)


def _refresh(
    fdir: Path,
    frequency: Frequency,
    now: datetime,
    fetch: Fetcher,
) -> pd.DataFrame:
    """Download both daily and monthly files, reconcile, and atomically update both caches."""
    _LAST_ATTEMPT[fdir] = now
    release = _resolve_release(fetch)
    today = now.astimezone(UTC).date()

    daily_ds = DATASETS["daily"]
    monthly_ds = DATASETS["monthly"]

    raw_daily, lm_daily = fetch(daily_ds.url_for(release))
    raw_monthly, lm_monthly = fetch(monthly_ds.url_for(release))

    daily_frame = parse_iima_csv(raw_daily, daily_ds, today=today)
    monthly_frame = parse_iima_csv(raw_monthly, monthly_ds, today=today)
    reconcile_daily_monthly(daily_frame, monthly_frame)

    fdir.mkdir(parents=True, exist_ok=True)
    stamped_daily = _write_dataset_cache(
        fdir, daily_ds, daily_frame, raw_daily, release, lm_daily, now
    )
    stamped_monthly = _write_dataset_cache(
        fdir, monthly_ds, monthly_frame, raw_monthly, release, lm_monthly, now
    )
    return stamped_daily if frequency == "daily" else stamped_monthly


def _stale(meta: Mapping[str, Any], now: datetime) -> bool:
    try:
        last = date.fromisoformat(str(meta["last_date"]))
    except (KeyError, ValueError):
        return True
    return (now.astimezone(UTC).date() - last).days > STALE_AFTER_DAYS


def _retry_allowed(fdir: Path, meta: Mapping[str, Any], now: datetime) -> bool:
    attempts: list[datetime] = []
    last = _LAST_ATTEMPT.get(fdir)
    if last is not None:
        attempts.append(last)
    if meta.get("downloaded_at"):
        with contextlib.suppress(ValueError):
            attempts.append(datetime.fromisoformat(str(meta["downloaded_at"])))
    return not attempts or now - max(attempts) > RETRY_ATTEMPT_GAP


# --------------------------------------------------------------------------- public API
def load_india(
    frequency: Frequency = "daily",
    *,
    refresh: bool = False,
    data_dir: Path | None = None,
    now: datetime | None = None,
    fetch: Fetcher | None = None,
) -> pd.DataFrame:
    """Load the IIMA India four-factor + RF frame (decimals) at ``frequency`` from cache.

    Downloads when there is no cache, when ``refresh`` is True, or when the cached data are more
    than 150 days behind ``now`` and the last attempt was over 12 hours ago. A failed forced or
    first download raises (``FactorError``); a failed automatic refresh logs a warning and
    returns the cached data. Output columns are ``Mkt-RF, SMB, HML, RF, Mom`` with INR currency
    and vintage metadata in ``frame.attrs``.
    """
    if frequency not in DATASETS:
        raise ValueError(f"unknown frequency {frequency!r}; use 'daily' or 'monthly'")
    dataset = DATASETS[frequency]
    now = now or datetime.now(UTC)
    getter = http_get if fetch is None else fetch
    fdir = _dir(data_dir)
    cached = _read_cache(fdir, dataset.key)
    if cached is None or refresh:
        return _refresh(fdir, frequency, now, getter)
    frame, meta = cached
    if _stale(meta, now) and _retry_allowed(fdir, meta, now):
        try:
            return _refresh(fdir, frequency, now, getter)
        except (FactorError, httpx.HTTPError, OSError) as exc:
            logger.warning(
                "Automatic refresh of %s failed (%s); serving the cache", dataset.key, exc
            )
    return _stamped(frame, meta)


def iima_status(
    frequency: Frequency = "daily",
    data_dir: Path | None = None,
    now: datetime | None = None,
) -> FactorStatus | None:
    """Freshness and vintage of the cached IIMA factor file, or ``None`` if not cached."""
    if frequency not in DATASETS:
        raise ValueError(f"unknown frequency {frequency!r}; use 'daily' or 'monthly'")
    dataset = DATASETS[frequency]
    now = now or datetime.now(UTC)
    cached = _read_cache(_dir(data_dir), dataset.key)
    if cached is None:
        return None
    frame, meta = cached
    if frame.empty:
        return None
    try:
        first_d = date.fromisoformat(str(meta["first_date"]))
        last_d = date.fromisoformat(str(meta["last_date"]))
        dl_raw = meta.get("downloaded_at")
        dl_at = datetime.fromisoformat(str(dl_raw)) if dl_raw else None
        source_url = str(meta.get("source_url", INDEX_URL))
    except (KeyError, ValueError):
        first_d = cast(pd.Timestamp, frame.index[0]).date()
        last_d = cast(pd.Timestamp, frame.index[-1]).date()
        dl_at = None
        source_url = INDEX_URL
    days_behind = (now.astimezone(UTC).date() - last_d).days
    return FactorStatus(
        last_date=last_d,
        first_date=first_d,
        days_behind=days_behind,
        last_download_at=dl_at,
        source_url=source_url,
        stale=days_behind > STALE_AFTER_DAYS,
    )
