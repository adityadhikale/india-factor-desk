"""AMFI India mutual-fund scheme master and NAV history loader.

Downloads and caches:
- Scheme master from AMFI ``NAVAll.txt`` (refreshed daily under ``<data_dir>/amfi/``).
- Daily NAV history per scheme from ``api.mfapi.in`` (with a parser for ``portal.amfiindia.com``
  chunked history text as well), cached under ``<data_dir>/amfi/`` and appended incrementally.

Rules:
- Growth plans only: IDCW / dividend / bonus plans are refused with ``AmfiPlanError`` because
  payout drops in NAV would read as investment losses.
- Direct vs Regular plan is preserved in the scheme metadata and display label.
- Duplicate dates and non-positive NAVs (``<= 0``) are recorded as ``AuditFinding`` entries and
  never dropped silently.
"""

from __future__ import annotations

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
from typing import Any, cast

import httpx
import numpy as np
import pandas as pd

from factordesk.config import get_settings
from factordesk.data.audit import AuditFinding

logger = logging.getLogger(__name__)

NAV_ALL_URL = "https://www.amfiindia.com/spages/NAVAll.txt"
PORTAL_NAV_HISTORY_URL = "https://portal.amfiindia.com/DownloadNAVHistoryReport_Po.aspx"
MFAPI_NAV_URL_TEMPLATE = "https://api.mfapi.in/mf/{scheme_code}"

SCHEME_CACHE_TTL = timedelta(hours=24)
NAV_CACHE_TTL = timedelta(hours=24)
DOWNLOAD_TIMEOUT_S = 20.0
_USER_AGENT = "factordesk-amfi-loader/0.1"

_SCHEME_CODE_RE = re.compile(r"^\d{4,10}$")
_NON_GROWTH_RE = re.compile(r"\b(idcw|dividend|div|payout|reinvest|re-invest|bonus)\b", re.I)

Fetcher = Callable[[str], bytes]
"""``fetch(url) -> raw bytes``; raises ``AmfiDownloadError``."""


class AmfiError(Exception):
    """Base error for AMFI mutual-fund data loading."""


class AmfiDownloadError(AmfiError):
    """AMFI or mirror endpoint could not be reached."""


class AmfiDataError(AmfiError):
    """AMFI response is malformed or scheme was not found."""


class AmfiPlanError(AmfiError):
    """Requested scheme is an IDCW / dividend / non-growth plan."""


@dataclass(frozen=True)
class AmfiScheme:
    """One mutual-fund scheme from the AMFI scheme master."""

    scheme_code: str
    scheme_name: str
    plan: str
    option: str
    amc: str
    category: str
    isin: str | None = None
    last_nav: float | None = None
    last_date: date | None = None

    @property
    def is_growth(self) -> bool:
        """True when the option/name is a growth plan (not IDCW / dividend / bonus)."""
        text = f"{self.option} {self.scheme_name}"
        if _NON_GROWTH_RE.search(text):
            return False
        if self.option:
            return "growth" in self.option.lower()
        return True

    @property
    def display_label(self) -> str:
        """Human-readable label including Direct vs Regular plan when known."""
        if self.plan and self.plan.lower() not in self.scheme_name.lower():
            return f"{self.scheme_name} ({self.plan})"
        return self.scheme_name


@dataclass(frozen=True)
class AmfiFundHistory:
    """Validated NAV history for one growth mutual fund scheme."""

    scheme: AmfiScheme
    frame: pd.DataFrame
    """``DatetimeIndex`` named ``date`` (tz-naive, unique, increasing) and float ``nav`` column."""
    fetched_at: datetime
    source: str
    findings: tuple[AuditFinding, ...] = ()


# --------------------------------------------------------------------------- HTTP & atomic cache
def http_get_bytes(url: str) -> bytes:
    """Download ``url`` with a bounded timeout; raises ``AmfiDownloadError``."""
    try:
        with httpx.Client(
            timeout=DOWNLOAD_TIMEOUT_S,
            follow_redirects=True,
            headers={"User-Agent": _USER_AGENT},
        ) as client:
            resp = client.get(url)
    except httpx.HTTPError as exc:
        raise AmfiDownloadError(f"network error fetching {url}: {exc}") from exc
    if resp.status_code >= 400:
        raise AmfiDownloadError(f"HTTP {resp.status_code} fetching {url}")
    return resp.content


def _dir(data_dir: Path | None) -> Path:
    base = data_dir if data_dir is not None else get_settings().data_dir
    return Path(base) / "amfi"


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


def validate_scheme_code(raw: str) -> str:
    """Normalize and validate an AMFI scheme code (4-10 digits)."""
    cleaned = raw.strip()
    if cleaned.upper().startswith("MF:"):
        cleaned = cleaned[3:].strip()
    if not _SCHEME_CODE_RE.fullmatch(cleaned):
        raise AmfiDataError(f"invalid AMFI scheme code: {raw!r}")
    return cleaned


def _infer_plan(scheme_name: str, explicit_plan: str) -> str:
    if explicit_plan:
        return explicit_plan
    lower = scheme_name.lower()
    if "direct" in lower:
        return "Direct Plan"
    if "regular" in lower:
        return "Regular Plan"
    return ""


# --------------------------------------------------------------------------- pure parsers
def parse_nav_all(raw: bytes) -> list[AmfiScheme]:
    """Parse AMFI ``NAVAll.txt`` bytes (8-column current or 6-column legacy layout)."""
    try:
        lines = raw.decode("utf-8", errors="replace").splitlines()
    except Exception as exc:  # pragma: no cover
        raise AmfiDataError(f"could not decode AMFI NAVAll.txt: {exc}") from exc

    header_idx: int | None = None
    header_cols: list[str] = []
    for idx, line in enumerate(lines):
        if ";" in line and line.strip().lower().startswith("scheme code"):
            header_idx = idx
            header_cols = [c.strip().lower() for c in line.split(";")]
            break
    if header_idx is None:
        raise AmfiDataError("AMFI NAVAll.txt is missing the 'Scheme Code;...' header")

    is_eight = "plan" in header_cols and "option" in header_cols
    expected_len = 8 if is_eight else 6

    schemes: list[AmfiScheme] = []
    category = ""
    amc = ""
    for line in lines[header_idx + 1 :]:
        stripped = line.strip()
        if not stripped:
            continue
        if ";" not in stripped:
            if "(" in stripped and "scheme" in stripped.lower():
                category = stripped
                amc = ""
            else:
                amc = stripped
            continue
        parts = [p.strip() for p in stripped.split(";")]
        if len(parts) < expected_len:
            continue
        code = parts[0]
        if not _SCHEME_CODE_RE.fullmatch(code):
            continue
        isin_raw = parts[1]
        isin = isin_raw if isin_raw and isin_raw != "-" else None
        if is_eight:
            name, plan, option, nav_s, date_s = parts[3], parts[4], parts[5], parts[6], parts[7]
        else:
            name, nav_s, date_s = parts[3], parts[4], parts[5]
            plan = _infer_plan(name, "")
            option = ""
        last_nav: float | None = None
        try:
            val = float(nav_s)
            if np.isfinite(val):
                last_nav = val
        except ValueError:
            last_nav = None
        last_date: date | None = None
        if date_s:
            try:
                last_date = datetime.strptime(date_s, "%d-%b-%Y").date()
            except ValueError:
                last_date = None
        schemes.append(
            AmfiScheme(
                scheme_code=code,
                scheme_name=name,
                plan=_infer_plan(name, plan),
                option=option,
                amc=amc,
                category=category,
                isin=isin,
                last_nav=last_nav,
                last_date=last_date,
            )
        )
    if not schemes:
        raise AmfiDataError("AMFI NAVAll.txt contained zero scheme rows")
    return schemes


def _finalize_nav_rows(
    rows: list[tuple[date, float]], label: str
) -> tuple[pd.DataFrame, tuple[AuditFinding, ...]]:
    """Sort raw ``(date, nav)`` pairs, audit duplicates and non-positive NAVs without dropping."""
    if not rows:
        raise AmfiDataError(f"{label}: no NAV rows found")
    rows.sort(key=lambda item: item[0])

    findings: list[AuditFinding] = []
    seen: set[date] = set()
    dup_dates: list[date] = []
    non_pos_dates: list[date] = []
    clean_dates: list[pd.Timestamp] = []
    clean_navs: list[float] = []

    for d, nav in rows:
        if d in seen:
            dup_dates.append(d)
            continue
        seen.add(d)
        clean_dates.append(pd.Timestamp(d))
        if not np.isfinite(nav) or nav <= 0.0:
            non_pos_dates.append(d)
            clean_navs.append(float("nan"))
        else:
            clean_navs.append(float(nav))

    if dup_dates:
        findings.append(
            AuditFinding(
                code="duplicate_date",
                severity="error",
                message=f"{label}: {len(dup_dates)} duplicate NAV date(s) collapsed (first kept).",
                dates=tuple(sorted(set(dup_dates))),
            )
        )
    if non_pos_dates:
        findings.append(
            AuditFinding(
                code="non_positive_nav",
                severity="error",
                message=f"{label}: {len(non_pos_dates)} non-positive NAV(s) marked missing.",
                dates=tuple(sorted(set(non_pos_dates))),
            )
        )

    index = pd.DatetimeIndex(clean_dates, name="date")
    frame = pd.DataFrame({"nav": np.asarray(clean_navs, dtype=np.float64)}, index=index)
    return frame, tuple(findings)


def parse_mfapi_nav_json(
    raw: bytes, scheme: AmfiScheme
) -> tuple[pd.DataFrame, tuple[AuditFinding, ...]]:
    """Parse ``https://api.mfapi.in/mf/<scheme_code>`` JSON into a validated NAV frame."""
    try:
        payload: Any = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AmfiDataError(f"{scheme.scheme_code}: invalid JSON from mfapi: {exc}") from exc
    if not isinstance(payload, dict):
        raise AmfiDataError(f"{scheme.scheme_code}: unexpected mfapi response structure")
    payload_dict = cast(dict[str, Any], payload)
    raw_data = payload_dict.get("data")
    if not isinstance(raw_data, list):
        raise AmfiDataError(f"{scheme.scheme_code}: unexpected mfapi response structure")

    rows: list[tuple[date, float]] = []
    for entry in cast(list[dict[str, Any]], raw_data):
        d_str = str(entry.get("date", "")).strip()
        n_str = str(entry.get("nav", "")).strip()
        if not d_str or not n_str:
            continue
        try:
            d = datetime.strptime(d_str, "%d-%m-%Y").date()
            nav = float(n_str)
        except ValueError:
            continue
        rows.append((d, nav))
    return _finalize_nav_rows(rows, scheme.display_label)


def parse_portal_nav_history(
    raw: bytes, scheme: AmfiScheme
) -> tuple[pd.DataFrame, tuple[AuditFinding, ...]]:
    """Parse AMFI ``DownloadNAVHistoryReport_Po.aspx`` semicolon text for ``scheme.scheme_code``."""
    lines = raw.decode("utf-8", errors="replace").splitlines()
    rows: list[tuple[date, float]] = []
    for line in lines:
        if ";" not in line:
            continue
        parts = [p.strip() for p in line.split(";")]
        if len(parts) < 8 or parts[0] != scheme.scheme_code:
            continue
        try:
            nav = float(parts[6])
            d = datetime.strptime(parts[7], "%d-%b-%Y").date()
        except ValueError:
            continue
        rows.append((d, nav))
    return _finalize_nav_rows(rows, scheme.display_label)


# --------------------------------------------------------------------------- scheme master & search
def _scheme_to_dict(s: AmfiScheme) -> dict[str, Any]:
    return {
        "scheme_code": s.scheme_code,
        "scheme_name": s.scheme_name,
        "plan": s.plan,
        "option": s.option,
        "amc": s.amc,
        "category": s.category,
        "isin": s.isin,
        "last_nav": s.last_nav,
        "last_date": s.last_date.isoformat() if s.last_date is not None else None,
    }


def _scheme_from_dict(d: Mapping[str, Any]) -> AmfiScheme:
    raw_date = d.get("last_date")
    return AmfiScheme(
        scheme_code=str(d["scheme_code"]),
        scheme_name=str(d["scheme_name"]),
        plan=str(d.get("plan", "")),
        option=str(d.get("option", "")),
        amc=str(d.get("amc", "")),
        category=str(d.get("category", "")),
        isin=str(d["isin"]) if d.get("isin") else None,
        last_nav=float(d["last_nav"]) if d.get("last_nav") is not None else None,
        last_date=date.fromisoformat(str(raw_date)) if raw_date else None,
    )


def load_scheme_master(
    *,
    refresh: bool = False,
    data_dir: Path | None = None,
    now: datetime | None = None,
    fetch: Fetcher | None = None,
) -> list[AmfiScheme]:
    """Load the AMFI scheme master, refreshing daily from ``NAVAll.txt``."""
    now = now or datetime.now(UTC)
    adir = _dir(data_dir)
    cache_path = adir / "schemes.json"
    if not refresh and cache_path.is_file():
        try:
            payload: Any = json.loads(cache_path.read_text(encoding="utf-8"))
            fetched_at = datetime.fromisoformat(str(payload["fetched_at"]))
            if now - fetched_at <= SCHEME_CACHE_TTL:
                return [_scheme_from_dict(item) for item in payload["schemes"]]
        except (OSError, KeyError, ValueError, TypeError) as exc:
            logger.warning("Could not read AMFI scheme cache: %s", exc)

    getter = http_get_bytes if fetch is None else fetch
    try:
        raw = getter(NAV_ALL_URL)
        schemes = parse_nav_all(raw)
    except (AmfiError, httpx.HTTPError, OSError) as exc:
        if cache_path.is_file() and not refresh:
            logger.warning("AMFI scheme refresh failed (%s); serving cache", exc)
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            return [_scheme_from_dict(item) for item in payload["schemes"]]
        raise

    record = {
        "fetched_at": now.astimezone(UTC).isoformat(),
        "source_url": NAV_ALL_URL,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "schemes": [_scheme_to_dict(s) for s in schemes],
    }
    _atomic_write(cache_path, json.dumps(record).encode("utf-8"))
    return schemes


def search_schemes(
    query: str,
    schemes: list[AmfiScheme],
    *,
    limit: int = 20,
    growth_only: bool = True,
) -> list[AmfiScheme]:
    """Search schemes by code or name, ranking exact code and prefix matches first."""
    q = query.strip().lower()
    if not q:
        return []
    tokens = [tok for tok in q.split() if tok]
    scored: list[tuple[tuple[int, int, str], AmfiScheme]] = []
    for s in schemes:
        if growth_only and not s.is_growth:
            continue
        code_l = s.scheme_code.lower()
        name_l = s.display_label.lower()
        if code_l == q:
            rank = 0
        elif code_l.startswith(q):
            rank = 1
        elif name_l.startswith(q):
            rank = 2
        elif all(tok in name_l or tok in code_l or tok in s.amc.lower() for tok in tokens):
            rank = 3
        else:
            continue
        scored.append(((rank, len(name_l), name_l), s))
    scored.sort(key=lambda item: item[0])
    return [s for _, s in scored[:limit]]


# --------------------------------------------------------------------------- NAV history cache
def _merge_nav_frames(existing: pd.DataFrame, incoming: pd.DataFrame) -> pd.DataFrame:
    """Append dates newer than ``existing.index[-1]`` without mutating prior history."""
    if existing.empty:
        return incoming
    last_date = existing.index[-1]
    newer = cast(pd.DataFrame, incoming.loc[incoming.index > last_date])
    if newer.empty:
        return existing
    merged = pd.concat([existing, newer])
    merged.index = pd.DatetimeIndex(merged.index, name="date")
    return merged


def _read_nav_cache(adir: Path, scheme_code: str) -> tuple[pd.DataFrame, dict[str, Any]] | None:
    pq = adir / f"nav_{scheme_code}.parquet"
    js = adir / f"nav_{scheme_code}.json"
    if not pq.is_file() or not js.is_file():
        return None
    try:
        meta: Any = json.loads(js.read_text(encoding="utf-8"))
        frame = pd.read_parquet(pq)
        frame.index = pd.DatetimeIndex(frame.index, name="date")
        return frame, cast(dict[str, Any], meta)
    except (OSError, ValueError) as exc:
        logger.warning("Could not read AMFI NAV cache for %s: %s", scheme_code, exc)
        return None


def load_fund_nav(
    scheme_code: str,
    *,
    refresh: bool = False,
    data_dir: Path | None = None,
    now: datetime | None = None,
    fetch: Fetcher | None = None,
) -> AmfiFundHistory:
    """Load daily NAV history for a growth AMFI scheme, caching and appending incrementally."""
    code = validate_scheme_code(scheme_code)
    now = now or datetime.now(UTC)
    schemes = load_scheme_master(data_dir=data_dir, now=now, fetch=fetch)
    by_code = {s.scheme_code: s for s in schemes}
    scheme = by_code.get(code)
    if scheme is None:
        raise AmfiDataError(f"AMFI scheme {code!r} was not found in the scheme master")
    if not scheme.is_growth:
        raise AmfiPlanError(
            f"{scheme.display_label} is not a Growth plan ({scheme.option or 'IDCW'})."
        )

    adir = _dir(data_dir)
    cached = _read_nav_cache(adir, code)
    if cached is not None and not refresh:
        c_frame, c_meta = cached
        try:
            fetched_at = datetime.fromisoformat(str(c_meta["fetched_at"]))
            if now - fetched_at <= NAV_CACHE_TTL:
                findings = tuple(
                    AuditFinding(
                        code=f["code"],
                        severity=f["severity"],
                        message=f["message"],
                        dates=tuple(date.fromisoformat(d) for d in f.get("dates", [])),
                    )
                    for f in c_meta.get("findings", [])
                )
                return AmfiFundHistory(
                    scheme=scheme,
                    frame=c_frame,
                    fetched_at=fetched_at,
                    source=str(c_meta.get("source", "amfi")),
                    findings=findings,
                )
        except (KeyError, ValueError):
            pass

    getter = http_get_bytes if fetch is None else fetch
    url = MFAPI_NAV_URL_TEMPLATE.format(scheme_code=code)
    try:
        raw = getter(url)
        incoming, findings = parse_mfapi_nav_json(raw, scheme)
    except (AmfiError, httpx.HTTPError, OSError) as exc:
        if cached is not None and not refresh:
            logger.warning("AMFI NAV refresh for %s failed (%s); serving cache", code, exc)
            c_frame, c_meta = cached
            return AmfiFundHistory(
                scheme=scheme,
                frame=c_frame,
                fetched_at=datetime.fromisoformat(str(c_meta["fetched_at"])),
                source=str(c_meta.get("source", "amfi")),
            )
        raise

    frame = _merge_nav_frames(cached[0], incoming) if cached is not None else incoming
    buf = io.BytesIO()
    frame.to_parquet(buf)
    meta = {
        "scheme_code": code,
        "fetched_at": now.astimezone(UTC).isoformat(),
        "source": "amfi",
        "source_url": url,
        "findings": [
            {
                "code": f.code,
                "severity": f.severity,
                "message": f.message,
                "dates": [d.isoformat() for d in f.dates],
            }
            for f in findings
        ],
    }
    _atomic_write(adir / f"nav_{code}.parquet", buf.getvalue())
    _atomic_write(adir / f"nav_{code}.json", json.dumps(meta, indent=2).encode("utf-8"))
    return AmfiFundHistory(
        scheme=scheme,
        frame=frame,
        fetched_at=now,
        source="amfi",
        findings=findings,
    )
