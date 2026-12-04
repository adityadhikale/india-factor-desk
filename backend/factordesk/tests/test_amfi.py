"""AMFI mutual-fund loader, fund subject, search endpoint, and MF:<code> reports (Phase 5)."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factordesk.analytics.subject import subject_from_fund
from factordesk.api.main import create_app
from factordesk.data.amfi import (
    MFAPI_NAV_URL_TEMPLATE,
    NAV_ALL_URL,
    AmfiFundHistory,
    AmfiPlanError,
    AmfiScheme,
    load_fund_nav,
    load_scheme_master,
    parse_nav_all,
    parse_portal_nav_history,
    search_schemes,
)
from factordesk.report.schema import AmfiFundSearch, FactorReport
from factordesk.tests.fixtures.amfi_excerpt import (
    NAV_ALL_EXCERPT,
    PORTAL_HISTORY_EXCERPT,
    make_mfapi_json,
)
from factordesk.tests.test_api_factor_set_india import india_of
from factordesk.tests.test_api_report import (
    ApiClient,
    assert_api_error,
    make_world,
    serve,
)
from factordesk.tests.test_ff6_report import with_mom

NOW = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)


def test_parse_nav_all_and_growth_filter() -> None:
    schemes = parse_nav_all(NAV_ALL_EXCERPT.encode("utf-8"))
    assert len(schemes) == 5
    by_code = {s.scheme_code: s for s in schemes}
    assert by_code["120505"].is_growth is True
    assert by_code["120505"].display_label == "Axis Midcap Fund (Direct Plan)"
    assert by_code["120503"].display_label == "Axis Midcap Fund (Regular Plan)"
    assert by_code["120506"].is_growth is False
    assert by_code["120504"].is_growth is False
    assert by_code["120505"].amc == "Axis Mutual Fund"
    assert "Mid Cap Fund" in by_code["120505"].category


def test_parse_portal_nav_history() -> None:
    scheme = AmfiScheme(
        scheme_code="120505",
        scheme_name="Axis Midcap Fund",
        plan="Direct Plan",
        option="Growth Option",
        amc="Axis Mutual Fund",
        category="Mid Cap Fund",
    )
    frame, findings = parse_portal_nav_history(PORTAL_HISTORY_EXCERPT.encode("utf-8"), scheme)
    assert list(frame["nav"]) == [137.90, 139.34]
    assert findings == ()


def test_search_schemes_ranks_exact_code_and_excludes_idcw() -> None:
    schemes = parse_nav_all(NAV_ALL_EXCERPT.encode("utf-8"))
    by_code = search_schemes("120505", schemes)
    assert [s.scheme_code for s in by_code] == ["120505"]
    by_name = search_schemes("axis midcap", schemes)
    assert [s.scheme_code for s in by_name] == ["120505", "120503"]
    assert all(s.is_growth for s in by_name)


def test_load_fund_nav_refuses_idcw_and_appends_incrementally(tmp_path: Path) -> None:
    d1 = pd.bdate_range("2026-11-02", periods=5)
    nav1 = [100.0, 101.0, 100.5, 102.0, 103.0]
    d2 = pd.bdate_range("2026-11-02", periods=7)
    nav2 = [100.0, 101.0, 100.5, 102.0, 103.0, 104.0, 105.0]

    payloads: dict[str, bytes] = {
        NAV_ALL_URL: NAV_ALL_EXCERPT.encode("utf-8"),
        MFAPI_NAV_URL_TEMPLATE.format(scheme_code="120505"): make_mfapi_json(d1, nav1),
    }

    def fetch(url: str) -> bytes:
        return payloads[url]

    with pytest.raises(AmfiPlanError, match="Growth"):
        load_fund_nav("120506", data_dir=tmp_path, now=NOW, fetch=fetch)

    hist = load_fund_nav("120505", data_dir=tmp_path, now=NOW, fetch=fetch)
    assert len(hist.frame) == 5

    # After TTL (>24h), incremental append adds the 2 newer dates without losing prior rows.
    payloads[MFAPI_NAV_URL_TEMPLATE.format(scheme_code="120505")] = make_mfapi_json(d2, nav2)
    hist2 = load_fund_nav("120505", data_dir=tmp_path, now=NOW + timedelta(days=2), fetch=fetch)
    assert len(hist2.frame) == 7
    assert hist2.frame["nav"].iloc[-1] == pytest.approx(105.0)


def test_nav_audit_records_duplicates_and_non_positive_navs(tmp_path: Path) -> None:
    dates = pd.DatetimeIndex(["2026-11-02", "2026-11-02", "2026-11-03", "2026-11-04"])
    navs = [100.0, 101.0, 0.0, 103.0]
    payloads = {
        NAV_ALL_URL: NAV_ALL_EXCERPT.encode("utf-8"),
        MFAPI_NAV_URL_TEMPLATE.format(scheme_code="120505"): make_mfapi_json(dates, navs),
    }
    hist = load_fund_nav("120505", data_dir=tmp_path, now=NOW, fetch=lambda u: payloads[u])
    codes = {f.code for f in hist.findings}
    assert codes == {"duplicate_date", "non_positive_nav"}
    assert len(hist.frame) == 3
    assert np.isnan(hist.frame["nav"].iloc[1])

    subj = subject_from_fund(hist.frame, label=hist.scheme.display_label, findings=hist.findings)
    assert subj.kind == "fund"
    assert subj.currency == "INR"
    assert subj.returns.isna().all()


# --------------------------------------------------------------------------- API integration
@pytest.fixture
def amfi_world(tmp_path: Path) -> Iterator[ApiClient]:
    world = make_world(tmp_path)
    india_frame = india_of(world.factors.frame)
    us = with_mom(world.factors.frame, 91)

    dates = pd.DatetimeIndex(india_frame.index)
    origin = dates[0] - pd.offsets.BDay(1)
    cal = pd.DatetimeIndex([origin, *dates], name="date")
    rng = np.random.default_rng(123)
    f_mat = india_frame.loc[:, ["Mkt-RF", "SMB", "HML", "Mom"]].to_numpy(dtype=np.float64)
    rf = india_frame["RF"].to_numpy(dtype=np.float64)
    rets = (
        rf
        + 0.0001
        + f_mat @ np.array([0.85, 0.30, -0.10, 0.15])
        + rng.normal(0.0, 0.004, len(dates))
    )
    navs = (100.0 * np.concatenate([[1.0], np.cumprod(1.0 + rets)])).tolist()

    payloads = {
        NAV_ALL_URL: NAV_ALL_EXCERPT.encode("utf-8"),
        MFAPI_NAV_URL_TEMPLATE.format(scheme_code="120505"): make_mfapi_json(cal, navs),
    }

    def load_us(_now: datetime) -> pd.DataFrame:
        return us

    def load_in(_now: datetime) -> pd.DataFrame:
        return india_frame

    def load_schemes_fn(now: datetime) -> list[AmfiScheme]:
        return load_scheme_master(data_dir=tmp_path, now=now, fetch=lambda u: payloads[u])

    def load_fund_fn(code: str, now: datetime) -> AmfiFundHistory:
        return load_fund_nav(code, data_dir=tmp_path, now=now, fetch=lambda u: payloads[u])

    deps = dataclasses.replace(
        world.service.deps,
        load_ff6=load_us,
        load_set_frame={"india": load_in},
        load_schemes=load_schemes_fn,
        load_fund=load_fund_fn,
    )
    app = create_app(deps)
    with serve(app) as client:
        yield client


def test_api_funds_search_and_fund_report(amfi_world: ApiClient) -> None:
    search = amfi_world.get("/api/funds?q=axis%20midcap")
    assert search.status_code == 200, search.text
    parsed = AmfiFundSearch.model_validate_json(search.text)
    assert [i.scheme_code for i in parsed.items] == ["120505", "120503"]

    rep_res = amfi_world.get("/api/report/MF:120505?factor_set=india")
    assert rep_res.status_code == 200, rep_res.text
    rep = FactorReport.model_validate_json(rep_res.text)
    assert rep.factor_set == "india"
    assert rep.model == "carhart"
    assert rep.subject is not None
    assert rep.subject.kind == "fund"
    assert rep.subject.currency == "INR"
    assert [f.name for f in rep.regression.factors] == ["Mkt-RF", "SMB", "HML", "Mom"]

    # IDCW plan refused
    assert_api_error(
        amfi_world.get("/api/report/MF:120506?factor_set=india"),
        422,
        "unsupported_currency",
    )
    # Invalid MF identifier refused
    assert_api_error(amfi_world.get("/api/report/MF:bad"), 422, "invalid_ticker")

    # Stream endpoint works for MF:<code>
    stream = amfi_world.get("/api/report/MF:120505/stream?factor_set=india")
    assert stream.status_code == 200
    assert '"kind":"fund"' in stream.text


@pytest.mark.live
def test_live_amfi_scheme_master_and_nav(tmp_path: Path) -> None:
    schemes = load_scheme_master(data_dir=tmp_path)
    assert len(schemes) > 1000
    growth = [s for s in schemes if s.is_growth]
    assert growth
    hist = load_fund_nav(growth[0].scheme_code, data_dir=tmp_path)
    assert len(hist.frame) >= 10


def test_converted_fund_levels_start_at_100() -> None:
    from factordesk.pipeline import _price_section  # pyright: ignore[reportPrivateUsage]

    idx = pd.bdate_range("2024-01-01", periods=5, name="date")
    nav = pd.DataFrame({"nav": [0.18, 0.19, 0.185, 0.2, 0.21]}, index=idx)
    subject = subject_from_fund(nav, label="MF:120505", currency="USD")
    raw = _price_section(subject, idx[-1].date())
    rebased = _price_section(subject, idx[-1].date(), rebase=True)
    assert raw.adj_close[0] == pytest.approx(0.18)
    assert rebased.adj_close[0] == pytest.approx(100.0)
    assert rebased.adj_close[-1] == pytest.approx(0.21 / 0.18 * 100.0)
