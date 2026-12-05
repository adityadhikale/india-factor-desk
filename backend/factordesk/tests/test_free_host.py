"""``FREE_HOST``: a server that fits a free plan's memory leaves out the India nowcast.

The nowcast build needs more memory than a 512 MB plan has, so with ``FREE_HOST`` it is not
wired at all: reports, uploads and refreshes on it are refused with the India set as the way
out, ``/api/health`` stops listing it (the dashboard hides it), and fewer reports are cached.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Generator
from pathlib import Path
from typing import cast

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from factordesk.api import deps as deps_module
from factordesk.api.deps import FREE_HOST_REPORT_CACHE_SIZE, AppDeps, default_deps
from factordesk.api.main import create_app
from factordesk.tests.test_api_basic import ApiClient, make_deps


class StubSettings:
    def __init__(self, data_dir: Path, *, free_host: bool) -> None:
        self.data_dir = data_dir
        self.free_host = free_host


def wired(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, free_host: bool) -> AppDeps:
    monkeypatch.setattr(
        deps_module, "get_settings", lambda: StubSettings(tmp_path, free_host=free_host)
    )
    return default_deps(None)


def test_free_host_leaves_out_the_nowcast_and_caches_fewer_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    deps = wired(tmp_path, monkeypatch, free_host=True)
    assert "india_nowcast" not in (deps.load_set_frame or {})
    assert deps.load_nowcast_monthly is None
    assert deps.report_cache_size == FREE_HOST_REPORT_CACHE_SIZE
    assert deps.offered_factor_sets == ("us", "europe", "india")


def test_a_normal_server_offers_every_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    deps = wired(tmp_path, monkeypatch, free_host=False)
    assert deps.offered_factor_sets == ("us", "europe", "india", "india_nowcast")
    assert deps.load_nowcast_monthly is not None
    assert deps.report_cache_size > FREE_HOST_REPORT_CACHE_SIZE


@pytest.fixture
def client(tmp_path: Path) -> Generator[ApiClient]:
    """The test app with the India set wired and the nowcast left out, as on a free host."""
    base, _, _ = make_deps(tmp_path)
    india_loads: list[object] = []

    def india(now: object) -> pd.DataFrame:
        india_loads.append(now)
        raise AssertionError("not loaded by these tests")

    deps = dataclasses.replace(base, load_set_frame={"india": india})
    with TestClient(create_app(deps)) as test_client:  # pyright: ignore[reportUnknownVariableType]
        yield cast(ApiClient, test_client)


def test_health_lists_only_the_sets_this_server_offers(client: ApiClient) -> None:
    assert client.get("/api/health").json()["factor_sets"] == ["us", "india"]


def test_a_nowcast_report_is_refused_with_the_india_set_as_the_way_out(
    client: ApiClient,
) -> None:
    response = client.get("/api/report/RELIANCE.NS?factor_set=india_nowcast")
    assert response.status_code == 503
    body = response.json()
    assert "not available on this server" in body["message"]
    assert "India factor set" in body["action"]


def test_a_nowcast_refresh_is_refused_without_building_it(client: ApiClient) -> None:
    response = client.post("/api/factors/refresh?factor_set=india_nowcast")
    assert response.status_code == 503
    assert "not available on this server" in response.json()["message"]
