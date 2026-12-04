"""FRED keyed API route (``FRED_API_KEY``): conversion, routing and secrecy of the key. Offline."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx
import numpy as np
import pytest

from factordesk.data import fred

SECRET = "abcdef0123456789abcdef0123456789"


@dataclass(frozen=True)
class _Settings:
    fred_api_key: str


def _with_transport(
    monkeypatch: pytest.MonkeyPatch, handler: Callable[[httpx.Request], httpx.Response], key: str
) -> list[httpx.Request]:
    seen: list[httpx.Request] = []
    real_client = httpx.Client

    def recording(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    def client(**kwargs: Any) -> httpx.Client:
        return real_client(transport=httpx.MockTransport(recording), **kwargs)

    monkeypatch.setattr(fred.httpx, "Client", client)
    monkeypatch.setattr(fred, "get_settings", lambda: _Settings(key))
    return seen


def test_observations_to_csv_keeps_missing_values_as_dots() -> None:
    payload = {
        "observations": [
            {"date": "2026-09-01", "value": "5.28"},
            {"date": "2026-10-01", "value": "."},
        ]
    }
    text = fred.observations_to_csv(payload, "INDIR3TIB01STM")
    assert text == "observation_date,INDIR3TIB01STM\n2026-09-01,5.28\n2026-10-01,.\n"
    values = fred.parse_fred_csv(text, "INDIR3TIB01STM")
    assert values.iloc[0] == pytest.approx(5.28)
    assert np.isnan(values.iloc[1])


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"error_code": 400, "error_message": "Bad Request."},
        {"observations": [{"date": "2026-09-01"}]},
        {"observations": ["x"]},
    ],
)
def test_observations_to_csv_refuses_malformed_answers(payload: object) -> None:
    with pytest.raises(fred.FredError):
        fred.observations_to_csv(payload, "DEXINUS")


def test_fetch_uses_the_keyed_api_when_a_key_is_set(monkeypatch: pytest.MonkeyPatch) -> None:
    body = {"observations": [{"date": "2026-11-27", "value": "84.10"}]}
    seen = _with_transport(monkeypatch, lambda _r: httpx.Response(200, json=body), SECRET)
    text = fred._fetch("DEXINUS")  # pyright: ignore[reportPrivateUsage]
    assert text == "observation_date,DEXINUS\n2026-11-27,84.10\n"
    assert len(seen) == 1
    url = seen[0].url
    assert url.host == "api.stlouisfed.org"
    assert url.params["series_id"] == "DEXINUS"
    assert url.params["api_key"] == SECRET
    assert url.params["file_type"] == "json"


def test_fetch_uses_the_public_file_without_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    csv = "observation_date,DEXINUS\n2026-11-27,84.10\n"
    seen = _with_transport(monkeypatch, lambda _r: httpx.Response(200, text=csv), "  ")
    assert fred._fetch("DEXINUS") == csv  # pyright: ignore[reportPrivateUsage]
    assert seen[0].url.host == "fred.stlouisfed.org"
    assert "api_key" not in seen[0].url.params


def _refused(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(400, json={"error_message": "Bad Request"})


def _unavailable(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(503)


def _timeout(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("timed out", request=request)


def _not_json(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, text="<html>")


@pytest.mark.parametrize(
    ("handler", "match"),
    [
        (_refused, "refused"),
        (_unavailable, "HTTP 503"),
        (_timeout, "ReadTimeout"),
        (_not_json, "not JSON"),
    ],
)
def test_api_errors_never_reveal_the_key(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[httpx.Request], httpx.Response],
    match: str,
) -> None:
    _with_transport(monkeypatch, handler, SECRET)
    with pytest.raises(fred.FredError, match=match) as info:
        fred._fetch("DEXINUS")  # pyright: ignore[reportPrivateUsage]
    assert SECRET not in str(info.value)
    assert "api.stlouisfed.org" not in str(info.value)
