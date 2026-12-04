"""INR currency support (Phase 3): FX (ECB/FRED), cash rates, listing suffixes, CurrencyContext."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factordesk.analytics.currency import EXCHANGE_SUFFIXES, listing_currency
from factordesk.api.currency_ctx import CurrencyContext, CurrencySources
from factordesk.data import fx, rates
from factordesk.data.prices import Security, UnsupportedCurrencyError

NOW = datetime(2026, 2, 10, 12, 0, tzinfo=UTC)
DATES = pd.DatetimeIndex(["2026-02-02", "2026-02-03", "2026-02-04", "2026-02-05"], name="date")

_ECB_INR = (
    "KEY,FREQ,CURRENCY,CURRENCY_DENOM,EXR_TYPE,EXR_SUFFIX,TIME_PERIOD,OBS_VALUE\n"
    "EXR.D.INR.EUR.SP00.A,D,INR,EUR,SP00,A,2026-02-02,90.0\n"
    "EXR.D.INR.EUR.SP00.A,D,INR,EUR,SP00,A,2026-02-03,90.9\n"
    "EXR.D.INR.EUR.SP00.A,D,INR,EUR,SP00,A,2026-02-04,90.0\n"
    "EXR.D.INR.EUR.SP00.A,D,INR,EUR,SP00,A,2026-02-05,91.0\n"
)
_ECB_USD = (
    "KEY,FREQ,CURRENCY,CURRENCY_DENOM,EXR_TYPE,EXR_SUFFIX,TIME_PERIOD,OBS_VALUE\n"
    "EXR.D.USD.EUR.SP00.A,D,USD,EUR,SP00,A,2026-02-02,1.08\n"
    "EXR.D.USD.EUR.SP00.A,D,USD,EUR,SP00,A,2026-02-03,1.08\n"
    "EXR.D.USD.EUR.SP00.A,D,USD,EUR,SP00,A,2026-02-04,1.09\n"
    "EXR.D.USD.EUR.SP00.A,D,USD,EUR,SP00,A,2026-02-05,1.10\n"
)
_FRED_DEXINUS = (
    "observation_date,DEXINUS\n"
    "2026-02-02,83.50\n"
    "2026-02-03,84.00\n"
    "2026-02-04,83.80\n"
    "2026-02-05,84.20\n"
)


def test_inr_registered_in_fx_and_exchange_suffixes() -> None:
    assert "INR" in fx.CURRENCIES
    assert fx.FRED_QUOTES["INR"] == ("DEXINUS", "units_per_usd")
    assert {"NS", "BO"}.issubset(EXCHANGE_SUFFIXES)


def test_fx_prices_and_returns_for_inr_ecb_and_fred_fallback(tmp_path: Path) -> None:
    def fetch_ecb(_flow: str, key: str) -> str:
        if key == "D.INR.EUR.SP00.A":
            return _ECB_INR
        if key == "D.USD.EUR.SP00.A":
            return _ECB_USD
        raise AssertionError(f"unexpected ECB key {key}")

    res_eur = fx.fx_prices("INR", "EUR", DATES, data_dir=tmp_path, now=NOW, fetch_ecb=fetch_ecb)
    assert res_eur.source == fx.SOURCE_ECB
    assert res_eur.series is not None
    assert float(res_eur.series.iloc[0]) == pytest.approx(1.0 / 90.0)

    res_same = fx.fx_returns("INR", "INR", DATES, data_dir=tmp_path, now=NOW)
    assert res_same.series is not None
    assert (res_same.series == 0.0).all()

    # Force ECB failure to exercise FRED DEXINUS fallback (INR per USD -> inverted).
    def failing_ecb(_flow: str, _key: str) -> str:
        raise fx.EcbError("ecb down")

    def fetch_fred(series_id: str) -> str:
        assert series_id == "DEXINUS"
        return _FRED_DEXINUS

    res_usd = fx.fx_prices(
        "INR",
        "USD",
        DATES,
        data_dir=tmp_path,
        now=NOW,
        fetch_ecb=failing_ecb,
        fetch_fred=fetch_fred,
    )
    assert res_usd.source == fx.SOURCE_FRED
    assert res_usd.series is not None
    assert float(res_usd.series.iloc[0]) == pytest.approx(1.0 / 83.50)


def test_listing_currency_indian_suffixes() -> None:
    assert listing_currency("RELIANCE.NS", Security(currency="INR")) == ("INR", 1.0)
    assert listing_currency("500325.BO", Security(currency="INR")) == ("INR", 1.0)
    with pytest.raises(UnsupportedCurrencyError):
        listing_currency("M&M.NS", Security(currency=None))


def _india_frame() -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "Mkt-RF": [0.01, -0.005, 0.004, 0.008],
            "SMB": [0.002, 0.001, -0.001, 0.003],
            "HML": [-0.001, 0.002, 0.001, -0.002],
            "RF": [0.0002, 0.0002, 0.0002, 0.0002],
            "Mom": [0.003, -0.002, 0.004, 0.001],
        },
        index=DATES,
    )
    df.attrs["currency"] = "INR"
    return df


def _fake_sources() -> CurrencySources:
    def fx_prices(_c: str, _r: str, dates: pd.DatetimeIndex) -> fx.FxResult:
        return fx.FxResult(pd.Series(1.0, index=dates, name="fx"), None, fx.SOURCE_ECB)

    def fx_returns(ccy: str, ref: str, dates: pd.DatetimeIndex) -> fx.FxResult:
        val = 0.0 if ccy == ref else 0.001
        return fx.FxResult(pd.Series(val, index=dates[1:], name="fx"), None, fx.SOURCE_ECB)

    eur_s = pd.Series([3.0] * len(DATES), index=DATES, name="eur_rate")
    inr_s = pd.Series([0.0002] * len(DATES), index=DATES, name="RF")
    usd_s = pd.Series([0.00015] * len(DATES), index=DATES, name="RF")
    return CurrencySources(
        fx_prices=fx_prices,
        fx_returns=fx_returns,
        eur_rate=lambda: rates.RateResult(eur_s, None, rates.ECB_ESTR_CREDIT),
        usd_rate=lambda: rates.RateResult(usd_s, None, "French"),
        inr_rate=lambda: rates.RateResult(inr_s, None, "IIMA"),
    )


def test_currency_context_inr_cash_and_factor_conversion() -> None:
    sources = _fake_sources()
    inr_ctx = CurrencyContext("INR", sources)

    cash = inr_ctx.cash(DATES)
    assert list(cash.index) == list(DATES[1:])
    np.testing.assert_allclose(cash.to_numpy(), 0.0002, rtol=1e-9)  # compounded, one day each

    india_df = _india_frame()
    # Same currency (INR -> INR) passes through untouched without conversion
    same = inr_ctx.factors(india_df)
    assert same is india_df

    # Cross-currency conversion (INR -> EUR and INR -> USD) uses attrs["currency"]
    eur_ctx = CurrencyContext("EUR", sources)
    in_eur = eur_ctx.factors(india_df)
    assert len(in_eur) == len(india_df) - 1
    assert list(in_eur.columns) == list(india_df.columns)

    usd_ctx = CurrencyContext("USD", sources)
    in_usd = usd_ctx.factors(india_df)
    assert len(in_usd) == len(india_df) - 1
    np.testing.assert_allclose(in_usd["RF"].to_numpy(), 0.00015, rtol=1e-9)


@pytest.mark.live
def test_live_inr_fx_rates(tmp_path: Path) -> None:
    dates = pd.DatetimeIndex(["2026-01-05", "2026-01-06", "2026-01-07"], name="date")
    res = fx.fx_prices("INR", "USD", dates, data_dir=tmp_path)
    assert res.series is not None
    assert res.source in (fx.SOURCE_ECB, fx.SOURCE_FRED)
    # 1 INR in USD is roughly 0.008 - 0.025
    assert (res.series > 0.005).all() and (res.series < 0.03).all()
