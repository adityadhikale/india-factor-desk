"""India factor nowcast: extend a published factor library past its last date (Phase 8).

The IIM Ahmedabad library is published about three times a year, so its last row trails today by
months. This module extends it day by day from inputs that are available now, calibrated on the
overlap with the library:

- ``RF``: the monthly 3-month interbank rate, as known on each day (``daily_rate_accrual``).
- ``Mkt-RF``: a broad market index return minus the risk-free rate.
- ``SMB``: a bottom-up 2x3 size/momentum sort of a stock universe (``sort_factors``).
- ``HML``: index return spreads plus the sorted SMB and the market (a proxy; no free book values).
- ``Mom``: **not nowcast**. The sorted momentum factor tracks the library's too loosely, so the
  momentum column stays empty after the library's last date and every fit that needs momentum
  (Carhart, the alpha strip) stops there; CAPM and FF3 run to the nowcast's last date.

Each nowcast factor is an OLS map (with intercept) of the library factor on its inputs, fitted on
every complete overlap row (``fit_calibration``). Its quality is measured on a holdout: the map is
refitted without the library's last ``holdout_rows`` dates and scored on them (``holdout_check``);
a factor whose daily holdout correlation is below the threshold is reported as low confidence.

Every function is pure (CODING_STANDARDS section 4); look-ahead rules (section 2) hold: a
portfolio formed at a month-end uses prices up to that day and is held from the next row, and the
rate used on a day was published (its month had ended) before that day.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Literal, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from factordesk.analytics.sample import validate_date_index

LIBRARY_COLUMNS: tuple[str, ...] = ("Mkt-RF", "SMB", "HML", "RF", "Mom")
"""Columns of the library frame and of the extended frame, in order."""
NOWCAST_COLUMNS: tuple[str, ...] = ("Mkt-RF", "SMB", "HML", "RF")
"""Columns the nowcast fills after the library's last date (``Mom`` stays empty)."""

CheckStatus = Literal["pass", "low_confidence", "insufficient_data", "not_nowcast"]


# --------------------------------------------------------------------------- settings
@dataclass(frozen=True)
class SortSettings:
    """The 2x3 size/momentum sort, Fama-French style, value-weighted, rebalanced monthly."""

    size_quantile: float = 0.5
    """Big = market cap at or above this quantile of the eligible stocks at formation."""
    low_quantile: float = 0.3
    high_quantile: float = 0.7
    lookback_months: int = 12
    """The momentum signal runs from the month-end ``lookback_months`` before formation ..."""
    skip_months: int = 1
    """... to the month-end ``skip_months`` before formation (the usual 12-2 signal)."""
    min_stocks: int = 5
    """A portfolio with fewer live stocks on a day has no return that day (the factor is NaN)."""

    def __post_init__(self) -> None:
        if not 0.0 < self.low_quantile < self.high_quantile < 1.0:
            raise ValueError("need 0 < low_quantile < high_quantile < 1")
        if not 0.0 < self.size_quantile < 1.0:
            raise ValueError("size_quantile must lie in (0, 1)")
        if not 0 <= self.skip_months < self.lookback_months:
            raise ValueError("need 0 <= skip_months < lookback_months")
        if self.min_stocks < 1:
            raise ValueError("min_stocks must be at least 1")


@dataclass(frozen=True)
class NowcastSettings:
    holdout_rows: int = 252
    """Library dates held out to score each calibration (one trading year)."""
    min_train_rows: int = 504
    """Below this many complete overlap rows a calibration is not fitted."""
    min_holdout_rows: int = 126
    min_holdout_months: int = 6
    pass_correlation: float = 0.9
    """A nowcast factor passes when its daily holdout correlation reaches this value."""
    calibration_start: date | None = None
    """Ignore overlap rows before this date (``None``: use every row)."""

    def __post_init__(self) -> None:
        if self.holdout_rows < 1 or self.min_train_rows < 2 or self.min_holdout_rows < 2:
            raise ValueError("holdout and training sizes must be positive")
        if not 0.0 < self.pass_correlation <= 1.0:
            raise ValueError("pass_correlation must lie in (0, 1]")


# --------------------------------------------------------------------------- results
@dataclass(frozen=True)
class Formation:
    """One monthly rebalance of the sort."""

    date: date
    eligible: int
    """Stocks with a price, a market cap and a momentum signal at formation."""
    smallest_portfolio: int
    """Stocks in the smallest of the six portfolios at formation."""
    exits: int
    """Holdings that left their portfolio before the next rebalance on a missing return."""


@dataclass(frozen=True)
class SortedFactors:
    frame: pd.DataFrame
    """Columns ``smb``, ``wml`` (decimal daily returns), indexed by the holding dates."""
    formations: tuple[Formation, ...]


@dataclass(frozen=True)
class Calibration:
    target: str
    inputs: tuple[str, ...]
    intercept: float
    coefficients: tuple[float, ...]
    n: int
    start: date
    end: date


@dataclass(frozen=True)
class HoldoutCheck:
    """How well one factor's calibration predicts library rows it was not fitted on."""

    target: str
    status: CheckStatus
    reason: str | None
    daily_corr: float | None
    monthly_corr: float | None
    n_train: int
    n_test: int
    test_start: date | None
    test_end: date | None


@dataclass(frozen=True)
class NowcastInputs:
    """Everything ``build_nowcast`` needs, on daily date indexes (decimal returns)."""

    library: pd.DataFrame
    """The published daily library: ``Mkt-RF, SMB, HML, RF, Mom``."""
    market: pd.Series
    """Simple daily return of the broad market index. Its index is the nowcast calendar."""
    sorted_factors: pd.DataFrame
    """``smb`` (and ``wml``) from ``sort_factors``."""
    hml_spreads: pd.DataFrame
    """Daily return spreads used as HML inputs (index or fund return minus a large-cap index)."""
    rate: pd.Series
    """Daily accrual of the short rate from ``daily_rate_accrual`` (NaN where unknown)."""


@dataclass(frozen=True)
class NowcastResult:
    frame: pd.DataFrame
    """Library rows, then nowcast rows after the library's last date (``Mom`` NaN there)."""
    library_last_date: date
    nowcast_first_date: date | None
    nowcast_last_date: date | None
    calibrations: tuple[Calibration, ...]
    checks: tuple[HoldoutCheck, ...]
    """One per library column, in ``LIBRARY_COLUMNS`` order (``Mom``: ``not_nowcast``)."""
    excluded_rows: tuple[date, ...] = field(default=())
    """Nowcast dates inside the range on which some factor could not be computed (NaN)."""


# --------------------------------------------------------------------------- helpers
def _as_date(stamp: object) -> date:
    return cast(pd.Timestamp, stamp).date()


def month_end_positions(index: pd.DatetimeIndex) -> NDArray[np.intp]:
    """Positions of the last row of every calendar month in ``index`` except the month of the
    last row (that month may not have ended)."""
    periods = index.to_period("M")
    last_of_month = np.flatnonzero(periods[1:] != periods[:-1])
    return last_of_month.astype(np.intp)


def _portfolio_returns(
    ret: NDArray[np.float64], cap: NDArray[np.float64], min_stocks: int
) -> tuple[NDArray[np.float64], int]:
    """Daily value-weighted buy-and-hold return of one portfolio over a holding period.

    ``ret`` is days x stocks, ``cap`` the formation weights. A stock leaves the portfolio on its
    first missing return and does not come back before the next rebalance; a day with fewer than
    ``min_stocks`` live stocks has no return (NaN). Returns the daily returns and the exits.
    """
    if ret.shape[0] == 0:
        return np.empty(0, dtype=np.float64), 0
    valid = np.isfinite(ret)
    alive = np.cumprod(valid, axis=0).astype(bool)
    growth = np.where(alive, 1.0 + np.where(valid, ret, 0.0), 1.0)
    cum = np.cumprod(growth, axis=0)
    value_before = cap[np.newaxis, :] * np.vstack([np.ones((1, ret.shape[1])), cum[:-1]])
    weight = np.where(alive, value_before, 0.0)
    gain = np.where(alive, value_before * np.where(valid, ret, 0.0), 0.0)
    total = weight.sum(axis=1)
    n_alive = alive.sum(axis=1)
    out = np.full(ret.shape[0], np.nan)
    ok = (n_alive >= min_stocks) & (total > 0.0)
    out[ok] = gain.sum(axis=1)[ok] / total[ok]
    exits = int(ret.shape[1] - alive[-1].sum())
    return out, exits


# --------------------------------------------------------------------------- the sort
def sort_factors(
    prices: pd.DataFrame,
    shares: Mapping[str, float],
    settings: SortSettings | None = None,
) -> SortedFactors:
    """Bottom-up daily SMB and WML from a universe's adjusted closes.

    ``prices`` is dates x tickers (adjusted closes on one calendar, NaN where a stock has no
    price). ``shares`` maps a ticker to its shares outstanding; market cap at formation is
    ``price x shares``. Tickers without a positive share count are not eligible.

    At every month-end ``m`` (last row of a calendar month) the eligible stocks are split at the
    ``size_quantile`` of market cap (small/big) and at the ``low``/``high`` quantiles of the
    return from month-end ``m - lookback`` to month-end ``m - skip`` (losers/middle/winners). The
    six value-weighted portfolios are held from the row after ``m`` to the next month-end.
    ``SMB`` is the mean of the three small minus the mean of the three big portfolios; ``WML`` the
    mean of the two winner minus the mean of the two loser portfolios. A day on which any of the
    six portfolios has no return has NaN factors.
    """
    cfg = settings or SortSettings()
    index = validate_date_index(prices.index, "universe prices")
    share_values = pd.Series(
        {t: float(shares[t]) for t in prices.columns if t in shares}, dtype="float64"
    )
    share_values = share_values[np.isfinite(share_values) & (share_values > 0.0)]
    tickers = [str(t) for t in prices.columns if t in share_values.index]
    px = prices.loc[:, tickers].astype("float64")
    ret = px.pct_change(fill_method=None).to_numpy()
    values = px.to_numpy()
    share_arr = share_values.reindex(tickers).to_numpy()
    ends = month_end_positions(index)

    smb = np.full(len(index), np.nan)
    wml = np.full(len(index), np.nan)
    formations: list[Formation] = []
    for k in range(cfg.lookback_months, len(ends)):
        pos = int(ends[k])
        hold_end = int(ends[k + 1]) if k + 1 < len(ends) else len(index) - 1
        price_now = values[pos]
        start_px = values[int(ends[k - cfg.lookback_months])]
        end_px = values[int(ends[k - cfg.skip_months])]
        with np.errstate(divide="ignore", invalid="ignore"):
            signal = end_px / start_px - 1.0
        cap = price_now * share_arr
        eligible = np.isfinite(cap) & (cap > 0.0) & np.isfinite(signal)
        idx = np.flatnonzero(eligible)
        if idx.size < 6 * cfg.min_stocks:
            formations.append(Formation(_as_date(index[pos]), int(idx.size), 0, 0))
            continue
        cap_e, sig_e = cap[idx], signal[idx]
        big = cap_e >= np.quantile(cap_e, cfg.size_quantile)
        lo, hi = np.quantile(sig_e, [cfg.low_quantile, cfg.high_quantile])
        legs = {"L": sig_e <= lo, "M": (sig_e > lo) & (sig_e < hi), "W": sig_e >= hi}
        hold = slice(pos + 1, hold_end + 1)
        port: dict[str, NDArray[np.float64]] = {}
        exits = 0
        sizes: list[int] = []
        for size_name, size_mask in (("S", ~big), ("B", big)):
            for leg_name, leg_mask in legs.items():
                members = idx[size_mask & leg_mask]
                sizes.append(int(members.size))
                port[size_name + leg_name], gone = _portfolio_returns(
                    ret[hold][:, members], cap[members], cfg.min_stocks
                )
                exits += gone
        smb[hold] = (port["SL"] + port["SM"] + port["SW"]) / 3.0 - (
            port["BL"] + port["BM"] + port["BW"]
        ) / 3.0
        wml[hold] = (port["SW"] + port["BW"]) / 2.0 - (port["SL"] + port["BL"]) / 2.0
        formations.append(Formation(_as_date(index[pos]), int(idx.size), min(sizes), exits))

    frame = pd.DataFrame({"smb": smb, "wml": wml}, index=index)
    first = int(ends[cfg.lookback_months]) + 1 if len(ends) > cfg.lookback_months else len(index)
    frame = frame.iloc[first:]
    frame.index.name = "date"
    return SortedFactors(frame=frame, formations=tuple(formations))


# --------------------------------------------------------------------------- the rate
def daily_rate_accrual(
    rate_pct: pd.Series, calendar: pd.DatetimeIndex, *, max_age_days: int = 62
) -> pd.Series:
    """Risk-free accrual of each calendar day from a monthly annual-percent rate.

    ``rate_pct`` is stamped at the first day of its month (FRED style) and counts as known only
    after that month has ended. A day uses the latest month known **before** it, accrued over
    the calendar days since the previous calendar row (``rate / 100 x days / 365``). A day whose
    latest known month ended more than ``max_age_days`` earlier, and the first row, are NaN.
    """
    validate_date_index(calendar, "nowcast calendar")
    validate_date_index(rate_pct.index, "short rate")
    month_ends = pd.DatetimeIndex(rate_pct.index) + pd.offsets.MonthEnd(0)
    known = pd.Series(rate_pct.to_numpy(dtype="float64"), index=month_ends).dropna()
    out = np.full(len(calendar), np.nan)
    if known.empty or len(calendar) < 2:
        return pd.Series(out, index=calendar, name="rate")
    known_dates = pd.DatetimeIndex(known.index).to_numpy()
    cal = calendar.to_numpy()
    pos = np.searchsorted(known_dates, cal, side="left") - 1  # strictly before the day
    gaps = np.diff(cal).astype("timedelta64[D]").astype(np.float64)
    for i in range(1, len(cal)):
        p = int(pos[i])
        if p < 0:
            continue
        age = (cal[i] - known_dates[p]).astype("timedelta64[D]").astype(np.int64)
        if age > max_age_days:
            continue
        out[i] = float(known.iloc[p]) / 100.0 * gaps[i - 1] / 365.0
    series = pd.Series(out, index=calendar, name="rate")
    series.index.name = "date"
    return series


# --------------------------------------------------------------------------- calibration
def _complete(target: pd.Series, inputs: pd.DataFrame) -> pd.DataFrame:
    joined = pd.concat([target.rename("__y__"), inputs], axis=1, join="inner")
    mask = np.isfinite(joined.to_numpy(dtype="float64")).all(axis=1)
    return joined.loc[mask]


def _fit(rows: pd.DataFrame) -> tuple[float, NDArray[np.float64]]:
    y: NDArray[np.float64] = np.asarray(rows["__y__"], dtype=np.float64)
    x: NDArray[np.float64] = np.asarray(rows.drop(columns="__y__"), dtype=np.float64)
    design: NDArray[np.float64] = np.column_stack([np.ones(len(y)), x])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    return float(beta[0]), np.asarray(beta[1:], dtype=np.float64)


def fit_calibration(
    target: pd.Series, inputs: pd.DataFrame, *, min_rows: int = 2
) -> Calibration | None:
    """OLS map (with intercept) of ``target`` on ``inputs`` over their complete common rows.

    ``None`` when fewer than ``min_rows`` (or fewer than inputs + 2) complete rows exist.
    """
    validate_date_index(target.index, f"calibration target {target.name}")
    validate_date_index(inputs.index, "calibration inputs")
    rows = _complete(target, inputs)
    if len(rows) < max(min_rows, inputs.shape[1] + 2):
        return None
    intercept, coefs = _fit(rows)
    return Calibration(
        target=str(target.name),
        inputs=tuple(str(c) for c in inputs.columns),
        intercept=intercept,
        coefficients=tuple(float(c) for c in coefs),
        n=len(rows),
        start=_as_date(rows.index[0]),
        end=_as_date(rows.index[-1]),
    )


def predict(calibration: Calibration, inputs: pd.DataFrame) -> pd.Series:
    """``intercept + inputs @ coefficients``; NaN on rows with a missing input."""
    missing = [c for c in calibration.inputs if c not in inputs.columns]
    if missing:
        raise ValueError(f"prediction inputs lack {missing}")
    x = inputs.loc[:, list(calibration.inputs)].to_numpy(dtype="float64")
    values = calibration.intercept + x @ np.asarray(calibration.coefficients, dtype=np.float64)
    out = pd.Series(values, index=inputs.index, name=calibration.target)
    out.index.name = "date"
    return out


def _corr(a: NDArray[np.float64], b: NDArray[np.float64]) -> float | None:
    if len(a) < 3 or float(np.std(a)) == 0.0 or float(np.std(b)) == 0.0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _monthly_compound(series: pd.Series) -> pd.Series:
    grouped = (1.0 + series).groupby(pd.DatetimeIndex(series.index).to_period("M"))
    return grouped.prod() - 1.0


def holdout_check(
    target: pd.Series, inputs: pd.DataFrame, settings: NowcastSettings | None = None
) -> HoldoutCheck:
    """Refit without the target's last ``holdout_rows`` dates and score the prediction there.

    Daily correlation over the complete held-out rows, and monthly correlation of the compounded
    calendar months of those rows (both need their minimum sizes, else ``insufficient_data``).
    """
    cfg = settings or NowcastSettings()
    name = str(target.name)
    target_index = validate_date_index(target.dropna().index, f"holdout target {name}")
    if len(target_index) <= cfg.holdout_rows:
        return HoldoutCheck(
            name,
            "insufficient_data",
            "the library is shorter than the holdout",
            None,
            None,
            0,
            0,
            None,
            None,
        )
    test_start = target_index[-cfg.holdout_rows]
    rows = _complete(target, inputs)
    train = rows.loc[rows.index < test_start]
    test = rows.loc[rows.index >= test_start]
    if (
        len(train) < max(cfg.min_train_rows, inputs.shape[1] + 2)
        or len(test) < cfg.min_holdout_rows
    ):
        return HoldoutCheck(
            name,
            "insufficient_data",
            f"{len(train)} training and {len(test)} holdout rows (need "
            f"{cfg.min_train_rows} and {cfg.min_holdout_rows})",
            None,
            None,
            len(train),
            len(test),
            None,
            None,
        )
    intercept, coefs = _fit(train)
    x_test = test.drop(columns="__y__").to_numpy(dtype="float64")
    pred = pd.Series(intercept + x_test @ coefs, index=test.index)
    actual = test["__y__"]
    daily = _corr(np.asarray(pred, dtype=np.float64), np.asarray(actual, dtype=np.float64))
    pred_m, actual_m = _monthly_compound(pred), _monthly_compound(actual)
    monthly = (
        _corr(np.asarray(pred_m, dtype=np.float64), np.asarray(actual_m, dtype=np.float64))
        if len(pred_m) >= cfg.min_holdout_months
        else None
    )
    if daily is None:
        status: CheckStatus = "insufficient_data"
        reason: str | None = "a holdout series does not vary"
    elif daily >= cfg.pass_correlation:
        status, reason = "pass", None
    else:
        status = "low_confidence"
        reason = f"daily holdout correlation {daily:.2f} is below {cfg.pass_correlation:.2f}"
    return HoldoutCheck(
        target=name,
        status=status,
        reason=reason,
        daily_corr=daily,
        monthly_corr=monthly,
        n_train=len(train),
        n_test=len(test),
        test_start=_as_date(test.index[0]),
        test_end=_as_date(test.index[-1]),
    )


# --------------------------------------------------------------------------- assembly
def _factor_inputs(
    inputs: NowcastInputs, rf: pd.Series, calendar: pd.DatetimeIndex
) -> dict[str, pd.DataFrame]:
    """Inputs of every nowcast factor on ``calendar``, with the market excess over ``rf``."""
    market_x = (inputs.market.reindex(calendar) - rf.reindex(calendar)).rename("market_x")
    smb = inputs.sorted_factors["smb"].reindex(calendar).rename("smb_sorted")
    spreads = inputs.hml_spreads.reindex(calendar)
    return {
        "RF": inputs.rate.reindex(calendar).rename("rate").to_frame(),
        "Mkt-RF": market_x.to_frame(),
        "SMB": smb.to_frame(),
        "HML": pd.concat([spreads, smb, market_x], axis=1),
    }


def build_nowcast(inputs: NowcastInputs, settings: NowcastSettings | None = None) -> NowcastResult:
    """Calibrate every nowcast factor on the library overlap and extend the library.

    The calendar of the nowcast rows is the market index's dates after the library's last date.
    ``RF`` is predicted first; the market input of the nowcast rows is the index return minus
    that predicted ``RF`` (in calibration, minus the library's ``RF``). Trailing nowcast rows
    where any factor is missing (inputs not yet published) are not part of the result; a missing
    factor on an earlier nowcast row stays NaN and is listed in ``excluded_rows``.

    ``ValueError`` when a factor cannot be calibrated (too few overlap rows).
    """
    cfg = settings or NowcastSettings()
    library = inputs.library
    lib_index = validate_date_index(library.index, "factor library")
    missing = [c for c in LIBRARY_COLUMNS if c not in library.columns]
    if missing:
        raise ValueError(f"factor library lacks columns {missing}")
    calendar = validate_date_index(inputs.market.index, "market index")
    lib_last = lib_index[-1]

    fit_index = lib_index
    if cfg.calibration_start is not None:
        fit_index = lib_index[lib_index >= pd.Timestamp(cfg.calibration_start)]
    fit_inputs = _factor_inputs(inputs, library["RF"], fit_index)

    calibrations: dict[str, Calibration] = {}
    checks: dict[str, HoldoutCheck] = {}
    for column in NOWCAST_COLUMNS:
        target = library[column].reindex(fit_index).rename(column)
        cal = fit_calibration(target, fit_inputs[column], min_rows=cfg.min_train_rows)
        if cal is None:
            raise ValueError(
                f"cannot calibrate the {column} nowcast: fewer than {cfg.min_train_rows} "
                "complete overlap rows"
            )
        calibrations[column] = cal
        checks[column] = holdout_check(target, fit_inputs[column], cfg)
    checks["Mom"] = HoldoutCheck(
        "Mom",
        "not_nowcast",
        "momentum is not nowcast; models with momentum stop at the library's last date",
        None,
        None,
        0,
        0,
        None,
        None,
    )

    future = calendar[calendar > lib_last]
    rf_now = predict(calibrations["RF"], _factor_inputs(inputs, library["RF"], future)["RF"])
    now_inputs = _factor_inputs(inputs, rf_now, future)
    nowcast = pd.DataFrame(index=future)
    nowcast["RF"] = rf_now
    for column in ("Mkt-RF", "SMB", "HML"):
        nowcast[column] = predict(calibrations[column], now_inputs[column])
    nowcast = nowcast.loc[:, list(NOWCAST_COLUMNS)]
    complete = np.isfinite(nowcast.to_numpy(dtype="float64")).all(axis=1)
    if complete.any():
        last_ok = int(np.flatnonzero(complete)[-1])
        nowcast = nowcast.iloc[: last_ok + 1]
        complete = complete[: last_ok + 1]
    else:
        nowcast = nowcast.iloc[:0]
        complete = complete[:0]
    nowcast["Mom"] = np.nan
    excluded = tuple(_as_date(d) for d, ok in zip(nowcast.index, complete, strict=True) if not ok)

    frame = pd.concat([library.loc[:, list(LIBRARY_COLUMNS)], nowcast], axis=0)
    frame = frame.astype("float64")
    frame.index = pd.DatetimeIndex(frame.index, name="date")
    has_rows = len(nowcast) > 0
    return NowcastResult(
        frame=frame,
        library_last_date=_as_date(lib_last),
        nowcast_first_date=_as_date(nowcast.index[0]) if has_rows else None,
        nowcast_last_date=_as_date(nowcast.index[-1]) if has_rows else None,
        calibrations=tuple(calibrations[c] for c in NOWCAST_COLUMNS),
        checks=tuple(checks[c] for c in LIBRARY_COLUMNS),
        excluded_rows=excluded,
    )


def monthly_extension(
    daily: pd.DataFrame, library_monthly: pd.DataFrame, nowcast_last_date: date | None
) -> pd.DataFrame:
    """The monthly library extended by the nowcast's complete calendar months.

    A month after the library's last month is added when the daily nowcast covers it and it is
    not the month of ``nowcast_last_date`` (which may not have ended); each column is the
    compounded daily return, as in the library's own monthly file. ``Mom`` stays NaN.
    """
    lib_index = validate_date_index(library_monthly.index, "monthly factor library")
    validate_date_index(daily.index, "daily extended factors")
    out = library_monthly.loc[:, list(LIBRARY_COLUMNS)].astype("float64")
    if nowcast_last_date is None:
        return out
    after = daily.loc[daily.index > lib_index[-1], list(NOWCAST_COLUMNS)]
    current = pd.Timestamp(nowcast_last_date).to_period("M")
    rows: dict[pd.Timestamp, dict[str, float]] = {}
    for period, block in after.groupby(pd.DatetimeIndex(after.index).to_period("M")):
        month = period
        if month >= current:
            continue
        values = block.to_numpy(dtype="float64")
        # A month with a missing day compounds to NaN: the sample then reports it as excluded.
        compounded = np.prod(1.0 + values, axis=0) - 1.0
        stamp = month.to_timestamp(how="end").normalize()
        rows[stamp] = dict(zip(NOWCAST_COLUMNS, (float(v) for v in compounded), strict=True))
    if not rows:
        return out
    extra = pd.DataFrame.from_dict(rows, orient="index")
    extra["Mom"] = np.nan
    extended = pd.concat([out, extra.loc[:, list(LIBRARY_COLUMNS)]], axis=0)
    extended.index = pd.DatetimeIndex(extended.index, name="date")
    return extended


def check_by_target(checks: Sequence[HoldoutCheck]) -> dict[str, HoldoutCheck]:
    return {c.target: c for c in checks}
