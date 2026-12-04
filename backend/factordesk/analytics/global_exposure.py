"""Global equity exposure of an Indian subject (WP6): the report's factor model plus the world
market (ACWI in the report's currency, excess of RF).

An Indian fund that holds foreign stocks loads on the world market, which the Indian factors do
not span: that return lands in alpha. This module fits the model twice on the same rows, without
and with the world factor, and reports the world beta and how far alpha moves.

ACWI trades in New York, after the NSE close, so a world move on day t shows up in Indian prices on
day t + 1 as well as on day t. On daily data the world factor enters with its value on the same row
and on the previous row; the reported world beta is the sum of the two (``summed_beta``), as the
macro section does for its lagged inputs.

Pure: arrays in, a frozen result out. No I/O and no look-ahead (the lag uses the previous row only).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from factordesk.analytics.macro import summed_beta
from factordesk.analytics.regression import ols_hac

FloatArray = NDArray[np.float64]

MIN_GLOBAL_ROWS = 252
"""Rows a daily fit needs: about one year of trading days."""
MIN_GLOBAL_ROWS_MONTHLY = 36
"""Rows a monthly fit needs: three years, the floor of every monthly regression."""
GLOBAL_T_THRESHOLD = 1.96
"""|t| of the summed world beta above which it counts as clear evidence (two-sided 5%, normal)."""
GLOBAL_ALPHA_SHIFT = 0.01
"""Fall in annual alpha (1 percentage point a year) that, with a clear world beta, triggers the
summary warning."""


@dataclass(frozen=True)
class GlobalFit:
    """The two fits on the same rows and the world beta of the second."""

    n: int
    lags: int
    beta_same_day: float
    beta_next_day: float | None
    """Beta on the previous row's world return (daily only; None on monthly data)."""
    beta: float
    beta_se: float
    alpha_without: float
    alpha_without_t: float | None
    alpha_with: float
    alpha_with_t: float | None
    r2_without: float
    r2_with: float

    @property
    def beta_t(self) -> float | None:
        return self.beta / self.beta_se if self.beta_se > 0 else None

    @property
    def alpha_shift(self) -> float:
        """Annual alpha without the world factor minus alpha with it."""
        return self.alpha_without - self.alpha_with

    @property
    def material(self) -> bool:
        """A clear world beta that takes at least ``GLOBAL_ALPHA_SHIFT`` a year out of alpha."""
        t = self.beta_t
        return (
            t is not None
            and abs(t) >= GLOBAL_T_THRESHOLD
            and self.alpha_shift >= GLOBAL_ALPHA_SHIFT
        )


class TooFewRows(ValueError):
    """Fewer usable rows than ``MIN_GLOBAL_ROWS``."""


def _t(value: float, se: float) -> float | None:
    return value / se if se > 0 and math.isfinite(se) else None


def fit_global_exposure(
    y: FloatArray,
    factors: FloatArray,
    world: FloatArray,
    periods: int,
    *,
    lagged: bool,
    min_rows: int = MIN_GLOBAL_ROWS,
) -> GlobalFit:
    """Fit ``y`` on ``factors`` without and with the world factor ``world``, on the same rows.

    ``y`` (n), ``factors`` (n x k) and ``world`` (n) are aligned on consecutive rows of the
    analysis sample; ``world`` is NaN where the world return is not usable. With ``lagged`` the
    world factor also enters with its previous-row value. Rows with any NaN are left out of both
    fits. Raises ``TooFewRows`` below ``min_rows`` usable rows (``MIN_GLOBAL_ROWS``, daily).
    """
    yv = np.asarray(y, dtype=np.float64)
    fx = np.asarray(factors, dtype=np.float64).reshape(len(yv), -1)
    g = np.asarray(world, dtype=np.float64)
    columns = [g]
    if lagged:
        prev = np.full_like(g, np.nan)
        prev[1:] = g[:-1]
        columns.append(prev)
    extra = np.column_stack(columns)
    keep = np.isfinite(yv) & np.isfinite(fx).all(axis=1) & np.isfinite(extra).all(axis=1)
    n = int(keep.sum())
    if n < min_rows:
        raise TooFewRows(f"{n} usable rows, fewer than the {min_rows} the fit needs")
    yk, fk, ek = yv[keep], fx[keep], extra[keep]
    base = ols_hac(yk, fk)
    full = ols_hac(yk, np.column_stack([fk, ek]))
    k = fk.shape[1]
    i_same = k + 1
    if lagged:
        beta, se = summed_beta(full.params, full.cov, i_same, i_same + 1)
        next_day: float | None = float(full.params[i_same + 1])
    else:
        beta, se = float(full.params[i_same]), float(full.bse[i_same])
        next_day = None
    return GlobalFit(
        n=n,
        lags=full.lags,
        beta_same_day=float(full.params[i_same]),
        beta_next_day=next_day,
        beta=beta,
        beta_se=se,
        alpha_without=float(base.params[0]) * periods,
        alpha_without_t=_t(float(base.params[0]), float(base.bse[0])),
        alpha_with=float(full.params[0]) * periods,
        alpha_with_t=_t(float(full.params[0]), float(full.bse[0])),
        r2_without=float(base.rsquared),
        r2_with=float(full.rsquared),
    )
