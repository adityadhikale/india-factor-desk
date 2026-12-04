"""Pipeline hook of the global exposure section (WP6), India factor sets only.

Reads the ACWI history of ``ctx.inputs.world_benchmark`` (already in the report's currency) and
its native history for the audit, as the world beta section does. The world factor is the ACWI
total return minus the sample's RF, on the rows where the ACWI return spans the same interval as
the subject's (``align_overlap``). The hook never raises for data reasons: a missing benchmark,
an audit error on the days used, too few rows or a singular design give a not-ok section.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from factordesk.analytics.global_exposure import (
    MIN_GLOBAL_ROWS,
    MIN_GLOBAL_ROWS_MONTHLY,
    GlobalFit,
    TooFewRows,
    fit_global_exposure,
)
from factordesk.analytics.models import model_codes
from factordesk.analytics.sample import DegenerateInputError
from factordesk.analytics.subject import subject_from_history_monthly
from factordesk.analytics.world_beta import align_overlap
from factordesk.data.audit import audit_history, errors_in_window
from factordesk.data.prices import PriceHistory
from factordesk.report.base import Status
from factordesk.report.sections.global_exposure import GLOBAL_WARNING, GlobalExposure
from factordesk.section_hooks.context import SectionContext

logger = logging.getLogger(__name__)

NO_BENCHMARK = "The ACWI prices could not be fetched, so the world factor is not available."


def _empty(ctx: SectionContext, status: Status, reason: str, lagged: bool) -> GlobalExposure:
    return GlobalExposure.model_validate(
        {
            "status": status,
            "reason": reason,
            "sample": ctx.sample_info(None),
            "proxy": "ACWI",
            "n_days": 0,
            "lagged": lagged,
            "hac_lags": None,
            "beta": None,
            "beta_se": None,
            "beta_t": None,
            "beta_same_day": None,
            "beta_next_day": None,
            "alpha_without_annual": None,
            "alpha_without_t": None,
            "alpha_with_annual": None,
            "alpha_with_t": None,
            "r2_without": None,
            "r2_with": None,
            "warning": None,
        }
    )


def _warning(fit: GlobalFit) -> str | None:
    if not fit.material:
        return None
    return GLOBAL_WARNING.format(
        without=f"{fit.alpha_without * 100:+.2f}%", with_=f"{fit.alpha_with * 100:+.2f}%"
    )


def _monthly_world(ctx: SectionContext, history: PriceHistory) -> pd.Series:
    """ACWI excess returns on the sample's month-ends (NaN where a month has none).

    The months are built as the subject's are (``subject_from_history_monthly``): the last
    adjusted close of each calendar month over the previous month's, stamped at the month-end.
    """
    monthly = subject_from_history_monthly(history).returns
    dates = pd.DatetimeIndex(ctx.sample.xret.index)
    return monthly.reindex(dates) - ctx.sample.rf.reindex(dates)


def build_global_exposure(ctx: SectionContext) -> GlobalExposure | None:
    """The section, or ``None`` when no benchmark input is wired."""
    bench = ctx.inputs.world_benchmark
    if bench is None:
        return None
    lagged = ctx.sample.frequency == "daily"
    history = bench.history
    if history is None:
        return _empty(ctx, "failed", bench.unavailable_reason or NO_BENCHMARK, lagged)
    dates = pd.DatetimeIndex(ctx.sample.xret.index)
    if lagged:
        overlap = align_overlap(ctx.sample, ctx.subject.calendar, history)
        # The world factor on every sample row (NaN where the ACWI return is not usable), so
        # the lag is the previous sample row and never a later one.
        world = pd.Series(np.nan, index=dates, dtype="float64")
        world.loc[overlap.dates] = overlap.bench_xret
    else:
        try:
            world = _monthly_world(ctx, history)
        except ValueError as exc:  # a month without an ACWI price
            return _empty(ctx, "failed", f"The ACWI monthly returns are incomplete: {exc}.", lagged)
    present = pd.DatetimeIndex(world.index[np.isfinite(world.to_numpy(dtype=np.float64))])
    if len(present):
        start = (present[0] - pd.offsets.MonthBegin(1)) if not lagged else present[0]
        used = (start.date(), present[-1].date())
        audit = audit_history(history if bench.audit_history is None else bench.audit_history)
        errors = errors_in_window(audit, used)
        if errors:
            codes = ", ".join(sorted({e.code for e in errors}))
            return _empty(
                ctx,
                "failed",
                f"The ACWI price history has errors on the days this section uses ({codes}), so "
                "the world factor is not computed.",
                lagged,
            )
    # The report's own model columns (the nowcast set's FF3 never reads the empty momentum)
    factors = ctx.sample.factor_columns(model_codes(ctx.model)).to_numpy(dtype=np.float64)
    try:
        fit = fit_global_exposure(
            ctx.sample.xret.to_numpy(dtype=np.float64),
            factors,
            np.asarray(world.to_numpy(), dtype=np.float64),
            ctx.sample.periods,
            lagged=lagged,
            min_rows=MIN_GLOBAL_ROWS if lagged else MIN_GLOBAL_ROWS_MONTHLY,
        )
    except TooFewRows as exc:
        unit = "days" if lagged else "months"
        return _empty(
            ctx, "insufficient_data", f"Too few {unit} with an ACWI return: {exc}.", lagged
        )
    except (DegenerateInputError, ValueError) as exc:
        logger.info("Global exposure not computed: %s", exc)
        return _empty(ctx, "failed", f"The world factor could not be fitted: {exc}.", lagged)
    info = ctx.sample_info(None).model_copy(update={"n": fit.n})
    return GlobalExposure.model_validate(
        {
            "status": "ok",
            "reason": None,
            "sample": info,
            "proxy": "ACWI",
            "n_days": fit.n,
            "lagged": lagged,
            "hac_lags": fit.lags,
            "beta": fit.beta,
            "beta_se": fit.beta_se,
            "beta_t": fit.beta_t,
            "beta_same_day": fit.beta_same_day,
            "beta_next_day": fit.beta_next_day,
            "alpha_without_annual": fit.alpha_without,
            "alpha_without_t": fit.alpha_without_t,
            "alpha_with_annual": fit.alpha_with,
            "alpha_with_t": fit.alpha_with_t,
            "r2_without": fit.r2_without,
            "r2_with": fit.r2_with,
            "warning": _warning(fit),
        }
    )
