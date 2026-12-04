import type { FactorReport } from "../api/types";
import { cloneReport } from "./fixture";

/** The fixture report as a nowcast report: IIMA ends 30 Jun 2026, the nowcast runs to 30 Sep 2026. */
export function nowcastReport(rowsInSample = 64): FactorReport {
  const report = cloneReport();
  report.factor_set = "india_nowcast";
  report.nowcast = {
    library_last_date: "2026-06-30",
    nowcast_first_date: "2026-07-01",
    nowcast_last_date: "2026-09-30",
    rows_in_sample: rowsInSample,
    pass_correlation: 0.9,
    universe: "Nifty Total Market",
    universe_as_of: "2026-10-01",
    universe_size: 747,
    checks: [
      { factor: "Mkt-RF", status: "pass", reason: null, daily_corr: 0.975, monthly_corr: 0.99, n_train: 100, n_test: 50, test_start: null, test_end: null },
      { factor: "SMB", status: "low_confidence", reason: "why", daily_corr: 0.888, monthly_corr: null, n_train: 100, n_test: 50, test_start: null, test_end: null },
      { factor: "Mom", status: "not_nowcast", reason: "why", daily_corr: null, monthly_corr: null, n_train: 0, n_test: 0, test_start: null, test_end: null },
    ],
  };
  return report;
}
