import { describe, expect, it } from "vitest";
import { nowcastLine, nowcastTip, reportFactorSet } from "../components/report/Header";
import type { FactorReport } from "../api/types";
import { defaultCurrencyForSet } from "./currency";
import { FACTOR_SET_LONG_LABELS, factorSetParam, isIndiaSet, parseFactorSet } from "./factorSet";
import { applyPatch, defaultModelForSet, modelsForSet, parseUrl, toSearch } from "./url";

describe("India nowcast factor set", () => {
  it("parses fs=india_nowcast, sends it to the API and counts as an India set", () => {
    expect(parseFactorSet("india_nowcast")).toBe("india_nowcast");
    expect(parseFactorSet("INDIA_NOWCAST")).toBe("india_nowcast");
    expect(factorSetParam("india_nowcast")).toEqual({ factor_set: "india_nowcast" });
    expect(isIndiaSet("india_nowcast")).toBe(true);
    expect(isIndiaSet("india")).toBe(true);
    expect(isIndiaSet("us")).toBe(false);
    expect(defaultCurrencyForSet("india_nowcast")).toBe("INR");
    expect(FACTOR_SET_LONG_LABELS.india_nowcast).toContain("nowcast");
  });

  it("defaults to FF3 (Carhart ends at the IIMA date) and still allows Carhart", () => {
    expect(defaultModelForSet("india_nowcast")).toBe("ff3");
    expect(modelsForSet("india_nowcast")).toEqual(["ff3", "carhart"]);
    const state = parseUrl("?t=RELIANCE.NS&fs=india_nowcast");
    expect(state.model).toBe("ff3");
    expect(toSearch(state)).toBe("?t=RELIANCE.NS&fs=india_nowcast");
  });

  it("switching from India adopts FF3 unless Carhart was chosen explicitly elsewhere", () => {
    const india = parseUrl("?t=RELIANCE.NS");
    expect(india.model).toBe("carhart");
    expect(applyPatch(india, { fs: "india_nowcast" }).model).toBe("ff3");
    const chosen = parseUrl("?t=RELIANCE.NS&fs=india&model=ff3");
    expect(applyPatch(chosen, { fs: "india_nowcast" }).model).toBe("ff3");
    const nowcastCarhart = parseUrl("?t=RELIANCE.NS&fs=india_nowcast&model=carhart");
    expect(applyPatch(nowcastCarhart, { fs: "india" }).model).toBe("carhart");
  });
});

describe("report header for a nowcast report", () => {
  const nowcast = {
    library_last_date: "2025-12-31",
    nowcast_first_date: "2026-01-02",
    nowcast_last_date: "2026-12-01",
    rows_in_sample: 228,
    pass_correlation: 0.9,
    universe: "NSE Nifty Total Market constituents",
    universe_as_of: "2026-12-03",
    universe_size: 741,
    checks: [
      { factor: "Mkt-RF", status: "pass", reason: null, daily_corr: 0.975, monthly_corr: 0.979, n_train: 3193, n_test: 250, test_start: null, test_end: null },
      { factor: "HML", status: "low_confidence", reason: "below", daily_corr: 0.656, monthly_corr: 0.519, n_train: 2316, n_test: 248, test_start: null, test_end: null },
      { factor: "Mom", status: "not_nowcast", reason: "no", daily_corr: null, monthly_corr: null, n_train: 0, n_test: 0, test_start: null, test_end: null },
    ],
  } as const;
  const report = { factor_set: "india_nowcast", nowcast } as unknown as FactorReport;

  it("names the set and where IIMA ends and the nowcast runs to", () => {
    expect(reportFactorSet(report)).toBe("india_nowcast");
    expect(reportFactorSet({} as unknown as FactorReport)).toBe("us");
    const line = nowcastLine(report);
    expect(line).toContain("IIMA to");
    expect(line).toContain("nowcast to");
  });

  it("lists each factor's holdout correlation and status in the tooltip", () => {
    const tip = nowcastTip(report) ?? "";
    expect(tip).toContain("Mkt-RF 0.97 (passes)");
    expect(tip).toContain("HML 0.66 (low confidence)");
    expect(tip).toContain("Mom (not nowcast)");
    expect(tip).toContain("228 of this report's rows are nowcast");
  });

  it("returns nothing for a report without a nowcast block", () => {
    const plain = { factor_set: "india" } as unknown as FactorReport;
    expect(nowcastLine(plain)).toBeNull();
    expect(nowcastTip(plain)).toBeNull();
  });
});
