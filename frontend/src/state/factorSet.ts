/**
 * The factor set of the page (Sprint 4): the US Fama-French factors (the default) or the Developed
 * Europe ones. It lives in the URL only: `fs=europe` names Europe, and the US set leaves the
 * parameter out, as USD leaves out `ccy`. Nothing is stored, so a shared link always means the same.
 */
export const FACTOR_SETS = ["india", "india_nowcast", "us", "europe"] as const;
export type FactorSet = (typeof FACTOR_SETS)[number];
export const DEFAULT_FACTOR_SET: FactorSet = "india";

/** What each set is called in the sidebar, the header and the status line. */
export const FACTOR_SET_LABELS: Record<FactorSet, string> = {
  india: "India",
  india_nowcast: "Nowcast",
  us: "US",
  europe: "Europe",
};

/** The full name of each set, for the report header. */
export const FACTOR_SET_LONG_LABELS: Record<FactorSet, string> = {
  india: "India (IIMA)",
  india_nowcast: "India (IIMA + nowcast)",
  us: "US",
  europe: "Developed Europe",
};

/** True for the sets built on Indian factors (the published IIMA library, and its nowcast). */
/** The pill of the report header: which factors the report was fitted on. */
export const FACTOR_SET_PILLS: Record<FactorSet, string> = {
  india: "India factors",
  india_nowcast: "India factors + nowcast",
  us: "US factors",
  europe: "Europe factors",
};

/** The benchmark of the header's analysis bar, with its tooltip. */
export const FACTOR_SET_BENCHMARKS: Record<FactorSet, { name: string; tip: string }> = {
  india: { name: "Nifty 50", tip: "Nifty 50 index, with MSCI EM (EEM) as a second benchmark" },
  india_nowcast: { name: "Nifty 50", tip: "Nifty 50 index, with MSCI EM (EEM) as a second benchmark" },
  us: { name: "ACWI", tip: "ACWI ETF, a stand-in for the MSCI ACWI index" },
  europe: { name: "ACWI", tip: "ACWI ETF, a stand-in for the MSCI ACWI index" },
};

export function isIndiaSet(set: FactorSet | null | undefined): boolean {
  return set === "india" || set === "india_nowcast";
}

/** The set named by a URL value (case-insensitive). Anything else, or nothing, is the default set. */
export function parseFactorSet(value: string | null | undefined): FactorSet {
  if (value === null || value === undefined) return DEFAULT_FACTOR_SET;
  const lower = value.trim().toLowerCase();
  return (FACTOR_SETS as readonly string[]).includes(lower) ? (lower as FactorSet) : DEFAULT_FACTOR_SET;
}

/** `factor_set=<set>` for non-US sets; nothing for US, which is the API default. */
export function factorSetParam(set: FactorSet): Record<string, string> {
  return set === "us" ? {} : { factor_set: set };
}
