import { describe, expect, it } from "vitest";
import { DEFAULT_FACTOR_SET, factorSetParam, parseFactorSet } from "./factorSet";
import { applyPatch, EMPTY_URL_STATE, parseUrl, toSearch } from "./url";

describe("factor set in the URL", () => {
  it("reads fs=europe and fs=us, ignoring case, and treats anything else as the default (india)", () => {
    expect(parseUrl("?t=SPY&fs=europe").fs).toBe("europe");
    expect(parseUrl("?t=SPY&fs=EUROPE").fs).toBe("europe");
    expect(parseUrl("?t=SPY&fs=us").fs).toBe("us");
    expect(parseUrl("?t=SPY&fs=asia").fs).toBe("india");
    expect(parseUrl("?t=RELIANCE.NS").fs).toBe("india");
    expect(parseFactorSet(null)).toBe(DEFAULT_FACTOR_SET);
  });

  it("writes non-default fs and omits the default india set", () => {
    expect(toSearch({ ...EMPTY_URL_STATE, ticker: "SPY", fs: "europe", model: "ff6" })).toBe("?t=SPY&fs=europe");
    expect(toSearch({ ...EMPTY_URL_STATE, ticker: "RELIANCE.NS", fs: "india" })).toBe("?t=RELIANCE.NS");
    expect(toSearch({ ...EMPTY_URL_STATE, ticker: "SPY", ccy: "EUR", fs: "europe", model: "ff6" })).toBe("?t=SPY&ccy=EUR&fs=europe");
  });

  it("round trips through parse and serialise, and a patch changes only the set", () => {
    const search = "?t=SPY&range=3Y&ccy=EUR&fs=europe";
    expect(toSearch(parseUrl(search))).toBe(search);
    expect(toSearch(parseUrl("?t=RELIANCE.NS&fs=india"))).toBe("?t=RELIANCE.NS");
    const next = applyPatch(parseUrl("?t=SPY&range=3Y"), { fs: "europe" });
    expect(toSearch(next)).toBe("?t=SPY&range=3Y&fs=europe");
    expect(toSearch(applyPatch(next, { fs: "india" }))).toBe("?t=SPY&range=3Y");
  });

  it("sends factor_set for non-US sets only", () => {
    expect(factorSetParam("india")).toEqual({ factor_set: "india" });
    expect(factorSetParam("europe")).toEqual({ factor_set: "europe" });
    expect(factorSetParam("us")).toEqual({});
  });
});
