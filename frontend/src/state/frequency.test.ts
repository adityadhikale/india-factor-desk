import { render, screen, fireEvent } from "@testing-library/react";
import { createElement } from "react";
import { describe, expect, it, vi } from "vitest";
import { downloadHref, reportParams, reportQueryKey } from "../api/queries";
import { FrequencyToggle } from "../components/controls/FrequencyToggle";
import { EMPTY_URL_STATE, parseUrl, toSearch } from "./url";

describe("monthly mode (freq)", () => {
  it("reads and writes freq=monthly, and leaves daily out of the URL", () => {
    const monthly = parseUrl("?t=RELIANCE.NS&freq=monthly");
    expect(monthly.freq).toBe("monthly");
    expect(toSearch(monthly)).toContain("freq=monthly");
    const daily = parseUrl("?t=RELIANCE.NS");
    expect(daily.freq ?? "daily").toBe("daily");
    expect(toSearch(daily)).not.toContain("freq");
  });

  it("sends frequency=monthly to the report, keys the query by it and downloads the same view", () => {
    const state = { ...EMPTY_URL_STATE, ticker: "RELIANCE.NS", freq: "monthly" as const };
    expect(reportParams(state)).toMatchObject({ frequency: "monthly" });
    expect(reportParams({ ...state, freq: "daily" })).not.toHaveProperty("frequency");
    expect(reportQueryKey(state)).not.toEqual(reportQueryKey({ ...state, freq: "daily" }));
    expect(downloadHref(state)).toContain("frequency=monthly");
  });

  it("commits the pick from the sidebar toggle", () => {
    const onSelect = vi.fn();
    render(createElement(FrequencyToggle, { selected: "daily", onSelect }));
    fireEvent.click(screen.getByRole("radio", { name: "Monthly" }));
    expect(onSelect).toHaveBeenCalledWith("monthly");
  });
});
