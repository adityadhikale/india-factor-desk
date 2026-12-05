import { describe, expect, it } from "vitest";
import { rowsHref } from "./Header";

describe("rowsHref", () => {
  it("points the rows download at the same report and query as the HTML download", () => {
    expect(rowsHref("/api/report/RELIANCE.NS/html?range=10Y&model=carhart&ccy=INR&factor_set=india")).toBe(
      "/api/report/RELIANCE.NS/rows.csv?range=10Y&model=carhart&ccy=INR&factor_set=india",
    );
    expect(rowsHref("/api/report/MF%3A120505/html?factor_set=india")).toBe("/api/report/MF%3A120505/rows.csv?factor_set=india");
    expect(rowsHref("/api/report/SPY/html")).toBe("/api/report/SPY/rows.csv");
  });

  it("gives no rows link for anything that is not a ticker report's download", () => {
    expect(rowsHref("#")).toBeNull();
    expect(rowsHref("/api/portfolio/html")).toBeNull();
  });
});
