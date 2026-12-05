import { render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { ValidationCheck, ValidationReport } from "../api/types";
import { ValidationPage } from "./ValidationPage";

function check(over: Partial<ValidationCheck>): ValidationCheck {
  return {
    id: "engine-statsmodels",
    group: "engine",
    title: "Same answer as statsmodels",
    question: "Does our regression code give the same numbers as statsmodels?",
    status: "pass",
    outcome: "Both give the same alpha, betas, standard errors and R².",
    subject: "^CRSLDX (Nifty 500 index), IIM Ahmedabad Indian factors",
    rows: [{ label: "Largest difference in a coefficient", expected: "below 1e-06", actual: "2.5e-12", ok: true }],
    detail: "Both fit the exact rows of the report.",
    report_query: "t=%5ECRSLDX&fs=india&range=10Y",
    rows_path: "/api/report/%5ECRSLDX/rows.csv?range=10Y&model=carhart&ccy=INR&factor_set=india",
    ...over,
  };
}

const REPORT: ValidationReport = {
  generated_at: "2026-12-05T09:30:00Z",
  version: "1.0.0",
  checks: [
    check({}),
    check({
      id: "reality-^CRSLDX",
      group: "reality",
      title: "^CRSLDX: a broad index looks like the market",
      status: "fail",
      outcome: "Market beta +0.850: outside what the broad market should show.",
      rows: [{ label: "Market beta", expected: "0.90 to 1.10", actual: "+0.850", ok: false }],
    }),
    check({
      id: "reproduce-SPY",
      group: "reproduce",
      title: "SPY: the report matches its downloadable rows",
      status: "unavailable",
      outcome: "Could not run today: Yahoo Finance did not answer.",
      rows: [],
      detail: null,
      rows_path: null,
      report_query: null,
    }),
  ],
  n_pass: 1,
  n_fail: 1,
  n_unavailable: 1,
};

function answer(body: unknown, status = 200) {
  return vi.fn((_url: string) =>
    Promise.resolve(new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })),
  );
}

afterEach(() => vi.unstubAllGlobals());

describe("ValidationPage", () => {
  it("says the checks are running until they come back", () => {
    vi.stubGlobal("fetch", vi.fn(() => new Promise(() => {})));
    render(<ValidationPage />);
    expect(screen.getByRole("heading", { level: 1, name: "How we check the numbers" })).toBeTruthy();
    expect(screen.getByRole("status").textContent).toMatch(/Running the checks on today's data/);
  });

  it("shows every check as it came out, failures and checks that could not run included", async () => {
    const fetcher = answer(REPORT);
    vi.stubGlobal("fetch", fetcher);
    render(<ValidationPage />);
    expect(await screen.findByText("1 of 3 checks passed, 1 failed, 1 could not run.")).toBeTruthy();
    expect(fetcher.mock.calls[0]?.[0]).toBe("/api/validation");
    expect(screen.getByText(/A failed check is shown as it came out, not hidden/)).toBeTruthy();

    const engine = screen.getByRole("article", { name: "Same answer as statsmodels" });
    expect(within(engine).getByText("Passed")).toBeTruthy();
    expect(within(engine).getByRole("cell", { name: "2.5e-12" })).toBeTruthy();
    expect(within(engine).getByRole("link", { name: "Open this report" }).getAttribute("href")).toBe(
      "./?t=%5ECRSLDX&fs=india&range=10Y",
    );
    expect(within(engine).getByRole("link", { name: "Download the rows (CSV)" }).getAttribute("href")).toBe(
      "/api/report/%5ECRSLDX/rows.csv?range=10Y&model=carhart&ccy=INR&factor_set=india",
    );

    const reality = screen.getByRole("article", { name: "^CRSLDX: a broad index looks like the market" });
    expect(within(reality).getByText("Failed")).toBeTruthy();
    expect(within(reality).getByText("(outside the expectation)")).toBeTruthy();

    const missing = screen.getByRole("article", { name: "SPY: the report matches its downloadable rows" });
    expect(within(missing).getByText("Could not run")).toBeTruthy();
    expect(within(missing).getByText("Could not run today: Yahoo Finance did not answer.")).toBeTruthy();
    expect(within(missing).queryByRole("table")).toBeNull();
  });

  it("groups the checks under their questions", async () => {
    vi.stubGlobal("fetch", answer(REPORT));
    render(<ValidationPage />);
    await screen.findByText(/checks passed/);
    for (const name of ["Is the arithmetic right?", "Can you reproduce a report?", "Does it agree with the market?"]) {
      expect(screen.getByRole("heading", { level: 2, name })).toBeTruthy();
    }
  });

  it("explains a request that failed", async () => {
    vi.stubGlobal(
      "fetch",
      answer({ code: "network", message: "Yahoo Finance did not answer.", action: "Try again in a few minutes." }, 503),
    );
    render(<ValidationPage />);
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("Yahoo Finance did not answer.");
    expect(alert.textContent).toContain("Try again in a few minutes.");
  });

  it("tells you how to reproduce a report and who to tell when a figure looks wrong", () => {
    vi.stubGlobal("fetch", vi.fn(() => new Promise(() => {})));
    render(<ValidationPage />);
    expect(screen.getByRole("heading", { name: "Check any report yourself" })).toBeTruthy();
    expect(screen.getByLabelText("Python example").textContent).toContain('rows["Excess return"]');
    expect(screen.getByRole("link", { name: "report it on GitHub" }).getAttribute("href")).toMatch(/\/issues$/);
    expect(screen.getByRole("heading", { name: "Known limits" })).toBeTruthy();
  });
});
