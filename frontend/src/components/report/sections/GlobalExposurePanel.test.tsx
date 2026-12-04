import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { cloneReport } from "../../../test/fixture";
import { withSection } from "../../../test/sectionFixtures";
import { globalOutcome } from "./GlobalExposureBody";
import { GlobalExposurePanel } from "./GlobalExposurePanel";

describe("GlobalExposurePanel", () => {
  it("shows the world beta, both alphas and the warning", async () => {
    const report = withSection(cloneReport(), "global_exposure");
    render(<GlobalExposurePanel report={report} />);
    expect(await screen.findByText("Alpha a year, with the world")).toBeTruthy();
    expect(screen.getByRole("heading", { level: 2, name: "Global exposure" })).toBeTruthy();
    expect(screen.getByText(/Part of the alpha is foreign-equity exposure/)).toBeTruthy();
    expect(screen.getByText("Alpha a year, with the world")).toBeTruthy();
    expect(globalOutcome(report.global_exposure!)).toBe("World beta +0.24; with it, alpha goes from +5.20% to +2.10% a year.");
  });

  it("counts months and shows one world beta on a monthly report", async () => {
    const report = withSection(cloneReport(), "global_exposure");
    const s = report.global_exposure!;
    report.global_exposure = { ...s, lagged: false, n_days: 151, beta_same_day: s.beta, beta_next_day: null };
    render(<GlobalExposurePanel report={report} />);
    expect(await screen.findByText("151 months")).toBeTruthy();
    expect(screen.queryByText(/next day/)).toBeNull();
  });

  it("explains a section that could not be computed", async () => {
    const report = withSection(cloneReport(), "global_exposure");
    const s = report.global_exposure!;
    report.global_exposure = { ...s, status: "failed", reason: "The ACWI prices could not be fetched.", beta: null, beta_se: null, beta_t: null, beta_same_day: null, beta_next_day: null, alpha_without_annual: null, alpha_without_t: null, alpha_with_annual: null, alpha_with_t: null, r2_without: null, r2_with: null, warning: null };
    render(<GlobalExposurePanel report={report} />);
    expect(await screen.findByText("The ACWI prices could not be fetched.")).toBeTruthy();
  });

  it("renders nothing off the India sets", () => {
    const { container } = render(<GlobalExposurePanel report={cloneReport()} />);
    expect(container.innerHTML).toBe("");
  });
});
