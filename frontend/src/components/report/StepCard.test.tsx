import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { RunView } from "../../api/runProgress";
import { StepCard } from "./StepCard";

const view: RunView = {
  rows: [
    { id: "prices", label: "Downloading prices", state: "done", detail: null },
    { id: "factors", label: "Loading factor data", state: "running", detail: "Building the India nowcast: 150 of 215 prices downloaded" },
    { id: "models", label: "Fitting the models", state: "waiting", detail: null },
  ],
  done: 1,
  total: 3,
  current: 2,
  currentLabel: "Loading factor data",
};

describe("StepCard", () => {
  it("shows how far the running step has come under its name", () => {
    render(<StepCard title="RELIANCE.NS" view={view} status="running" />);
    expect(screen.getByText("Building the India nowcast: 150 of 215 prices downloaded")).toBeTruthy();
    expect(screen.getByText("Step 2 of 3")).toBeTruthy();
  });
});
