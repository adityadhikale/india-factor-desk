import { lazy, Suspense } from "react";
import { PanelBoundary } from "../PanelBoundary";
import type { ReportPanelProps } from "../types";

/**
 * The Kalman, shrunk-beta, alpha-strip, macro and energy panels load as their own chunks (dashboard
 * spec DV7): they are large and only reports with their section need them. Each renders nothing while its section is null;
 * while its chunk loads, an empty frame with the panel's id and a fixed height holds the place. A
 * chunk that fails to load leaves a notice in the panel's place and the rest of the report on screen.
 */
const Kalman = lazy(() => import("./KalmanPanel").then((m) => ({ default: m.KalmanPanel })));
const Shrunk = lazy(() => import("./ShrunkBetasPanel").then((m) => ({ default: m.ShrunkBetasPanel })));
const AlphaStrip = lazy(() => import("./AlphaStripPanel").then((m) => ({ default: m.AlphaStripPanel })));
const Macro = lazy(() => import("./MacroPanel").then((m) => ({ default: m.MacroPanel })));
const Energy = lazy(() => import("./EnergyPanel").then((m) => ({ default: m.EnergyPanel })));
const Regression = lazy(() => import("../RegressionDetail").then((m) => ({ default: m.RegressionDetail })));

function Holder({ id }: { id: string }) {
  return <section className="panel sk-lazy" id={id} aria-busy="true" />;
}

export function LazyKalmanPanel({ report }: ReportPanelProps) {
  if (report.kalman_betas === null) return null;
  return (
    <PanelBoundary id="kalman" title="Tracked day by day" question="">
      <Suspense fallback={<Holder id="kalman" />}>
        <Kalman report={report} />
      </Suspense>
    </PanelBoundary>
  );
}

/** The regression detail sits at the foot of the page and is the largest text table, so it is a chunk too. */
export function LazyRegressionDetail({ report }: ReportPanelProps) {
  return (
    <PanelBoundary id="regression-detail" title="Regression detail" question="">
      <Suspense fallback={<Holder id="regression-detail" />}>
        <Regression report={report} />
      </Suspense>
    </PanelBoundary>
  );
}

export function LazyShrunkBetasPanel({ report }: ReportPanelProps) {
  if (report.shrunk_betas === null) return null;
  return (
    <PanelBoundary id="shrunk" title="Adjusted for noise" question="">
      <Suspense fallback={<Holder id="shrunk" />}>
        <Shrunk report={report} />
      </Suspense>
    </PanelBoundary>
  );
}

export function LazyAlphaStripPanel({ report }: ReportPanelProps) {
  if (report.alpha_strip == null) return null;
  return (
    <PanelBoundary id="alpha-strip" title="Alpha across models" question="">
      <Suspense fallback={<Holder id="alpha-strip" />}>
        <AlphaStrip report={report} />
      </Suspense>
    </PanelBoundary>
  );
}

export function LazyMacroPanel({ report }: ReportPanelProps) {
  if (report.macro == null) return null;
  return (
    <PanelBoundary id="macro" title="Macro sensitivities" question="">
      <Suspense fallback={<Holder id="macro" />}>
        <Macro report={report} />
      </Suspense>
    </PanelBoundary>
  );
}

export function LazyEnergyPanel({ report }: ReportPanelProps) {
  if (report.energy == null) return null;
  return (
    <PanelBoundary id="energy" title="Energy & carbon" question="">
      <Suspense fallback={<Holder id="energy" />}>
        <Energy report={report} />
      </Suspense>
    </PanelBoundary>
  );
}
