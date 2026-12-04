import { lazy, Suspense } from "react";
import { Panel } from "../Panel";
import { PanelBoundary } from "../PanelBoundary";
import type { ReportPanelProps } from "../types";

const TITLE = "Global exposure";

/** The panel body is its own chunk, as for the world beta panel, to keep the first load small. */
const Body = lazy(() => import("./GlobalExposureBody").then((m) => ({ default: m.GlobalExposureBody })));

/** Panel of the `global_exposure` section (WP6, India factor sets). Renders nothing when the section is absent. */
export function GlobalExposurePanel({ report }: ReportPanelProps) {
  if (report.global_exposure == null) return null;
  return (
    <PanelBoundary id="global-exposure" title={TITLE} question="">
      <Suspense fallback={<Panel id="global-exposure" title={TITLE} />}>
        <Body report={report} />
      </Suspense>
    </PanelBoundary>
  );
}
