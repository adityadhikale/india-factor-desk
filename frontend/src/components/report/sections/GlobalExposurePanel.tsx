import type { FactorReport } from "../../../api/types";
import { count, num, pct, signed, tstat } from "../../../format";
import { Panel } from "../Panel";
import type { ReportPanelProps } from "../types";

export const TITLE = "Global exposure";
export const QUESTION = "How much of the return moved with world equities, which the Indian factors leave out?";

type Section = NonNullable<FactorReport["global_exposure"]>;

function finite(x: number | null | undefined): x is number {
  return typeof x === "number" && Number.isFinite(x);
}

/** The outcome sentence: the world beta and how far alpha moves when it is added. */
export function globalOutcome(s: Section): string | null {
  if (s.status !== "ok" || !finite(s.beta) || !finite(s.alpha_without_annual) || !finite(s.alpha_with_annual)) return null;
  const clear = finite(s.beta_t) && Math.abs(s.beta_t) >= 1.96;
  const beta = `World beta ${signed(s.beta, 2)}${clear ? "" : " (could be noise)"}`;
  return `${beta}; with it, alpha goes from ${pct(s.alpha_without_annual, 2)} to ${pct(s.alpha_with_annual, 2)} a year.`;
}

function how(s: Section): string {
  return [
    `The report's factor model is fitted twice on the same ${s.lagged ? "days" : "months"}: alone, and with the world market added (the ACWI ETF's total return in the report's currency, minus the risk-free rate).`,
    s.lagged
      ? "ACWI trades in New York after the NSE closes, so a world move on one day reaches Indian prices that day and the next: the world factor enters with its same-day and previous-day values, and the world beta is their sum, with the standard error of the sum."
      : "On monthly data the world factor enters once, with its same-month value.",
    `Standard errors are Newey-West with ${s.hac_lags ?? "n/a"} lags; intervals are 95% and normal.`,
    "A clear world beta (|t| of at least 1.96) that lowers alpha by 1 point a year or more puts a warning in the summary: part of the alpha is then foreign-equity exposure.",
  ].join(" ");
}

/** Panel of the `global_exposure` section (WP6, India factor sets). Renders nothing when the section is absent. */
export function GlobalExposurePanel({ report }: ReportPanelProps) {
  const s = report.global_exposure;
  if (s == null) return null;
  if (s.status !== "ok") {
    return (
      <Panel
        id="global-exposure"
        title={TITLE}
        question={QUESTION}
        empty={{ reason: s.reason ?? "The world factor could not be fitted for this range.", action: "The rest of the report is not affected." }}
      />
    );
  }
  const rows: [string, string, string][] = [
    ["World beta", finite(s.beta) ? signed(s.beta, 2) : "n/a", finite(s.beta_t) ? tstat(s.beta_t) : "n/a"],
  ];
  if (s.lagged) {
    rows.push(["  same day", finite(s.beta_same_day) ? signed(s.beta_same_day, 2) : "n/a", ""]);
    rows.push(["  next day", finite(s.beta_next_day) ? signed(s.beta_next_day, 2) : "n/a", ""]);
  }
  rows.push(
    ["Alpha a year, model alone", finite(s.alpha_without_annual) ? pct(s.alpha_without_annual, 2) : "n/a", finite(s.alpha_without_t) ? tstat(s.alpha_without_t) : "n/a"],
    ["Alpha a year, with the world", finite(s.alpha_with_annual) ? pct(s.alpha_with_annual, 2) : "n/a", finite(s.alpha_with_t) ? tstat(s.alpha_with_t) : "n/a"],
    ["R², model alone", finite(s.r2_without) ? num(s.r2_without, 3) : "n/a", ""],
    ["R², with the world", finite(s.r2_with) ? num(s.r2_with, 3) : "n/a", ""],
  );
  return (
    <Panel
      id="global-exposure"
      title={TITLE}
      question={QUESTION}
      outcome={globalOutcome(s)}
      aside={`${count(s.n_days)} ${s.lagged ? "days" : "months"}`}
      reading={s.warning ?? undefined}
      footnote="ACWI is an ETF used as a stand-in for the MSCI ACWI index. A world beta is a co-movement, not proof of foreign holdings."
      how={how(s)}
    >
      <table className="tbl kv">
        <caption className="vh">World beta and alpha without and with the world factor, on the same days</caption>
        <thead>
          <tr>
            <th scope="col">Measure</th>
            <th scope="col" className="num">
              Value
            </th>
            <th scope="col" className="num">
              t
            </th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([label, value, t]) => (
            <tr key={label}>
              <th scope="row">{label}</th>
              <td className="num">{value}</td>
              <td className="num">{t}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Panel>
  );
}
