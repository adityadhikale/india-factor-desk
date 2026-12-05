import { useRef, useState } from "react";
import { reportCurrency } from "../../api/currency";
import { dateLong } from "../../format";
import { isSubjectReport, observations, subjectLine } from "../../report/subject";
import { Icon } from "../shell/icons";
import { EurChanges } from "./EurChanges";
import { noticeItems, plural } from "./leadHelpers";
import { defaultCurrencyForSet } from "../../state/currency";
import { FACTOR_SET_BENCHMARKS, FACTOR_SET_LONG_LABELS, FACTOR_SET_PILLS } from "../../state/factorSet";
import type { FactorSet } from "../../state/factorSet";
import type { ReportPanelProps } from "./types";
import "./lead.css";

export interface HeaderProps extends ReportPanelProps {
  /** `/api/report/{t}/html?{same range}` for the "Download report" link (DB6.5); null hides the link (an uploaded record has no HTML export). */
  downloadHref: string | null;
}

/**
 * What Yahoo says the ticker is (`data.security`, an optional field of the report). Read loosely:
 * a report without it, or with only some of its parts, shows the ticker alone.
 */
export interface SecurityLike {
  name?: string | null;
  exchange?: string | null;
  currency?: string | null;
  quote_type?: string | null;
}

export function securityOf(report: ReportPanelProps["report"]): SecurityLike {
  const value = (report.data as { security?: SecurityLike | null }).security;
  return value ?? {};
}

const CURRENCY_WORDS: Record<string, string> = {
  USD: "US dollars",
  EUR: "euros",
  INR: "Indian rupees",
};
const TYPE_BADGE: Record<string, string> = { ETF: "ETF", EQUITY: "Equity", MUTUALFUND: "Fund" };
/** Indian ETF names Yahoo files as equities ("Nippon India ETF Nifty BeES", "...BEES"). */
const ETF_NAME = /\bETF\b|BEES\b/i;

/** The type badge: Yahoo's quote type, except that an Indian ETF filed as an equity is an ETF; an AMFI fund is a fund. */
export function typeBadge(report: ReportPanelProps["report"], security: SecurityLike): string | null {
  if (report.ticker.startsWith("MF:")) return "Fund";
  const type = security.quote_type?.toUpperCase() ?? null;
  if (type === "EQUITY" && ETF_NAME.test(security.name ?? "")) return "ETF";
  return type ? (TYPE_BADGE[type] ?? null) : null;
}

/** "Listed on NYSE Arca, priced in US dollars"; a missing part is left out, and both missing give null. */
export function listingLine(security: SecurityLike): string | null {
  const exchange = security.exchange?.trim() || null;
  const code = security.currency?.trim() || null;
  const currency = code === null ? null : (CURRENCY_WORDS[code.toUpperCase()] ?? code);
  if (exchange && currency) return `Listed on ${exchange}, priced in ${currency}`;
  if (exchange) return `Listed on ${exchange}`;
  if (currency) return `Priced in ${currency}`;
  return null;
}

/** The factor set a report was built on: `factor_set` names every set but the US one, where it is absent. */
export function reportFactorSet(report: ReportPanelProps["report"]): FactorSet {
  return report.factor_set ?? "us";
}

const CHECK_WORDS: Record<string, string> = {
  pass: "passes",
  low_confidence: "low confidence",
  insufficient_data: "not scored",
  not_nowcast: "not nowcast",
};

/** "Factor data" of a nowcast report: where IIMA ends and the nowcast runs to. */
export function nowcastLine(report: ReportPanelProps["report"]): string | null {
  const n = report.nowcast;
  if (!n) return null;
  const tail = n.nowcast_last_date ? `, nowcast to ${dateLong(n.nowcast_last_date)}` : "";
  return `IIMA to ${dateLong(n.library_last_date)}${tail}`;
}

/** Tooltip of the nowcast line: each factor's holdout correlation against IIMA and its status. */
export function nowcastTip(report: ReportPanelProps["report"]): string | null {
  const n = report.nowcast;
  if (!n) return null;
  const parts = n.checks.map((c) => {
    const corr = c.daily_corr === null ? "" : ` ${c.daily_corr.toFixed(2)}`;
    return `${c.factor}${corr} (${CHECK_WORDS[c.status] ?? c.status})`;
  });
  return (
    `Daily holdout correlation with IIMA (pass at ${n.pass_correlation.toFixed(2)}): ${parts.join(", ")}. ` +
    `Models with momentum end on ${dateLong(n.library_last_date)}. ` +
    `${n.rows_in_sample} of this report's rows are nowcast.`
  );
}

/** The rows download of a ticker report: `/api/report/{t}/rows.csv` with the HTML link's query; null for any other link. */
export function rowsHref(downloadHref: string): string | null {
  const match = /^(\/api\/report\/[^/?]+)\/html(\?.*)?$/.exec(downloadHref);
  return match ? `${match[1]}/rows.csv${match[2] ?? ""}` : null;
}

/**
 * Page header (prototype v4a): the ticker with the company name and the type badge, the listing
 * line, "Download rows (CSV)" and "Download report" on the right, and the analysis bar (analysis period, observations,
 * factor data, factor set, benchmark). It names the factor set in a pill and, in the euro view, opens
 * the "What EUR changes" panel from a link beside the pills.
 */
export function Header({ report, downloadHref }: HeaderProps) {
  const rows = downloadHref === null ? null : rowsHref(downloadHref);
  const d = report.data;
  const security = securityOf(report);
  const name = security.name?.trim() || null;
  const badge = typeBadge(report, security);
  const listing = subjectLine(report) ?? listingLine(security);
  const warnings = noticeItems(report).length;
  const currency = reportCurrency(report);
  const factorSet = reportFactorSet(report);
  const nowcast = nowcastLine(report);
  const [eurOpen, setEurOpen] = useState(false);
  const eurButton = useRef<HTMLButtonElement>(null);
  return (
    <header className="masthead" id="header">
      <div className="page-head">
        <h1>
          <span className="ticker" translate="no">
            {report.ticker}
          </span>
          {name ? (
            <span className="nm" translate="no">
              {name}
            </span>
          ) : null}
        </h1>
        {badge ? (
          <span className="badge" title="Security type">
            {badge}
          </span>
        ) : null}
        {currency !== defaultCurrencyForSet(factorSet) ? <span className="ccy-pill">Figures in {currency}</span> : null}
        <span className={factorSet === "us" ? "set-pill plain" : "set-pill"}>{FACTOR_SET_PILLS[factorSet]}</span>
        {currency === "EUR" ? (
          <button ref={eurButton} type="button" className="hd-link" aria-haspopup="dialog" onClick={() => setEurOpen(true)}>
            <Icon name="info" />
            What EUR changes
          </button>
        ) : null}
        {downloadHref !== null ? (
          <div className="head-actions">
            {rows !== null ? (
              <a className="btn-outline" href={rows} download title="The exact rows this report's regression was fitted on, to check it yourself">
                <Icon name="download" />
                Download rows (CSV)
              </a>
            ) : null}
            <a className="btn-outline" href={downloadHref} download>
              <Icon name="download" />
              Download report
            </a>
          </div>
        ) : null}
        {listing ? <p className="listing">{listing}</p> : null}
        {warnings > 0 ? (
          <p className="warn-link">
            <a href="#notice">{plural(warnings, "warning", "warnings")}</a>
          </p>
        ) : null}
      </div>
      <dl className="abar" aria-label="Analysis settings">
        <div>
          <dt>Analysis period</dt>
          <dd>
            {dateLong(d.actual_start)} to {dateLong(d.actual_end)}
          </dd>
        </div>
        <div>
          <dt>Observations</dt>
          <dd>{observations(report, d.n_obs)}</dd>
        </div>
        <div>
          <dt>Factor data</dt>
          {nowcast ? (
            <dd className="tip" title={nowcastTip(report) ?? undefined}>
              {nowcast}
            </dd>
          ) : (
            <dd title={`${plural(d.factors_days_behind, "day", "days")} old`}>To {dateLong(d.factors_last_date)}</dd>
          )}
        </div>
        <div>
          <dt>Factor set</dt>
          <dd>{FACTOR_SET_LONG_LABELS[factorSet]}</dd>
        </div>
        {currency !== "USD" ? (
          <div>
            <dt>Currency</dt>
            <dd>{currency}</dd>
          </div>
        ) : null}
        {isSubjectReport(report) ? null : (
          <div>
            <dt>Benchmark</dt>
            <dd className="tip" title={FACTOR_SET_BENCHMARKS[factorSet].tip}>
              {FACTOR_SET_BENCHMARKS[factorSet].name}
            </dd>
          </div>
        )}
      </dl>
      {eurOpen && currency === "EUR" ? (
        <EurChanges
          portfolio={report.portfolio_backtest != null}
          returnFocus={eurButton}
          onClose={() => setEurOpen(false)}
        />
      ) : null}
    </header>
  );
}
