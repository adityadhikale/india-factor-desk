import { useEffect, useState } from "react";
import { ApiRequestError, apiRequest } from "../api/client";
import type { ApiError, ValidationCheck, ValidationReport } from "../api/types";
import { REPO_URL, ISSUES_URL, CI_URL } from "./links";

/** One of the page's three states: the checks are running, they came back, or the request failed. */
type State = { kind: "loading" } | { kind: "done"; report: ValidationReport } | { kind: "error"; error: ApiError };

const STATUS_TEXT: Record<ValidationCheck["status"], string> = {
  pass: "Passed",
  fail: "Failed",
  unavailable: "Could not run",
};

const GROUPS: { id: ValidationCheck["group"]; title: string; intro: string }[] = [
  {
    id: "engine",
    title: "Is the arithmetic right?",
    intro:
      "The regression code is compared with an independent library and tested on returns whose answer we chose in advance.",
  },
  {
    id: "reproduce",
    title: "Can you reproduce a report?",
    intro: "Every report can be downloaded as the exact rows it was fitted on. Refitting them must give the same figures.",
  },
  {
    id: "reality",
    title: "Does it agree with the market?",
    intro:
      "A broad market index must come out looking like the market: beta near 1, alpha near 0, most of its movement explained.",
  },
];

function stamp(iso: string): string {
  const t = new Date(iso);
  if (Number.isNaN(t.getTime())) return iso;
  return `${t.toISOString().slice(0, 10)} at ${t.toISOString().slice(11, 16)} UTC`;
}

function summary(report: ValidationReport): string {
  const total = report.checks.length;
  const parts = [`${report.n_pass} of ${total} checks passed`];
  if (report.n_fail > 0) parts.push(`${report.n_fail} failed`);
  if (report.n_unavailable > 0) parts.push(`${report.n_unavailable} could not run`);
  return `${parts.join(", ")}.`;
}

function CheckCard({ check }: { check: ValidationCheck }) {
  return (
    <article className={`vcheck vcheck-${check.status}`} aria-labelledby={`check-${check.id}`}>
      <header className="vcheck-head">
        <h3 id={`check-${check.id}`}>{check.title}</h3>
        <span className={`vstatus vstatus-${check.status}`}>{STATUS_TEXT[check.status]}</span>
      </header>
      <p className="vquestion">{check.question}</p>
      <p className="voutcome">{check.outcome}</p>
      {check.subject ? (
        <p className="vsubject">
          <span>Data: </span>
          {check.subject}
        </p>
      ) : null}
      {check.rows.length > 0 ? (
        // A focusable region so the table can be scrolled sideways from the keyboard on a phone.
        // eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex
        <div className="vtable-wrap" tabIndex={0} role="region" aria-label={`${check.title}: figures, scrolls sideways`}>
          <table className="vtable">
            <caption className="vh">{check.title}: expected and today's figures</caption>
            <thead>
              <tr>
                <th scope="col">Measure</th>
                <th scope="col">Expected</th>
                <th scope="col">Today</th>
              </tr>
            </thead>
            <tbody>
              {check.rows.map((row) => (
                <tr key={row.label} className={row.ok === false ? "vrow-off" : undefined}>
                  <th scope="row">{row.label}</th>
                  <td>{row.expected}</td>
                  <td>
                    {row.actual}
                    {row.ok === false ? <span className="vh"> (outside the expectation)</span> : null}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}
      {check.detail ? (
        <details className="vdetail">
          <summary>How this check works</summary>
          <p>{check.detail}</p>
        </details>
      ) : null}
      {check.report_query || check.rows_path ? (
        <p className="vlinks">
          {check.report_query ? <a href={`./?${check.report_query}`}>Open this report</a> : null}
          {check.rows_path ? (
            <a href={check.rows_path} download>
              Download the rows (CSV)
            </a>
          ) : null}
        </p>
      ) : null}
    </article>
  );
}

function LiveChecks({ state }: { state: State }) {
  if (state.kind === "loading") {
    return (
      <div className="vnotice" role="status" aria-busy="true">
        Running the checks on today's data. The first run of the day downloads prices and factor files and takes about a
        minute; after that the answer is kept for the day.
      </div>
    );
  }
  if (state.kind === "error") {
    return (
      <div className="vnotice vnotice-error" role="alert">
        <p>{state.error.message}</p>
        <p>{state.error.action}</p>
      </div>
    );
  }
  const { report } = state;
  return (
    <>
      <p className={`vsummary ${report.n_fail > 0 ? "vsummary-fail" : ""}`} role="status">
        <strong>{summary(report)}</strong> Run on {stamp(report.generated_at)}, version {report.version}.
        {report.n_fail > 0 ? " A failed check is shown as it came out, not hidden." : ""}
      </p>
      {GROUPS.map((group) => {
        const checks = report.checks.filter((c) => c.group === group.id);
        if (checks.length === 0) return null;
        return (
          <section key={group.id} className="vgroup" aria-labelledby={`group-${group.id}`}>
            <h2 id={`group-${group.id}`}>{group.title}</h2>
            <p className="vgroup-intro">{group.intro}</p>
            <div className="vchecks">
              {checks.map((check) => (
                <CheckCard key={check.id} check={check} />
              ))}
            </div>
          </section>
        );
      })}
    </>
  );
}

const PYTHON = `import pandas as pd
import statsmodels.api as sm

rows = pd.read_csv("RELIANCE.NS_india_carhart_rows.csv", index_col="date")
factors = rows.columns[3:]          # Mkt-RF, SMB, HML, Mom
X = sm.add_constant(rows[factors])
fit = sm.OLS(rows["Excess return"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 8})
print(fit.params)                   # the betas; const x 252 is alpha a year
print(fit.bse, fit.rsquared)`;

/** The public validation page: live checks, how to reproduce a report, method, limits and who makes it. */
export function ValidationPage() {
  const [state, setState] = useState<State>({ kind: "loading" });

  useEffect(() => {
    const controller = new AbortController();
    apiRequest<ValidationReport>("/api/validation", { signal: controller.signal })
      .then((report) => setState({ kind: "done", report }))
      .catch((error: unknown) => {
        if (error instanceof DOMException && error.name === "AbortError") return;
        const apiError: ApiError =
          error instanceof ApiRequestError
            ? error.apiError
            : { code: "internal", message: "The checks could not be loaded.", action: "Reload the page." };
        setState({ kind: "error", error: apiError });
      });
    return () => controller.abort();
  }, []);

  return (
    <div className="vpage">
      <header className="vtop">
        <a className="vmark" href="./" aria-label="CREST Factor Desk home" translate="no">
          <span className="vmark-crest">CREST</span>
          <span className="vmark-desk">Factor Desk</span>
        </a>
        <a className="vback" href="./">
          Back to the dashboard
        </a>
      </header>

      <main className="vmain">
        <header className="vhero">
          <p className="veyebrow">Validation</p>
          <h1>How we check the numbers</h1>
          <p className="vlead">
            You should not have to take a factor report on trust. This page runs its checks on live data the first time
            it is opened each day and shows when they last ran. It shows the results whether they pass or fail, and tells
            you how to reproduce any report yourself.
          </p>
        </header>

        <section className="vsection" aria-labelledby="live">
          <h2 id="live" className="vsection-title">
            Today's checks
          </h2>
          <LiveChecks state={state} />
        </section>

        <section className="vsection" aria-labelledby="yourself">
          <h2 id="yourself" className="vsection-title">
            Check any report yourself
          </h2>
          <ol className="vsteps">
            <li>Open a report in the dashboard, for any stock, ETF or fund.</li>
            <li>
              Press <strong>Download rows (CSV)</strong> next to Download report. The file holds the exact rows the report
              was fitted on: the date, the return, the risk-free rate, the excess return and each factor, as decimals
              per day (or month).
            </li>
            <li>
              Regress the excess return on the factor columns with an intercept, in Excel (LINEST), Python or R. The
              slopes are the report's betas; 252 times the intercept (12 on monthly data) is its alpha a year.
            </li>
          </ol>
          <p className="vnote">In Python, with the free statsmodels library:</p>
          {/* eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex */}
          <pre className="vcode" tabIndex={0} role="region" aria-label="Python example">
            <code>{PYTHON}</code>
          </pre>
          <p className="vnote">
            The betas and R² do not depend on the lag setting. The standard errors use Newey-West with{" "}
            <code>floor(4 × (n/100)^(2/9))</code> lags, 8 for about ten years of daily rows.
          </p>
        </section>

        <section className="vsection" aria-labelledby="method">
          <h2 id="method" className="vsection-title">
            What every report is built on
          </h2>
          <dl className="vdefs">
            <div>
              <dt>Indian factors</dt>
              <dd>
                The IIM Ahmedabad Indian Fama-French-Momentum data library (market, size, value, momentum and the
                risk-free rate), downloaded as published. Agarwalla, Jacob and Varma (2013).
              </dd>
            </div>
            <div>
              <dt>US and European factors</dt>
              <dd>The Kenneth R. French Data Library, the standard source in academic finance.</dd>
            </div>
            <div>
              <dt>Prices and NAVs</dt>
              <dd>
                Daily prices from Yahoo Finance and mutual-fund NAVs from AMFI. Each price history is audited before use:
                splits, dividends and gaps are checked against the exchange calendar, known split errors are repaired
                and listed in the report, and figures from a history with audit errors are not shown.
              </dd>
            </div>
            <div>
              <dt>Method</dt>
              <dd>
                Ordinary least squares of the excess return on the factors, with Newey-West standard errors and a
                Benjamini-Hochberg correction across the betas. Alpha is annualised with 252 trading days (12 months).
                A beta is tagged Significant when it is statistically clear and Material when it moves the return by at
                least 1% a year.
              </dd>
            </div>
            <div>
              <dt>Testing</dt>
              <dd>
                Every change runs the full automated test suite, backend and dashboard, on{" "}
                <a href={CI_URL}>GitHub Actions</a>. The checks on this page run on live data in addition.
              </dd>
            </div>
          </dl>
        </section>

        <section className="vsection" aria-labelledby="limits">
          <h2 id="limits" className="vsection-title">
            Known limits
          </h2>
          <ul className="vlist">
            <li>
              Yahoo Finance is a free source and has errors. The audit catches most of them; a few old one-day glitches
              remain (Reliance and TCS on 28 July 2005, L&amp;T on 27 September 2006) and affect only reports that start
              before 2007.
            </li>
            <li>
              IIM Ahmedabad publishes its factors a few times a year, so India reports end at its latest release. The
              India nowcast set extends them with this project's own estimate, which tracks IIMA closely for the market
              but only roughly for value (see the fit scores in each nowcast report).
            </li>
            <li>
              India reports use four factors (the Carhart model: market, size, value and momentum), not the Fama-French
              five, because IIM Ahmedabad does not publish profitability (RMW) or investment (CMA) factors for India.
              Building them would need decades of balance sheets for every listed company, which no free source has, so
              we use only published factors. US and European reports use all five.
            </li>
            <li>
              A factor report describes how past returns moved with published factors. It does not forecast, and past
              exposures can change.
            </li>
            <li>
              A beta is a co-movement, not proof of what a fund holds. A short history gives wide ranges; the report
              shows them.
            </li>
          </ul>
        </section>

        <section className="vsection" aria-labelledby="who">
          <h2 id="who" className="vsection-title">
            Who makes this
          </h2>
          <p>
            CREST Factor Desk is built and run by CREST. The code is public on <a href={REPO_URL}>GitHub</a>, under a
            noncommercial licence, so anyone can read how every number is computed. If a figure looks wrong, please{" "}
            <a href={ISSUES_URL}>report it on GitHub</a> with the report's address; corrections are listed in the
            project's history.
          </p>
          <p className="vfine">
            A research and education tool. Nothing here is investment, tax or legal advice, or a recommendation to buy
            or sell anything.
          </p>
        </section>
      </main>
    </div>
  );
}
