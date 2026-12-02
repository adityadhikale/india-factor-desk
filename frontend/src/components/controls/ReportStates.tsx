import { ArrowUpRight, BarChart3, Globe2, Layers } from "lucide-react";

const QUICK_PICKS = [
  { ticker: "RELIANCE.NS", label: "Reliance · NSE" },
  { ticker: "TCS.NS", label: "TCS · NSE" },
  { ticker: "NIFTYBEES.NS", label: "Nifty 50 ETF" },
  { ticker: "MF:120505", label: "AMFI Fund" },
  { ticker: "SPY", label: "S&P 500 · US" },
] as const;

/** Landing: no ticker in the URL (dashboard spec DB6.4). The sidebar holds the focused search field. */
export function Landing({ recent, onPick }: { recent: string[]; onPick: (ticker: string) => void }) {
  return (
    <main className="landing mx-auto max-w-4xl px-8 py-14" data-testid="landing">
      <div className="flex flex-col gap-6">
        <div className="inline-flex w-fit items-center gap-2 rounded-full border border-[var(--line)] bg-[var(--accent-50)] px-3 py-1 text-[11px] font-semibold uppercase tracking-[0.14em] text-[var(--accent)]">
          <span>IIMA 4-Factor</span>
          <span aria-hidden="true">·</span>
          <span>Ken French</span>
          <span aria-hidden="true">·</span>
          <span>AMFI NAVs</span>
        </div>

        <div className="flex flex-col gap-3">
          <h1 className="text-[2rem] font-semibold tracking-[-0.02em] leading-[1.15] text-[var(--ink)]">
            Factor attribution &amp; risk,{" "}
            <span className="text-[var(--accent)]">built for CREST.</span>
          </h1>
          <p className="coverage max-w-2xl text-[var(--fs-sub)] leading-relaxed text-[var(--ink-2)]">
            Type a ticker and press Factor it, for example RELIANCE.NS, MF:120505, or SPY.
          </p>
        </div>

        <div className="flex flex-col gap-2.5 pt-1">
          <span className="text-[11px] font-semibold uppercase tracking-[0.12em] text-[var(--ink-3)]">
            Try an example
          </span>
          <div className="flex flex-wrap gap-2">
            {QUICK_PICKS.map((item) => (
              <button
                key={item.ticker}
                type="button"
                onClick={() => onPick(item.ticker)}
                className="group inline-flex items-center gap-2 rounded-md border border-[var(--line)] bg-[var(--surface)] px-3 py-1.5 text-[var(--fs-cap)] font-medium text-[var(--ink)] transition-colors hover:border-[var(--accent)] hover:bg-[var(--accent-50)] hover:text-[var(--accent)] cursor-pointer"
              >
                <span className="font-semibold tracking-[0.02em]">{item.ticker}</span>
                <span className="text-[var(--ink-3)] group-hover:text-[var(--accent)]">{item.label}</span>
                <ArrowUpRight className="h-3.5 w-3.5 text-[var(--ink-3)] group-hover:text-[var(--accent)]" aria-hidden="true" />
              </button>
            ))}
          </div>
        </div>

        {recent.length > 0 ? (
          <p className="landing-recent pt-1">
            <span>Recent tickers</span>
            {recent.map((ticker) => (
              <button key={ticker} type="button" className="chip" onClick={() => onPick(ticker)}>
                {ticker}
              </button>
            ))}
          </p>
        ) : null}

        <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-3">
          <div className="flex flex-col gap-2 rounded-lg border border-[var(--line)] bg-[var(--surface)] p-4">
            <BarChart3 className="h-4 w-4 text-[var(--accent)]" aria-hidden="true" />
            <h2 className="text-[var(--fs-body)] font-semibold text-[var(--ink)]">India Carhart &amp; FF3</h2>
            <p className="text-[var(--fs-cap)] leading-relaxed text-[var(--ink-2)]">
              IIM Ahmedabad Mkt-RF, SMB, HML &amp; WML in INR across NSE/BSE stocks and AMFI growth funds.
            </p>
          </div>
          <div className="flex flex-col gap-2 rounded-lg border border-[var(--line)] bg-[var(--surface)] p-4">
            <Globe2 className="h-4 w-4 text-[var(--accent)]" aria-hidden="true" />
            <h2 className="text-[var(--fs-body)] font-semibold text-[var(--ink)]">US &amp; Europe Sets</h2>
            <p className="text-[var(--fs-cap)] leading-relaxed text-[var(--ink-2)]">
              Switch factor sets or convert returns between INR, USD, and EUR with FF3, FF5, and FF6.
            </p>
          </div>
          <div className="flex flex-col gap-2 rounded-lg border border-[var(--line)] bg-[var(--surface)] p-4">
            <Layers className="h-4 w-4 text-[var(--accent)]" aria-hidden="true" />
            <h2 className="text-[var(--fs-body)] font-semibold text-[var(--ink)]">Track Records &amp; Portfolios</h2>
            <p className="text-[var(--fs-cap)] leading-relaxed text-[var(--ink-2)]">
              Upload monthly return CSVs or compose multi-asset portfolios directly from the sidebar.
            </p>
          </div>
        </div>
      </div>
    </main>
  );
}

/** Landing of the track-record mode: nothing uploaded yet. The controls are in the sidebar. */
export function TrackLanding() {
  return (
    <main className="landing" data-testid="track-landing">
      <h1>
        <span className="ticker">Track record</span>
      </h1>
      <p className="coverage">
        Drop a CSV file with a date and a return column in the sidebar and press Factor it. Each row is one calendar
        month and the return is a decimal, for example 2021-01-31,0.012. At least 36 months are needed. The file is
        analysed in memory and is not stored.
      </p>
    </main>
  );
}
