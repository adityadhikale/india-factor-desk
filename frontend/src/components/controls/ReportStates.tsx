import { ArrowUpRight, BarChart3, Globe2, Layers } from "lucide-react";

const QUICK_PICKS = [
  { ticker: "RELIANCE.NS", label: "Reliance · NSE" },
  { ticker: "TCS.NS", label: "TCS · NSE" },
  { ticker: "NIFTYBEES.NS", label: "Nifty 50 ETF" },
  { ticker: "MF:120505", label: "AMFI Fund" },
  { ticker: "SPY", label: "S&P 500 · US" },
] as const;

const FEATURES = [
  {
    Icon: BarChart3,
    title: "India Carhart & FF3",
    text: "IIM Ahmedabad Mkt-RF, SMB, HML & WML in INR across NSE/BSE stocks and AMFI growth funds.",
  },
  {
    Icon: Globe2,
    title: "US & Europe Sets",
    text: "Switch factor sets or convert returns between INR, USD, and EUR with FF3, FF5, and FF6.",
  },
  {
    Icon: Layers,
    title: "Track Records & Portfolios",
    text: "Upload monthly return CSVs or compose multi-asset portfolios directly from the sidebar.",
  },
] as const;

/** Landing: no ticker in the URL (dashboard spec DB6.4). The sidebar holds the focused search field. */
export function Landing({ recent, onPick }: { recent: string[]; onPick: (ticker: string) => void }) {
  return (
    <main className="landing" data-testid="landing">
      <div className="landing-inner">
        <header className="hero">
          <p className="eyebrow">
            <span className="dot" aria-hidden="true" />
            <span>IIMA 4-Factor</span>
            <span className="sep" aria-hidden="true">/</span>
            <span>Ken French</span>
            <span className="sep" aria-hidden="true">/</span>
            <span>AMFI NAVs</span>
          </p>
          <h1>
            Factor attribution &amp; risk, <span className="accent">built for CREST.</span>
          </h1>
          <p className="coverage lead">Type a ticker and press Factor it, for example RELIANCE.NS, MF:120505, or SPY.</p>
          <p className="coverage">
            Every report can be reproduced from its downloadable rows, and the numbers are checked daily on live data.{" "}
            <a href="validation">See how we check the numbers</a>.
          </p>
        </header>

        <section aria-labelledby="landing-picks">
          <h2 className="eyebrow-title" id="landing-picks">
            Try an example
          </h2>
          <ul className="qp-grid">
            {QUICK_PICKS.map((item) => (
              <li key={item.ticker}>
                <button type="button" className="qp" onClick={() => onPick(item.ticker)}>
                  <span className="qp-sym" translate="no">
                    {item.ticker}
                  </span>
                  <span className="qp-label">{item.label}</span>
                  <ArrowUpRight className="qp-arrow" aria-hidden="true" />
                </button>
              </li>
            ))}
          </ul>
          {recent.length > 0 ? (
            <p className="landing-recent mt-5">
              <span>Recent tickers</span>
              {recent.map((ticker) => (
                <button key={ticker} type="button" className="chip" onClick={() => onPick(ticker)}>
                  {ticker}
                </button>
              ))}
            </p>
          ) : null}
        </section>

        <div className="features">
          {FEATURES.map(({ Icon, title, text }) => (
            <div key={title} className="feature">
              <span className="feature-icon" aria-hidden="true">
                <Icon />
              </span>
              <h2>{title}</h2>
              <p>{text}</p>
            </div>
          ))}
        </div>
      </div>
    </main>
  );
}

/** Landing of the track-record mode: nothing uploaded yet. The controls are in the sidebar. */
export function TrackLanding() {
  return (
    <main className="landing landing-plain" data-testid="track-landing">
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
