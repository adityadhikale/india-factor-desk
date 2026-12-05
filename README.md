# india-factor-desk

**Fama-French factor analysis for Indian and global stocks, ETFs, mutual funds, fund track records and
portfolios, on your own machine or on a server you host.**

Type a ticker (for example `RELIANCE.NS`, `NIFTYBEES.NS` or `SPY`) or search for an Indian mutual fund,
and press **Factor it**. The tool downloads prices and public factor data, runs a factor regression,
and says in one sentence what the stock, fund or portfolio is exposed to: market, size, value,
momentum (and, on the US and European factors, profitability and investment), and whether any alpha
is left over.

No account needed. It uses free public data and caches it locally. Run it on your laptop, or host it
for others with the included Dockerfile (see [Hosting](#hosting)). One free API key (FRED) is
recommended; see [Configuration](#configuration).

## What it does

| You want to | You get |
| --- | --- |
| Know what a stock or ETF is exposed to | Factor betas with confidence intervals: market, size, value and momentum (India); plus profitability and investment (US, Europe). Each beta is tagged **Significant** (statistically clear) and **Material** (moves the return by at least 1% a year) |
| Analyse an Indian mutual fund | Search AMFI schemes by name; the fund's NAV history becomes the report subject (`MF:<scheme code>`, Growth plans only) |
| Check a fund for foreign holdings | **Global exposure** (India sets): the model refitted with the world market (ACWI in INR) added, the world beta and how much of the alpha it explains, with a warning when part of the alpha is foreign-equity exposure |
| Test a fund manager's alpha | Upload monthly returns and compare alpha under CAPM, FF3 and Carhart (India) or CAPM and the Fama-French 3-, 5- and 6-factor models (US, Europe) |
| Work on monthly data | The **Daily / Monthly** switch fits one total return per complete calendar month on the monthly factor files, for tickers and funds |
| X-ray a portfolio | Build an allocation from stocks, ETFs and AMFI funds (`MF:` codes), backtest it with monthly rebalancing, and attribute return and risk to holdings and factors. Start from a preset such as **India balanced** |
| Measure risk | Volatility, Sharpe ratio, max drawdown, VaR and CVaR, with risk attribution by factor |
| See macro sensitivities | India: gold, Brent, the rupee and the 10-year G-Sec. US: rates, credit, inflation, commodities, the dollar, oil, gas and carbon |
| Check that exposures are stable | Rolling and Kalman-filter betas that use only past data |
| Check the numbers yourself | **Download rows (CSV)** on any report: the exact rows its regression is fitted on, so any statistics package reproduces the betas and alpha. The **How we check the numbers** page (`/validation`) runs live checks the first time it is opened each day |

The tool describes the past. It does not forecast, rank or recommend anything.

## Current coverage

**Factor sets** (the switch in the sidebar, or `--factor-set` on the command line):

| Set | Factors | Currency | Default model | Source |
| --- | --- | --- | --- | --- |
| `india` (default) | Mkt-RF, SMB, HML, WML | INR | Carhart | IIM Ahmedabad Indian Fama-French-Momentum library |
| `india_nowcast` | as `india`, extended past the IIMA release (see below) | INR | FF3 | IIMA, then the India nowcast |
| `us` | Mkt-RF, SMB, HML, RMW, CMA, Mom | USD | FF5 | Kenneth R. French Data Library |
| `europe` | Developed Europe, same six factors | USD | FF5 | Kenneth R. French Data Library |

- **Indian securities:** NSE (`.NS`) and BSE (`.BO`) tickers from Yahoo Finance, Indian ETFs
  (`NIFTYBEES.NS`, `JUNIORBEES.NS`, `BANKBEES.NS`, `GOLDBEES.NS`, ...), and AMFI mutual-fund NAVs. The
  price audit uses the NSE trading calendar.
- **Currencies:** INR, USD and EUR views. India reports, uploads and portfolios run in INR end to end,
  and INR cash earns the IIMA 91-day T-bill rate. Other listing currencies are converted with FRED
  and ECB rates.
- **India sections:** India reports add a world-beta panel against the Nifty 50 and MSCI EM, a
  global-exposure panel, and an India macro panel (gold, Brent, the rupee, and the 10-year G-Sec on
  monthly data). The US-only sections (shrunk betas, energy) are hidden for the India sets.
- **Asset class library (portfolios):** India lines for large, next-50, mid and small caps, banks,
  the Nasdaq 100 in INR, gilts, AAA PSU bonds, gold and INR cash, next to the global lines.
- **Price quality:** split adjustments that Yahoo applies a few sessions early on some Indian ETFs
  (NIFTYBEES and others) are realigned at download, and the repair is listed in **Data and audit**.
  Benchmarks, macro series, portfolio holdings and nowcast inputs are audited too; an input with
  price errors is left out, or the run is refused, with the reason stated.

### Factor data lag and the India nowcast

IIM Ahmedabad publishes its factors about three times a year, so the `india` set ends at the latest
release date (currently 31 December 2025) and every regression on it stops there.

The `india_nowcast` set extends the IIMA factors to the latest NSE session. Each factor is mapped onto
IIMA over their common history and scored on the last year of IIMA data that the mapping was not
fitted on:

| Factor | Nowcast input | Fit with IIMA (daily correlation, held-out year) |
| --- | --- | --- |
| Mkt-RF | Nifty 500 | about 0.97 |
| SMB | 2x3 size/momentum sort of the NSE Nifty Total Market constituents (small minus big, averaged over the momentum terciles) | about 0.89 (0.93 monthly), low confidence |
| HML | index and ETF return spreads (a proxy) | about 0.66, low confidence |
| RF | India 3-month interbank rate (FRED) | about 0.99 |
| Momentum | not nowcast | |

Because momentum is not extended, **CAPM and FF3 run to the latest session, while Carhart and the alpha
strip stop at the IIMA release date**. Every report on this set shows where IIMA ends, where the nowcast
ends, and each factor's score. Known limits: the stock universe is today's constituent list
(survivorship bias in the calibration history), market caps use today's share counts, and there is no
free source of book values, so HML is only a proxy.

The first nowcast build downloads about 750 price histories (a few minutes); a report waiting for it
shows how many prices are in. After that the server rebuilds it in the background once a day while
serving the previous build, so reports open in seconds. Rebuild it on demand with:

```bash
uv run factordesk factors refresh --set india_nowcast
```

## How we check the numbers

The dashboard links to a public page at `/validation` that answers "why trust these figures?" with
checks anyone can repeat. They run on live data the first time the page is opened each day (UTC), and
the page shows when they last ran (`GET /api/validation`):

1. **The engine matches statsmodels.** The same rows are fitted by the tool and by statsmodels OLS
   with Newey-West errors; betas, alpha, R² and standard errors must agree to one part in a million.
2. **It finds a planted answer.** 400 simulated stocks with known alpha and betas: the estimates are
   centred on the truth and the 95% confidence intervals contain it about 95% of the time.
3. **Reports reproduce from their rows.** The figures shown in a live report are refitted from its
   downloadable rows and must match.
4. **Broad indexes look like the market.** The Nifty 500 on the India factors and SPY on the US
   factors must show a market beta near 1, a high R² and almost no alpha.

A check that cannot run (a data source down) says so instead of passing. The page also lists the
data sources, the methods and the known limits. To reproduce any report yourself, press **Download
rows (CSV)** (or call `GET /api/report/<ticker>/rows.csv` with the report's arguments) and regress
the `Excess return` column on the factor columns with an intercept; the intercept times 252 (12 on
monthly data) is the annual alpha.

## Quick start

You need [uv](https://docs.astral.sh/uv/) (it installs Python for you). The interactive dashboard also
needs Node 26+ with npm 12+, to build the page once.

```bash
git clone https://github.com/adityadhikale/india-factor-desk.git
cd india-factor-desk
uv sync                # Python and every dependency, pinned
uv run poe setup       # once: build the dashboard page
uv run poe serve       # start it and open http://127.0.0.1:8000
```

For a one-file report with no Node needed:

```bash
uv run factordesk report RELIANCE.NS --factor-set india --open
uv run factordesk report NIFTYBEES.NS --factor-set india_nowcast --open
uv run factordesk report SPY --open
```

Useful options: `--model ff3|carhart` (India) or `ff5|ff6` (US, Europe), `--ccy INR|USD|EUR`,
`--start` / `--end`, `--frequency monthly` and `--json`. Run `uv run factordesk report --help` for all
of them. In the dashboard the same choices are the sidebar switches, and the page URL keeps them, so a
link reproduces the view.

The first run downloads the factor files and price history and caches them in `data/`. The Python
package and the command are still called `factordesk`.

## Configuration

Settings are read from a `.env` file in the repository root. Copy [.env.example](.env.example) to `.env`
and fill in what you need; `.env` is ignored by git, so keys stay on your machine.

| Setting | What it does |
| --- | --- |
| `FRED_API_KEY` | Recommended. A free [FRED API key](https://fred.stlouisfed.org/docs/api/api_key.html). FRED supplies the India nowcast's risk-free rate, the rupee and G-Sec series of the India macro panel, and US macro series. With a key they come from FRED's API; without one, from FRED's public CSV files, which can time out for scripted downloads. |
| `IIMA_RELEASE` | Optional. Pin an IIM Ahmedabad release (`YYYY-MM`); empty uses the latest. |
| `DATA_DIR` | Optional. Where downloads are cached (default `data/`). |
| `PRICE_*` | Optional. Pace of multi-ticker Yahoo downloads; the defaults are deliberately gentle. |
| `FREE_HOST` | Optional. `true` on a free host with about 512 MB of memory (Render's free plan): the India nowcast is not offered and fewer reports are kept in memory. |

## Hosting

The repository includes a `Dockerfile` that builds the dashboard and serves it with the API on one
port:

```bash
docker build -t factordesk .
docker run -d -p 8000:8000 -v factordesk-data:/data --restart unless-stopped factordesk
```

- The server listens on `$PORT` (default 8000), so hosts such as Render, Railway, Fly.io and Cloud Run
  work as they are. Put HTTPS in front (the host's, or a reverse proxy such as Caddy).
- Mount a persistent volume at `/data` for the factor files, price caches and the nowcast, and run
  one instance.
- **There is no login:** anyone who can reach the address can use the site. Uploaded track records
  are processed in memory and portfolios stay in each visitor's browser, so nothing a visitor enters
  is shown to anyone else.
- The `/validation` page is served with the dashboard. Its checks download a few price histories
  on the first visit of each day, and the answer is kept until midnight UTC.
- **Free hosting:** Render's free plan runs the same Dockerfile with `FREE_HOST=true` (the India
  nowcast needs more memory than its 512 MB); see [docs/hosting.md](docs/hosting.md#free-hosting-on-render).
- Before opening it to the public, check that the data sources' terms (below) allow it. Heavy traffic
  can get the server rate-limited by Yahoo for a while.

Without Docker: `uv run factordesk serve --host 0.0.0.0 --port 8000` after `uv run poe setup`. See
[docs/hosting.md](docs/hosting.md) for details.

## How it works

1. **Data.** Daily prices from Yahoo Finance; Indian factors from the IIM Ahmedabad data library; US and
   European factors from the Kenneth R. French Data Library; mutual-fund NAVs from AMFI; index
   constituent lists from NSE; exchange and interest rates from FRED, the ECB and the Swiss National
   Bank. All cached locally.
2. **Audit.** Splits and distributions are checked against the exchange's trading calendar, mis-dated
   split adjustments are realigned and reported, every input (benchmarks, macro legs, holdings) is
   audited, and a quality gate flags prices that are out of step with the factor data. Figures from a
   price history with audit errors are not shown.
3. **Analysis.** Ordinary least squares on the factor set's factors, with Newey-West errors and a
   Benjamini-Hochberg correction; then attribution, rolling and Kalman betas and tail risk.
4. **Report.** One typed report feeds both the dashboard and the offline HTML file; the rows it was
   fitted on can be downloaded as CSV.
5. **Validation.** The `/validation` page re-runs the checks above against statsmodels, simulated
   data and broad indexes the first time it is opened each day.

By default the server listens on `127.0.0.1` only (see [Hosting](#hosting) to open it up). Uploaded
track records stay in memory and portfolios are saved in the browser. The only outgoing network
traffic is the download of public prices, factors, NAVs and rates.

## Development

```bash
uv sync
uv run poe setup
uv run poe test        # the fast test suite, offline
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the rules and [CODING_STANDARDS.md](CODING_STANDARDS.md) for
the conventions every change follows.

## Licence and credits

The code is under the factordesk Noncommercial License 1.0 (see [LICENSE](LICENSE)). Check that your
use, for example inside a firm, is permitted before relying on it. Fonts and bundled libraries are
listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Data sources and credits:

- **Indian factors:** IIM Ahmedabad Indian Fama-French-Momentum data library. Cite: Agarwalla, S. K.,
  Jacob, J. and Varma, J. R. (2013), *Four factor model in Indian equities market*, Working Paper
  W.P. No. 2013-09-05, Indian Institute of Management, Ahmedabad. The library states no licence; its
  files are downloaded at run time and never stored in this repository.
- **US and European factors:** Kenneth R. French Data Library, based on the research of Eugene F. Fama
  and Kenneth R. French.
- **Mutual-fund NAVs:** Association of Mutual Funds in India (AMFI).
- **Index constituents:** National Stock Exchange of India (NSE).
- **Prices:** Yahoo Finance, for personal use under Yahoo's terms.
- **Rates and macro series:** Federal Reserve Bank of St. Louis (FRED), the ECB and the Swiss National
  Bank.

Each data source keeps its own terms. Data is downloaded at run time and is not stored in this
repository. The India nowcast is this project's own construction, not a product of IIM Ahmedabad.

## Not financial advice

This is a research and education tool. Its output describes how past returns related to published
factors. It is not investment, tax or legal advice and not a recommendation to buy or sell anything.
Past exposures may not persist.
