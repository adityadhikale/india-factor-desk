# india-factor-desk

**Fama-French factor analysis for stocks, ETFs, fund track records and portfolios, running on your own machine.**

Type a ticker and press **Factor it**. The tool downloads prices and public factor data, runs a factor
regression, and says in one sentence what the stock, fund or portfolio is exposed to: market, size,
value, profitability, investment and momentum, and whether any alpha is left over.

No account, no API key and no cloud. It uses free public data and keeps everything local.

## What it does

| You want to | You get |
| --- | --- |
| Know what a stock or ETF is exposed to | Factor betas (market, size, value, profitability, investment, momentum) with confidence intervals |
| Test a fund manager's alpha | Upload monthly returns and compare alpha under CAPM and the Fama-French 3-, 5- and 6-factor models |
| X-ray a portfolio | Build an allocation, backtest it with monthly rebalancing, and attribute return and risk to holdings and factors |
| Measure risk | Volatility, Sharpe ratio, max drawdown, VaR and CVaR, with risk attribution by factor |
| See macro sensitivities | Exposure to rates, credit, inflation, commodities, the US dollar, oil, gas and carbon |
| Check that exposures are stable | Rolling and Kalman-filter betas that use only past data |

The tool describes the past. It does not forecast, rank or recommend anything.

## Current coverage

- **Factor sets:** Ken French **US** and **Developed Europe**.
- **Currencies:** USD and EUR views; other listing currencies are converted with ECB rates.
- **Indian market:** not supported yet. The US and European factors do not describe Indian stocks, and
  there is no INR handling. Planned work: an Indian factor loader (for example the IIM Ahmedabad
  Fama-French-Carhart library), INR support and an Indian risk-free series.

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
uv run factordesk report SPY --open
```

The first run downloads the factor files and price history and caches them in `data/`. The Python
package and the command are still called `factordesk`.

## How it works

1. **Data.** Daily prices from Yahoo Finance; factor returns from the Kenneth R. French Data Library;
   exchange and cash rates from the ECB, FRED and the Swiss National Bank. All cached locally.
2. **Audit.** Splits and distributions are checked, and a quality gate flags prices that are out of
   step with the factor data.
3. **Analysis.** Ordinary least squares on the five Fama-French factors plus momentum, with
   Newey-West errors and a Benjamini-Hochberg correction; then attribution, rolling and Kalman betas
   and tail risk.
4. **Report.** One typed report feeds both the dashboard and the offline HTML file.

The server listens on `127.0.0.1` only. Uploaded track records stay in memory and portfolios are saved
in your browser. The only network traffic is the download of public prices, factors and rates.

## Development

```bash
uv sync
uv run poe setup
uv run poe test        # the fast test suite, offline
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the rules.

## Licence and credits

The code is under the factordesk Noncommercial License 1.0 (see [LICENSE](LICENSE)). Fonts and bundled
libraries are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Factor data comes from the Kenneth R. French Data Library, based on the research of Eugene F. Fama and
Kenneth R. French. Prices come from Yahoo Finance and are for personal use under Yahoo's terms. Each
data source keeps its own terms. Data is downloaded at run time and is not stored in this repository.

## Not financial advice

This is a research and education tool. Its output describes how past returns related to published
factors. It is not investment, tax or legal advice and not a recommendation to buy or sell anything.
Past exposures may not persist.
