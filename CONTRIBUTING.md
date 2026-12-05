# Contributing to India Factor Desk

Thanks for helping. Bug reports, statistical review, documentation fixes and new features are all
welcome. This page covers how to get set up and what a good pull request looks like.

## Ways to contribute

- **Report a bug.** Open an issue with the ticker, the command you ran, the output you got and
  the output you expected. Include your operating system and `uv --version`.
- **Challenge a number.** If a statistic looks wrong, open an issue with a small reproducible
  case. Methodology problems are as valuable as code bugs.
- **Suggest a feature.** Open an issue describing the problem first, not only the solution.
- **Send a pull request.** For anything larger than a small fix, open an issue first so we can
  agree on the approach.
- **Security problems.** Do not file a public issue. Follow [SECURITY.md](SECURITY.md).

## Set up

India Factor Desk works on Windows, macOS and Linux. You need
[uv](https://docs.astral.sh/uv/getting-started/installation/), git and, for the dashboard page,
Node.js 26 or later. The Python package and the command are called `factordesk`.

```bash
git clone https://github.com/adityadhikale/india-factor-desk.git
cd india-factor-desk
uv sync
uv run poe setup
uv run factordesk --help
```

`uv sync` installs Python (3.12 or later) and every dependency pinned in `uv.lock`;
`uv run poe setup` installs the page's dependencies and builds the dashboard page. The last line
checks that the install works. Copy `.env.example` to `.env` only if
you need to override settings.

## Before you open a pull request

Both commands must pass:

```bash
uv run poe check   # ruff, ruff format, pyright, and the frontend's typecheck and lint
uv run poe test    # the Python and frontend unit tests
```

`uv run poe ci` runs every gate CI runs (check, test, build, bundle size and the browser tests).
If you change a route or the report schema, regenerate the API types with
`uv run python -m factordesk.api.openapi_dump frontend/src/api/openapi.json` and
`npm --prefix frontend run gen:types`; CI fails when they are out of date.

The default test run is offline and fast. Tests that call a data source (IIM Ahmedabad, AMFI, NSE,
the Ken French library, Yahoo Finance, FRED) carry the `live` marker. Run them when you change the data layer:

```bash
uv run pytest -m live
```

CI runs the offline suite on Windows and Linux, so avoid anything platform-specific:
use `pathlib` for paths, open text files as UTF-8, and do not add shell scripts.

## Tests

- Compare floats with a tolerance, never with `==`: use `pytest.approx(expected, rel=1e-12)`.
- Run `make build` after you pull frontend changes. `factordesk serve` warns when the built
  dashboard page is older than its source.

## Code and statistics rules

The full list is in [CODING_STANDARDS.md](CODING_STANDARDS.md). The ones that matter most:

- **No look-ahead.** Every result stamped at date t may use only data up to and including t. No
  negative shifts, no centred windows. New rolling or regime features need a test that proves it.
- **Units.** Returns are decimals (0.01 is 1%) and simple, daily unless the subject is monthly.
  Alphas are annualised and labelled as such.
- **Never hide data problems.** Do not drop rows or fill missing values with zero silently.
  Report what was excluded and why.
- **Every statistic carries its sample size and date range**, and says whether it is in-sample.
- **Pure functions with typed inputs and outputs** for analytics. The API exposes only the
  pydantic models in the schema.
- **New statistic means three things:** the code, its schema in `report/schema.py`, and a test with
  a known answer (a synthetic dataset or an algebraic identity).
- **India first.** Indian tickers, funds and portfolios run in INR on the IIM Ahmedabad factors by
  default. A change must keep India reports right, not only US ones.
- **No data and no secrets in the repository.** `data/`, `.env` and parquet files are gitignored.
  Keep it that way.

## Branches and pull requests

| Branch | Purpose |
| --- | --- |
| `main` | Released code. Every commit here passed review and CI. Releases are tagged `vX.Y.Z`. |
| `feat/<topic>` | A new feature, branched from `main`. |
| `fix/<topic>` | A bug fix, branched from `main`. |

Rules:

- Nobody commits directly to `main`. Every change goes through a pull request.
- Keep branches short-lived and name them in lowercase with hyphens: `feat/rolling-drift-alerts`,
  `fix/pence-quoted-tickers`.
- A pull request needs a passing CI run and the maintainer's approval before it is merged. Feature
  and fix branches are squash-merged into `main`.

## Pull request checklist

- [ ] The pull request targets `main`.
- [ ] The change is focused and the description says why it is needed.
- [ ] `uv run poe check` and `uv run poe test` pass locally.
- [ ] New behaviour has tests, including the edge cases (empty input, missing data, short history).
- [ ] Docs updated if behaviour, units or definitions changed.
- [ ] If the change touches the report or dashboard: screenshots in light and dark at desktop
      and phone widths.

Keep commits small and write messages in the imperative ("Add HAC lag rule", not "Added").
A maintainer will review; expect questions about the statistics as well as the code.

## Data and terms

India Factor Desk downloads data at run time from IIM Ahmedabad, AMFI, NSE, the Ken French Data
Library, Yahoo Finance (through yfinance), FRED, the ECB and the Swiss National Bank. Contributors
and users are responsible for following those providers' terms.
Do not commit downloaded data, cached files or screenshots that contain licensed data beyond what
the terms allow.

## License

factordesk is under the [factordesk Noncommercial License 1.0](LICENSE): free for personal and
other noncommercial use, with commercial use only by written consent of the licensor, the
factordesk owner. The owner also grants commercial licences. For that to work, they must be able to license every
part of the code, including yours.

By opening a pull request you agree that:

1. Your contribution is released to everyone under the project's [license](LICENSE).
2. You grant the factordesk owner a perpetual, worldwide, non-exclusive, royalty-free, irrevocable
   licence to use, change, distribute and sublicense your contribution under any terms, including
   commercial licences.
3. You keep the copyright in your contribution.
4. The contribution is your own work, or you have the right to submit it (for example, your
   employer allows it), and it contains no code under terms that conflict with the above.

The pull request template has a box to tick for this. If you cannot agree, open an issue and
describe the change instead.
