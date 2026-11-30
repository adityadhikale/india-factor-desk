# Contributing to factordesk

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

factordesk works on Windows, macOS and Linux. You only need
[uv](https://docs.astral.sh/uv/getting-started/installation/) and git.

```bash
git clone https://github.com/adityadhikale/india-factor-desk.git
cd factordesk
uv sync
uv run factordesk --help
```

`uv sync` is uv's install command: it installs Python 3.12 and every dependency pinned in
`uv.lock`. The last line checks that the install works. Copy `.env.example` to `.env` only if
you need to override settings.

## Before you open a pull request

All three commands must pass:

```bash
uv run ruff check .
uv run pyright
uv run pytest
```

The default test run is offline and fast. Tests that call the Ken French library or Yahoo Finance
carry the `live` marker. Run them when you change the data layer:

```bash
uv run pytest -m live
```

CI runs the offline suite on Windows, macOS and Linux, so avoid anything platform-specific:
use `pathlib` for paths, open text files as UTF-8, and do not add shell scripts.

## Tests

- Compare floats with a tolerance, never with `==`: use `pytest.approx(expected, rel=1e-12)`.
- Run `make build` after you pull frontend changes. `factordesk serve` warns when the built
  dashboard page is older than its source.

## Code and statistics rules

The full list is in [CODING_STANDARDS.md](CODING_STANDARDS.md). The ones that matter most:

- **No look-ahead.** Every result stamped at date t may use only data up to and including t. No
  negative shifts, no centred windows. New rolling or regime features need a test that proves it.
- **Units.** Returns are decimals (0.01 is 1%), daily and simple. Alphas are annualised and
  labelled as such.
- **Never hide data problems.** Do not drop rows or fill missing values with zero silently.
  Report what was excluded and why.
- **Every statistic carries its sample size and date range**, and says whether it is in-sample.
- **Pure functions with typed inputs and outputs** for analytics. The API exposes only the
  pydantic models in the schema.
- **New statistic means three things:** the code, a test with a known answer (a synthetic dataset
  or an algebraic identity).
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
- [ ] `ruff`, `pyright` and `pytest` pass locally.
- [ ] New behaviour has tests, including the edge cases (empty input, missing data, short history).
- [ ] Docs updated if behaviour, units or definitions changed.
- [ ] If the change touches the report or dashboard: screenshots in light and dark at desktop
      and phone widths.

Keep commits small and write messages in the imperative ("Add HAC lag rule", not "Added").
A maintainer will review; expect questions about the statistics as well as the code.

## Data and terms

factordesk downloads data at runtime from the Ken French Data Library and Yahoo Finance
(through yfinance). Contributors and users are responsible for following those providers' terms.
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
