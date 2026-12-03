# Handoff: India Fama-French-Carhart factor set

Written for any AI assistant or developer picking up this work in a fresh session. Read this file
first, then [`INDIA_FACTOR_PLAN.md`](INDIA_FACTOR_PLAN.md) (the full phased plan) and
[`../CODING_STANDARDS.md`](../CODING_STANDARDS.md) (non-negotiable rules).

Last updated: 2026-12-03, after Phase 8, the FRED fix, the README rewrite and the dashboard layout
change.

---

## 1. What this project is

`factordesk` is a local FastAPI (Python) + React/TypeScript tool that runs Fama-French factor
regressions on stock/ETF tickers, uploaded fund track records and portfolios. Upstream it supports
the Ken French **US** and **Developed Europe** factor sets in **USD/EUR**.

**Goal of this work:** add an **India** factor set based on the **IIM Ahmedabad four-factor
library** (market, size SMB, value HML, momentum WML, risk-free RF), with an **INR** view,
**NSE/BSE tickers via Yahoo** (`.NS` / `.BO`), and **AMFI mutual-fund NAVs**. US/Europe must keep
working unchanged.

Decisions already made by the owner (do not reopen):
- India is a **third factor set** (`"india"`), not a fork.
- Factors come from the **IIMA library** first; Phase 8 extends them with a proxy nowcast
  (`india_nowcast`), on which only CAPM and FF3 run past the IIMA last date.
- Prices: **Yahoo `.NS` / `.BO`** through the existing loader.
- **AMFI NAV history** becomes a new report subject (Phase 5).

## 2. Repository state

- Path: `a:\CREST\Stock Factor\india-factor-desk` (Windows 11).
- Branch: **`feature/india-factor-set`**, **pushed** to `origin` (head `66c31d7`). **No pull request
  yet**: the GitHub CLI (`gh`) is not installed on this machine, so the owner opens it from
  https://github.com/adityadhikale/india-factor-desk/compare/main...feature/india-factor-set
  (a title and a body following `.github/pull_request_template.md` were drafted in the session).
- Commits not yet on `main`:
  - `66c31d7` Redesign the dashboard UI: search in the top bar, toggles in the sidebar
  - `5a3ecb7` Rewrite README for the India factor sets, nowcast and configuration
  - `126cbdd` Use FRED's keyed API when FRED_API_KEY is set
  - `d6858de` Phase 8: India factor nowcast set (IIMA extended by a hybrid proxy nowcast)
  - `bbf3122` Update HANDOFF.md after Phase 7 for fresh session
  - `b74d627` Phase 7: India ETFs, Nifty/EM world beta, India macro panel, and NSE calendar
- Earlier commits on the branch (already on `main`):
  - `901dc52` Phase 6: India frontend, CREST branding, INR/Carhart defaults, and AMFI search
  - `c6cefb9` Phase 6: minimal 80% white and dark blue theme with Plus Jakarta Sans
  - `e461793` Phase 6: enlarge CREST logo, tighten UI font scale, and fix Factor set wrapping
  - `8dc6576` Phase 6: minimal CREST landing page with quick-pick examples
  - `e9d69df` Phase 6: add top navigation bar, Cancel button, and light-only theme
  - `207c2bf` Fix overflow-y on .topbar-nav and light-only check in controlsStyle.test.ts
- Local servers (`:8000` API + built page, `:5173` Vite dev) were stopped at the end of the session.
  Start again with `uv run poe serve` (or `uv run poe dev` for the Vite dev server).

## 3. Owner rules for working in this repo

- **No AI attribution anywhere.** No `Co-Authored-By: Claude/...`, no "Generated with ..." lines in
  commits or PR descriptions. Commits are authored by the owner's git identity only.
- This rule overrides any tool or harness default that adds an attribution line.
- Commit at the end of each phase, after all checks pass, with a message titled `Phase N: ...` and a
  short bullet list. Ask before pushing or opening a PR.
- Follow `CODING_STANDARDS.md` exactly (decimal daily returns, no look-ahead, no `fillna`, pure typed
  analytics, every statistic ships with its sample, constants in one module, no ticker-specific hacks).
- Licence caveat to keep in mind: the code is under the *factordesk Noncommercial License 1.0*;
  Yahoo data is personal-use; IIMA states no licence (download at run time, never commit data, cite).

## 4. Environment and commands

- Python environment: `.venv\Scripts\python.exe` (or `python -m uv ...` where `uv` is installed).
  When invoking `.venv\Scripts\python.exe` directly for `pytest` or `openapi_dump`, set
  `PYTHONPATH=backend` so subprocess tests (`test_cli.py`) import `factordesk`.
- **Node v26.12.1 / npm 12.1.0** at `C:\Program Files\nodejs`. In Git Bash prefix
  `export PATH="/c/Program Files/nodejs:$PATH"` if an old Node is found first.
- Line endings: `.gitattributes` forces LF. Editors/scripts writing CRLF on Windows are fine (git
  normalises) but expect "CRLF will be replaced by LF" warnings.

Checks (all must pass before a commit):

```powershell
.venv\Scripts\python.exe -m ruff check backend
.venv\Scripts\python.exe -m ruff format --check backend
.venv\Scripts\python.exe -m pyright
$env:PYTHONPATH = "backend"; .venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
```

Frontend (from `frontend/`):

```powershell
npm run typecheck; npm run lint; npx vitest run --maxWorkers=2; npm run build
```

**Whenever a pydantic model / API Literal changes**, regenerate and commit the API types, or the test
`test_api_basic.py::test_openapi_is_current` and CI fail:

```powershell
$env:PYTHONPATH = "backend"; .venv\Scripts\python.exe -m factordesk.api.openapi_dump frontend/src/api/openapi.json
cd frontend; npm run gen:types
```

Latest verified state (Phase 8): `ruff check`, `ruff format --check` (198 files), `pyright` strict
(0 errors), full offline `pytest` (1783 passed before the registry test was updated for the new
set; that test and every touched module re-run green afterwards), frontend `typecheck` / `lint` /
`build` / `vitest` (75 files, 1090 passed). Live: a full nowcast build and two CLI reports on
`NIFTYBEES.NS` (FF3 to 2026-12-01, Carhart to 2025-12-31). Live tests (`pytest -m live`) and
Playwright E2E were not re-run.

After the layout change (frontend only): `tsc --noEmit`, `eslint .`, `vitest run` (75 files, 1091
passed), `npm run build`, and a browser check at 1440 px, 1100 px and 375 px in all three modes.

## 5. Phase status

| Phase | Scope | Status |
|---|---|---|
| 0 | Branch, baseline, pin IIMA format, standards update | **Done** |
| 1 | Factor-set registry, k-generic factor contract, Carhart model | **Done** |
| 2 | IIMA factor loader (`data/iima.py`) | **Done** |
| 3 | INR currency (FX, cash, listing suffixes, ticker regex) | **Done** |
| 4 | Wire `india` through pipeline, API, CLI (+ items moved from Phase 1) | **Done** |
| 5 | AMFI mutual-fund NAVs | **Done** |
| 6 | Frontend | **Done** |
| 7 | India extras (Indian ETFs, Nifty benchmark, India macro, NSE calendar) | **Done** |
| 8 | Hybrid proxy nowcast (`india_nowcast`) | **Done** |
| 9 | Docs, packaging, CI | **Partly done** (README rewritten; rest pending) |

### What Phase 1 built (use it, don't rebuild it)

- [`backend/factordesk/factor_sets.py`](../backend/factordesk/factor_sets.py): pure constants module.
  - `FactorLayout`: `FF5_LAYOUT` (Mkt-RF, SMB, HML, RMW, CMA; models ff5/ff6; strip capm/ff3/ff5/ff6)
    and `FF3_LAYOUT` (Mkt-RF, SMB, HML; models ff3/carhart; strip capm/ff3/carhart).
  - `FactorSetSpec` + `FACTOR_SET_SPECS` for `us`, `europe`, `india` (India: `FF3_LAYOUT`, currency
    `INR`, source URL, Agarwalla-Jacob-Varma citation, `us_sections=False`, `shrinkage=False`).
  - `layout_of_columns(columns)`, `layout_of_codes(codes)`, `factor_set_spec(key)`.
- `analytics/sample.py`: `factor_frame_to_codes` detects the layout; `AnalysisSample.base_codes`
  (FF5 codes by default, `("mkt_rf","smb","hml")` for an India frame). Momentum stays the optional
  extra `mom` (column `Mom`).
- `analytics/models.py`: `carhart = (mkt_rf, smb, hml, mom)`, `ALL_MODEL_ORDER`, `strip_models(sample)`,
  `available_models(sample)`. `MODEL_ORDER` is still the Ken French strip (tests pin it).
- k-generic: `analytics/kalman.py`, `analytics/residual.py`, `analytics/residual_stability.py`,
  `section_hooks/kalman.py` (`section_from_result(..., codes=...)`), Kalman section validator
  (`report/base.py: BASE_FACTOR_NAME_SETS`). Shrunk betas return `None` for non-FF5 samples.
- Schema: `AlphaStripRow.model` accepts `carhart` (OpenAPI/types regenerated).
- Tests: `backend/factordesk/tests/test_india_layout.py` (24 tests) with an India-shaped synthetic
  DGP (`_india_case`) you can reuse.

### What Phase 2 built

- [`backend/factordesk/data/iima.py`](../backend/factordesk/data/iima.py): `IimaDataset` (`four_daily`,
  `four_monthly`), `discover_release(html)`, `parse_iima_csv(raw, dataset)`,
  `reconcile_daily_monthly(daily, monthly)`, `load_india(frequency, ...)`, `iima_status(frequency, ...)`.
  Caches parquet + json under `<data_dir>/factors/iima/`, 150-day stale threshold, 12 h retry gate,
  reconciles daily compounding vs monthly within `1e-9` on every refresh.
- [`backend/factordesk/config.py`](../backend/factordesk/config.py): `iima_release: str | None = None`;
  [`.env.example`](../.env.example): `IIMA_RELEASE=` placeholder.
- Tests: `backend/factordesk/tests/fixtures/iima_excerpt.py` (invented excerpts) and
  `backend/factordesk/tests/test_iima.py` (11 offline tests + 1 `@pytest.mark.live` test).

### What Phase 3 built

- [`backend/factordesk/data/fx.py`](../backend/factordesk/data/fx.py): `"INR": ("DEXINUS", "units_per_usd")`
  in `FRED_QUOTES` (plus ECB `EXR.D.INR.EUR.SP00.A`).
- [`backend/factordesk/api/currency_ctx.py`](../backend/factordesk/api/currency_ctx.py): `CurrencySources`
  optional `usd_rate` / `inr_rate`, `CurrencyContext.cash()` dispatch by currency (EUR €STR, INR
  IIMA `RF`, USD French `RF`), `CurrencyContext.factors()` reads `attrs["currency"]` (no-op when equal).
- [`backend/factordesk/report/schema.py`](../backend/factordesk/report/schema.py): `ReferenceCurrency = Literal["USD", "EUR", "INR"]`
  (OpenAPI and TS types regenerated).
- Ticker regex `^[A-Za-z0-9.^=&-]{1,20}$` in `prices.py`, `portfolio_models.py`, and frontend
  (`csv.ts`, `tree.ts`, `url.ts`); `prices.check_currency` takes optional `reference_currency`;
  INR/EUR wording in `render_html.py`, `service.py`, `Header.tsx`.
- Tests: `backend/factordesk/tests/test_inr_currency.py` (offline + `@pytest.mark.live`).

### What Phase 4 built

- [`backend/factordesk/data/french.py`](../backend/factordesk/data/french.py): `FactorSet` includes `"india"`.
- [`backend/factordesk/report/schema.py`](../backend/factordesk/report/schema.py): `FactorModel`
  (`ff3`, `ff5`, `ff6`, `carhart`), `SCHEMA_VERSION = "5"`, `FactorReport.model` / `factor_set`
  expanded (OpenAPI and TS types regenerated).
- [`backend/factordesk/section_hooks/registry.py`](../backend/factordesk/section_hooks/registry.py):
  `BASE_MODELS` (`ff3`, `ff5`) and `HookSpec.sets` (`US_CAPABLE_SETS` hides `shrunk_betas`,
  `world_beta`, `macro`, `energy` for `india`).
- [`backend/factordesk/api/deps.py`](../backend/factordesk/api/deps.py), `runtime.py`, `service.py`,
  `routes_*.py`: `load_set_frame`, `/api/factors/{status,refresh}?factor_set=`, per-set model
  validation (400 on invalid model), default `ccy`/`model` per set, upload monthly India frame.
- [`backend/factordesk/pipeline.py`](../backend/factordesk/pipeline.py) & `cli.py`: `india` wired
  end-to-end (`--factor-set`, `--model`, `--ccy`, `--frequency`, `factors --set`).
- Tests: `backend/factordesk/tests/test_api_factor_set_india.py` (7 tests).

### What Phase 5 built

- [`backend/factordesk/data/amfi.py`](../backend/factordesk/data/amfi.py): scheme master
  (`NAVAll.txt`), NAV history (`api.mfapi.in` + `portal.amfiindia.com` parser), Growth-only guard
  (`AmfiPlanError`), Direct/Regular labels, duplicate/non-positive NAV audit findings, incremental
  cache under `<data_dir>/amfi/`.
- [`backend/factordesk/analytics/subject.py`](../backend/factordesk/analytics/subject.py):
  `SubjectKind` includes `"fund"`, `subject_from_fund` (INR daily returns on fund calendar).
- API: `GET /api/funds?q=` in `routes_factors.py`, `MF:<scheme_code>` in `errors.py`, `deps.py`,
  `service.py` (report, ranges, html, stream); OpenAPI and TS types regenerated.
- Tests: `backend/factordesk/tests/fixtures/amfi_excerpt.py` and `test_amfi.py` (6 offline + 1 live).

### What Phase 7 built

- `data/asset_class_library.json`: added 6 INR proxies (`LIQUIDBEES.NS`, `NIFTYBEES.NS`, `JUNIORBEES.NS`, `BANKBEES.NS`, `MON100.NS`, `GOLDBEES.NS`) with `currency: "INR"`.
- `data/prices.py` & `data/audit.py`: `is_indian_ticker`, exchange-aware `latest_completed_session` (`Asia/Kolkata` for `.NS`/`.BO`/Indian indices), and `nse` trading calendar excluding fixed Indian holidays (`calendar_for_ticker`).
- `analytics/world_beta.py`, `report/sections/world_beta.py`, `section_hooks/world_beta.py`, `WorldBetaBody.tsx`: added Nifty 50 (`^NSEI`, price index) and MSCI EM (`EEM`) blocks to `WorldBetaSection` for India reports.
- `data/fred.py`, `analytics/macro.py`, `report/sections/macro.py`, `section_hooks/macro.py`: added India macro panel (`GOLDBEES.NS`, Brent `DCOILBRENTEU`, `DEXINUS`, and monthly 10Y G-Sec `INDIRLTLT01STM`).
- `tests/test_india_extras.py`, `test_audit.py`, `test_prices_incremental.py`, `test_portfolio_models.py`; OpenAPI and TS types regenerated.

### What Phase 8 built

See `INDIA_FACTOR_PLAN.md` ("Phase 8 done") for the feasibility numbers and decisions. In short:
- `analytics/nowcast.py` (pure sort, rate accrual, calibration, holdout, assembly) and
  `data/india_nowcast.py` (NSE Nifty Total Market list, Yahoo shares/prices, FRED `INDIR3TIB01STM`,
  daily cache under `<data_dir>/factors/india_nowcast/`).
- New set `india_nowcast` in `factor_sets.py` (`region="india"`, `nowcast=True`, default model FF3).
  Its frame is IIMA to the IIMA last date, then nowcast rows with `Mom` NaN, so `_model_frame` ends
  Carhart there while CAPM/FF3 run on. `FactorReport.nowcast` carries per-factor holdout checks.
- Region-based branching (`spec.region == "india"`) replaced key comparisons in `service.py` and
  `section_hooks/macro.py`.
- CLI: `factordesk factors refresh --set india_nowcast` (first build downloads ~750 histories; later
  builds reuse the price cache, ~20 s).
- Tests: `tests/test_india_nowcast.py` (16), `frontend/src/state/nowcastSet.test.ts` (6).
- Fixed in passing: `WorldBetaSection` OpenAPI schema (Phase 7 serializer) and the report header,
  which labelled every non-Europe set "US".

FRED access (fixed after Phase 8): FRED's public CSV endpoint hangs for the project's `httpx`
client (curl works). `data/fred.py` now uses FRED's keyed API when `FRED_API_KEY` is set in `.env`
(free key: https://fred.stlouisfed.org/docs/api/api_key.html) and falls back to the CSV endpoint
otherwise; the key never reaches logs, errors or the cache (`tests/test_fred_api.py`). The owner's
key is in the gitignored `.env` (it was first saved as `.env.local`, which the app does not read and
git does not ignore; it was renamed). **Verified live:** `factordesk factors refresh --set
india_nowcast` built IIMA to 2025-12-31 and the nowcast 2026-01-02 to 2026-12-01; holdout daily
correlations Mkt-RF 0.97 (pass), SMB 0.89 and HML 0.66 (low confidence), RF 0.99 (pass), Mom not
nowcast. Never print or commit the key.

### After Phase 8: README and dashboard layout

- `README.md` rewritten: India factor sets table (`india`, `india_nowcast`, `us`, `europe`), the
  nowcast and its scores and limits, AMFI funds, `.env` configuration (`FRED_API_KEY`,
  `IIMA_RELEASE`, `DATA_DIR`, `PRICE_*`), data credits with the IIMA citation. No AI mentions.
- Dashboard (frontend only, no API change):
  - The ticker search and "Factor it" live in the **top bar** (`TickerSearchField`, exported from
    `components/controls/ControlsStrip.tsx`; `ControlsStrip` takes `search={false}`). The currency
    switch stays at the right of the top bar.
  - The **sidebar** holds Analyse (Ticker / Track record / Portfolio), Factor set (label above the
    four options), date range, factor-data line, "Show statistics", then the section list.
  - Track record mode shows no search in the top bar. Portfolio mode (`PortfolioMode.tsx`, its own
    `Shell`) was not changed.
  - Design tokens refined (`styles/tokens.css`): radii 12/8/6 px, wider spacing, faint navy panel
    shadow, larger headings, ease-out motion; reduced motion is respected.
  - Phones: the search wraps to its own row in the top bar; the other controls are in the drawer.
  - Test: `App.test.tsx` "page layout" pins where the search and the switches sit.
  - Owner feedback to remember: a version with a horizontal command bar and a right "Sections" rail
    was rejected ("looks worse"); keep the left sidebar.
- The design skill `emil-design-eng` (https://github.com/emilkowalski/skills) is installed in the
  user's skills folder, outside this repository.

### Known issues (not fixed)

- **Font:** `index.html` loads Plus Jakarta Sans from Google Fonts, but the server's CSP
  (`style-src 'self' 'unsafe-inline'`, `api/static.py`) blocks it, so the page falls back to the
  bundled IBM Plex Sans. Owner to choose: bundle the font file (download needs approval) or allow
  Google Fonts in the CSP (adds a call to Google on every page load). `src/test/tokens.test.ts`
  pins the Google link.
- **CLI status label:** `cli.py` `_print_status` calls India data "Fama-French 5 factors".
- **Short histories:** a report needs at least 504 trading days (about two years) where prices and
  factors overlap. Recent listings fail with `insufficient_history` (for example JPL.BO, JKIPL.NS);
  KROSS.NS (listed 2024-09) works only on `india_nowcast`. This is intended, not a bug.

### Deliberately deferred from Phase 1 to Phase 4 (API surface)

`FactorSet` Literal in `data/french.py:72` (add `india`), `FactorModel` in `report/schema.py:103`
(add `ff3`, `carhart`), report `model` / `factor_set` fields, `AlphaStrip.model` +
`MODEL_NOTES["carhart"]` in `report/sections/alpha_strip.py`, hook-registry model gating
(`section_hooks/registry.py`: `FF5_ONLY` → "base model of the set") and a factor-set dimension on
`HookSpec`, `section_hooks/context.py: FACTOR_MODELS`.

## 6. Next options

Phases 0–8 are complete and the branch is pushed. Before writing code in a new session, confirm
with the user which to do:

- **Open the pull request** into `main` (owner, or install `gh` and run `gh auth login` first).
- **Font fix** and **CLI status label** (see Known issues).
- **Phase 9 (Docs, packaging, CI) & final verification:**
  - `README.md` is done. Update `THIRD_PARTY_NOTICES.md` (IIMA and AMFI data terms). Leave
    `CITATION.cff` untouched.
  - Run full offline `pytest -q -p no:cacheprovider` (with `PYTHONPATH=backend`), live smoke tests
    (`pytest -m live`), Playwright E2E (`frontend/e2e`), and `poe build` packaging.
  - Ask the user before pushing or opening a PR.

## 7. Key files map

- Plan: `docs/INDIA_FACTOR_PLAN.md`. Standards: `CODING_STANDARDS.md`.
- Factor data: `backend/factordesk/data/factors.py` (US daily FF5), `data/french.py` (all other Ken
  French files, `FactorSet`, `load_ff6`, `join_momentum`), `data/fx.py`, `data/rates.py`,
  `data/prices.py` (Yahoo), `data/audit.py`.
- Analytics: `backend/factordesk/analytics/` (`sample.py`, `models.py`, `regression.py`,
  `model_comparison.py`, `kalman.py`, `residual*.py`, `currency.py`, `subject.py`).
- Report/schema: `backend/factordesk/report/schema.py`, `report/base.py`, `report/sections/*`.
- Section hooks: `backend/factordesk/section_hooks/registry.py`, `context.py`.
- API: `backend/factordesk/api/service.py`, `deps.py`, `currency_ctx.py`, `routes_*.py`.
- Pipeline/CLI: `backend/factordesk/pipeline.py`, `cli.py`.
- Frontend: `frontend/src/state/{factorSet,currency,url}.ts`, `frontend/src/api/`, `App.tsx` (what
  goes in the top bar and the sidebar), `components/shell/` (shell, sidebar, section list),
  `components/controls/` (search, switches), `styles/tokens.css` (the only file with colours).
