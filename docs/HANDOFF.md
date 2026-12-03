# Handoff: India Fama-French-Carhart factor set

Written for any AI assistant or developer picking up this work in a fresh session. Read this file
first, then [`INDIA_FACTOR_PLAN.md`](INDIA_FACTOR_PLAN.md) (the full phased plan) and
[`../CODING_STANDARDS.md`](../CODING_STANDARDS.md) (non-negotiable rules).

Last updated: 2026-12-03, after Phase 8.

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
- Branch: **`feature/india-factor-set`**, Phase 8 committed on top of `bbf3122` (synced with
  `origin/main` at `8817021`; not pushed).
- Recent commits on `feature/india-factor-set`:
  - `901dc52` Phase 6: India frontend, CREST branding, INR/Carhart defaults, and AMFI search
  - `c6cefb9` Phase 6: minimal 80% white and dark blue theme with Plus Jakarta Sans
  - `e461793` Phase 6: enlarge CREST logo, tighten UI font scale, and fix Factor set wrapping
  - `8dc6576` Phase 6: minimal CREST landing page with quick-pick examples
  - `e9d69df` Phase 6: add top navigation bar, Cancel button, and light-only theme
  - `207c2bf` Fix overflow-y on .topbar-nav and light-only check in controlsStyle.test.ts
  - `b74d627` Phase 7: India ETFs, Nifty/EM world beta, India macro panel, and NSE calendar

## 3. Owner rules for working in this repo

- **No AI attribution anywhere.** No `Co-Authored-By: Claude/...`, no "Generated with ..." lines in
  commits or PR descriptions. Commits are authored by the owner's git identity only.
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
| 9 | Docs, packaging, CI | Pending |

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
otherwise; the key never reaches logs, errors or the cache (`tests/test_fred_api.py`). **The owner
must create the key and put it in `.env`**; until then cold FRED loads can still time out. The keyed
route has not yet been exercised live (no key in this environment).

### Deliberately deferred from Phase 1 to Phase 4 (API surface)

`FactorSet` Literal in `data/french.py:72` (add `india`), `FactorModel` in `report/schema.py:103`
(add `ff3`, `carhart`), report `model` / `factor_set` fields, `AlphaStrip.model` +
`MODEL_NOTES["carhart"]` in `report/sections/alpha_strip.py`, hook-registry model gating
(`section_hooks/registry.py`: `FF5_ONLY` → "base model of the set") and a factor-set dimension on
`HookSpec`, `section_hooks/context.py: FACTOR_MODELS`.

## 6. Next options

Phases 0–8 are complete. Before writing code in a new session, confirm with the user which to do:

- **Verify FRED live** once `FRED_API_KEY` is in `.env`: `factordesk factors refresh --set
  india_nowcast` should build without a cached rate file.
- **Phase 9 (Docs, packaging, CI) & final verification:**
  - Update `README.md` (India coverage, IIMA citation, data lag, INR, AMFI usage, licence caveat)
    and `THIRD_PARTY_NOTICES.md` (IIMA and AMFI data terms). Leave `CITATION.cff` untouched.
  - Run full offline `pytest -q -p no:cacheprovider` (with `PYTHONPATH=backend`), live smoke tests
    (`pytest -m live`), Playwright E2E (`frontend/e2e`), and `poe build` packaging.
  - Ask the user before pushing `feature/india-factor-set` or opening a PR.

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
- Frontend: `frontend/src/state/{factorSet,currency,url}.ts`, `frontend/src/api/`.
