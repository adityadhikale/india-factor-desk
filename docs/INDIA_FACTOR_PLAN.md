# India Fama-French-Carhart on factordesk: end-to-end build plan

## Context

The repo (`A:\CREST\Stock Factor\factordesk`, cloned from lbsm2017/factordesk `prod` and cleaned) is a local
FastAPI + React tool that runs Fama-French regressions on tickers, uploaded track records and portfolios,
on **Ken French US / Developed Europe** factors, in **USD / EUR**. Its README already names India as
missing. Goal: add an **India factor set** built on the **IIM Ahmedabad four-factor library**
(Mkt-RF, SMB, HML, WML, RF), with an **INR** view, **NSE/BSE tickers via Yahoo**, and **AMFI mutual-fund NAVs**,
while US/Europe keep working unchanged.

Decisions made with the user:
- India is a **3rd factor set** (`"india"`), not a fork. US/Europe tests must stay green.
- Factors: **IIMA library first**; own factor construction is a later phase.
- Prices: **Yahoo `.NS` / `.BO`** through the existing loader.
- **AMFI NAV history** becomes a new report subject.

### What the exploration found (constraints that shape the plan)
1. **Hard 5-factor contract.** `analytics/sample.py:37` `FACTOR_CODES=(mkt_rf,smb,hml,rmw,cma)` and
   `factor_frame_to_codes` (sample.py:278) refuse any frame without RMW/CMA, so even CAPM/FF3 fail on a
   4-factor frame. `CODING_STANDARDS.md` §1 pins the same columns. Also hardwired to 5: `kalman.py:53`
   (`N_FACTORS=5`), `residual.py:696`, `residual_stability.py:204`, `shrinkage*.py`, `report/base.py:21`
   `FACTOR_NAMES`, `report/sections/{kalman,shrunk,alpha_strip}.py`, `render_html.py:39-58,332`.
2. **No Carhart model.** `analytics/models.py:19` has capm/ff3/ff5/ff6; `schema.py:103`
   `FactorModel=Literal["ff5","ff6"]`; `section_hooks/context.py:40`; `pipeline.py:1124`.
3. **Factor-set plumbing is binary.** `data/french.py:72` `FactorSet=Literal["us","europe"]`;
   `api/service.py:626` sends every `!= "us"` to `_europe_frame`; `pipeline.py:1261` `europe = factor_set=="europe"`;
   `schema.py:580` `factor_set: Literal["europe"]|None`; `api/deps.py` has `load_europe_ff6` only.
4. **Factor frames are assumed USD.** `api/currency_ctx.py:154-173` converts "from USD"; `ReferenceCurrency`
   (`schema.py:539`) is USD|EUR; `data/fx.py:65` has no INR; cash: EUR €STR, CHF SARON, USD = French RF.
5. **Indian tickers are refused today.** `.NS/.BO` download, but `analytics/currency.py:128-170`
   `EXCHANGE_SUFFIXES` and `fx.CURRENCIES` lack INR, and `prices.py:69` `SUPPORTED_CURRENCY="USD"`.
   Ticker regex `prices.py:47` (`{1,12}`, no `&`) rejects `BAJAJFINSV.NS`, `TATAMOTORS.NS`, `M&M.NS`;
   same regex in `frontend/src/state/url.ts:69`, `portfolio/csv.ts:30`, `portfolio/tree.ts:72`.
6. **US-only sections.** `section_hooks/registry.py:66` world_beta/macro/energy always run on a US-factor
   sample with US ETF/FRED legs; shrunk betas use a US portfolio prior (already off for non-US, `service.py:723`).
7. **Frontend is a closed two-value world.** `src/state/factorSet.ts:6` (`us|europe`),
   `src/state/currency.ts:9` (`USD|EUR`), many `=== "europe"` / `=== "EUR"` branches, hardcoded
   "five factors" text, `text/plain.ts` has no WML. Types come from `openapi.json` → `types.gen.ts`; CI
   fails if they are stale (`ci.yml:72-76`).
8. **IIMA library facts.** `https://faculty.iima.ac.in/iffm/Indian-Fama-French-Momentum/DATA/`
   `<YYYY-MM>_FourFactors_and_Market_Returns_{Daily,Monthly,Yearly}_SurvivorshipBiasAdjusted.csv`
   (release prefix changes: Mar/Sep/Dec; latest listed `2025-12`, Oct-1993 → Dec-2025). Returns are
   holding-period returns, monthly = compounded daily; RF from RBI 91-day T-bill yields. Column headers
   and units are **not documented**: pin them from a real download in Phase 0. No licence stated;
   citation requested: Agarwalla, Jacob & Varma (2013), IIMA WP 2013-09-05.

### Risks to accept up front
- **Licence:** the code is under the *factordesk Noncommercial License 1.0*. Using a customised copy
  inside CREST (a commercial firm) may not be allowed; check with the author / legal before relying on it.
  Yahoo data is personal-use; IIMA has no stated licence (download at run time, never commit data, cite).
- **Factor lag:** IIMA updates ~3×/year; today (2026-11-30) the latest listed file ends Dec-2025, so every
  India regression ends at the factor file's last date. Phase 8 (own construction / nowcast) closes this.
- **Yahoo India quality:** adjusted closes for small caps and old splits/bonuses can be wrong; the
  existing audit flags them, it does not fix them. Yahoo indices (`^NSEI`) are price, not total return.

---

## Phase 0: Groundwork (½ day)
- Branch `feature/india-factor-set`. Confirm `uv sync`, `uv run poe test`, `uv run poe check` pass on a clean tree.
- Download one daily and one monthly IIMA file into a scratch dir (not the repo). Record: exact header,
  date format, units (percent vs decimal), whether the market column is `MF`/`Mkt` or already `MF-RF`,
  whether RF is a daily HPR or an annualised yield. These facts drive the parser.
- Update `CODING_STANDARDS.md` §1: factor columns become "the base columns declared by the factor set,
  in its declared order" (US/EU: `mkt_rf,smb,hml,rmw,cma`; India: `mkt_rf,smb,hml`), momentum stays the
  optional extra `mom`. Standards say to change the file before the code.

### Phase 0 baseline (2026-12-01, branch `feature/india-factor-set`)
- uv 0.13.10 (installed with `pip install --user uv`; call it as `python -m uv` until its folder is on PATH).
- `uv sync --locked`: OK. `pytest`: **1708 passed**, 229 deselected (live/slow), 3 min 24 s.
  `ruff check` and `ruff format --check`: clean. `pyright` strict: 0 errors.
- Frontend: Node upgraded to v26.12.1 / npm 12.1.0 (winget `OpenJS.NodeJS`). `npm ci`, `typecheck`,
  `lint`: clean. `vitest`: **1120 passed** in 76 files. `build`: OK. (`npm audit` reports advisories in
  dev dependencies; left alone, since `npm audit fix` would change the lock file.)

### Phase 0 findings: IIMA file format (pinned 2026-12-01 from release `2025-12`)
Checked against the real files (kept outside the repo; no data committed).
- **Links:** the index page links `DATA/<YYYY-MM>_FourFactors_and_Market_Returns_{Daily,Monthly,Yearly}_SurvivorshipBiasAdjusted.csv`
  as relative `href`s, so release discovery = regex over the index page, take the max `YYYY-MM`.
- **Header (both files):** `Date,SMB,HML,WML,MF,RF`. Plain CSV, ASCII, no preamble, no annual block, no zip.
- **Dates:** daily `YYYY-MM-DD` (8,004 rows, 1993-10-01 → 2025-12-31); monthly `YYYY-MM` (387 rows,
  1993-10 → 2025-12), stamped at the calendar month-end on parse. Dates are unique and increasing.
  **Weekend rows exist** (33 Saturdays, 7 Sundays: special and Muhurat sessions). They are real sessions;
  the loader must keep them.
- **Units:** percent → divide by 100.
- **`MF` is the market *excess* return (Rm − Rf)**, so it maps straight to `Mkt-RF`. Evidence: geometric
  annual MF = 5.6% vs MF+RF = 12.9% (a plausible Indian total market return for 1993-2025), and the site
  labels it "Market premium %".
- **`RF` is a holding-period return over the interval since the previous trading date, accruing calendar
  days.** A 1-day gap gives about 0.018%, a 3-day weekend gap gives 3× that, and the largest is 0.23%
  over an 11-day gap. Annualised ×365, it runs 2.7%-12.2%. Use it as is; do not rescale by 252.
- **Missing values:** literal `NA`. Daily: the first row (1993-10-01, all columns) and 1994-11-28
  (SMB/HML/WML only; MF and RF present). Monthly: the first month only. They become NaN and are never
  filled (§3). The monthly Nov-1994 value equals the compounded daily values *skipping* the NA day.
- **Daily ↔ monthly reconciliation:** compounding the daily rows of each month reproduces the monthly file
  to < 1.1e-15 in every column. That makes a strict validation check in the loader (tolerance 1e-9).
- **Plausibility bounds:** largest absolute daily value is MF 15.8% (2009-05-18, election result day),
  WML 9.1%, HML 6.7%, SMB 6.2%. Use `max_abs_factor = 0.5` (as the French sets) and daily
  `rf_bounds = (0.0, 0.004)` to allow long holiday gaps. Monthly `rf_bounds = (0.0, 0.02)`.
- **Row floors:** daily 7,500, monthly 360.
- **Column mapping:** `MF → Mkt-RF`, `SMB → SMB`, `HML → HML`, `WML → Mom`, `RF → RF`; output frame order
  `Mkt-RF, SMB, HML, RF, Mom`, `attrs["currency"] = "INR"`, `attrs["vintage"] = "2025-12"`.

## Phase 1: Generalise the factor contract (no behaviour change for US/EU)
Create a **factor-set registry** so every place that hardcodes five factors asks the set instead.
- New `backend/factordesk/factor_sets.py` (constants module, per §7):
  `FactorSetSpec(key, label, base_columns, base_codes, momentum: bool, native_currency, models, default_model,
  source_label, source_url, citation, us_sections: bool, shrinkage: bool)`.
  Entries: `us` (FF5+Mom, USD), `europe` (FF5+Mom, USD), `india` (FF3+Mom, INR, models capm/ff3/carhart).
  `FactorSet` Literal and `FACTOR_SETS` move here; `data/french.py:72-75` re-exports for compatibility.
- `analytics/sample.py`: `factor_frame_to_codes(frame, spec)` requires only the set's base columns;
  `AnalysisSample.factors` holds `spec.base_codes`; add `sample.base_codes`. Row selection = base factors + RF.
- `analytics/models.py`: add `carhart = ("mkt_rf","smb","hml","mom")`, label "Carhart (FF3+Mom)";
  `available_models(sample)` returns only models whose codes the sample has.
  `model_comparison.compare_models` defaults to `available_models`.
- `analytics/regression.py:49` `KNOWN_CODES` already includes all codes; just check against the sample.
- Make k-generic: `kalman.py` (`N_FACTORS` from input shape, `STATE_SIZE=k+1`), `residual.py:696` and
  `residual_stability.py:204,226` (use `sample.base_codes`), `diagnostics.py` defaults.
  `shrinkage*.py` stays FF5/US-only and its hook is gated by `spec.shrinkage`.
- Schema: `FactorModel = Literal["ff3","ff5","ff6","carhart"]` (validated against the set's `models`);
  `report/base.py` `FACTOR_NAMES` becomes the full ordered superset `Mkt-RF,SMB,HML,RMW,CMA,Mom`, and
  `report/sections/kalman.py`, `shrunk.py`, `alpha_strip.py` (`StripModel` + `MODEL_NOTES["carhart"]`)
  validate against the report's own factor list instead of a fixed 5.
- `section_hooks/registry.py`: add a factor-set dimension to `HookSpec.applies`; `FF5_ONLY` hooks become
  "needs-base-factors" hooks; `alpha_strip` hook (`section_hooks/alpha_strip.py:52`) works for any set with mom.
- **Exit check:** full existing suite green with no fixture changes (golden `ticker_report.json` identical).

**Phase 1 done (2026-12-01).** What landed:
- `factor_sets.py`: `FactorLayout` (FF5, FF3) and `FactorSetSpec` (us, europe, india); `layout_of_columns`,
  `layout_of_codes`, `factor_set_spec`.
- `analytics/sample.py`: the frame's layout decides the base codes; `AnalysisSample.base_codes`.
- `analytics/models.py`: `carhart`, `strip_models(sample)`, `available_models(sample)`;
  `compare_models` defaults to the layout's strip models.
- k-generic: `kalman.py`, `residual.py`, `residual_stability.py`, Kalman hook and Kalman section validator
  (accepts the FF5 or FF3 factor names). Shrunk-beta hook returns `None` for a non-FF5 sample.
- Schema: `AlphaStripRow.model` gained `carhart` (additive; OpenAPI and `types.gen.ts` regenerated).
- Tests: `tests/test_india_layout.py` (24 tests: registry, layout detection, India sample, Carhart beta
  recovery and statsmodels HAC equality, India alpha strip, Kalman with 3 and 4 factors, split-half alpha).
  Backend 1732 passed; frontend 1120 passed; ruff and pyright clean; golden fixture unchanged.

**Moved to Phase 4** (they change the API surface and only matter once India is wired): the API's
`FactorSet` Literal (`india`), `FactorModel` (`ff3`, `carhart`), the report's `model` / `factor_set` fields,
`AlphaStrip.model` / `MODEL_NOTES["carhart"]`, the hook registry's model gating (`FF5_ONLY` → "base model of
the set"), and `HookSpec` factor-set dimension.

## Phase 2: IIMA factor loader
- New `backend/factordesk/data/iima.py`, modelled on `data/french.py` (same pattern: pure parser +
  cached loader with injected clock, fetcher and data dir; atomic parquet + json cache under
  `<data_dir>/factors/iima/`).
  - `IimaDataset(key, frequency, min_rows, max_abs_factor, rf_bounds)` for `four_daily`, `four_monthly`.
  - **Release discovery:** fetch the index page, regex
    `(\d{4}-\d{2})_FourFactors_and_Market_Returns_Daily_SurvivorshipBiasAdjusted\.csv`, take the max;
    `IIMA_RELEASE` setting in `config.py` overrides (and `.env.example` gets a placeholder).
  - `parse_iima_csv(raw, dataset)`: exact-header check (`Date,SMB,HML,WML,MF,RF`), aliases `WML→Mom`,
    `MF→Mkt-RF` (already excess, see Phase 0 findings), `NA`→NaN, percent → decimal,
    monthly rows stamped at calendar month-end, consecutive-month check, no fill, plausibility bounds.
  - Validation unique to IIMA: compounded daily factors per month must match the monthly file within
    tolerance (the library says monthly = compounded daily). Mismatch → `FactorDataError`.
  - Cache policy: stale after **150 days** (release cadence ~4 months), 12 h retry gate, serve cache on failure.
  - `load_india(frequency)` returns `Mkt-RF,SMB,HML,RF,Mom`, decimals, `date` index, attrs
    `factor_set="india"`, `currency="INR"`, `vintage=<release>`, `source_url`, first/last date.
- Constants (URLs, thresholds, citation) live in `factor_sets.py` / the module header, not scattered.
- Tests: `tests/fixtures/iima_excerpt.py` with **invented values in the real layout** (no real data
  committed, as `europe_excerpt.py` does); `tests/test_iima.py` mirroring `test_french_europe.py`
  (parse daily/monthly, header refusal, units, month-end stamps, release discovery from a fake index
  page, cache/refresh/stale rules, daily↔monthly reconciliation, sentinel/NaN handling). One `@live` test
  downloads the real file.

**Phase 2 done (2026-12-02).** What landed:
- `data/iima.py`: `IimaDataset` (`four_daily`, `four_monthly`), `discover_release`, `parse_iima_csv`
  (strict `Date,SMB,HML,WML,MF,RF` header, `MF -> Mkt-RF`, `WML -> Mom`, percent -> decimal,
  weekend rows kept, `NA -> NaN`, calendar month-end stamps, plausibility bounds),
  `reconcile_daily_monthly` (`1e-9` tolerance), `load_india`, `iima_status` (150-day stale threshold,
  12 h retry gate, atomic parquet + json cache under `<data_dir>/factors/iima/`).
- `config.py` (`iima_release: str | None = None`) and `.env.example` (`IIMA_RELEASE=` placeholder).
- `tests/fixtures/iima_excerpt.py` and `tests/test_iima.py` (11 offline tests + 1 `@pytest.mark.live`
  test verified against the live IIMA release).

## Phase 3: INR currency
- `data/fx.py`: add INR. ECB series `EXR.D.INR.EUR.SP00.A` (primary, generic path) and FRED `DEXINUS`
  (INR per USD) in `FRED_QUOTES` as fallback.
- Cash rates: INR cash = the IIMA `RF` column (91-day T-bill, already a daily HPR), so no new source is
  needed for v1. Add a `CashSource` per currency in `api/currency_ctx.py` (USD → French RF, EUR → €STR,
  INR → IIMA RF) replacing the hardcoded `eur_rate`.
- Generalise `CurrencyContext.factors()` (`currency_ctx.py:154`) to convert **from the frame's
  `attrs["currency"]`** to the reference currency; `convert_factors` (`analytics/currency.py:174`) is
  already factor-agnostic. Same currency → no conversion.
- `ReferenceCurrency = Literal["USD","EUR","INR"]` (`schema.py:539`); default reference = the set's
  `native_currency` (India → INR).
- `analytics/currency.py`: `EXCHANGE_SUFFIXES` add `NS`, `BO` → INR. `prices.check_currency` on the CLI
  path takes the reference currency instead of `SUPPORTED_CURRENCY="USD"`.
- Ticker format (backend `prices.py:47` and the three frontend copies): length up to 20, allow `&`
  (`M&M.NS`), keep the leading-dot refusal; add tests for `BAJAJFINSV.NS`, `M&M.NS`, `500325.BO`.
- `render_html.py:553` `_CURRENCY_NAMES` and frontend wording: "Indian rupees".

**Phase 3 done (2026-12-02).** What landed:
- `data/fx.py`: added `"INR": ("DEXINUS", "units_per_usd")` to `FRED_QUOTES` (and ECB `EXR.D.INR.EUR.SP00.A` via generic path).
- `api/currency_ctx.py`: added `usd_rate` / `inr_rate` cash sources on `CurrencySources`, dispatched `CurrencyContext.cash()` per currency (EUR -> ECB €STR, INR -> IIMA RF, USD -> French RF), and generalized `CurrencyContext.factors()` to convert from `frame.attrs["currency"]` (same currency returns untouched).
- `report/schema.py`: `ReferenceCurrency = Literal["USD", "EUR", "INR"]`; OpenAPI and TS types regenerated.
- `data/prices.py`, `api/portfolio_models.py`, and frontend (`csv.ts`, `tree.ts`, `url.ts`): expanded ticker regex to `^[A-Za-z0-9.^=&-]{1,20}$`; `check_currency` accepts optional `reference_currency`.
- `report/render_html.py`, `api/service.py`, `frontend/src/components/report/Header.tsx`: added INR/EUR wording (`"Indian rupees"`, `"euros"`).
- `tests/test_inr_currency.py` (+ `test_prices.py`, `test_security.py`): offline + live INR FX tests, cash/context tests, Indian ticker & suffix tests.

## Phase 4: Wire "india" through pipeline, API and CLI
- `api/deps.py`: replace `load_europe_ff6` with `load_set_frame: Mapping[FactorSet, loader]`
  (`us`, `europe`, `india`); `default_deps` wires `iima.load_india`.
- `api/service.py`: `_usd_model_frame` / `_set_frame` dispatch on the registry, not `!= "us"`; cache key
  already includes `factor_set`; `_downloaded_at` and vintage read the frame attrs.
- `pipeline.py`: notes, source URL and `factor_set` field come from `FactorSetSpec` (remove the
  `europe = ...` branches at 1190, 1261-1286); `_model_frame` handles `carhart`; `_with_us_context`
  only when `spec.us_sections`.
- `schema.py:580`: `factor_set: FactorSet | None` (absent for us, as today); bump `SCHEMA_VERSION` to 5.
- Routes: `routes_report.py`, `routes_stream.py`, `routes_upload.py`, `portfolio_models.py` already type
  `factor_set` with the Literal, so they pick up `india`; add model validation per set (400 for `ff5` on india).
  Uploads: monthly India frame; record currency INR allowed.
- `routes_factors.py`: `GET /api/factors/status?factor_set=` and `POST /api/factors/refresh` refresh
  the IIMA files too (`api/runtime.py:94`).
- **Sections for india v1:** performance, regression, rolling, Kalman, residual alpha, tail risk, alpha
  strip (CAPM / FF3 / Carhart), holdings, portfolio backtest. **Hidden:** shrunk betas (US prior),
  world beta, macro, energy (US legs) until Phase 7 supplies Indian equivalents.
- `cli.py`: `report TICKER --factor-set india --model carhart --ccy INR --frequency daily`;
  `factors refresh --set india`, `factors status --set india`. `build_report` takes those parameters.
- Tests: `tests/test_api_factor_set_india.py` modelled on `test_api_factor_set.py` (fake India loader,
  US unchanged, india report shape, Carhart betas recovered, alpha-strip rows, 400 on bad model, 503 on
  loader failure, INR default, USD view converts, cache separation, uploads, portfolios, streams).
  Extend `tests/fixtures/dgp.py` with a 4-factor DGP so the Carhart betas are oracle-tested.

**Phase 4 done (2026-12-02).** What landed:
- `data/french.py`: `FactorSet = Literal["us", "europe", "india"]`, `FACTOR_SETS = ("us", "europe", "india")` (Ken French loaders still guard `_FRENCH_SETS`).
- `report/schema.py` & `report/sections/alpha_strip.py`: `FactorModel = Literal["ff3", "ff5", "ff6", "carhart"]`, `SCHEMA_VERSION = "5"`, `SUPPORTED_SCHEMA_VERSIONS = ("3", "4", "5")`, `FactorReport.model` (`ff6`/`carhart`) & `FactorReport.factor_set` (`europe`/`india`), `MODEL_NOTES["ff3"|"carhart"]`, `render_html.py` `MODEL_HEADERS["ff3"|"carhart"]`. OpenAPI and TS types regenerated.
- `section_hooks/context.py` & `registry.py`: `FACTOR_MODELS` includes `ff3`/`carhart`, `SectionContext.factor_set`, `BASE_MODELS = {"ff3", "ff5"}` replacing `FF5_ONLY`, and `HookSpec.sets` (`US_CAPABLE_SETS` hides `shrunk_betas`, `world_beta`, `macro`, `energy` for India v1).
- `api/deps.py`, `runtime.py`, `service.py`, `routes_*.py`: `load_set_frame` mapping (`europe`, `india` -> `iima.load_india`), `set_status`/`refresh_set` on `/api/factors/{status,refresh}?factor_set=`, per-set model validation (400 for `ff5`/`ff6` on `india`), default `ccy`/`model` per set, `ctx.ref == src_ccy` check in `_model_frame`, and monthly India support on `/api/report/upload`.
- `pipeline.py` & `cli.py`: `FactorSetSpec`-driven notes/URLs/`_with_us_context`, `_model_frame` for `ff3`/`carhart`, `build_report` parameters, CLI `--factor-set`/`--model`/`--ccy`/`--frequency` and `factors {status,refresh} --set`.
- `tests/test_api_factor_set_india.py` (7 offline tests covering Carhart DGP beta recovery, alpha strip, hidden US sections, `ff3` Kalman/residual, 400 on bad model, 503 on loader failure, INR default / USD conversion, stream, CLI).

## Phase 5: AMFI mutual funds
- New `backend/factordesk/data/amfi.py` (injected fetcher/clock/dir, cache under `<data_dir>/amfi/`):
  - Scheme master from AMFI `https://www.amfiindia.com/spages/NAVAll.txt` (code, ISIN, name, AMC,
    category), refreshed daily.
  - NAV history from the AMFI NAV-history report on `portal.amfiindia.com`, fetched in date chunks and
    appended incrementally; URL constants in one place. (Optionally `api.mfapi.in` as a configurable
    faster mirror.) Verify both endpoints' current formats in a `@live` test.
  - Rules: Growth plans only; IDCW/dividend plans are refused with a typed error (NAV drops on payout
    would read as losses). Direct vs Regular shown in the label. Duplicate/zero/negative NAVs are audit
    findings, never dropped silently.
- `analytics/subject.py`: `SubjectKind` adds `"fund"`; NAV levels → simple returns on the fund's own
  calendar, currency INR. Reuse the existing ticker-subject path otherwise (audit, sample, hooks).
- API: `GET /api/funds?q=` (name/code search on the scheme master); report and stream routes accept the
  identifier `MF:<scheme_code>` so the ticker endpoints serve funds without new report routes.
- Tests: fixture NAV text in the real layout (invented values), IDCW refusal, incremental append,
  search ranking, a fund report end-to-end on the fake India frame.

**Phase 5 done (2026-12-02).** What landed:
- `data/amfi.py`: `AmfiScheme`, `AmfiFundHistory`, `parse_nav_all` (8-column & 6-column `NAVAll.txt`),
  `parse_mfapi_nav_json`, `parse_portal_nav_history`, `load_scheme_master` (daily cache under
  `<data_dir>/amfi/schemes.json`), `search_schemes` (code/name ranking, growth-only), `load_fund_nav`
  (refuses IDCW/dividend plans with `AmfiPlanError`, caches per-scheme parquet+json with incremental
  append, audits duplicate dates & non-positive NAVs via `AuditFinding`).
- `analytics/subject.py`: `SubjectKind` adds `"fund"`, `subject_from_fund` builds daily INR return
  subjects on the fund's own calendar; `report/schema.py` adds `"fund"`, `AmfiFundItem`,
  `AmfiFundSearch`; `section_hooks/registry.py` includes `"fund"` in `NOT_PORTFOLIO`.
- `api/`: `GET /api/funds?q=`, `MF:<scheme_code>` in `check_ticker` (`errors.py`), `load_schemes` /
  `load_fund` in `deps.py`, and `MF:<scheme_code>` handling in `service.py` (supports `/report/`,
  `/ranges`, `/html`, `/stream`); `AmfiError` mapped in `to_api_exception` / `_DOMAIN_EXCEPTIONS`.
- `tests/fixtures/amfi_excerpt.py` & `tests/test_amfi.py` (6 offline tests + 1 `@pytest.mark.live`
  test verified against live AMFI `NAVAll.txt` and `api.mfapi.in`).

## Phase 6: Frontend
- `src/state/factorSet.ts`: add `india` (label "India"); `src/state/currency.ts`: add `INR`; selecting
  India defaults the currency to INR (user can switch to USD/EUR).
- Replace binary branches with lookups: `Header.tsx:47-48,87,126`, `Shell.tsx:110-114`,
  `FactorSetSwitch.tsx:11-22` (per-set note: "IIMA four-factor library (Agarwalla, Jacob & Varma); data
  to <last date>"), `src/api/currency.ts:14-28`, `App.tsx:107`, `PortfolioMode.tsx:86`,
  `BacktestCard.tsx:47`, `SummaryPanel.tsx:51-54,79-97,229-272`, `EurChanges.tsx` (generalise to a
  "What the currency view changes" dialog).
- Models: `src/state/url.ts:24` models per set (`carhart` default for India); `AlphaStripPanel.tsx:70`
  copy includes Carhart. Fix hardcoded "five factors" (`ResidualAlphaBody.tsx:85`, `SummaryPanel.tsx`).
- Factor labels: keep the internal name `Mom` (so `--f6` colour and `PLAIN` work); show "WML (momentum)"
  in India copy. Fix `slotOf` (`report/derive.ts:36`) to use `FACTOR_NAMES` superset so colours never shift.
- Ticker search: accept the new ticker pattern; merge `/api/funds` suggestions; show "NSE/BSE/Fund" tag;
  portfolio copy (`TreePanel.tsx:118`, `composer.ts:248`) uses the set's currency.
- Regenerate: `uv run python -m factordesk.api.openapi_dump frontend/src/api/openapi.json` then
  `npm run gen:types`. Update unit tests listed by the scan (`factorSet`, `currency`, `chartTokens`,
  `App.factorSet`, `App.currency`, requests tests) and add `e2e/india.spec.ts`; extend
  `tests/fixtures/fake_app.py` with an India frame.

**Phase 6 done (2026-12-02).** What landed:
- Defaulted to the **India** factor set (`INR`, `Carhart`), with **US** and **Europe** selectable via `FactorSetSwitch` (`india` | `us` | `europe`) and `CurrencySwitch` (`INR` | `USD` | `EUR`).
- Branded the shell and mobile top bar for **CREST — Factor Desk** using the `Maharlika` font-face (`/fonts/Maharlika.woff2` / `.ttf` in `frontend/public/fonts/`).
- Installed Tailwind CSS (`@tailwindcss/vite`), `clsx`, `tailwind-merge`, `lucide-react`, and `motion` (`cn` helper in `src/lib/utils.ts`).
- Wired per-set models (`carhart`/`ff3` for India, `ff6`/`ff5`/`ff3` for US/Europe), `MF:<scheme_code>` ticker validation and `/api/funds` AMFI suggestions in `TickerSearch`, `factorSet` in factor status/refresh queries, `INR` backtest wording, and `factorCount` for 3/4/5/6 factors.
- Verified `npm run typecheck`, `npm run lint`, `npm run test`, `npm run build`, and `npm run size` (`528.0 kB raw / 162.5 kB gzip`, within `540 / 166` budget).

## Phase 7: India-specific extras (after v1 works)
- `data/asset_class_library.json`: INR proxies (e.g. NIFTYBEES.NS, JUNIORBEES.NS, BANKBEES.NS,
  GOLDBEES.NS, LIQUIDBEES.NS, MON100.NS) with `currency: "INR"`; portfolio mode uses the set currency.
- Indian world beta: benchmark Nifty 50 / Nifty 500 (note price-index caveat) vs MSCI EM proxy.
- Indian macro panel: 10Y G-sec (FRED `INDIRLTLT01STM`, monthly), INR/USD, Brent, gold; reuse
  `analytics/macro.py` with an India leg set.
- NSE trading calendar for the audit (`audit.py:454` uses Mon-Fri) and `prices.latest_completed_session`
  (New York only) made exchange-aware.

**Phase 7 done (2026-12-03).** What landed:
- `data/asset_class_library.json`: added 6 INR proxies (`LIQUIDBEES.NS`, `NIFTYBEES.NS`, `JUNIORBEES.NS`, `BANKBEES.NS`, `MON100.NS`, `GOLDBEES.NS`) with `currency: "INR"`.
- `data/prices.py` & `data/audit.py`: added `is_indian_ticker`, `Asia/Kolkata` timezone in `latest_completed_session`, and `nse` trading calendar excluding fixed Indian holidays (`calendar_for_ticker`, wired in `pipeline.py` and `section_hooks/world_beta.py`).
- Indian world beta: added `NIFTY50_TICKER` (`^NSEI`, price index) and `EM_TICKER` (`EEM`) to `analytics/world_beta.py`, `WorldBetaSection.{india,em}`, `section_hooks/world_beta.py`, `api/{deps,service}.py`, and `WorldBetaBody.tsx`.
- Indian macro panel: added `INDIA_GSEC_SERIES` (`INDIRLTLT01STM`) and `INR_USD_SERIES` (`DEXINUS`) in `data/fred.py`, `MacroCode` expansion in `report/sections/macro.py`, `build_india_design`/`run_india_macro` in `analytics/macro.py`, `IndiaMacroInput` and `_build_india_macro` in `section_hooks/macro.py`, and `load_india_macro` in `api/{deps,service}.py`.
- Regenerated `openapi.json` and `types.gen.ts`; added `tests/test_india_extras.py`.

## Phase 8: Own factor construction (later, separate workstream)
- Build Indian SMB/HML/WML (and optionally RMW/CMA for an Indian FF5) from a stock universe with a
  fundamentals vendor (Prowess / Ace Equity / similar); validate against IIMA (correlation > 0.9 on the
  overlap) before use. Primary payoff: a **nowcast** that extends factors past the IIMA release date.
  Registers as another `FactorSetSpec` (e.g. `india_crest`) with no other code changes, thanks to Phase 1.

**Phase 8 done (2026-12-03): hybrid proxy nowcast, set `india_nowcast`.** Owner decisions: proxy-based
nowcast (no fundamentals vendor), hybrid build, and **only CAPM and FF3 run on nowcast rows** (Carhart
and the alpha strip stop at the IIMA last date).
- Feasibility (out-of-sample, train to 2024-12, test 2025): pure index/ETF proxies passed 0.9 only for
  Mkt-RF; HML ~0.6, WML ~0 (momentum ETFs start 2021-22 and are long-only). Bottom-up sorts on the
  ~750-stock NSE Nifty Total Market list lift SMB to ~0.87 daily / ~0.93 monthly; WML reaches only
  ~0.75, so momentum is **not nowcast**.
- `analytics/nowcast.py` (pure): 2x3 value-weighted size/momentum sort (`sort_factors`, 12-2 signal,
  median size break, 30/70, a stock leaves its portfolio on a missing return), rate accrual from a
  monthly rate known only after its month ends (`daily_rate_accrual`), OLS calibration with intercept
  (`fit_calibration`/`predict`), last-252-row holdout scoring (`holdout_check`, pass at daily corr 0.9),
  `build_nowcast` (library rows then nowcast rows, `Mom` NaN after the library) and `monthly_extension`.
- `data/india_nowcast.py`: NSE list (`nsearchives.nseindia.com/.../ind_niftytotalmarket_list.csv`),
  Yahoo share counts (`fast_info`, refreshed every 30 days), Yahoo prices through `fetch_many`, FRED
  `INDIR3TIB01STM` for RF, market `^CRSLDX` (Nifty 500), HML spreads (NV20BEES, PSUBNKBEES, CPSEETF and
  ten NSE sector indices minus `^NSEI`). Cached under `<data_dir>/factors/india_nowcast/`, rebuilt at
  most once per completed NSE session.
- `factor_sets.py`: `FactorSetSpec.region` and `.nowcast`, `default_model` (FF3 for the nowcast);
  `== "india"` call sites now read the region, so the nowcast set also gets the Nifty 50 world beta and
  the India macro panel. Report: `FactorReport.nowcast` (`NowcastInfo`, per-factor holdout checks).
  API/CLI/upload/frontend wired (`fs=india_nowcast`, header shows "IIMA to ..., nowcast to ...").
- Live build (2026-12-03): IIMA to 2025-12-31, nowcast 2026-01-02 to 2026-12-01; holdout daily
  correlation Mkt-RF 0.97 (pass), SMB 0.89 (low confidence; 0.93 monthly), HML 0.66 (low confidence),
  RF 0.99 (pass).
- Also fixed: Phase 7's wrap `model_serializer` on `WorldBetaSection` collapsed its OpenAPI schema to a
  bare object (the committed `openapi.json` was stale); replaced by `exclude_if` on `india`/`em`.
- Known limits: today's constituent list (survivorship in the calibration history), market cap =
  adjusted close x today's shares, HML has no book-value source. FRED's CSV endpoint hangs for the
  project's `httpx` client (curl with the same agent works), which also affects the Phase 7 macro
  panel. Fixed afterwards: `fred.py` uses the keyed API (`api.stlouisfed.org`) when `FRED_API_KEY` is
  set, else the CSV endpoint.

## Phase 9: Docs, packaging, CI
- README: India coverage, IIMA citation, data lag, INR, AMFI usage, licence caveat.
  `THIRD_PARTY_NOTICES.md`: IIMA and AMFI data terms. `CITATION.cff` untouched.
- `uv run poe build` packages the web build; CI (`ci.yml`) unchanged except new tests; keep the
  openapi diff check green.

---

## Critical files
Backend: `factor_sets.py` (new), `data/iima.py` (new), `data/amfi.py` (new), `analytics/sample.py`,
`analytics/models.py`, `analytics/model_comparison.py`, `analytics/kalman.py`, `analytics/residual*.py`,
`analytics/currency.py`, `analytics/subject.py`, `data/fx.py`, `data/prices.py`, `data/french.py`,
`api/currency_ctx.py`, `api/service.py`, `api/deps.py`, `api/routes_*.py`, `pipeline.py`, `cli.py`,
`report/schema.py`, `report/base.py`, `report/sections/{kalman,shrunk,alpha_strip}.py`,
`report/render_html.py`, `section_hooks/registry.py`, `section_hooks/context.py`, `config.py`.
Frontend: `src/state/{factorSet,currency,url}.ts`, `src/api/{currency,queries}.ts`, `src/report/derive.ts`,
`src/text/plain.ts`, `components/controls/{FactorSetSwitch,CurrencySwitch,TickerSearch}.tsx`,
`components/report/{Header,SummaryPanel}.tsx`.
Reuse: `french.py` cache/refresh/atomic-write helpers, `parse_french_block` validation style,
`join_momentum`-style attrs, `convert_factors`, `ecb.py`/`fred.py` generic downloaders,
`europe_excerpt.py` + `test_api_factor_set.py` as templates for India tests.

## Verification
1. `uv run poe check` (ruff, pyright strict, eslint, tsc) and `uv run poe test` green after **each** phase;
   Phase 1 must leave the golden `ticker_report.json` byte-identical.
2. Oracle tests: 4-factor synthetic DGP recovers known Carhart betas and alpha within CI; look-ahead tests
   T102-T104 stay green.
3. `uv run pytest -m live -k iima` downloads the real IIMA release; check daily↔monthly reconciliation.
4. CLI smoke: `uv run factordesk report NIFTYBEES.NS --factor-set india --model carhart --open` →
   market beta ≈ 1, SMB < 0 (large-cap tilt), alpha ≈ 0. Then `RELIANCE.NS`, `M&M.NS`, `JUNIORBEES.NS`
   (SMB > NIFTYBEES), and a small-cap fund `MF:<code>` (SMB clearly > 0).
5. Dashboard: `uv run poe serve`, switch to India → INR default, Carhart betas, alpha strip
   CAPM/FF3/Carhart, USD switch converts; US/Europe reports unchanged. `uv run poe e2e` green.
6. Openapi/types regenerated with no diff (`git diff --exit-code frontend/src/api`).
