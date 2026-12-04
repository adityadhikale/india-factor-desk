import { useState } from "react";
import type { AmfiFundItem, FactorDataStatus, FactorReport, RangeOptions, TickerSuggestion } from "../../api/types";
import { checkTicker, DEFAULT_RANGE } from "../../state/url";
import type { Preset, UrlState } from "../../state/url";
import { AnalysedRange } from "./AnalysedRange";
import { CustomRange } from "./CustomRange";
import { FactorDataLine } from "./FactorDataLine";
import { FrequencyToggle } from "./FrequencyToggle";
import { RangeChips } from "./RangeChips";
import { TickerSearch } from "./TickerSearch";

export interface ControlsStripProps {
  /** Committed URL state. */
  state: UrlState;
  /** Recent tickers, newest first (at most 8). */
  recent: string[];
  /** Server suggestions for the text being typed. */
  suggestions: TickerSuggestion[];
  /** AMFI growth mutual-fund matches for the text being typed. */
  funds?: AmfiFundItem[];
  /** Availability of each preset for the current ticker. */
  ranges: RangeOptions | undefined;
  factorStatus: FactorDataStatus | undefined;
  /** The report on screen, for the analysed-range label. */
  report: FactorReport | undefined;
  /** A request is running (the strip stays usable). */
  busy: boolean;
  /** Fill of the busy button's line, 0 to 1. */
  progress?: number;
  /** A factor refresh is running. */
  refreshing: boolean;
  /** Result of the last factor refresh, announced politely. */
  refreshMessage: string | null;
  /** Text typed into the search field (debounced by App before it becomes a query). */
  onQueryChange: (query: string) => void;
  /** Commit a change: submit a ticker, pick a chip, complete a date. App pushes a history entry. */
  onCommit: (patch: Partial<UrlState>) => void;
  onCancel?: (() => void) | undefined;
  onRefreshFactors: () => void;
  /** Show the ticker search at the top of the strip; false when the page shows it in the top bar. */
  search?: boolean;
}

export type TickerSearchFieldProps = Pick<
  ControlsStripProps,
  "state" | "recent" | "suggestions" | "funds" | "busy" | "progress" | "onQueryChange" | "onCommit" | "onCancel"
>;

/** Ticker search and "Factor it", with the check of the typed ticker and its error message. */
export function TickerSearchField({
  state,
  recent,
  suggestions,
  funds = [],
  busy,
  progress = 0,
  onQueryChange,
  onCommit,
  onCancel,
}: TickerSearchFieldProps) {
  const [tickerError, setTickerError] = useState<string | null>(null);
  return (
    <TickerSearch
      value={state.ticker ?? ""}
      recent={recent}
      suggestions={suggestions}
      funds={funds}
      error={tickerError}
      focusOnMount={state.ticker === null}
      busy={busy}
      onCancel={onCancel}
      progress={progress}
      onQueryChange={(query) => {
        setTickerError(null);
        onQueryChange(query);
      }}
      onSubmit={(text) => {
        const checked = checkTicker(text);
        if (!checked.ok) {
          setTickerError(checked.message);
          return;
        }
        setTickerError(null);
        onCommit({ ticker: checked.ticker });
      }}
    />
  );
}

const WHY_ID = "ctl-why";
const LANDING_WHY = "Choose a ticker first. The date range applies to a loaded report.";

/** The preset the chips show: custom dates clear it, and no range in the URL means the default range (10Y). */
export function selectedPreset(state: UrlState): Preset | null {
  if (state.start || state.end) return null;
  return state.range ?? DEFAULT_RANGE;
}

/**
 * The controls in the sidebar (prototype v4a, design J.2; dashboard spec DB6.3): ticker search and
 * "Factor it" unless `search` is false (the page shows it in the top bar); the date range (presets, From and To, the analysed-range summary, with a one-line note
 * for any disabled preset and its reason in the details); the factor-data line.
 */
export function ControlsStrip({
  state,
  recent,
  suggestions,
  funds = [],
  ranges,
  factorStatus,
  report,
  busy,
  progress = 0,
  refreshing,
  refreshMessage,
  onQueryChange,
  onCommit,
  onCancel,
  onRefreshFactors,
  search = true,
}: ControlsStripProps) {

  const unavailable = ranges?.options.filter((o) => !o.available && o.reason !== null) ?? [];
  const max = ranges?.factors_last_date ?? factorStatus?.last_date ?? null;
  const noTicker = state.ticker === null;

  return (
    <section className="controls" aria-label="Report controls">
      {search ? (
        <div className="side-group">
          <TickerSearchField
            state={state}
            recent={recent}
            suggestions={suggestions}
            funds={funds}
            busy={busy}
            progress={progress}
            onQueryChange={onQueryChange}
            onCommit={onCommit}
            onCancel={onCancel}
          />
        </div>
      ) : null}
      <div className="side-group">
        <RangeChips
          options={ranges?.options}
          selected={selectedPreset(state)}
          onSelect={(preset) => onCommit({ range: preset, start: null, end: null })}
          disabled={noTicker}
          {...(unavailable.length > 0 || noTicker ? { describedBy: WHY_ID } : {})}
        />
        <CustomRange
          start={state.start ?? report?.data.actual_start ?? ""}
          end={state.end ?? report?.data.actual_end ?? ""}
          max={max}
          disabled={noTicker}
          onCommit={(start, end) => onCommit({ range: null, start, end })}
        />
        {noTicker ? (
          <>
            <AnalysedRange report={report} />
            <div className="ctl-why side-note" id={WHY_ID}>
              <p>{LANDING_WHY}</p>
            </div>
          </>
        ) : (
          <AnalysedRange
            report={report}
            noteId={WHY_ID}
            unavailable={unavailable.map((o) => ({ preset: o.preset, reason: o.reason ?? "" }))}
          />
        )}
      </div>
      <div className="side-group">
        <FrequencyToggle
          selected={state.freq ?? "daily"}
          disabled={noTicker}
          onSelect={(freq) => onCommit({ freq })}
        />
      </div>
      <div className="side-group">
        <FactorDataLine status={factorStatus} refreshing={refreshing} message={refreshMessage} onRefresh={onRefreshFactors} />
      </div>
    </section>
  );
}
