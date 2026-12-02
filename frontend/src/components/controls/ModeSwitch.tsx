import type { Currency } from "../../state/currency";
import type { FactorSet } from "../../state/factorSet";
import type { Mode } from "../../state/url";
import { CurrencySwitch } from "./CurrencySwitch";
import { FactorSetSwitch } from "./FactorSetSwitch";

export interface ModeSwitchProps {
  mode: Mode;
  onSelect: (mode: Mode) => void;
  /** The reference currency and its setter. */
  currency?: Currency;
  onCurrency?: (currency: Currency) => void;
  /** The factor set and its setter. */
  factorSet?: FactorSet;
  onFactorSet?: (factorSet: FactorSet) => void;
  /** Render horizontally in the top navigation bar instead of stacked in the sidebar. */
  horizontal?: boolean;
}

const MODES: readonly (readonly [Mode, string])[] = [
  ["ticker", "Ticker"],
  ["track", "Track record"],
  ["portfolio", "Portfolio"],
];

/**
 * The mode of the page as a segmented control, built like the date-range presets: native radios in a
 * fieldset with a visible legend, so arrow keys work. Ticker is the default; Track record is `m=track` and Portfolio is `m=portfolio`.
 */
export function ModeSwitch({ mode, onSelect, currency, onCurrency, factorSet, onFactorSet, horizontal = false }: ModeSwitchProps) {
  if (horizontal) {
    return (
      <div className="top-controls">
        <fieldset className="ctl-range top-field">
          <legend className="vh">Analyse</legend>
          <span className="seg-range">
            {MODES.map(([value, label]) => (
              <label key={value} className="seg-opt">
                <input type="radio" name="mode" value={value} checked={mode === value} onChange={() => onSelect(value)} />
                <span>{label}</span>
              </label>
            ))}
          </span>
        </fieldset>
        <div className="top-right-controls">
          {factorSet !== undefined && onFactorSet !== undefined ? <FactorSetSwitch factorSet={factorSet} onSelect={onFactorSet} /> : null}
          {currency !== undefined && onCurrency !== undefined ? <CurrencySwitch currency={currency} onSelect={onCurrency} /> : null}
        </div>
      </div>
    );
  }
  return (
    <div className="side-group">
      <fieldset className="ctl-range">
        <legend className="side-label">Analyse</legend>
        <span className="seg-range">
          {MODES.map(([value, label]) => (
            <label key={value} className="seg-opt">
              <input type="radio" name="mode" value={value} checked={mode === value} onChange={() => onSelect(value)} />
              <span>{label}</span>
            </label>
          ))}
        </span>
      </fieldset>
      {currency !== undefined && onCurrency !== undefined ? <CurrencySwitch currency={currency} onSelect={onCurrency} /> : null}
      {factorSet !== undefined && onFactorSet !== undefined ? <FactorSetSwitch factorSet={factorSet} onSelect={onFactorSet} /> : null}
    </div>
  );
}
