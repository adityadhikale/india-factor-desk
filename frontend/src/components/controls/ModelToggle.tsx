import type { FactorSet } from "../../state/factorSet";
import { modelsForSet } from "../../state/url";
import type { FactorModel } from "../../state/url";

export interface ModelToggleProps {
  selected: FactorModel;
  onSelect: (model: FactorModel) => void;
  factorSet?: FactorSet;
  /** Nothing is loaded yet: both options are disabled. */
  disabled?: boolean;
}

const LABELS: Record<FactorModel, string> = {
  ff3: "FF3",
  carhart: "Carhart",
  ff5: "FF5",
  ff6: "FF6",
};
const TITLES: Record<FactorModel, string> = {
  ff3: "Three Fama-French factors: market, size and value",
  carhart: "Carhart four-factor: FF3 plus momentum (WML)",
  ff5: "Five Fama-French factors: market, size, value, profitability and investment",
  ff6: "The five factors plus momentum (recent winners minus recent losers)",
};

export function ModelToggle({
  selected,
  onSelect,
  factorSet = "us",
  disabled = false,
}: ModelToggleProps) {
  const models = modelsForSet(factorSet);
  return (
    <fieldset className="ctl-range">
      <legend className="side-label">Factor model</legend>
      <span className="seg-range">
        {models.map((model) => (
          <label key={model} className={disabled ? "seg-opt off" : "seg-opt"} title={TITLES[model]}>
            <input
              type="radio"
              name="model"
              value={model}
              checked={!disabled && selected === model}
              disabled={disabled}
              onChange={() => onSelect(model)}
            />
            <span>{LABELS[model]}</span>
          </label>
        ))}
      </span>
    </fieldset>
  );
}
