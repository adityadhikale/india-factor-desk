import type { Frequency } from "../../state/url";

export interface FrequencyToggleProps {
  selected: Frequency;
  onSelect: (frequency: Frequency) => void;
  disabled?: boolean;
}

const OPTIONS: readonly [Frequency, string, string][] = [
  ["daily", "Daily", "Daily returns on the daily factor files"],
  ["monthly", "Monthly", "One total return per complete calendar month, on the monthly factor files"],
];

/** Daily or monthly returns (`freq=monthly` in the URL). */
export function FrequencyToggle({ selected, onSelect, disabled = false }: FrequencyToggleProps) {
  return (
    <fieldset className="ctl-range">
      <legend className="side-label">Returns</legend>
      <span className="seg-range">
        {OPTIONS.map(([value, label, title]) => (
          <label key={value} className={disabled ? "seg-opt off" : "seg-opt"} title={title}>
            <input
              type="radio"
              name="frequency"
              value={value}
              checked={selected === value}
              disabled={disabled}
              onChange={() => onSelect(value)}
            />
            <span>{label}</span>
          </label>
        ))}
      </span>
    </fieldset>
  );
}
