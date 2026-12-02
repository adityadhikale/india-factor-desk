import { useId } from "react";
import { CURRENCIES } from "../../state/currency";
import type { Currency } from "../../state/currency";

export interface CurrencySwitchProps {
  currency: Currency;
  onSelect: (currency: Currency) => void;
}

/** What the euro view changes: a tooltip on the label, and hidden text for screen readers. */
export const CURRENCY_NOTE = "Returns, factors and cash in EUR. US bond lines are hedged to EUR.";

const CURRENCY_NOTES: Partial<Record<Currency, string>> = {
  INR: "Returns, factors and cash in INR (IIMA 91-day T-bill).",
  EUR: CURRENCY_NOTE,
};

export function CurrencySwitch({ currency, onSelect }: CurrencySwitchProps) {
  const labelId = useId();
  const noteId = useId();
  const note = CURRENCY_NOTES[currency] ?? null;
  return (
    <>
      <div className="ccy-row">
        <span
          className={note ? "side-label has-tip" : "side-label"}
          id={labelId}
          title={note ?? undefined}
        >
          Currency
        </span>
        {note ? (
          <span className="vh" id={noteId}>
            {note}
          </span>
        ) : null}
        <span
          className="seg-range ccy-seg"
          role="radiogroup"
          aria-labelledby={labelId}
          aria-describedby={note ? noteId : undefined}
        >
          {CURRENCIES.map((value) => (
            <label key={value} className="seg-opt">
              <input type="radio" name="ccy" value={value} checked={currency === value} onChange={() => onSelect(value)} />
              <span>{value}</span>
            </label>
          ))}
        </span>
      </div>
    </>
  );
}
