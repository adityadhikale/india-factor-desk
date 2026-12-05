import { useId } from "react";
import { useOfferedFactorSets } from "../../api/offeredSets";
import { FACTOR_SETS, FACTOR_SET_LABELS } from "../../state/factorSet";
import type { FactorSet } from "../../state/factorSet";

export interface FactorSetSwitchProps {
  factorSet: FactorSet;
  onSelect: (factorSet: FactorSet) => void;
}

/** What the Europe set changes: a tooltip on the label, and hidden text for screen readers. */
export const FACTOR_SET_NOTE =
  "Factors: Developed Europe, five factors plus momentum. Macro, energy and world beta keep their US inputs.";

const NOTES: Partial<Record<FactorSet, string>> = {
  india:
    "Factors: IIM Ahmedabad four-factor library (Mkt-RF, SMB, HML, WML) in INR. Shrunk betas are left out (their prior is built from US portfolios).",
  india_nowcast:
    "Factors: IIM Ahmedabad library, extended past its last date by the CREST nowcast (Mkt-RF, SMB, HML, RF). Momentum is not nowcast, so Carhart stops at the IIMA end; HML is a low-confidence proxy.",
  europe: FACTOR_SET_NOTE,
};

export function FactorSetSwitch({ factorSet, onSelect }: FactorSetSwitchProps) {
  const labelId = useId();
  const noteId = useId();
  const note = NOTES[factorSet] ?? null;
  // A free host (FREE_HOST) does not offer the nowcast; the open set always stays visible.
  const offered = useOfferedFactorSets();
  const nowcastOff = offered !== null && !offered.includes("india_nowcast");
  const shown = FACTOR_SETS.filter((value) => value !== "india_nowcast" || !nowcastOff || value === factorSet);
  return (
    <>
      <div className="fs-row">
        <span
          className={note ? "side-label has-tip" : "side-label"}
          id={labelId}
          title={note ?? undefined}
        >
          Factor set
        </span>
        {note ? (
          <span className="vh" id={noteId}>
            {note}
          </span>
        ) : null}
        <span
          className="seg-range fs-seg"
          role="radiogroup"
          aria-labelledby={labelId}
          aria-describedby={note ? noteId : undefined}
        >
          {shown.map((value) => (
            <label key={value} className="seg-opt">
              <input type="radio" name="fs" value={value} checked={factorSet === value} onChange={() => onSelect(value)} />
              <span>{FACTOR_SET_LABELS[value]}</span>
            </label>
          ))}
        </span>
      </div>
    </>
  );
}
