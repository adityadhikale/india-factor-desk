import { useCallback, useEffect, useMemo, useState } from "react";

/**
 * The reference currency of the page. The URL parameter `ccy` wins; without it the last choice
 * made for the factor set on screen is read from browser storage; without that it is the set's
 * own currency (INR for the India sets, USD otherwise). Choosing a currency writes the storage of
 * that set, and puts `ccy` in the URL unless it is the set's own currency. A stored choice that is
 * not the set's currency is written to the URL too, so a copied link shows the same view.
 */
import { DEFAULT_FACTOR_SET, isIndiaSet } from "./factorSet";
import type { FactorSet } from "./factorSet";

export const CURRENCIES = ["INR", "USD", "EUR"] as const;
export type Currency = (typeof CURRENCIES)[number];
export const DEFAULT_CURRENCY: Currency = "INR";

export function defaultCurrencyForSet(set: FactorSet): Currency {
  return isIndiaSet(set) ? "INR" : "USD";
}

/** `localStorage` key of the last choice for the default (India) set. */
export const CURRENCY_KEY = "factordesk.currency";

/** `localStorage` key of the last choice for `set`: each set remembers its own. */
export function currencyKey(set: FactorSet = DEFAULT_FACTOR_SET): string {
  return set === DEFAULT_FACTOR_SET ? CURRENCY_KEY : `${CURRENCY_KEY}.${set}`;
}

/** The currency named by a URL value or a stored value (case-insensitive), or null for anything else. */
export function parseCurrency(value: string | null | undefined): Currency | null {
  if (value === null || value === undefined) return null;
  const upper = value.trim().toUpperCase();
  return (CURRENCIES as readonly string[]).includes(upper) ? (upper as Currency) : null;
}

/** The stored choice for `set`, or null when there is none or the storage throws (private windows, blocked site data). */
export function readStoredCurrency(set: FactorSet = DEFAULT_FACTOR_SET): Currency | null {
  try {
    return parseCurrency(window.localStorage.getItem(currencyKey(set)));
  } catch {
    return null;
  }
}

export function writeStoredCurrency(currency: Currency, set: FactorSet = DEFAULT_FACTOR_SET): void {
  try {
    window.localStorage.setItem(currencyKey(set), currency);
  } catch {
    /* storage is a convenience: the choice still works for this page view */
  }
}

/** The effective currency: the URL wins over the stored choice, which wins over the default. */
export function resolveCurrency(
  fromUrl: Currency | null,
  stored: Currency | null,
  fallback: Currency = DEFAULT_CURRENCY,
): Currency {
  return fromUrl ?? stored ?? fallback;
}

/**
 * The effective currency and its setter. `fromUrl` is `ccy` of the URL state and `commit` writes it
 * back to the URL; `set` is the factor set on screen, whose stored choice applies.
 */
export function useCurrency(
  fromUrl: Currency | null,
  commit: (patch: { ccy: Currency | null }) => void,
  defaultCcy: Currency = DEFAULT_CURRENCY,
  set: FactorSet = DEFAULT_FACTOR_SET,
): [Currency, (next: Currency) => void] {
  // A choice made in this page view (the storage may refuse to keep it), by set.
  const [picked, setPicked] = useState<Partial<Record<FactorSet, Currency>>>({});
  const stored = useMemo(() => picked[set] ?? readStoredCurrency(set), [picked, set]);
  const choose = useCallback(
    (next: Currency) => {
      writeStoredCurrency(next, set);
      setPicked((was) => ({ ...was, [set]: next }));
      commit({ ccy: next === defaultCcy ? null : next });
    },
    [commit, defaultCcy, set],
  );
  // A remembered currency that is not the set's own goes into the URL, so the link reproduces the view.
  useEffect(() => {
    if (fromUrl === null && stored !== null && stored !== defaultCcy) commit({ ccy: stored });
  }, [fromUrl, stored, defaultCcy, commit]);
  return [resolveCurrency(fromUrl, stored, defaultCcy), choose];
}
