import { useEffect, useState } from "react";
import type { FactorSet } from "../state/factorSet";
import { apiRequest } from "./client";
import type { Health } from "./types";

let offered: Promise<readonly FactorSet[] | null> | null = null;

/** The factor sets the server offers (`GET /api/health`), asked once per page. `null` when the
 *  answer has no list or the request fails: then every set is shown, as before. */
export function loadOfferedFactorSets(): Promise<readonly FactorSet[] | null> {
  offered ??= apiRequest<Health>("/api/health").then(
    (health) => (Array.isArray(health.factor_sets) ? health.factor_sets : null),
    () => null,
  );
  return offered;
}

/** Forget the cached answer (tests). */
export function resetOfferedFactorSets(): void {
  offered = null;
}

/** The offered factor sets, or `null` until (or unless) the server says. */
export function useOfferedFactorSets(): readonly FactorSet[] | null {
  const [sets, setSets] = useState<readonly FactorSet[] | null>(null);
  useEffect(() => {
    let live = true;
    void loadOfferedFactorSets().then((answer) => {
      if (live && answer !== null) setSets(answer);
    });
    return () => {
      live = false;
    };
  }, []);
  return sets;
}
