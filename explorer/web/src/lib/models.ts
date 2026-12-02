/**
 * The five models, shared by client and server.
 *
 * These constants live outside src/server/ on purpose: importing them from a
 * router would drag tRPC and better-sqlite3 into the client bundle, which
 * Next.js rightly refuses to build.
 */

/** Display order — pipeline order, not alphabetical. */
export const MODEL_ORDER = ["MMSE", "MRI", "CSF", "MMSE+MRI", "MMSE+MRI+CSF"] as const;

/**
 * The full-fusion model is the headline figure: the one every variant trains,
 * and the one the dissertation's claims rest on.
 */
export const HEADLINE_MODEL = "MMSE+MRI+CSF";

export function byModelOrder<T extends { name: string }>(rows: T[]): T[] {
  const rank = new Map<string, number>(MODEL_ORDER.map((name, i) => [name, i]));
  return [...rows].sort((a, b) => (rank.get(a.name) ?? 99) - (rank.get(b.name) ?? 99));
}

/**
 * The two hand-off chains, in hop order (PLAN.md §3, stages s10/s11).
 *
 * `modality` swaps one modality for the next; `fusion` accumulates them. Both
 * start at MMSE, so hop 1 is identical between them by construction.
 */
export const HIERARCHY_CHAINS = {
  modality: ["MMSE", "MRI", "CSF"],
  fusion: ["MMSE", "MMSE+MRI", "MMSE+MRI+CSF"],
} as const;

export type HierarchyName = keyof typeof HIERARCHY_CHAINS;

export const HIERARCHY_LABEL: Record<HierarchyName, string> = {
  modality: "Single modality",
  fusion: "Combined modalities",
};
