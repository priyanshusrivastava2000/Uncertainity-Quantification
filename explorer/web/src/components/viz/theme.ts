/**
 * Chart colour roles, as CSS custom properties.
 *
 * Values live in globals.css so light and dark swap in one place; components
 * reference roles, never raw hex. Hue is assigned to a *model*, in fixed slot
 * order — never to its rank — so filtering the series list never repaints the
 * survivors.
 */
import { MODEL_ORDER } from "@/lib/models";

export const SERIES_VAR: Record<string, string> = Object.fromEntries(
  MODEL_ORDER.map((name, i) => [name, `var(--series-${i + 1})`]),
);

export function seriesColor(model: string): string {
  return SERIES_VAR[model] ?? "var(--text-muted)";
}

export const OUTCOME_COLOR = {
  correct: "var(--status-good)",
  incorrect: "var(--status-critical)",
} as const;

export const INK = {
  primary: "var(--text-primary)",
  secondary: "var(--text-secondary)",
  muted: "var(--text-muted)",
  grid: "var(--gridline)",
  axis: "var(--axis)",
  surface: "var(--surface-1)",
} as const;
