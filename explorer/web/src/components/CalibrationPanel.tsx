/**
 * Platt-scaling diagnostics, for the six calibrated variants.
 *
 * Each model has an uncalibrated and a calibrated row, so the panel shows them
 * paired: the question is whether calibration moved the metric in the right
 * direction, which is a comparison, not two separate numbers.
 */
import type { Calibration } from "@/db/schema";

import { MODEL_ORDER } from "@/lib/models";

const fmt = (v: number | null, digits = 4) => (v === null ? "—" : v.toFixed(digits));

/** Brier and log-loss: lower is better. Slope: 1.0 is ideal. */
const METRICS = [
  { key: "brier", label: "Brier", lowerIsBetter: true },
  { key: "logLoss", label: "Log loss", lowerIsBetter: true },
  { key: "calibrationSlope", label: "Slope", target: 1 },
  { key: "calibrationIntercept", label: "Intercept", target: 0 },
] as const;

export function CalibrationPanel({ rows }: { rows: Calibration[] }) {
  if (rows.length === 0) return null;

  const byModel = MODEL_ORDER.map((name) => ({
    name,
    uncalibrated: rows.find((r) => r.model === name && r.probabilities === "uncalibrated"),
    calibrated: rows.find((r) => r.model === name && r.probabilities === "calibrated"),
  })).filter((m) => m.uncalibrated || m.calibrated);

  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b border-neutral-200 text-[11px] uppercase tracking-wide text-neutral-500 dark:text-neutral-400 dark:border-neutral-800">
            <th className="py-2 text-left font-medium">Model</th>
            {METRICS.map((metric) => (
              <th key={metric.key} className="py-2 text-right font-medium">
                {metric.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {byModel.map((m) => (
            <tr key={m.name} className="border-b border-neutral-100 dark:border-neutral-900">
              <td className="py-2">{m.name}</td>
              {METRICS.map((metric) => {
                const before = m.uncalibrated?.[metric.key] ?? null;
                const after = m.calibrated?.[metric.key] ?? null;

                let improved: boolean | null = null;
                if (before !== null && after !== null) {
                  improved =
                    "lowerIsBetter" in metric
                      ? after < before
                      : Math.abs(after - metric.target) < Math.abs(before - metric.target);
                }

                return (
                  <td key={metric.key} className="py-2 text-right tabular-nums">
                    <span className="text-neutral-500 dark:text-neutral-400">
                      {fmt(before, 3)}
                    </span>
                    <span aria-hidden className="mx-1 text-neutral-500 dark:text-neutral-400">
                      →
                    </span>
                    <span
                      className={
                        improved === null
                          ? ""
                          : improved
                            ? "font-medium text-emerald-700 dark:text-emerald-400"
                            : "font-medium text-neutral-900 dark:text-neutral-100"
                      }
                      title={
                        improved === null
                          ? undefined
                          : improved
                            ? "Calibration moved this toward its target"
                            : "Calibration moved this away from its target"
                      }
                    >
                      {fmt(after, 3)}
                    </span>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-2 text-xs text-neutral-500 dark:text-neutral-400">
        Uncalibrated → calibrated. Brier and log loss: lower is better. Slope targets 1.0,
        intercept 0.0.
      </p>
    </div>
  );
}
