/**
 * Per-model metrics for one experiment.
 *
 * Also the ROC overlay's required "table view": the three light-mode series
 * colours that sit under 3:1 contrast are relieved by these labelled numbers.
 */
import type { Model } from "@/db/schema";

import { seriesColor } from "@/components/viz/theme";

const fmt = (v: number | null, digits = 4) => (v === null ? "—" : v.toFixed(digits));

export function MetricsTable({ models }: { models: Model[] }) {
  const hasCi = models.some((m) => m.aucCiLo !== null);
  const hasConfusion = models.some((m) => m.tp !== null);

  return (
    <div className="viz-root overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b border-neutral-200 text-[11px] uppercase tracking-wide text-neutral-500 dark:text-neutral-400 dark:border-neutral-800">
            <th className="py-2 text-left font-medium">Model</th>
            <th className="py-2 text-right font-medium">AUC</th>
            {hasCi && <th className="py-2 text-right font-medium">95% CI</th>}
            <th className="py-2 text-right font-medium">Accuracy</th>
            <th className="py-2 text-right font-medium">Max conf.</th>
            <th className="py-2 text-right font-medium">Features</th>
            {hasConfusion && <th className="py-2 text-right font-medium">TP/FP/FN/TN</th>}
          </tr>
        </thead>
        <tbody>
          {models.map((m) => (
            <tr key={m.name} className="border-b border-neutral-100 dark:border-neutral-900">
              <td className="py-2">
                <span className="flex items-center gap-2">
                  <span
                    aria-hidden
                    className="inline-block h-0.5 w-4 rounded-full"
                    style={{ background: seriesColor(m.name) }}
                  />
                  {m.name}
                </span>
              </td>
              <td className="py-2 text-right tabular-nums font-medium">{fmt(m.rocAuc)}</td>
              {hasCi && (
                <td className="py-2 text-right tabular-nums text-neutral-500 dark:text-neutral-400">
                  {m.aucCiLo === null || m.aucCiHi === null
                    ? "—"
                    : `${m.aucCiLo.toFixed(3)}–${m.aucCiHi.toFixed(3)}`}
                </td>
              )}
              <td className="py-2 text-right tabular-nums">{fmt(m.accuracy)}</td>
              <td className="py-2 text-right tabular-nums text-neutral-500 dark:text-neutral-400">
                {fmt(m.maxConfidence)}
              </td>
              <td className="py-2 text-right tabular-nums text-neutral-500 dark:text-neutral-400">
                {m.nNonzero ?? "—"}
                <span className="text-neutral-500 dark:text-neutral-400">
                  {" "}
                  / {m.nFeatures ?? "—"}
                </span>
              </td>
              {hasConfusion && (
                <td className="py-2 text-right tabular-nums text-neutral-500 dark:text-neutral-400">
                  {m.tp === null ? "—" : `${m.tp}/${m.fp}/${m.fn}/${m.tn}`}
                </td>
              )}
            </tr>
          ))}
        </tbody>
      </table>
      {!hasConfusion && (
        <p className="mt-2 text-xs text-neutral-500 dark:text-neutral-400">
          Confusion counts come from <code>roc_summary.csv</code>, which only the baseline
          variant ships in that shape.
        </p>
      )}
    </div>
  );
}
