/**
 * AUC per model for one method, as a mean with its range across seeds.
 *
 * A single seed's figure to four decimals implies a precision the data does not
 * have: on the corrected method MMSE swings 0.597–0.671 on the seed alone. The
 * bar shows the mean, the whisker the observed range.
 */
import { seriesColor } from "@/components/viz/theme";

export type AucRow = {
  name: string;
  isHeadline: boolean;
  mean: number;
  min: number;
  max: number;
  n: number;
};

/** Axis floor: chance is 0.5, so a bar should start there, not at zero. */
const FLOOR = 0.5;
const CEILING = 0.9;

const toPct = (v: number) => ((v - FLOOR) / (CEILING - FLOOR)) * 100;

export function AucBlock({ rows }: { rows: AucRow[] }) {
  const seeds = rows[0]?.n ?? 0;

  return (
    <div className="viz-root">
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b border-neutral-200 text-[11px] uppercase tracking-wide text-neutral-500 dark:text-neutral-400 dark:border-neutral-800">
            <th className="py-2 text-left font-medium">Model</th>
            <th className="py-2 pl-4 text-left font-medium">
              AUC{" "}
              <span className="normal-case tracking-normal text-neutral-500 dark:text-neutral-400">
                (0.5 = chance)
              </span>
            </th>
            <th className="w-24 py-2 text-right font-medium">Mean</th>
            <th className="w-32 py-2 text-right font-medium">
              {seeds > 1 ? "Range" : "Seeds"}
            </th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.name} className="border-b border-neutral-100 dark:border-neutral-900">
              <td className="py-2.5 whitespace-nowrap">
                <span className="flex items-center gap-2">
                  <span
                    aria-hidden
                    className="inline-block h-0.5 w-4 rounded-full"
                    style={{ background: seriesColor(row.name) }}
                  />
                  <span className={row.isHeadline ? "font-medium" : ""}>{row.name}</span>
                </span>
              </td>
              <td className="py-2.5 pl-4">
                <div className="relative h-5">
                  {/* Range whisker, behind the bar end. */}
                  {row.n > 1 && (
                    <div
                      className="absolute top-1/2 h-px -translate-y-1/2 bg-neutral-400 dark:bg-neutral-500"
                      style={{
                        left: `${toPct(row.min)}%`,
                        width: `${toPct(row.max) - toPct(row.min)}%`,
                      }}
                      aria-hidden
                    />
                  )}
                  <div
                    className="absolute top-1/2 h-2 -translate-y-1/2 rounded-r-[4px]"
                    style={{
                      left: 0,
                      width: `${toPct(row.mean)}%`,
                      background: seriesColor(row.name),
                    }}
                    aria-hidden
                  />
                  {row.n > 1 &&
                    ([row.min, row.max] as const).map((v, i) => (
                      <div
                        key={i}
                        className="absolute top-1/2 h-2.5 w-px -translate-y-1/2 bg-neutral-500 dark:bg-neutral-400"
                        style={{ left: `${toPct(v)}%` }}
                        aria-hidden
                      />
                    ))}
                </div>
              </td>
              <td className="py-2.5 text-right tabular-nums font-medium">
                {row.mean.toFixed(4)}
              </td>
              <td className="py-2.5 text-right tabular-nums text-neutral-500 dark:text-neutral-400">
                {row.n > 1 ? (
                  `${row.min.toFixed(3)}–${row.max.toFixed(3)}`
                ) : (
                  <span className="text-neutral-500 dark:text-neutral-400">1 seed</span>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-2 text-xs text-neutral-500 dark:text-neutral-400">
        {seeds > 1
          ? `Mean of ${seeds} seeds; the line marks the lowest and highest observed. Bars start at 0.5.`
          : "A single run at this split, so no seed range to report. Bars start at 0.5."}
      </p>
    </div>
  );
}
