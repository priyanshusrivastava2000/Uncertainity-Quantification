"use client";

/**
 * The 2x2 confidence grid: correct/incorrect x confident/underconfident.
 *
 * Built as a real <table> with collapsed borders, so the gridlines are actual
 * cell borders rather than gaps faked with a background — they stay crisp at
 * any zoom, and the row/column headers are announced properly.
 *
 * Cell shade carries magnitude as a share of the stage's incoming subjects:
 * one hue across its full range, light to deep blue, which is the honest
 * sequential use and reads as a heatmap. Ink switches to white where the fill
 * is dark enough to carry it; every step/ink pairing is measured in globals.css
 * rather than assumed. Headers carry the meaning, so nothing depends on colour
 * alone. Hovering or focusing a cell reveals the stable/converter split.
 */
import { useId, useState } from "react";

import type { AggGrid, GridKey } from "@/lib/hierarchy";

const ROWS = [
  { label: "Correct", keys: ["confidentCorrect", "underconfidentCorrect"] },
  { label: "Incorrect", keys: ["confidentIncorrect", "underconfidentIncorrect"] },
] as const satisfies readonly { label: string; keys: readonly GridKey[] }[];

const COLS = ["Confident", "Underconfident"] as const;

/**
 * Five steps, so a cell reads as a level rather than a continuous smear.
 *
 * `intensity` is the cell against the *largest cell in its own grid*, not its
 * share of the stage's subjects. Four cells that sum to 100% sit near 25% each,
 * so shading by share put 19 of 24 cells on the same step — a heatmap with no
 * heat. Normalising per grid spends the whole ramp on the contrast that matters:
 * where this stage's subjects actually fell.
 */
function shadeStep(intensity: number): 1 | 2 | 3 | 4 | 5 {
  if (intensity < 0.2) return 1;
  if (intensity < 0.4) return 2;
  if (intensity < 0.6) return 3;
  if (intensity < 0.8) return 4;
  return 5;
}

const round = (n: number) => (Number.isInteger(n) ? String(n) : n.toFixed(1));

export function ConfidenceGrid({
  grid,
  incoming,
  seeds,
}: {
  grid: AggGrid;
  /** Subjects reaching this stage — the denominator for the shading. */
  incoming: number;
  /** How many seeds were averaged; 1 means the counts are exact. */
  seeds: number;
}) {
  const [active, setActive] = useState<GridKey | null>(null);
  const tooltipId = useId();

  // The busiest cell in this grid anchors the top of the ramp.
  const peak = Math.max(
    ...ROWS.flatMap((row) => row.keys.map((key) => grid[key].total)),
    1,
  );

  return (
    // `viz-root` declares --seq-* and --matrix-line. Without it every var()
    // below resolves to nothing: no fill, and borderColor falls back to
    // currentColor. The tokens are scoped, so every consumer must opt in.
    <div className="viz-root">
      <table
        className="w-full border-collapse text-xs"
        style={{ borderColor: "var(--matrix-line)" }}
      >
        <thead>
          <tr>
            <th className="w-[4.5rem] border-0 p-0" />
            {COLS.map((col) => (
              <th
                key={col}
                scope="col"
                className="border-0 px-1 pb-2 text-center text-[11px] font-semibold uppercase tracking-wide text-neutral-600 dark:text-neutral-400"
              >
                {col}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {ROWS.map((row) => (
            <tr key={row.label}>
              <th
                scope="row"
                className="border-0 pr-2.5 text-right align-middle text-[11px] font-semibold uppercase tracking-wide text-neutral-600 dark:text-neutral-400"
              >
                {row.label}
              </th>
              {row.keys.map((key) => {
                const cell = grid[key];
                const share = incoming > 0 ? cell.total / incoming : 0;
                const step = shadeStep(cell.total / peak);
                const isActive = active === key;
                return (
                  <td
                    key={key}
                    className="border p-0"
                    style={{
                      borderColor: "var(--matrix-line)",
                      background: `var(--seq-${step})`,
                    }}
                  >
                    <button
                      type="button"
                      onMouseEnter={() => setActive(key)}
                      onMouseLeave={() => setActive(null)}
                      onFocus={() => setActive(key)}
                      onBlur={() => setActive(null)}
                      aria-describedby={isActive ? tooltipId : undefined}
                      className="flex h-[4.5rem] w-full flex-col items-center justify-center outline-2 outline-offset-[-2px] outline-transparent focus-visible:outline-neutral-700 dark:focus-visible:outline-neutral-200"
                      style={{ color: `var(--seq-ink-${step})` }}
                    >
                      <span className="text-xl font-bold leading-none tabular-nums">
                        {round(cell.total)}
                      </span>
                      {/*
                        Full ink, no opacity: at 75% this measured 3.79:1 on the
                        step-4 fill. The percentage is a value, not a footnote.
                      */}
                      <span className="mt-1.5 text-xs font-medium leading-none tabular-nums">
                        {(share * 100).toFixed(0)}%
                      </span>
                    </button>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>

      {/* Reserved height, so hovering a cell does not shift the layout. */}
      <div
        id={tooltipId}
        role="status"
        className="mt-2.5 min-h-[2.25rem] text-xs leading-snug"
      >
        {active ? (
          <GoldBreakdown cell={grid[active]} seeds={seeds} />
        ) : (
          <span className="text-neutral-500 dark:text-neutral-400">
            Hover a cell for the stable / converter split
          </span>
        )}
      </div>
    </div>
  );
}

function GoldBreakdown({ cell, seeds }: { cell: AggGrid[GridKey]; seeds: number }) {
  const total = cell.stable + cell.converter;
  return (
    <span className="flex flex-wrap items-center gap-x-3 gap-y-0.5 text-neutral-600 dark:text-neutral-400">
      <span className="whitespace-nowrap">
        <strong className="tabular-nums">{round(cell.stable)}</strong> stable
      </span>
      <span className="whitespace-nowrap">
        <strong className="tabular-nums">{round(cell.converter)}</strong> converter
      </span>
      {total > 0 && (
        <span className="whitespace-nowrap text-neutral-500 dark:text-neutral-400">
          {((cell.converter / total) * 100).toFixed(0)}% converters
        </span>
      )}
      {seeds > 1 && (
        <span className="whitespace-nowrap text-neutral-500 dark:text-neutral-400">
          {cell.range[0]}–{cell.range[1]} across {seeds} seeds
        </span>
      )}
    </span>
  );
}

/** Shared key for the shading, shown once above a row of grids. */
export function ConfidenceGridLegend() {
  return (
    <div className="viz-root flex flex-wrap items-center gap-2 text-xs font-medium text-neutral-600 dark:text-neutral-400">
      <span className="uppercase tracking-wide">Relative to each stage&rsquo;s busiest cell</span>
      <span className="flex items-center gap-1">
        <span>low</span>
        {([1, 2, 3, 4, 5] as const).map((step) => (
          <span
            key={step}
            aria-hidden
            className="inline-block h-3 w-5 border"
            style={{
              background: `var(--seq-${step})`,
              borderColor: "var(--matrix-line)",
            }}
          />
        ))}
        <span>high</span>
      </span>
    </div>
  );
}
