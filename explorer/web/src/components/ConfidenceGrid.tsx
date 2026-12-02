"use client";

/**
 * The 2x2 confidence grid: correct/incorrect x confident/underconfident.
 *
 * Cell shade carries magnitude as a share of the stage's incoming subjects —
 * one hue, light to dark, which is the honest sequential use. The row and
 * column headers carry the meaning, so nothing depends on colour alone.
 * Hovering or focusing a cell reveals the stable/converter split, which is
 * where the clinically interesting asymmetry lives.
 */
import { useId, useState } from "react";

import type { AggGrid, GridKey } from "@/lib/hierarchy";

type CellSpec = { key: GridKey; row: 0 | 1; col: 0 | 1 };

const CELLS: CellSpec[] = [
  { key: "confidentCorrect", row: 0, col: 0 },
  { key: "underconfidentCorrect", row: 0, col: 1 },
  { key: "confidentIncorrect", row: 1, col: 0 },
  { key: "underconfidentIncorrect", row: 1, col: 1 },
];

const ROWS = ["Correct", "Incorrect"] as const;
const COLS = ["Confident", "Underconfident"] as const;

/** Five steps, so a cell's shade is readable rather than a continuous smear. */
function shadeStep(share: number): 1 | 2 | 3 | 4 | 5 {
  if (share < 0.08) return 1;
  if (share < 0.2) return 2;
  if (share < 0.35) return 3;
  if (share < 0.55) return 4;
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

  return (
    <div className="relative">
      <div className="grid grid-cols-[auto_1fr_1fr] gap-px text-xs">
        <div />
        {COLS.map((col) => (
          <div
            key={col}
            className="pb-1 text-center text-[10px] font-medium uppercase tracking-wide text-neutral-500 dark:text-neutral-400"
          >
            {col}
          </div>
        ))}

        {ROWS.map((rowLabel, rowIndex) => (
          <Row
            key={rowLabel}
            label={rowLabel}
            rowIndex={rowIndex as 0 | 1}
            grid={grid}
            incoming={incoming}
            active={active}
            setActive={setActive}
            tooltipId={tooltipId}
          />
        ))}
      </div>

      {active && (
        <div
          id={tooltipId}
          role="tooltip"
          className="pointer-events-none absolute inset-x-0 -bottom-1 translate-y-full rounded-md border border-neutral-200 bg-white px-3 py-2 text-[11px] shadow-sm dark:border-neutral-800 dark:bg-neutral-900"
        >
          <GoldBreakdown cell={grid[active]} seeds={seeds} />
        </div>
      )}
    </div>
  );
}

function Row({
  label,
  rowIndex,
  grid,
  incoming,
  active,
  setActive,
  tooltipId,
}: {
  label: string;
  rowIndex: 0 | 1;
  grid: AggGrid;
  incoming: number;
  active: GridKey | null;
  setActive: (key: GridKey | null) => void;
  tooltipId: string;
}) {
  return (
    <>
      <div className="flex items-center pr-2 text-[10px] font-medium uppercase tracking-wide text-neutral-500 dark:text-neutral-400">
        {label}
      </div>
      {CELLS.filter((c) => c.row === rowIndex).map((cell) => {
        const value = grid[cell.key];
        const share = incoming > 0 ? value.total / incoming : 0;
        const step = shadeStep(share);
        return (
          <button
            key={cell.key}
            type="button"
            onMouseEnter={() => setActive(cell.key)}
            onMouseLeave={() => setActive(null)}
            onFocus={() => setActive(cell.key)}
            onBlur={() => setActive(null)}
            aria-describedby={active === cell.key ? tooltipId : undefined}
            className="flex flex-col items-center justify-center rounded-sm px-2 py-3 transition-[outline] outline-2 outline-offset-[-2px] outline-transparent hover:outline-neutral-400 focus-visible:outline-neutral-500"
            style={{
              background: `var(--seq-${step})`,
              color: `var(--seq-ink-${step})`,
            }}
          >
            <span className="text-base font-semibold tabular-nums">
              {round(value.total)}
            </span>
            <span className="text-[10px] tabular-nums opacity-70">
              {(share * 100).toFixed(0)}%
            </span>
          </button>
        );
      })}
    </>
  );
}

function GoldBreakdown({
  cell,
  seeds,
}: {
  cell: AggGrid[GridKey];
  seeds: number;
}) {
  const total = cell.stable + cell.converter;
  return (
    <span className="flex flex-wrap items-center gap-x-3 gap-y-1 text-neutral-600 dark:text-neutral-300">
      <span>
        <strong className="tabular-nums">{round(cell.stable)}</strong> stable
      </span>
      <span>
        <strong className="tabular-nums">{round(cell.converter)}</strong> converter
      </span>
      {total > 0 && (
        <span className="text-neutral-400 dark:text-neutral-500">
          {((cell.converter / total) * 100).toFixed(0)}% converters
        </span>
      )}
      {seeds > 1 && (
        <span className="text-neutral-400 dark:text-neutral-500">
          range {cell.range[0]}–{cell.range[1]} across {seeds} seeds
        </span>
      )}
    </span>
  );
}
