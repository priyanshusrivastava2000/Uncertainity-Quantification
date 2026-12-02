/**
 * The confidence grids and the tests-saved figure.
 *
 * Both are derived from prediction rows rather than read from
 * `confidence_grids.csv`, which exists in only 3 of the 15 variants (the
 * 50/50 seed-2026 runs). Deriving them gets every variant, and the derivation
 * reproduces that CSV cell for cell where it does exist.
 */
import { HIERARCHY_CHAINS, type HierarchyName } from "@/lib/models";

export type PredictionRow = {
  rid: number;
  model: string;
  band: string | null;
  correct: number | null;
  gold: string | null;
};

/** A cell of the 2x2, with the gold breakdown the hover reveals. */
export type Cell = { total: number; stable: number; converter: number };

export type Grid = {
  confidentCorrect: Cell;
  confidentIncorrect: Cell;
  underconfidentCorrect: Cell;
  underconfidentIncorrect: Cell;
};

export type Stage = {
  hop: number;
  model: string;
  /** Subjects still undecided when this stage is reached. */
  incomingN: number;
  grid: Grid;
};

const emptyCell = (): Cell => ({ total: 0, stable: 0, converter: 0 });

const emptyGrid = (): Grid => ({
  confidentCorrect: emptyCell(),
  confidentIncorrect: emptyCell(),
  underconfidentCorrect: emptyCell(),
  underconfidentIncorrect: emptyCell(),
});

export const GRID_KEYS = [
  "confidentCorrect",
  "confidentIncorrect",
  "underconfidentCorrect",
  "underconfidentIncorrect",
] as const;

export type GridKey = (typeof GRID_KEYS)[number];

function add(cell: Cell, gold: string | null) {
  cell.total += 1;
  if (gold === "stable") cell.stable += 1;
  else if (gold === "converter") cell.converter += 1;
}

/** The 2x2 for one model over a given set of subjects. */
export function gridFor(rows: readonly PredictionRow[]): Grid {
  const grid = emptyGrid();
  for (const row of rows) {
    const confident = row.band === "confident";
    const correct = row.correct === 1;
    const key: GridKey = confident
      ? correct
        ? "confidentCorrect"
        : "confidentIncorrect"
      : correct
        ? "underconfidentCorrect"
        : "underconfidentIncorrect";
    add(grid[key], row.gold);
  }
  return grid;
}

/**
 * The per-stage grids for one chain.
 *
 * A subject the stage's model is confident about is decided there; an
 * underconfident one is handed on. So the incoming set at hop k is exactly the
 * subjects underconfident at every earlier hop — the same rule the loader's
 * verification gate uses, and the rule that makes `incomingN` fall
 * 388 -> 220 -> 117.
 */
export function hierarchyStages(
  rows: readonly PredictionRow[],
  hierarchy: HierarchyName,
): Stage[] {
  const chain = HIERARCHY_CHAINS[hierarchy];
  const byModel = new Map<string, PredictionRow[]>();
  for (const row of rows) {
    const list = byModel.get(row.model) ?? [];
    list.push(row);
    byModel.set(row.model, list);
  }

  let incoming: Set<number> | null = null; // null = everyone, at hop 1
  const stages: Stage[] = [];

  chain.forEach((model, index) => {
    const all = byModel.get(model) ?? [];
    const here = incoming === null ? all : all.filter((r) => incoming!.has(r.rid));
    stages.push({
      hop: index + 1,
      model,
      incomingN: here.length,
      grid: gridFor(here),
    });
    incoming = new Set(here.filter((r) => r.band !== "confident").map((r) => r.rid));
  });

  return stages;
}

export type TestsSaved = {
  saved: number;
  max: number;
  /** Subjects decided at each hop, hop 1 first. */
  decidedAtHop: number[];
  neverConfident: number;
};

/**
 * How many downstream tests the chain avoided.
 *
 * A subject decided at hop 1 of a three-stage chain skips the two tests behind
 * it; one decided at hop 2 skips one; hop 3 and never-confident skip nothing.
 * The ceiling is every subject being decided at hop 1.
 *
 * This counts a confidently *wrong* decision as saving tests too — it does
 * save them, at the cost of a wrong answer — so it is always reported beside
 * the confidently-incorrect count rather than alone.
 */
export function testsSaved(stages: readonly Stage[], subjects: number): TestsSaved {
  const decidedAtHop = stages.map(
    (s) => s.grid.confidentCorrect.total + s.grid.confidentIncorrect.total,
  );
  const skippableTests = stages.length - 1;

  let saved = 0;
  stages.forEach((stage, index) => {
    saved += decidedAtHop[index] * (stages.length - stage.hop);
  });

  return {
    saved,
    max: subjects * skippableTests,
    decidedAtHop,
    neverConfident: subjects - decidedAtHop.reduce((a, b) => a + b, 0),
  };
}

/** Mean plus the range, for a figure that exists once per seed. */
export type Spread = { mean: number; min: number; max: number; n: number };

export function spread(values: readonly number[]): Spread {
  if (values.length === 0) return { mean: Number.NaN, min: Number.NaN, max: Number.NaN, n: 0 };
  return {
    mean: values.reduce((a, b) => a + b, 0) / values.length,
    min: Math.min(...values),
    max: Math.max(...values),
    n: values.length,
  };
}

/** Average a set of grids cell by cell, keeping the per-cell range. */
export type AggCell = Cell & { range: [number, number] };
export type AggGrid = Record<GridKey, AggCell>;

export function averageGrids(grids: readonly Grid[]): AggGrid {
  const out = {} as AggGrid;
  for (const key of GRID_KEYS) {
    const totals = grids.map((g) => g[key].total);
    out[key] = {
      total: totals.reduce((a, b) => a + b, 0) / grids.length,
      stable: grids.reduce((a, g) => a + g[key].stable, 0) / grids.length,
      converter: grids.reduce((a, g) => a + g[key].converter, 0) / grids.length,
      range: [Math.min(...totals), Math.max(...totals)],
    };
  }
  return out;
}
