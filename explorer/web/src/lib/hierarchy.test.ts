/**
 * Confidence grids and tests saved.
 *
 * Synthetic data only — CI has no access to outputs/ and the database is
 * gitignored (explorer/CLAUDE.md). The real cross-check is that this same
 * derivation reproduces the pipeline's own confidence_grids.csv cell for cell;
 * the shape of that check is encoded in `reproduces the published grid shape`.
 */
import { describe, expect, it } from "vitest";

import {
  averageGrids,
  gridFor,
  hierarchyStages,
  spread,
  testsSaved,
  type PredictionRow,
} from "./hierarchy";
import { HIERARCHY_CHAINS } from "./models";

/** Build a subject's row for one model. Synthetic RIDs, 9000-series. */
function row(
  rid: number,
  model: string,
  band: "confident" | "underconfident",
  correct: 0 | 1,
  gold: "stable" | "converter",
): PredictionRow {
  return { rid, model, band, correct, gold };
}

/**
 * Four subjects through the modality chain:
 *  9001 confident+correct at MMSE          -> decided hop 1
 *  9002 confident+incorrect at MMSE        -> decided hop 1 (wrongly)
 *  9003 underconfident at MMSE, confident at MRI -> decided hop 2
 *  9004 underconfident everywhere          -> never decided
 */
function chainFixture(): PredictionRow[] {
  return [
    row(9001, "MMSE", "confident", 1, "stable"),
    row(9002, "MMSE", "confident", 0, "converter"),
    row(9003, "MMSE", "underconfident", 1, "stable"),
    row(9004, "MMSE", "underconfident", 0, "converter"),

    row(9001, "MRI", "confident", 1, "stable"),
    row(9002, "MRI", "confident", 1, "converter"),
    row(9003, "MRI", "confident", 0, "stable"),
    row(9004, "MRI", "underconfident", 1, "converter"),

    row(9001, "CSF", "confident", 1, "stable"),
    row(9002, "CSF", "confident", 1, "converter"),
    row(9003, "CSF", "confident", 1, "stable"),
    row(9004, "CSF", "underconfident", 0, "converter"),
  ];
}

describe("gridFor", () => {
  it("sorts rows into the four cells", () => {
    const grid = gridFor(chainFixture().filter((r) => r.model === "MMSE"));
    expect(grid.confidentCorrect.total).toBe(1);
    expect(grid.confidentIncorrect.total).toBe(1);
    expect(grid.underconfidentCorrect.total).toBe(1);
    expect(grid.underconfidentIncorrect.total).toBe(1);
  });

  it("splits each cell by gold, and the split sums to the total", () => {
    const grid = gridFor(chainFixture().filter((r) => r.model === "MMSE"));
    expect(grid.confidentCorrect.stable).toBe(1);
    expect(grid.confidentCorrect.converter).toBe(0);
    expect(grid.confidentIncorrect.converter).toBe(1);
    for (const cell of Object.values(grid)) {
      expect(cell.stable + cell.converter).toBe(cell.total);
    }
  });
});

describe("hierarchyStages", () => {
  it("restricts each hop to the subjects handed on to it", () => {
    const stages = hierarchyStages(chainFixture(), "modality");
    // Everyone arrives at hop 1; the two MMSE-confident subjects leave.
    expect(stages.map((s) => s.incomingN)).toEqual([4, 2, 1]);
    expect(stages.map((s) => s.model)).toEqual([...HIERARCHY_CHAINS.modality]);
  });

  it("counts a subject at exactly one hop", () => {
    const stages = hierarchyStages(chainFixture(), "modality");
    const decided = stages.reduce(
      (n, s) => n + s.grid.confidentCorrect.total + s.grid.confidentIncorrect.total,
      0,
    );
    const never =
      stages[stages.length - 1].grid.underconfidentCorrect.total +
      stages[stages.length - 1].grid.underconfidentIncorrect.total;
    expect(decided + never).toBe(4);
  });

  it("does not let a hop see a subject an earlier hop decided", () => {
    const stages = hierarchyStages(chainFixture(), "modality");
    // 9002 was decided (wrongly) at hop 1, so MRI's confident-correct call on
    // it must not appear at hop 2.
    expect(stages[1].grid.confidentCorrect.total).toBe(0);
    expect(stages[1].grid.confidentIncorrect.total).toBe(1); // 9003 only
  });

  it("starts both chains at the same model, so hop 1 is identical", () => {
    const rows = [
      ...chainFixture(),
      row(9001, "MMSE+MRI", "confident", 1, "stable"),
      row(9002, "MMSE+MRI", "confident", 1, "converter"),
      row(9003, "MMSE+MRI", "underconfident", 1, "stable"),
      row(9004, "MMSE+MRI", "underconfident", 0, "converter"),
      row(9001, "MMSE+MRI+CSF", "confident", 1, "stable"),
      row(9002, "MMSE+MRI+CSF", "confident", 1, "converter"),
      row(9003, "MMSE+MRI+CSF", "confident", 1, "stable"),
      row(9004, "MMSE+MRI+CSF", "underconfident", 0, "converter"),
    ];
    const modality = hierarchyStages(rows, "modality");
    const fusion = hierarchyStages(rows, "fusion");
    expect(fusion[0].grid).toEqual(modality[0].grid);
  });

  it("reproduces the published grid shape: incoming falls by those decided", () => {
    // confidence_grids.csv records incoming 388 -> 220 -> 117 for the baseline
    // modality chain, i.e. each hop loses exactly the subjects it was confident
    // about. That invariant is what this asserts, at fixture scale.
    const stages = hierarchyStages(chainFixture(), "modality");
    for (let i = 1; i < stages.length; i += 1) {
      const decidedBefore =
        stages[i - 1].grid.confidentCorrect.total +
        stages[i - 1].grid.confidentIncorrect.total;
      expect(stages[i].incomingN).toBe(stages[i - 1].incomingN - decidedBefore);
    }
  });
});

describe("testsSaved", () => {
  it("credits 2 tests to a hop-1 decision and 1 to a hop-2 decision", () => {
    const stages = hierarchyStages(chainFixture(), "modality");
    const saved = testsSaved(stages, 4);
    // 2 decided at hop 1 (x2 tests each), 1 at hop 2 (x1), none at hop 3:
    // 9004 is underconfident at CSF as well, so it is never decided.
    expect(saved.decidedAtHop).toEqual([2, 1, 0]);
    expect(saved.saved).toBe(2 * 2 + 1 * 1);
    expect(saved.max).toBe(4 * 2);
    expect(saved.neverConfident).toBe(1);
  });

  it("counts a confidently wrong decision as saving tests", () => {
    // 9002 was decided wrongly at hop 1 and still skipped two tests. The metric
    // is deliberately blind to that, which is why the UI shows it beside the
    // confidently-wrong count.
    const stages = hierarchyStages(chainFixture(), "modality");
    expect(stages[0].grid.confidentIncorrect.total).toBe(1);
    expect(testsSaved(stages, 4).saved).toBe(5);
  });

  it("reaches the ceiling only when everything is decided at hop 1", () => {
    const allConfident: PredictionRow[] = [9001, 9002].flatMap((rid) =>
      HIERARCHY_CHAINS.modality.map((model) => row(rid, model, "confident", 1, "stable")),
    );
    const saved = testsSaved(hierarchyStages(allConfident, "modality"), 2);
    expect(saved.saved).toBe(saved.max);
    expect(saved.neverConfident).toBe(0);
  });

  it("saves nothing when no model is ever confident", () => {
    const noneConfident: PredictionRow[] = [9001, 9002].flatMap((rid) =>
      HIERARCHY_CHAINS.modality.map((model) =>
        row(rid, model, "underconfident", 1, "stable"),
      ),
    );
    const saved = testsSaved(hierarchyStages(noneConfident, "modality"), 2);
    expect(saved.saved).toBe(0);
    expect(saved.neverConfident).toBe(2);
  });
});

describe("spread", () => {
  it("reports mean, min and max", () => {
    expect(spread([0.7621, 0.8176, 0.7813])).toMatchObject({
      min: 0.7621,
      max: 0.8176,
      n: 3,
    });
    expect(spread([1, 2, 3]).mean).toBe(2);
  });

  it("handles a single seed, where the range is the value itself", () => {
    expect(spread([0.7813])).toEqual({ mean: 0.7813, min: 0.7813, max: 0.7813, n: 1 });
  });

  it("is NaN for no values rather than throwing", () => {
    expect(Number.isNaN(spread([]).mean)).toBe(true);
  });
});

describe("averageGrids", () => {
  it("averages each cell and keeps its range", () => {
    const a = gridFor([row(9001, "MMSE", "confident", 1, "stable")]);
    const b = gridFor([
      row(9001, "MMSE", "confident", 1, "stable"),
      row(9002, "MMSE", "confident", 1, "converter"),
      row(9003, "MMSE", "confident", 1, "stable"),
    ]);
    const avg = averageGrids([a, b]);
    expect(avg.confidentCorrect.total).toBe(2);
    expect(avg.confidentCorrect.range).toEqual([1, 3]);
  });

  it("leaves a single grid unchanged", () => {
    const only = gridFor(chainFixture().filter((r) => r.model === "MMSE"));
    const avg = averageGrids([only]);
    expect(avg.confidentCorrect.total).toBe(only.confidentCorrect.total);
    expect(avg.confidentCorrect.range).toEqual([1, 1]);
  });
});
