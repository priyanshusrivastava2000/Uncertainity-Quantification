/**
 * The ROC derivation (PLAN.md §8.1).
 *
 * These run on synthetic data only — CI has no access to outputs/ and the
 * database is gitignored (explorer/CLAUDE.md). The check against the real
 * fifteen variants lives in the loader's verification gate and in the
 * `aucMatchesStored` flag the procedure returns at runtime.
 */
import { describe, expect, it } from "vitest";

import { rocCurve, simplifyCurve, trapezoidAuc, type ScoredSubject } from "./roc";

/** Perfect separation: every positive scores above every negative. */
const PERFECT: ScoredSubject[] = [
  { p: 0.9, y: 1 },
  { p: 0.8, y: 1 },
  { p: 0.2, y: 0 },
  { p: 0.1, y: 0 },
];

describe("rocCurve", () => {
  it("gives AUC 1 for perfect separation", () => {
    expect(rocCurve(PERFECT).auc).toBeCloseTo(1, 10);
  });

  it("gives AUC 0 when the scores are exactly inverted", () => {
    const inverted = PERFECT.map((s) => ({ ...s, y: s.y === 1 ? 0 : 1 }));
    expect(rocCurve(inverted).auc).toBeCloseTo(0, 10);
  });

  it("gives AUC 0.5 when every score is tied", () => {
    const tied: ScoredSubject[] = [
      { p: 0.5, y: 1 },
      { p: 0.5, y: 0 },
      { p: 0.5, y: 1 },
      { p: 0.5, y: 0 },
    ];
    expect(rocCurve(tied).auc).toBeCloseTo(0.5, 10);
  });

  it("collapses tied scores into one point", () => {
    // Four subjects, two distinct scores -> origin plus two points, not five.
    const tied: ScoredSubject[] = [
      { p: 0.8, y: 1 },
      { p: 0.8, y: 0 },
      { p: 0.3, y: 1 },
      { p: 0.3, y: 0 },
    ];
    expect(rocCurve(tied).points).toHaveLength(3);
  });

  it("starts at the origin and ends at (1, 1)", () => {
    const { points } = rocCurve(PERFECT);
    expect(points[0]).toEqual({ fpr: 0, tpr: 0, threshold: Number.POSITIVE_INFINITY });
    expect(points[points.length - 1].fpr).toBeCloseTo(1, 10);
    expect(points[points.length - 1].tpr).toBeCloseTo(1, 10);
  });

  it("counts positives and negatives", () => {
    const curve = rocCurve(PERFECT);
    expect(curve.positives).toBe(2);
    expect(curve.negatives).toBe(2);
  });

  it("returns NaN rather than a curve when one class is missing", () => {
    const oneClass: ScoredSubject[] = [
      { p: 0.9, y: 1 },
      { p: 0.4, y: 1 },
    ];
    const curve = rocCurve(oneClass);
    expect(curve.points).toHaveLength(0);
    expect(Number.isNaN(curve.auc)).toBe(true);
  });

  it("matches the rank-sum (Mann-Whitney) AUC on random data", () => {
    // An independent formula for the same quantity: the probability that a
    // random positive outranks a random negative, ties counting a half.
    let seed = 42;
    const rand = () => {
      seed = (seed * 1103515245 + 12345) % 2 ** 31;
      return seed / 2 ** 31;
    };
    const subjects: ScoredSubject[] = Array.from({ length: 200 }, () => {
      const y = rand() > 0.6 ? 1 : 0;
      // Positives drawn a little higher, so the AUC is not trivially 0.5.
      return { p: Math.min(1, rand() * 0.8 + (y === 1 ? 0.2 : 0)), y };
    });

    const positives = subjects.filter((s) => s.y === 1);
    const negatives = subjects.filter((s) => s.y === 0);
    let wins = 0;
    for (const pos of positives) {
      for (const neg of negatives) {
        if (pos.p > neg.p) wins += 1;
        else if (pos.p === neg.p) wins += 0.5;
      }
    }
    const rankSumAuc = wins / (positives.length * negatives.length);

    expect(rocCurve(subjects).auc).toBeCloseTo(rankSumAuc, 10);
  });
});

describe("simplifyCurve", () => {
  it("keeps a curve's AUC unchanged", () => {
    let seed = 7;
    const rand = () => {
      seed = (seed * 1103515245 + 12345) % 2 ** 31;
      return seed / 2 ** 31;
    };
    const subjects: ScoredSubject[] = Array.from({ length: 400 }, () => {
      const y = rand() > 0.5 ? 1 : 0;
      return { p: Math.min(1, rand() * 0.7 + (y === 1 ? 0.3 : 0)), y };
    });

    const { points, auc } = rocCurve(subjects);
    const simplified = simplifyCurve(points);

    expect(simplified.length).toBeLessThan(points.length);
    expect(trapezoidAuc(simplified)).toBeCloseTo(auc, 3);
  });

  it("always keeps both endpoints", () => {
    const { points } = rocCurve(PERFECT);
    const simplified = simplifyCurve(points);
    expect(simplified[0]).toEqual(points[0]);
    expect(simplified[simplified.length - 1]).toEqual(points[points.length - 1]);
  });

  it("leaves a two-point curve alone", () => {
    const points = [
      { fpr: 0, tpr: 0, threshold: Infinity },
      { fpr: 1, tpr: 1, threshold: 0 },
    ];
    expect(simplifyCurve(points)).toEqual(points);
  });
});
