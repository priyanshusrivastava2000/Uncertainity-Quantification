/**
 * ROC curves, derived from `predictions` rather than read from a table.
 *
 * `roc_all_models.csv` exists for only one of the fifteen variants, so a screen
 * built on stored curve points would be empty fourteen times out of fifteen.
 * Every variant does have per-subject `p_converter` and `y`, which is all a
 * curve needs — so curves are derived here, in the same spirit as PLAN.md §4.1.
 *
 * The derivation is checked against `models.roc_auc`, which the pipeline
 * computed independently with scikit-learn, for every experiment (see
 * `roc.test.ts` and the `aucMatchesStored` flag on the procedure's output).
 */

export type ScoredSubject = { p: number; y: number };

export type CurvePoint = { fpr: number; tpr: number; threshold: number };

export type Curve = {
  points: CurvePoint[];
  auc: number;
  positives: number;
  negatives: number;
};

/**
 * Sweep every distinct score as a threshold, highest first.
 *
 * Tied scores must be collapsed into a single point: a threshold cannot
 * separate two subjects with the same score, and emitting one point per subject
 * would draw a staircase through territory the classifier cannot actually
 * reach.
 */
export function rocCurve(subjects: readonly ScoredSubject[]): Curve {
  const positives = subjects.reduce((n, s) => n + (s.y === 1 ? 1 : 0), 0);
  const negatives = subjects.length - positives;

  if (positives === 0 || negatives === 0) {
    // A curve needs both classes present; with one class TPR or FPR is undefined.
    return { points: [], auc: Number.NaN, positives, negatives };
  }

  const sorted = [...subjects].sort((a, b) => b.p - a.p);
  const points: CurvePoint[] = [{ fpr: 0, tpr: 0, threshold: Number.POSITIVE_INFINITY }];

  let tp = 0;
  let fp = 0;
  for (let i = 0; i < sorted.length; i += 1) {
    if (sorted[i].y === 1) tp += 1;
    else fp += 1;

    const isLastOfTiedRun = i === sorted.length - 1 || sorted[i + 1].p !== sorted[i].p;
    if (isLastOfTiedRun) {
      points.push({ fpr: fp / negatives, tpr: tp / positives, threshold: sorted[i].p });
    }
  }

  return { points, auc: trapezoidAuc(points), positives, negatives };
}

/** Area under a curve given as ascending-FPR points. */
export function trapezoidAuc(points: readonly CurvePoint[]): number {
  let area = 0;
  for (let i = 1; i < points.length; i += 1) {
    const dx = points[i].fpr - points[i - 1].fpr;
    area += (dx * (points[i].tpr + points[i - 1].tpr)) / 2;
  }
  return area;
}

/**
 * Thin a curve for rendering without moving it.
 *
 * Drops points that lie on the straight line between their neighbours (within
 * `epsilon`), which is what makes a 388-point curve cheap to send to the
 * browser. Endpoints are always kept.
 */
export function simplifyCurve(points: readonly CurvePoint[], epsilon = 1e-4): CurvePoint[] {
  if (points.length <= 2) return [...points];

  const kept: CurvePoint[] = [points[0]];
  for (let i = 1; i < points.length - 1; i += 1) {
    const a = kept[kept.length - 1];
    const b = points[i];
    const c = points[i + 1];
    const dx = c.fpr - a.fpr;
    const dy = c.tpr - a.tpr;
    const span = Math.hypot(dx, dy);
    // Perpendicular distance from b to the segment a->c.
    const deviation =
      span === 0
        ? Math.hypot(b.fpr - a.fpr, b.tpr - a.tpr)
        : Math.abs(dy * (b.fpr - a.fpr) - dx * (b.tpr - a.tpr)) / span;
    if (deviation > epsilon) kept.push(b);
  }
  kept.push(points[points.length - 1]);
  return kept;
}
