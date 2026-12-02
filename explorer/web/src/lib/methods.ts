/**
 * The three experiments, and what each one was for.
 *
 * These are not a ranking. The seeds exist to show how much a result moves when
 * only the random seed changes; the three methods are three separate things
 * that were tried, described rather than scored against each other.
 */
export const METHODS = ["baseline", "corrected", "calibrated"] as const;

export type MethodName = (typeof METHODS)[number];

export type MethodCopy = {
  name: MethodName;
  title: string;
  blurb: string;
  note?: string;
};

export const METHOD_COPY: Record<MethodName, MethodCopy> = {
  baseline: {
    name: "baseline",
    title: "Baseline",
    blurb:
      "The five models trained as-is on a fixed 50/50 train/test split, with no adjustment for the uneven class sizes. Everything else is measured against this.",
    note: "One run at this split — the baseline's other two runs vary the split (60/40, 70/30) rather than the seed, so there is no seed spread to show here.",
  },
  corrected: {
    name: "corrected",
    title: "Corrected",
    blurb:
      "The same models with the class imbalance removed. The test set runs 247 stable subjects to 141 converters — roughly 64/36 — so a model can score respectably by leaning toward “stable” without having learned much about conversion.",
  },
  calibrated: {
    name: "calibrated",
    title: "Calibrated",
    blurb:
      "Platt scaling applied to the predicted probabilities. The hierarchy hands a subject on when a model is underconfident, so every routing decision rests on the confidence number meaning what it says: a model reporting 90% confidence should be right about 90% of the time. Calibration is what makes that assumption checkable.",
  },
};

export function isMethod(value: string | undefined): value is MethodName {
  return (METHODS as readonly string[]).includes(value ?? "");
}
