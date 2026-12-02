from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from ..io import write_csv
from ..paths import ROBUSTNESS_DIR, require
from .s10_modality_handoff import name
from .s14_fixed_split import split_paths
from .s15_fixed_split_hops import HIERARCHIES

# Two checks on the hand-off hierarchies, from the saved test predictions of several
# prior-corrected splits (stage 14 --prior-correct, then stage 15), with no retraining.
#  1. Partitions: the same counts on every split, then mean / SD / range across them,
#     so no number rests on one draw of train and test.
#  2. Cuts: the decision threshold t and the confident / underconfident boundary moved
#     a little either side. A patient is confident when |P - t| >= h, i.e. outside the
#     band (t - h, t + h); the defaults t = 0.5, h = 0.2 are the 0.3 / 0.7 band of
#     stages 14-16 (confidence max(P, 1-P) >= 0.70). Patients no hop is confident about
#     are left undecided (the reject option), not forced to a call.
# Each split is one variant - prior-corrected only, or Platt-calibrated (stage 14
# --calibrate sigmoid) and then corrected - and every table is kept per variant.

SEEDS = range(2026, 2032)


def run_dir(prefix: str, seed: int) -> str:
    return prefix if seed == SEEDS[0] else f"{prefix}_seed{seed}"


RUNS = [run_dir(prefix, s) for prefix in ("13_fixed_split_corrected",
                                          "13_fixed_split_calibrated") for s in SEEDS]
THRESHOLDS = (0.45, 0.50, 0.55)
HALF_WIDTHS = (0.15, 0.20, 0.25)
DEFAULT = (0.50, 0.20)
FULL = "mmse_mri_csf"
SYSTEMS = {**{f"{s.split()[0]} hierarchy": c for s, c in HIERARCHIES.items()},
           f"{name(FULL)} alone": [FULL]}
# counts that are compared across splits and settings
COUNTS = ["confident_correct", "confident_incorrect", "undecided", "TP", "TN", "FP", "FN",
          "mri_used", "csf_used"]
CALIBRATION = ["brier", "log_loss", "calibration_slope", "calibration_intercept"]
# Table-1 cells: what each hop / classifier did with the patients it saw. TP / FP / TN /
# FN split the CONFIDENT calls by true outcome (TP + TN = confident correct, FP + FN =
# confident incorrect); the underconfident patients are handed on, not called.
CELLS = ["patients_in", "confident_correct", "confident_incorrect",
         "underconfident_correct", "underconfident_incorrect", "TP", "FP", "TN", "FN"]
GROUPS = {"confident, correct": "confident_correct",
          "confident, incorrect": "confident_incorrect",
          "underconfident, correct": "underconfident_correct",
          "underconfident, incorrect": "underconfident_incorrect"}
# (outcome of the call, true label) of each confident cell
CONFUSION = {"TP": ("correct", "converter"), "FP": ("incorrect", "stable"),
             "TN": ("correct", "stable"), "FN": ("incorrect", "converter")}


def hop_cells(run, variant: str, seed: int) -> list:
    """Stage 15's per-hop counts for both hierarchies: summed over the true label, and
    the confident calls split by it."""
    rows = []
    for sheet in HIERARCHIES:
        saved = pd.read_csv(run.root / f"hierarchy_{sheet.split()[0].lower()}_counts.csv")
        for hop, block in saved.groupby("hop", sort=True):
            n = block.groupby("group")["n"].sum()
            by_gold = block.set_index(["group", "gold"])["n"]
            rows.append({"variant": variant, "seed": seed, "hierarchy": sheet,
                         "hop": hop, "model": block["model"].iloc[0],
                         "patients_in": int(block["incoming_n"].iloc[0]),
                         **{column: int(n[group]) for group, column in GROUPS.items()},
                         **{cell: int(by_gold[(f"confident, {outcome}", gold)])
                            for cell, (outcome, gold) in CONFUSION.items()}})
    return rows


def classifier_cells(run, variant: str, seed: int) -> list:
    """Stage 14's counts for each classifier on the whole test half."""
    saved = pd.read_csv(run.counts_csv)
    n = saved.groupby(["model", "band", "outcome"], sort=False)["n"].sum()
    by_gold = saved.set_index(["model", "band", "outcome", "gold"])["n"]
    return [{"variant": variant, "seed": seed, "model": model,
             "patients_in": int(n[model].sum()),
             **{f"{band}_{outcome}": int(n[(model, band, outcome)])
                for band in ("confident", "underconfident")
                for outcome in ("correct", "incorrect")},
             **{cell: int(by_gold[(model, "confident", outcome, gold)])
                for cell, (outcome, gold) in CONFUSION.items()}}
            for model in saved["model"].unique()]


def route(preds: pd.DataFrame, chain: list, t: float, h: float) -> dict:
    """Follow one hierarchy: each hop keeps the patients it is confident about and hands
    the rest on. Returns the counts of COUNTS plus each hop's own kept / handed-on split."""
    y = preds["y"].to_numpy() == 1
    open_ = np.ones(len(preds), dtype=bool)
    called = np.zeros(len(preds), dtype=bool)
    pred = np.zeros(len(preds), dtype=bool)
    out, arrivals = {}, []
    for hop, key in enumerate(chain, start=1):
        p = preds[f"{key}_p_converter"].to_numpy()
        arrivals.append(int(open_.sum()))
        # the tolerance keeps |P - 0.5| >= 0.2 identical to max(P, 1-P) >= 0.7
        take = open_ & (np.abs(p - t) >= h - 1e-9)
        pred[take] = p[take] >= t
        right = take & (pred == y)
        out[f"hop{hop}_in"] = arrivals[-1]
        out[f"hop{hop}_confident_correct"] = int(right.sum())
        out[f"hop{hop}_confident_incorrect"] = int((take & ~right).sum())
        called |= take
        open_ &= ~take
    out.update({
        "confident_correct": int((called & (pred == y)).sum()),
        "confident_incorrect": int((called & (pred != y)).sum()),
        "undecided": int(open_.sum()),
        "TP": int((called & pred & y).sum()),
        "TN": int((called & ~pred & ~y).sum()),
        "FP": int((called & pred & ~y).sum()),
        "FN": int((called & ~pred & y).sum()),
        # a model that uses a modality needs it for every patient who reaches it
        "mri_used": next((n for k, n in zip(chain, arrivals) if "mri" in k), 0),
        "csf_used": next((n for k, n in zip(chain, arrivals) if "csf" in k), 0),
    })
    return out


def check_stage15(run_dir, chain, sheet, counts):
    """At the default cuts the routing must reproduce stage 15's hop counts."""
    saved = pd.read_csv(run_dir / f"hierarchy_{sheet.split()[0].lower()}_counts.csv")
    for hop in range(1, len(chain) + 1):
        block = saved[saved["hop"] == hop]
        n = block.groupby("group")["n"].sum()
        assert int(block["incoming_n"].iloc[0]) == counts[f"hop{hop}_in"], (run_dir, hop)
        assert int(n["confident, correct"]) == counts[f"hop{hop}_confident_correct"]
        assert int(n["confident, incorrect"]) == counts[f"hop{hop}_confident_incorrect"]


def summarise(frame: pd.DataFrame, by: list, columns: list, digits: int = 2) -> pd.DataFrame:
    """Mean, SD, min and max of each column across splits, one row per group."""
    stats = frame.groupby(by, sort=False)[columns].agg(["mean", "std", "min", "max"])
    stats.columns = [f"{c}_{s}" for c, s in stats.columns]
    return stats.round(digits).reset_index()


def show(stats: pd.DataFrame, by: list, columns: list, digits: int = 1) -> pd.DataFrame:
    """'mean ± SD [min-max]' strings, for printing."""
    rows = stats[by].copy()
    for c in columns:
        rows[c] = [f"{m:.{digits}f} ± {s:.{digits}f} [{lo:g} to {hi:g}]" for m, s, lo, hi in
                   stats[[f"{c}_mean", f"{c}_std", f"{c}_min", f"{c}_max"]].to_numpy()]
    return rows


def variant_of(results: pd.DataFrame) -> str:
    method = (results["calibration"].iloc[0] if "calibration" in results else "none")
    return "corrected" if method == "none" else f"{method}-calibrated + corrected"


def main(argv: list | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="s17_robustness",
        description="The hand-off hierarchies across several prior-corrected splits "
                    "(mean / SD / range), and with the decision threshold and the "
                    "confident band moved either side of their defaults, per variant "
                    "(prior-corrected, or calibrated then corrected).",
    )
    parser.add_argument("--runs", nargs="+", default=RUNS,
                        help="split directories from stage 14 --prior-correct + stage 15")
    args = parser.parse_args(argv)
    runs = [split_paths(r) for r in args.runs]
    require(*[p for r in runs for p in (r.predictions_csv, r.results_csv, r.split_csv)])

    rows, aucs, calibration, hops, classifiers = [], [], [], [], []
    for run in runs:
        seed = int(pd.read_csv(run.split_csv)["seed"].iloc[0])
        preds = pd.read_csv(run.predictions_csv)
        results = pd.read_csv(run.results_csv)
        assert (results["prior_shift"] > 0).all(), f"{run.root.name} is not prior-corrected"
        variant = variant_of(results)
        aucs += [{"variant": variant, "seed": seed, "model": m, "roc_auc": a}
                 for m, a in zip(results["model"], results["roc_auc"])]
        if run.calibration_csv.exists():
            calibration.append(pd.read_csv(run.calibration_csv).assign(seed=seed))
        hops += hop_cells(run, variant, seed)
        classifiers += classifier_cells(run, variant, seed)
        for t in THRESHOLDS:
            for h in HALF_WIDTHS:
                for system, chain in SYSTEMS.items():
                    counts = route(preds, chain, t, h)
                    if (t, h) == DEFAULT and system.endswith("hierarchy"):
                        check_stage15(run.root, chain, system, counts)
                    rows.append({"variant": variant, "seed": seed, "threshold": t,
                                 "half_width": h, "band": f"{t - h:.2f}-{t + h:.2f}",
                                 "system": system, "test_n": len(preds), **counts})
    per_run = pd.DataFrame(rows)

    # each hierarchy against the full model on the same split, variant and cuts (paired)
    key = ["variant", "seed", "threshold", "half_width"]
    full = per_run[per_run["system"] == f"{name(FULL)} alone"].set_index(key)[COUNTS]
    deltas = []
    for system in [s for s in SYSTEMS if s.endswith("hierarchy")]:
        own = per_run[per_run["system"] == system].set_index(key)[COUNTS]
        diff = (own - full).reset_index()
        diff.insert(len(key), "system", f"{system} - full model")
        deltas.append(diff)
    deltas = pd.concat(deltas, ignore_index=True)

    by = ["variant", "threshold", "half_width", "system"]
    summary = pd.concat([summarise(per_run, by, COUNTS), summarise(deltas, by, COUNTS)],
                        ignore_index=True)
    auc = summarise(pd.DataFrame(aucs), ["variant", "model"], ["roc_auc"], digits=4)

    seeds = sorted(int(s) for s in per_run["seed"].unique())
    print("=" * 92)
    print(f"ROBUSTNESS  -  {len(runs)} runs: variants {list(per_run['variant'].unique())}, "
          f"seeds {seeds}, test n={per_run['test_n'].iloc[0]} each")
    print("=" * 92)
    print("\n  AUC across splits (mean ± SD [min-max]):")
    print(show(auc, ["variant", "model"], ["roc_auc"], digits=3).to_string(index=False))

    if calibration:
        calibration = pd.concat(calibration, ignore_index=True)
        cal_summary = summarise(calibration, ["model", "probabilities"], CALIBRATION, 4)
        print("\n  Calibration on the test half, before any prior shift "
              "(mean ± SD [min-max] over splits):")
        print(show(cal_summary, ["model", "probabilities"], CALIBRATION, digits=3)
              .to_string(index=False))

    hops, classifiers = pd.DataFrame(hops), pd.DataFrame(classifiers)
    hop_summary = summarise(hops, ["variant", "hierarchy", "hop", "model"], CELLS)
    classifier_summary = summarise(classifiers, ["variant", "model"], CELLS)
    print("\n  Each classifier on the whole test half (mean ± SD [min-max]):")
    print(show(classifier_summary, ["variant", "model"], CELLS).to_string(index=False))
    print("\n  Each hop of the hierarchies; underconfident patients are handed on "
          "(mean ± SD [min-max]):")
    print(show(hop_summary, ["variant", "hierarchy", "hop", "model"], CELLS)
          .to_string(index=False))

    at_default = summary[(summary["threshold"] == DEFAULT[0])
                         & (summary["half_width"] == DEFAULT[1])]
    print(f"\n  Default cuts (threshold {DEFAULT[0]}, band "
          f"{DEFAULT[0] - DEFAULT[1]:.1f}-{DEFAULT[0] + DEFAULT[1]:.1f}), "
          "counts per split, mean ± SD [min-max]:")
    print(show(at_default, ["variant", "system"], COUNTS).to_string(index=False))

    print("\n  Moving the cuts (mean over splits):")
    sweep = summary[[c for c in summary.columns if c in by or c.endswith("_mean")]]
    sweep.columns = [c.removesuffix("_mean") for c in sweep.columns]
    for (variant, system), block in sweep.groupby(["variant", "system"], sort=False):
        print(f"\n    {variant}: {system}")
        print(block.drop(columns=["variant", "system"]).to_string(index=False))

    out = ROBUSTNESS_DIR
    written = {"per_split_counts.csv": per_run, "per_split_vs_full_model.csv": deltas,
               "summary.csv": summary, "auc_summary.csv": auc,
               "hop_counts_per_split.csv": hops, "hop_counts_summary.csv": hop_summary,
               "classifier_counts_per_split.csv": classifiers,
               "classifier_counts_summary.csv": classifier_summary}
    if len(calibration):
        written["calibration_per_split.csv"] = calibration
        written["calibration_summary.csv"] = cal_summary
    for file, frame in written.items():
        write_csv(frame, out / file)
    print(f"\n  written to {out}:")
    for file in written:
        print(f"    {file}")


if __name__ == "__main__":
    main()
