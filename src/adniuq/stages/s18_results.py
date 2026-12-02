from __future__ import annotations

import argparse
import shutil

import numpy as np
import pandas as pd

from ..figures import plot_probability_grid, plot_roc_grid
from ..io import write_text
from ..paths import RESULTS_DIR, ROBUSTNESS_DIR, require
from .s10_modality_handoff import name
from .s14_fixed_split import CHAIN, split_paths

# Everything the 50-50 analysis produced, in one place: a single workbook (one sheet per
# table) and the figures, under outputs/15_results. Nothing is refitted here. The tables
# come from stage 17 (six splits, seeds 2026-2031) and the figures from the seed-2026
# split's saved test predictions in three versions:
#   raw         stage 14, probabilities as fitted               (13_fixed_split)
#   corrected   stage 14 --prior-correct                        (13_fixed_split_corrected)
#   calibrated  stage 14 --calibrate sigmoid --prior-correct    (13_fixed_split_calibrated)
# The calibrated version is the main result; the corrected-only one is kept beside it.

SCALES = {"raw": "13_fixed_split", "corrected": "13_fixed_split_corrected",
          "calibrated": "13_fixed_split_calibrated"}
MAIN, ALT = "sigmoid-calibrated + corrected", "corrected"
VARIANT_LABEL = {MAIN: "Platt-calibrated, then prior-corrected (main result)",
                 ALT: "Prior-corrected only (no calibration)"}
DEFAULT = (0.5, 0.2)
BOOTSTRAPS, BOOT_SEED = 2000, 0


def pm(values, digits: int = 1) -> str:
    """'mean ± SD' across splits."""
    values = pd.Series(values, dtype=float)
    if values.nunique() == 1 and float(values.iloc[0]).is_integer():
        return f"{int(values.iloc[0])}"      # the same on every split, e.g. 388 in
    return f"{values.mean():.{digits}f} ± {values.std(ddof=1):.{digits}f}"


def pm_range(values, digits: int = 1) -> str:
    values = pd.Series(values, dtype=float)
    return f"{pm(values, digits)} [{values.min():g}–{values.max():g}]"


# ---------------------------------------------------------------------------
# the Table-1 style tables, from stage 17's per-split counts


def classifier_table(classifiers: pd.DataFrame, variant: str) -> pd.DataFrame:
    rows = []
    for model, g in classifiers[classifiers["variant"] == variant].groupby("model",
                                                                          sort=False):
        rows.append({"Classifier": model,
                     "Confident correct": pm(g["confident_correct"]), "TP": pm(g["TP"]),
                     "Confident incorrect": pm(g["confident_incorrect"]), "FP": pm(g["FP"]),
                     "Underconfident correct": pm(g["underconfident_correct"]),
                     "Underconfident incorrect": pm(g["underconfident_incorrect"])})
    return pd.DataFrame(rows)


def hierarchy_table(hops: pd.DataFrame, systems: pd.DataFrame, variant: str,
                    hierarchy: str) -> pd.DataFrame:
    own = hops[(hops["variant"] == variant) & (hops["hierarchy"] == hierarchy)]
    last = own["hop"].max()
    rows = []
    for (hop, model), g in own.groupby(["hop", "model"], sort=True):
        passed = g["underconfident_correct"] + g["underconfident_incorrect"]
        rows.append({"Hop": f"{hop} {model}", "Patients in": pm(g["patients_in"]),
                     "Confident correct": pm(g["confident_correct"]), "TP": pm(g["TP"]),
                     "Confident incorrect": pm(g["confident_incorrect"]), "FP": pm(g["FP"]),
                     "Underconf. correct": pm(g["underconfident_correct"]),
                     "Underconf. incorrect": pm(g["underconfident_incorrect"]),
                     "Passed on": pm(passed) + (" undecided" if hop == last else "")})
    total = systems[(systems["variant"] == variant) & (systems["system"] == hierarchy)
                    & (systems["threshold"] == DEFAULT[0])
                    & (systems["half_width"] == DEFAULT[1])]
    rows.append({"Hop": "Total", "Patients in": "",
                 "Confident correct": pm(total["confident_correct"]), "TP": pm(total["TP"]),
                 "Confident incorrect": pm(total["confident_incorrect"]),
                 "FP": pm(total["FP"]), "Underconf. correct": "",
                 "Underconf. incorrect": "", "Passed on": pm(total["undecided"])})
    return pd.DataFrame(rows)


def system_table(systems: pd.DataFrame, deltas: pd.DataFrame, variant: str) -> pd.DataFrame:
    """At the default cuts: each hierarchy and the full model alone, then each hierarchy
    minus the full model on the same split (paired)."""
    at = lambda f: f[(f["variant"] == variant) & (f["threshold"] == DEFAULT[0])
                     & (f["half_width"] == DEFAULT[1])]
    rows = []
    for frame in (at(systems), at(deltas)):
        for system, g in frame.groupby("system", sort=False):
            row = {"System": system}
            for column, label in (("confident_correct", "Confident correct"),
                                  ("confident_incorrect", "Confident incorrect"),
                                  ("TP", "TP"), ("FP", "FP"), ("TN", "TN"), ("FN", "FN"),
                                  ("undecided", "Undecided"), ("mri_used", "MRI scans"),
                                  ("csf_used", "CSF samples")):
                row[label] = pm(g[column])
            ppv = g["TP"] / (g["TP"] + g["FP"])
            row["PPV = TP/(TP+FP)"] = "" if "-" in system else pm(ppv, 3)
            rows.append(row)
    return pd.DataFrame(rows)


def sweep_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Every threshold / band setting, mean ± SD over splits."""
    keep = ["variant", "threshold", "half_width", "system"]
    columns = ["confident_correct", "confident_incorrect", "undecided", "TP", "FP", "TN",
               "FN", "mri_used", "csf_used"]
    out = summary[keep].copy()
    out.insert(3, "band", [f"{t - h:.2f}–{t + h:.2f}" for t, h in
                           summary[["threshold", "half_width"]].to_numpy()])
    for c in columns:
        out[c] = [f"{m:.1f} ± {s:.1f}" for m, s in
                  summary[[f"{c}_mean", f"{c}_std"]].to_numpy()]
    return out


def calibration_table(calibration: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, probabilities), g in calibration.groupby(["model", "probabilities"],
                                                         sort=False):
        rows.append({"Model": model, "Probabilities": probabilities,
                     "Brier": pm(g["brier"], 3), "Log loss": pm(g["log_loss"], 3),
                     "Calibration slope": pm(g["calibration_slope"], 2),
                     "Calibration intercept": pm(g["calibration_intercept"], 2),
                     "Platt a": pm(g["platt_a"], 2), "Platt b": pm(g["platt_b"], 2)})
    return pd.DataFrame(rows)


def auc_table(auc: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Variant": auc["variant"], "Model": auc["model"],
        "AUC": [f"{m:.3f} ± {s:.3f} [{lo:.3f}–{hi:.3f}]" for m, s, lo, hi in
                auc[["roc_auc_mean", "roc_auc_std", "roc_auc_min", "roc_auc_max"]]
                .to_numpy()]})


# ---------------------------------------------------------------------------
# the seed-2026 split: ROC, bootstrap CI and the P = 0.5 decision point on each scale


def bootstrap_auc(y, p):
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(BOOT_SEED)
    draws = []
    for _ in range(BOOTSTRAPS):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            draws.append(roc_auc_score(y[i], p[i]))
    return np.percentile(draws, [2.5, 97.5])


def split_2026(out_dir):
    from sklearn.metrics import roc_auc_score, roc_curve

    preds = {scale: pd.read_csv(split_paths(d).predictions_csv)
             for scale, d in SCALES.items()}
    y = preds["raw"]["y"].to_numpy()
    for scale, frame in preds.items():
        assert (frame["y"].to_numpy() == y).all() and \
            (frame["RID"] == preds["raw"]["RID"]).all(), f"{scale}: a different split"

    rows, roc_panels, roc_points = [], [], []
    for key in CHAIN:
        raw = preds["raw"][f"{key}_p_converter"].to_numpy()
        auc = roc_auc_score(y, raw)
        lo, hi = bootstrap_auc(y, raw)
        fpr, tpr, cut = roc_curve(y, raw)
        roc_points.append(pd.DataFrame({"model": name(key), "fpr": fpr, "tpr": tpr,
                                        "threshold_raw_p": cut}))
        points = {}
        row = {"Model": name(key), "AUC": round(auc, 4), "95% CI low": round(lo, 4),
               "95% CI high": round(hi, 4)}
        for scale, frame in preds.items():
            p = frame[f"{key}_p_converter"].to_numpy()
            # a monotone recalibration ranks the patients the same: one ROC curve
            assert abs(roc_auc_score(y, p) - auc) < 1e-3, f"{key}/{scale}: AUC moved"
            call = p >= 0.5
            tp, fp = int((call & (y == 1)).sum()), int((call & (y == 0)).sum())
            fn, tn = int((~call & (y == 1)).sum()), int((~call & (y == 0)).sum())
            points[scale] = (fp / (fp + tn), tp / (tp + fn))
            row.update({f"{scale}: sensitivity": round(tp / (tp + fn), 3),
                        f"{scale}: specificity": round(tn / (tn + fp), 3),
                        f"{scale}: TP": tp, f"{scale}: FP": fp,
                        f"{scale}: TN": tn, f"{scale}: FN": fn})
        rows.append(row)
        roc_panels.append({"label": name(key), "fpr": fpr, "tpr": tpr, "auc": auc,
                           "lo": lo, "hi": hi, "points": points})

    figures = out_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plot_roc_grid(roc_panels, figures / "roc_curves.png")
    labels = {"raw": "as fitted", "corrected": "prior-corrected",
              "calibrated": "Platt-calibrated + corrected"}
    for scale, frame in preds.items():
        plot_probability_grid(
            [(name(k), frame[f"{k}_p_converter"].to_numpy(), y) for k in CHAIN],
            figures / f"probability_distributions_{scale}.png", labels[scale])
    return pd.DataFrame(rows), pd.concat(roc_points, ignore_index=True)


def copy_figures(out_dir) -> list:
    """The figures earlier stages already drew for these splits."""
    copied = []
    sources = [(split_paths(SCALES["calibrated"]).root / "reliability.png",
                "reliability_calibration.png")]
    for scale, d in SCALES.items():
        grids = split_paths(d).root / "confidence_grids"
        for png in ("standalone", "hierarchy_modality", "hierarchy_fusion"):
            sources.append((grids / f"{png}.png", f"confidence_grid_{png}_{scale}.png"))
    for source, target in sources:
        if source.exists():
            shutil.copy2(source, out_dir / "figures" / target)
            copied.append(target)
        else:
            print(f"  [skip] {source} not found")
    return copied


# ---------------------------------------------------------------------------
# the workbook


def write_book(path, sheets) -> None:
    """sheets: list of (sheet name, title, note, frame). Tables start under a title and
    a one-line note; the header row is frozen and the columns sized to their text."""
    with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
        book = writer.book
        title_fmt = book.add_format({"bold": True, "font_size": 12})
        note_fmt = book.add_format({"italic": True, "font_color": "#555555",
                                    "text_wrap": False})
        head_fmt = book.add_format({"bold": True, "bottom": 1, "bg_color": "#eef2f7",
                                    "text_wrap": True, "valign": "top"})
        for sheet, title, note, frame in sheets:
            start = 3 if (title or note) else 0
            frame.to_excel(writer, sheet_name=sheet, index=False, startrow=start)
            ws = writer.sheets[sheet]
            if title:
                ws.write(0, 0, title, title_fmt)
            if note:
                ws.write(1, 0, note, note_fmt)
            for j, column in enumerate(frame.columns):
                ws.write(start, j, column, head_fmt)
                width = max([len(str(column))] + [len(str(v)) for v in frame[column]])
                ws.set_column(j, j, min(max(width + 2, 8), 60))
            ws.freeze_panes(start + 1, 0)


def main(argv: list | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="s18_results",
        description="Collect the 50-50 split results (stages 14-17) into one workbook "
                    "and one figures folder under outputs/15_results.")
    parser.parse_args(argv)

    files = {k: ROBUSTNESS_DIR / f"{k}.csv" for k in (
        "hop_counts_per_split", "classifier_counts_per_split", "per_split_counts",
        "per_split_vs_full_model", "summary", "auc_summary", "calibration_per_split",
        "calibration_summary", "hop_counts_summary", "classifier_counts_summary")}
    require(*files.values(), *[split_paths(d).predictions_csv for d in SCALES.values()])
    t = {k: pd.read_csv(p) for k, p in files.items()}
    hops, classifiers = t["hop_counts_per_split"], t["classifier_counts_per_split"]
    systems, deltas = t["per_split_counts"], t["per_split_vs_full_model"]
    for frame in (hops, classifiers):
        assert ((frame["TP"] + frame["TN"]) == frame["confident_correct"]).all()
        assert ((frame["FP"] + frame["FN"]) == frame["confident_incorrect"]).all()
    seeds = sorted(int(s) for s in hops["seed"].unique())
    n_test = int(systems["test_n"].iloc[0])

    out = RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    print("=" * 92)
    print(f"RESULTS  -  stages 14-17 collected into {out}")
    print("=" * 92)
    roc_rows, roc_points = split_2026(out)
    copied = copy_figures(out)

    settings = (f"{len(seeds)} stratified 50-50 splits (seeds {seeds[0]}–{seeds[-1]}), "
                f"test n = {n_test} each. Cells are mean ± SD over the splits. Threshold "
                f"{DEFAULT[0]}, confident when P ≤ {DEFAULT[0] - DEFAULT[1]:.1f} or "
                f"P ≥ {DEFAULT[0] + DEFAULT[1]:.1f}.")
    confusion = ("TP / FP: confident converter calls that converted / stayed stable "
                 "(TP + TN = confident correct, FP + FN = confident incorrect).")
    sheets = []
    for variant, tag in ((MAIN, ""), (ALT, " (corr. only)")):
        label = VARIANT_LABEL[variant]
        sheets += [
            (f"Classifiers{tag}", f"Individual classifiers on all {n_test} test patients "
             f"— {label}", f"{settings} {confusion}", classifier_table(classifiers, variant)),
            (f"Modality hierarchy{tag}", f"Modality hierarchy (MMSE → MRI → CSF) — {label}",
             f"{settings} Underconfident patients are passed to the next hop. {confusion}",
             hierarchy_table(hops, systems, variant, "Modality hierarchy")),
            (f"Fusion hierarchy{tag}",
             f"Fusion hierarchy (MMSE → MMSE+MRI → MMSE+MRI+CSF) — {label}",
             f"{settings} Underconfident patients are passed to the next hop. {confusion}",
             hierarchy_table(hops, systems, variant, "Fusion hierarchy")),
            (f"vs full model{tag}", f"Hierarchies against MMSE+MRI+CSF alone — {label}",
             f"{settings} Rows 'X - full model' are paired differences on the same split.",
             system_table(systems, deltas, variant)),
        ]
    sheets += [
        ("Threshold sensitivity", "Moving the threshold and the confident band",
         "Confident when |P − threshold| ≥ half-width. Mean ± SD over the splits, "
         "both variants; rows 'X - full model' are paired differences.",
         sweep_table(t["summary"])),
        ("AUC 50-50 split", f"ROC AUC on the seed-{seeds[0]} test half, and the P = 0.5 "
         "decision point on each probability scale",
         f"AUC 95% CI: {BOOTSTRAPS} bootstrap resamples (seed {BOOT_SEED}). raw = as "
         "fitted; corrected = prior-corrected; calibrated = Platt-calibrated then "
         "prior-corrected. AUC is the same on all three (monotone maps). "
         "Counts here are all patients, confident or not.", roc_rows),
        ("AUC across splits", "ROC AUC across the splits (mean ± SD [min–max])",
         settings, auc_table(t["auc_summary"])),
        ("Calibration", "Probability calibration on the test half, before the prior "
         "shift", "Brier, log loss, calibration slope (1 = ideal) and intercept "
         "(0 = ideal); Platt sigmoid P = 1/(1 + exp(a·s + b)) on the lasso score s. "
         "Mean ± SD over the splits.", calibration_table(t["calibration_per_split"])),
        ("Per split - hops", "", "", hops),
        ("Per split - classifiers", "", "", classifiers),
        ("Per split - systems", "", "", systems),
        ("Per split - vs full model", "", "", deltas),
        ("Per split - calibration", "", "", t["calibration_per_split"]),
        ("Summary - hops", "", "", t["hop_counts_summary"]),
        ("Summary - classifiers", "", "", t["classifier_counts_summary"]),
        ("Summary - thresholds", "", "", t["summary"]),
        ("ROC points 50-50", "", "", roc_points),
    ]
    figures = sorted(p.name for p in (out / "figures").glob("*.png"))
    describe = {
        "roc_curves.png": "ROC per model on the 50-50 test half, with the P = 0.5 point "
                          "on the raw, prior-corrected and calibrated scales",
        "reliability_calibration.png": "reliability diagrams, raw vs Platt-calibrated",
    }
    contents = pd.DataFrame(
        [{"Item": s, "Kind": "sheet", "What it shows": title or "numbers behind the "
          "tables above, one row per split / group"} for s, title, _, _ in sheets]
        + [{"Item": f"figures/{f}", "Kind": "figure", "What it shows": describe.get(f, (
            "P(converter) by true outcome on the "
            f"{f.removeprefix('probability_distributions_').removesuffix('.png')} scale"
            if f.startswith("probability") else
            "confident / underconfident × correct / incorrect grid, "
            + f.removeprefix("confidence_grid_").removesuffix(".png").replace("_", " ")))}
           for f in figures])
    sheets.insert(0, ("Contents", "ADNI MCI → AD conversion: 50-50 split results",
                      settings, contents))
    xlsx = out / "results.xlsx"
    write_book(xlsx, sheets)

    readme = [
        "# Results: 50-50 split, hand-off hierarchies, Platt calibration",
        "",
        "Produced by `adniuq s18_results` from stages 14-17; nothing is refitted here.",
        "",
        f"- {settings}",
        "- Main result: Platt (sigmoid) calibration, then the prior correction "
        "(log-odds + log(stable/converters) of the train half).",
        "",
        "## results.xlsx",
        "",
        *[f"- **{s}**: {title or 'per-split / per-group numbers'}" for s, title, _, _
          in sheets],
        "",
        "## figures/",
        "",
        *[f"- `{f}`" for f in figures],
        "",
    ]
    write_text("\n".join(readme), out / "README.md")

    print(f"  {len(sheets)} sheets -> {xlsx.name}")
    print(f"  {len(figures)} figures -> figures/ ({len(copied)} copied from stages 14-16)")
    print(classifier_table(classifiers, MAIN).to_string(index=False))
    for h in ("Modality hierarchy", "Fusion hierarchy"):
        print(f"\n  {h}")
        print(hierarchy_table(hops, systems, MAIN, h).to_string(index=False))


if __name__ == "__main__":
    main()
