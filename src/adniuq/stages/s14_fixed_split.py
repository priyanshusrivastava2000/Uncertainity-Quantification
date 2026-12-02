from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..figures import plot_reliability
from ..io import write_csv, write_text
from ..modeling import calibrated_model, platt_parameters, predict_proba, preprocess
from ..paths import (
    FIXED_SPLIT_DIR,
    OUTPUT_ROOT,
    conversion_csv,
    ensure_output_dirs,
    require,
)
from .s10_modality_handoff import (
    MODALITIES,
    MODELS,
    assemble_features,
    fit_model,
    make_split,
    name,
)
from .s13_hop_outcome_maps import workbook_formats, write_hop_sheet

# A fresh start for the numbers: one stratified split of the tri-modal cohort (50-50
# by default), drawn once and written to disk, and all five classifiers fitted on its
# train part and scored on its test part. Re-running reads the saved split back instead
# of drawing it again, so every later step works on exactly the same patients. Lambda is
# chosen inside the train part only (same grids, folds and coverage floor as stages
# 10-11); only the split seed differs, so these numbers are not those stages' numbers.
# Each split lives in its own directory (--out), so a 60-40 run never touches the 50-50.
# --prior-correct removes the class imbalance from the probabilities: every model's
# log-odds is shifted by log(stable / converters) in the train part, so P = 0.5 means
# "as likely a converter as not" rather than sitting above the 36% base rate. The
# coefficients are unchanged (AUC too); the shift is saved with each model.
# --calibrate sigmoid first Platt-calibrates every model with sklearn's
# CalibratedClassifierCV (out-of-fold scores in the train part, same folds and lambda),
# so P matches observed conversion rates; any prior shift is then applied on top.

CHAIN = ["mmse", "mri", "csf", "mmse_mri", "mmse_mri_csf"]


@dataclass(frozen=True)
class SplitPaths:
    """Every file one fixed split owns, under its own directory."""
    root: Path

    @property
    def split_csv(self) -> Path:
        return self.root / "fixed_split.csv"

    @property
    def predictions_csv(self) -> Path:
        return self.root / "test_predictions.csv"

    @property
    def counts_csv(self) -> Path:
        return self.root / "confidence_counts.csv"

    @property
    def results_csv(self) -> Path:
        return self.root / "model_results.csv"

    @property
    def xlsx(self) -> Path:
        return self.root / "fixed_split_counts.xlsx"

    @property
    def calibration_csv(self) -> Path:
        return self.root / "calibration.csv"

    # one file per trained classifier: everything needed to score a patient with it
    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    def model(self, key: str) -> Path:
        return self.models_dir / f"{key}.json"


def split_paths(out: str | None) -> SplitPaths:
    """--out as given: absent = the 50-50 directory, a bare name = under outputs/."""
    if not out:
        return SplitPaths(FIXED_SPLIT_DIR)
    path = Path(out)
    return SplitPaths(path if path.is_absolute() or path.parent != Path(".")
                      else OUTPUT_ROOT / path)

BANDS = ("confident", "underconfident")
OUTCOMES = ("correct", "incorrect")
LABELS = ("stable", "converter")


def load_cohort():
    frames = {m: pd.read_csv(conversion_csv(m), low_memory=False) for m in MODALITIES}
    rids = frames[MODALITIES[0]]["RID"].tolist()
    for m in MODALITIES[1:]:
        assert frames[m]["RID"].tolist() == rids, \
            f"the {m} conversion file is not row-aligned with {MODALITIES[0]}"
    return frames


def fixed_split(rid, y, args, paths: SplitPaths):
    """The saved split if there is one, otherwise a new one - written before use."""
    if paths.split_csv.exists() and not args.resplit:
        saved = pd.read_csv(paths.split_csv)
        assert saved["RID"].tolist() == list(rid), \
            f"{paths.split_csv} does not match the current cohort; rerun with --resplit"
        is_test = (saved["split"] == "test").to_numpy()
        # a saved split of another size is a different experiment, never a silent reuse
        expected = len(make_split(y, args.test_size, args.seed)[1])
        assert is_test.sum() == expected, \
            (f"{paths.split_csv} holds a {is_test.sum()}-patient test set, not the "
             f"{expected} that --test-size {args.test_size} gives; pick another --out "
             "or rerun with --resplit")
        print(f"  split    : read from {paths.split_csv.name} "
              f"(seed {saved['seed'].iloc[0]})")
        return np.flatnonzero(~is_test), np.flatnonzero(is_test)

    train, test = make_split(y, args.test_size, args.seed)
    split = np.full(len(rid), "train", dtype=object)
    split[test] = "test"
    write_csv(pd.DataFrame({
        "RID": rid,
        "split": split,
        "y": (y > 0).astype(int),
        "gold": np.where(y > 0, "converter", "stable"),
        "seed": args.seed,
    }), paths.split_csv)
    print(f"  split    : drawn with seed {args.seed} and saved to {paths.split_csv.name}")
    return train, test


def prior_shift(y_train: np.ndarray) -> float:
    """Log-odds shift that re-weights the train prevalence to a 50/50 prior."""
    return float(np.log((y_train <= 0).sum() / (y_train > 0).sum()))


def shift_proba(proba: np.ndarray, shift: float) -> np.ndarray:
    logit = np.log(proba) - np.log1p(-proba)
    return 1.0 / (1.0 + np.exp(-(logit + shift)))


def rescore(fit: dict, proba: np.ndarray, gold: np.ndarray) -> dict:
    """The test-half fields of fit_model's result, re-derived from new (calibrated and/or
    shifted) probabilities. Both maps are monotone, so AUC does not move; accuracy does."""
    pred = (proba >= 0.5).astype(int)
    metrics = dict(fit["metrics"], accuracy=float((pred == gold).mean()))
    return dict(fit, proba=proba, confidence=np.maximum(proba, 1.0 - proba), pred=pred,
                correct=(pred == gold).astype(int), metrics=metrics)


def calibration_metrics(gold: np.ndarray, proba: np.ndarray) -> dict:
    """How well P matches the observed outcome: Brier score, log loss, and the slope and
    intercept of a logistic fit of the outcome on logit(P) (1 and 0 when calibrated)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, log_loss

    p = np.clip(proba, 1e-6, 1 - 1e-6)
    logit = (np.log(p) - np.log1p(-p)).reshape(-1, 1)
    fit = LogisticRegression(C=1e6, max_iter=1000).fit(logit, gold)
    return {"brier": brier_score_loss(gold, p), "log_loss": log_loss(gold, p),
            "calibration_slope": float(fit.coef_[0, 0]),
            "calibration_intercept": float(fit.intercept_[0]),
            "mean_p": float(p.mean()), "observed_rate": float(gold.mean())}


def save_model(key, fit, frames, train, test, args, paths: SplitPaths,
               shift: float = 0.0, calibrated=None) -> Path:
    """Write the train-half preprocessing and the fitted coefficients to JSON, then
    score the test half from that file alone and require it to match the fit."""
    X, feats, _, _ = assemble_features(key, frames, args.min_coverage)
    assert feats == fit["features"], f"{key}: feature list changed between fit and save"
    # the same median-impute + standardise the fit used, fitted on the same train rows
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    imputer = SimpleImputer(strategy="median").fit(X[train])
    scaler = StandardScaler().fit(imputer.transform(X[train]))
    clf = fit["model"]
    record = {
        "key": key,
        "display": name(key),
        "modalities": list(MODELS[key]["modalities"]),
        "features": feats,
        "impute_median": imputer.statistics_.tolist(),
        "scale_mean": scaler.mean_.tolist(),
        "scale_sd": scaler.scale_.tolist(),
        "intercept": float(clf.intercept_),
        "prior_shift": shift,
        "calibration": (dict(zip(("method", "a", "b"),
                                 ("sigmoid", *platt_parameters(calibrated))))
                        if calibrated is not None else None),
        "beta": clf.beta_.tolist(),
        "lam": fit["lam"],
        "split_seed": int(pd.read_csv(paths.split_csv)["seed"].iloc[0]),
        "train_n": len(train),
        "min_coverage": args.min_coverage,
        "folds": args.folds,
        "cv_seed": args.cv_seed,
    }
    path = write_text(json.dumps(record, indent=1), paths.model(key))

    # scored from the saved record, it must be the model that was fitted
    rescored = score_saved(record, X[test])
    assert np.allclose(rescored, fit["proba"], atol=1e-9), \
        f"{key}: the saved model does not reproduce the fitted probabilities"
    if calibrated is None:
        _, X_test = preprocess(X[train], X[test])
        expected = predict_proba(clf, X_test)
    else:
        expected = calibrated.predict_proba(X[test])[:, 1]
    assert np.allclose(shift_proba(expected, shift), rescored, atol=1e-9)
    return path


def load_model(key: str, paths: SplitPaths) -> dict:
    return json.loads(paths.model(key).read_text(encoding="utf-8"))


def score_saved(record: dict, X: np.ndarray) -> np.ndarray:
    """P(converter) from a saved classifier: impute, standardise, linear score, then the
    Platt sigmoid and the prior shift if the model was saved with them."""
    X = np.where(np.isnan(X), np.asarray(record["impute_median"]), X)
    Z = (X - np.asarray(record["scale_mean"])) / np.asarray(record["scale_sd"])
    # only the non-zero coefficients, summed directly, as CLGLasso.decision_function
    # does - a dense BLAS matmul raises spurious overflow warnings on macOS Accelerate
    beta = np.asarray(record["beta"])
    nz = np.flatnonzero(beta)
    scores = record["intercept"] + (Z[:, nz] * beta[nz]).sum(axis=1)
    calibration = record.get("calibration")
    if calibration:
        # Platt: P = 1 / (1 + exp(a * score + b)), so the calibrated log-odds is -(a s + b)
        scores = -(calibration["a"] * scores + calibration["b"])
    scores = scores + record.get("prior_shift", 0.0)
    return 1.0 / (1.0 + np.exp(-np.clip(scores, -500, 500)))


def band_counts(fits, gold, gate) -> pd.DataFrame:
    """Model x band x correct/incorrect x true label, on the test half."""
    rows = []
    for key, f in fits.items():
        confident = f["confidence"] >= gate
        correct = f["correct"] == 1
        for band, b_mask in zip(BANDS, (confident, ~confident)):
            for outcome, o_mask in zip(OUTCOMES, (correct, ~correct)):
                for label, l_mask in zip(LABELS, (gold == 0, gold == 1)):
                    rows.append({"model": name(key), "band": band, "outcome": outcome,
                                 "gold": label,
                                 "n": int((b_mask & o_mask & l_mask).sum())})
    return pd.DataFrame(rows)


def split_label(split_df: pd.DataFrame) -> str:
    """'50-50', '60-40' ... from the saved split itself."""
    test_pct = round(100 * (split_df["split"] == "test").mean())
    return f"{100 - test_pct}-{test_pct}"


def write_workbook(counts, models, split_df, predictions, args, paths: SplitPaths,
                   hop_tables: dict | None = None, shift: float = 0.0,
                   calibration: str | None = None) -> Path:
    """Counts sheet: one row per classifier. The eight band x outcome x label cells are
    the counted inputs; every total, the confident / underconfident sums and the test
    size are formulas over them. `hop_tables` (from stage 15) adds one hop sheet per
    hierarchy right after it. `shift` is the prior correction the probabilities carry,
    `calibration` the calibration method applied before it (None = uncalibrated)."""
    import xlsxwriter
    from xlsxwriter.utility import xl_rowcol_to_cell as cell

    paths.xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb = xlsxwriter.Workbook(paths.xlsx)
    fmt = workbook_formats(wb)
    gate = args.hi
    blocks = [
        ("Test set", None, None),
        (f"Confident (conf >= {gate:.2f})", "confident", None),
        (f"Underconfident (conf < {gate:.2f})", "underconfident", None),
        ("Confident & correct", "confident", "correct"),
        ("Confident & incorrect", "confident", "incorrect"),
        ("Underconfident & correct", "underconfident", "correct"),
        ("Underconfident & incorrect", "underconfident", "incorrect"),
    ]
    subs = ["Stable", "Converter", "Total"]
    metrics = [("AUC", "roc_auc", "metric"), ("Accuracy", "accuracy", "metric"),
               ("Lambda", "lam", "calc"), ("Non-zero features", "n_nonzero", "calc")]

    ws = wb.add_worksheet("Counts")
    ws.hide_gridlines(2)
    n_test = len(predictions)
    ws.write(0, 0, f"Five classifiers on one fixed {split_label(split_df)} split "
                   f"(test n={n_test})",
             fmt["title"])
    ws.write(1, 0, f"Every classifier scores the same {n_test} test patients. Confident = "
                   f"max(P, 1-P) >= {gate:.2f}. Stable / Converter = true outcome.",
             fmt["note"])

    top, sub = 3, 4
    ws.merge_range(top, 0, sub, 0, "Classifier", fmt["head"])
    col, c = {}, 1
    for title, band, outcome in blocks:
        ws.merge_range(top, c, top, c + 2, title, fmt["group"])
        for s in subs:
            ws.write(sub, c, s, fmt["head"])
            col[(band, outcome, s)] = c
            c += 1
    ws.merge_range(top, c, top, c + len(metrics) - 1, "Test-set performance",
                   fmt["group"])
    for label, _, _ in metrics:
        ws.write(sub, c, label, fmt["head"])
        c += 1

    first = sub + 1
    for i, key in enumerate(CHAIN):
        r = first + i
        model = name(key)
        ws.write(r, 0, model, fmt["text"])
        block = counts[counts["model"] == model]
        v = {}

        def ref(band, outcome, s):
            return cell(r, col[(band, outcome, s)])

        def put(band, outcome, s, text, value, style="calc"):
            v[(band, outcome, s)] = value
            ws.write_formula(r, col[(band, outcome, s)], text, fmt[style], value)

        for band in BANDS:
            for outcome in OUTCOMES:
                for s, label in zip(subs[:2], LABELS):
                    n = int(block.loc[(block["band"] == band)
                                      & (block["outcome"] == outcome)
                                      & (block["gold"] == label), "n"].iloc[0])
                    v[(band, outcome, s)] = n
                    ws.write_number(r, col[(band, outcome, s)], n, fmt["input"])
        for s in subs[:2]:
            for band in BANDS:
                put(band, None, s,
                    f"={ref(band, 'correct', s)}+{ref(band, 'incorrect', s)}",
                    v[(band, "correct", s)] + v[(band, "incorrect", s)])
            put(None, None, s,
                f"={ref('confident', None, s)}+{ref('underconfident', None, s)}",
                v[("confident", None, s)] + v[("underconfident", None, s)])
        for _, band, outcome in blocks:
            put(band, outcome, "Total",
                f"={ref(band, outcome, 'Stable')}+{ref(band, outcome, 'Converter')}",
                v[(band, outcome, "Stable")] + v[(band, outcome, "Converter")], "total")

        row = models[models["model"] == model].iloc[0]
        for j, (_, field, style) in enumerate(metrics):
            ws.write_number(r, len(blocks) * 3 + 1 + j, row[field], fmt[style])

    ws.set_column(0, 0, 16)
    ws.set_column(1, len(blocks) * 3, 10.5)
    ws.set_column(len(blocks) * 3 + 1, len(blocks) * 3 + len(metrics), 11)
    ws.set_row(top, 30)
    ws.set_row(sub, 18)
    ws.freeze_panes(first, 1)
    ws.write(first + len(CHAIN) + 1, 0,
             "Blue = counted from the test predictions; black = formula.", fmt["note"])

    for sheet_name, (chain_label, hop_counts, note) in (hop_tables or {}).items():
        write_hop_sheet(wb, fmt, sheet_name, chain_label, hop_counts, note, gate)

    # the patient-level record, so any count above can be traced to the RIDs behind it
    for sheet, frame in (("Test predictions", predictions), ("Split", split_df)):
        sh = wb.add_worksheet(sheet)
        for j, column in enumerate(frame.columns):
            sh.write(0, j, column, fmt["head"])
            sh.set_column(j, j, max(10, min(24, len(column) + 2)))
        for i, values in enumerate(frame.itertuples(index=False), start=1):
            for j, value in enumerate(values):
                if pd.isna(value):
                    continue
                if isinstance(value, (int, float, np.integer, np.floating)):
                    sh.write_number(i, j, float(value), fmt["text"])
                else:
                    sh.write(i, j, str(value), fmt["text"])
        sh.freeze_panes(1, 1)

    notes = wb.add_worksheet("Notes")
    notes.hide_gridlines(2)
    notes.set_column(0, 0, 110)
    n_train = int((split_df["split"] == "train").sum())
    lines = [
        "How these numbers were made",
        f"Cohort: {len(split_df)} patients with MMSE, MRI and CSF at baseline "
        f"({int(split_df['y'].sum())} converters).",
        f"Split: {split_label(split_df)}, stratified on the conversion label, "
        f"{n_train} train / {n_test} test, seed {int(split_df['seed'].iloc[0])}. Saved "
        "in fixed_split.csv and reused on every rerun; it differs from the seed-42 "
        "50-50 split used by stages 10-12.",
        "Classifiers: CLG-Lasso on MMSE, MRI, CSF, MMSE+MRI and MMSE+MRI+CSF, each "
        "fitted on the train part and scored on the test part.",
        f"Lambda: {args.folds}-fold CV inside the train part only (CV seed "
        f"{args.cv_seed}), same lambda grids as stages 10-11. Median imputation and "
        "standardisation fitted on the train part only. Features below "
        f"{100 * args.min_coverage:.0f}% coverage dropped.",
        f"Confidence = max(P(converter), 1-P(converter)); confident when >= {gate:.2f}. "
        "Prediction = converter when P(converter) >= 0.5.",
        (f"Prior correction: every model's log-odds is shifted by {shift:+.4f} = "
         "log(stable / converters) in the train part, so P(converter) is on a 50/50 "
         "prior. On the uncorrected scale the 0.5 cut sits at "
         f"{1 / (1 + np.exp(shift)):.3f} and the confidence band at "
         f"{1 / (1 + np.exp(shift) * gate / (1 - gate)):.3f} / "
         f"{1 / (1 + np.exp(shift) * (1 - gate) / gate):.3f}. "
         "Coefficients and AUC are unchanged."
         if shift else
         "Prior correction: none - probabilities carry the train base rate."),
        (f"Calibration: {calibration} (Platt) via sklearn CalibratedClassifierCV, "
         "ensemble=False - fitted on out-of-fold scores in the train part (same folds "
         "and lambda), applied before the prior correction; the sigmoid's a and b are "
         "saved with each model. Calibration metrics in calibration.csv."
         if calibration else "Calibration: none."),
        "Correct / incorrect compares the prediction with the true conversion label; "
        "on the Counts sheet every classifier is scored on all test patients.",
        "Each trained classifier is saved in models/<name>.json (features, train-half "
        "imputation medians and scaling, coefficients, intercept, lambda).",
    ]
    if hop_tables:
        lines.append(
            "Hierarchy sheets: no retraining. The saved classifiers score the test set; "
            "hop 1 (MMSE) sees all test patients, and each later hop sees only the "
            "patients the previous model left underconfident. The Check column confirms "
            "that each hop's underconfident patients are the next hop's arrivals.")
    for i, line in enumerate(lines):
        notes.write(i, 0, line, fmt["title"] if i == 0 else fmt["wrap"])

    wb.close()
    return paths.xlsx


def main(argv: list | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="s14_fixed_split",
        description="Draw (once) and save a stratified split (50-50 by default), fit "
                    "all five classifiers on it, and count confident / underconfident x "
                    "correct / incorrect x stable / converter on the test part.",
    )
    parser.add_argument("--test-size", type=float, default=0.50)
    parser.add_argument("--out", default=None,
                        help="directory for this split's files: a name under outputs/ "
                             "or a path (default outputs/13_fixed_split, the 50-50)")
    parser.add_argument("--seed", type=int, default=2026,
                        help="seed for drawing the split; ignored once it is saved")
    parser.add_argument("--resplit", action="store_true",
                        help="draw the split again even if fixed_split.csv exists")
    parser.add_argument("--hi", type=float, default=0.70,
                        help="confidence at or above which a patient is confident")
    parser.add_argument("--prior-correct", action="store_true",
                        help="shift every model's log-odds by log(stable / converters) "
                             "in the train part, so 0.5 and the confidence band sit on "
                             "a 50/50 prior instead of the train base rate")
    parser.add_argument("--calibrate", choices=("none", "sigmoid"), default="none",
                        help="Platt-calibrate every model on out-of-fold scores in the "
                             "train part (sklearn CalibratedClassifierCV) before any "
                             "prior correction")
    parser.add_argument("--min-coverage", type=float, default=0.5)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--cv-seed", type=int, default=0)
    parser.add_argument("--boot", type=int, default=2000)
    parser.add_argument("--boot-seed", type=int, default=0)
    args = parser.parse_args(argv)
    paths = split_paths(args.out)

    ensure_output_dirs()
    paths.root.mkdir(parents=True, exist_ok=True)
    require(*[conversion_csv(m) for m in MODALITIES])
    frames = load_cohort()
    base = frames[MODALITIES[0]]
    y = np.where(base["y"].to_numpy() == 1, 1.0, -1.0)
    rid = base["RID"].to_numpy()

    print("=" * 92)
    print(f"FIXED SPLIT  -  five classifiers on one saved "
          f"{100 - round(100 * args.test_size)}-{round(100 * args.test_size)} split "
          f"({paths.root.name})")
    print("=" * 92)
    print(f"  cohort   : {len(base)} tri-modal patients, "
          f"{int((y > 0).sum())} converters")
    train, test = fixed_split(rid, y, args, paths)
    gold = (y[test] > 0).astype(int)
    print(f"  train    : {len(train)} ({int((y[train] > 0).sum())} converters)   "
          f"test: {len(test)} ({int(gold.sum())} converters)")

    print("\n  fitting (lambda searched inside the train part only):")
    fits = {k: fit_model(k, frames, y, train, test, args) for k in CHAIN}

    calibrators, calibration_rows, reliability = {}, [], []
    if args.calibrate == "sigmoid":
        print("\n  calibration (Platt, out-of-fold scores in the train part):")
        for k, f in fits.items():
            X, _, _, _ = assemble_features(k, frames, args.min_coverage)
            cal = calibrated_model(X[train], (y[train] > 0).astype(int), f["lam"],
                                   args.folds, args.cv_seed)
            lasso = cal.calibrated_classifiers_[0].estimator.named_steps["clg"].model_
            assert np.allclose(lasso.beta_, f["model"].beta_) and \
                np.isclose(lasso.intercept_, f["model"].intercept_), \
                f"{k}: the calibrated classifier's lasso differs from the one fitted"
            calibrators[k] = cal
            calibrated = cal.predict_proba(X[test])[:, 1]
            a, b = platt_parameters(cal)
            # judged before any prior shift, against the real conversion rate
            for state, p in (("uncalibrated", f["proba"]), ("calibrated", calibrated)):
                calibration_rows.append({"model": name(k), "probabilities": state,
                                         "platt_a": a, "platt_b": b,
                                         **calibration_metrics(gold, p)})
            print(f"    {name(k):<13} a={a:+.4f} b={b:+.4f}   Brier "
                  f"{calibration_rows[-2]['brier']:.4f} -> "
                  f"{calibration_rows[-1]['brier']:.4f}   slope "
                  f"{calibration_rows[-2]['calibration_slope']:.2f} -> "
                  f"{calibration_rows[-1]['calibration_slope']:.2f}")
            reliability.append((name(k), gold, f["proba"], calibrated))
            fits[k] = rescore(f, calibrated, gold)

    shift = prior_shift(y[train]) if args.prior_correct else 0.0
    if shift:
        fits = {k: rescore(f, shift_proba(f["proba"], shift), gold)
                for k, f in fits.items()}
        print(f"\n  prior correction: log-odds shifted by {shift:+.4f} "
              f"(train {int((y[train] <= 0).sum())} stable / "
              f"{int((y[train] > 0).sum())} converters); the 0.5 cut is "
              f"{1 / (1 + np.exp(shift)):.3f} on the uncorrected scale")

    predictions = pd.DataFrame({
        "RID": rid[test],
        "gold": np.where(gold == 1, "converter", "stable"),
        "y": gold,
    })
    for k, f in fits.items():
        predictions[f"{k}_p_converter"] = np.round(f["proba"], 6)
        predictions[f"{k}_confidence"] = np.round(f["confidence"], 6)
        predictions[f"{k}_band"] = np.where(f["confidence"] >= args.hi,
                                            "confident", "underconfident")
        predictions[f"{k}_pred"] = np.where(f["pred"] == 1, "converter", "stable")
        predictions[f"{k}_correct"] = f["correct"]

    models = pd.DataFrame([{
        "model": name(k),
        "lam": f["lam"],
        "n_features": f["n_features"],
        "n_nonzero": f["n_nonzero"],
        "roc_auc": round(f["metrics"]["roc_auc"], 4),
        "accuracy": round(f["metrics"]["accuracy"], 4),
        "max_confidence": round(float(f["confidence"].max()), 4),
        "prior_shift": round(shift, 4),
        "calibration": args.calibrate,
    } for k, f in fits.items()])

    counts = band_counts(fits, gold, args.hi)

    print("\n" + "=" * 92)
    print(f"TEST SET (n={len(test)})  -  stable / converter / total, gate {args.hi:.2f}")
    print("=" * 92)
    table = counts.pivot_table(index="model", columns=["band", "outcome", "gold"],
                               values="n", aggfunc="sum")
    for k in CHAIN:
        m = name(k)
        parts = []
        for band in BANDS:
            for outcome in OUTCOMES:
                s = int(table.loc[m, (band, outcome, "stable")])
                c = int(table.loc[m, (band, outcome, "converter")])
                parts.append(f"{band[:5]}-{outcome[:5]} {s:>3}/{c:>3}/{s + c:>3}")
        print(f"  {m:<13} " + "   ".join(parts))
    print("\n" + models.to_string(index=False))

    paths.models_dir.mkdir(parents=True, exist_ok=True)
    for k in CHAIN:
        save_model(k, fits[k], frames, train, test, args, paths, shift,
                   calibrators.get(k))
    print(f"\n  saved {len(CHAIN)} classifiers to {paths.models_dir.name}/ "
          "(each re-scores the test set exactly)")

    split_df = pd.read_csv(paths.split_csv)
    write_csv(predictions, paths.predictions_csv)
    write_csv(counts, paths.counts_csv)
    write_csv(models, paths.results_csv)
    calibration = None if args.calibrate == "none" else args.calibrate
    xlsx = write_workbook(counts, models, split_df, predictions, args, paths, shift=shift,
                          calibration=calibration)
    written = [paths.split_csv, paths.predictions_csv, paths.counts_csv,
               paths.results_csv, xlsx]
    if calibration:
        write_csv(pd.DataFrame(calibration_rows).round(4), paths.calibration_csv)
        plot_reliability(reliability, paths.root / "reliability.png")
        written += [paths.calibration_csv, paths.root / "reliability.png"]
    print(f"\n  written to {paths.root}:")
    for path in written:
        print(f"    {Path(path).name}")


if __name__ == "__main__":
    main()
