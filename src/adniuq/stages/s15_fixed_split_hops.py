from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from ..io import write_csv
from ..paths import conversion_csv, require
from .s10_modality_handoff import assemble_features, name
from .s13_hop_outcome_maps import ROWS, UNSURE_ROWS, hop_counts
from .s14_fixed_split import (
    CHAIN,
    SplitPaths,
    load_cohort,
    load_model,
    score_saved,
    split_label,
    split_paths,
    write_workbook,
)

# The two hand-off hierarchies on a fixed split of stage 14, with NO retraining: the
# five classifiers stage 14 saved are loaded from models/*.json and score the test set.
# --out picks which split (the same directory stage 14 was given).
# Hop 1 is MMSE on every test patient; whoever it leaves underconfident goes to the
# next model, and whoever that one leaves underconfident goes to the last. A split
# fitted with --prior-correct and/or --calibrate carries its shift and Platt sigmoid in
# the saved models, so the hops route on those probabilities without being told.

HIERARCHIES = {
    "Modality hierarchy": ["mmse", "mri", "csf"],
    "Fusion hierarchy": ["mmse", "mmse_mri", "mmse_mri_csf"],
}


def score_test_set(frames, test, gold, gate, paths: SplitPaths) -> pd.DataFrame:
    """Every saved classifier on every test patient, and a check that it is the model
    stage 14 fitted: its probabilities must match the ones stage 14 wrote."""
    saved = pd.read_csv(paths.predictions_csv)
    preds = pd.DataFrame({"RID": saved["RID"], "gold": saved["gold"], "y": gold})
    assert (saved["y"].to_numpy() == gold).all(), "test labels differ from stage 14"
    for key in CHAIN:
        record = load_model(key, paths)
        X, feats, _, _ = assemble_features(key, frames, record["min_coverage"])
        assert feats == record["features"], f"{key}: feature columns changed since saving"
        proba = score_saved(record, X[test])
        assert np.allclose(proba, saved[f"{key}_p_converter"], atol=1e-6), \
            f"{key}: saved model does not reproduce stage 14's test probabilities"
        pred = (proba >= 0.5).astype(int)
        confidence = np.maximum(proba, 1.0 - proba)
        preds[f"{key}_p_converter"] = np.round(proba, 6)
        preds[f"{key}_confidence"] = confidence
        preds[f"{key}_band"] = np.where(confidence >= gate, "confident", "underconfident")
        preds[f"{key}_pred"] = np.where(pred == 1, "converter", "stable")
        preds[f"{key}_correct"] = (pred == gold).astype(int)
    return preds


def routing(preds, chain, gate) -> pd.DataFrame:
    """Per patient: which hop called them confidently (if any), and was it right."""
    decided_by = np.full(len(preds), "none (underconfident at every hop)", dtype=object)
    hop = np.zeros(len(preds), dtype=int)
    pred = np.full(len(preds), "", dtype=object)
    correct = np.full(len(preds), np.nan)
    open_ = np.ones(len(preds), dtype=bool)
    for i, key in enumerate(chain, start=1):
        take = open_ & (preds[f"{key}_confidence"].to_numpy() >= gate)
        decided_by[take] = name(key)
        hop[take] = i
        pred[take] = preds.loc[take, f"{key}_pred"]
        correct[take] = preds.loc[take, f"{key}_correct"]
        open_ &= ~take
    # a patient nobody was sure of still gets the last model's call
    pred[open_] = preds.loc[open_, f"{chain[-1]}_pred"]
    correct[open_] = preds.loc[open_, f"{chain[-1]}_correct"]
    return pd.DataFrame({"decided_by": decided_by, "decided_at_hop": hop,
                         "final_pred": pred, "final_correct": correct.astype(int)})


def main(argv: list | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="s15_fixed_split_hops",
        description="Route the fixed split's test half through MMSE -> MRI -> CSF and "
                    "MMSE -> MMSE+MRI -> MMSE+MRI+CSF using the classifiers stage 14 "
                    "saved, without retraining.",
    )
    parser.add_argument("--hi", type=float, default=0.70,
                        help="confidence a model must reach to keep a patient")
    parser.add_argument("--out", default=None,
                        help="the split's directory, as given to stage 14 "
                             "(default outputs/13_fixed_split, the 50-50)")
    args = parser.parse_args(argv)
    paths = split_paths(args.out)

    require(paths.split_csv, paths.predictions_csv, paths.counts_csv,
            paths.results_csv, *[paths.model(k) for k in CHAIN],
            *[conversion_csv(m) for m in ("mmse", "mri", "csf")])
    frames = load_cohort()
    split_df = pd.read_csv(paths.split_csv)
    assert split_df["RID"].tolist() == frames["mmse"]["RID"].tolist(), \
        "fixed_split.csv does not match the cohort"
    test = np.flatnonzero((split_df["split"] == "test").to_numpy())
    gold = split_df["y"].to_numpy()[test]

    print("=" * 92)
    print(f"FIXED-SPLIT HIERARCHIES  -  {split_label(split_df)} split, saved "
          f"classifiers, no retraining (test n={len(test)}, gate {args.hi:.2f})")
    print("=" * 92)
    preds = score_test_set(frames, test, gold, args.hi, paths)
    print(f"  loaded {len(CHAIN)} classifiers from models/ - each reproduces stage 14's "
          "test probabilities")
    shifts = {load_model(k, paths).get("prior_shift", 0.0) for k in CHAIN}
    assert len(shifts) == 1, f"the saved classifiers carry different prior shifts: {shifts}"
    shift = shifts.pop()
    methods = {(load_model(k, paths).get("calibration") or {}).get("method") for k in CHAIN}
    assert len(methods) == 1, f"the saved classifiers are calibrated differently: {methods}"
    calibration = methods.pop()
    print(f"  calibration: {calibration or 'none'}")
    print(f"  prior correction: log-odds shift {shift:+.4f}" if shift
          else "  prior correction: none")

    hop_tables, routes = {}, {"RID": preds["RID"], "gold": preds["gold"]}
    for sheet, chain in HIERARCHIES.items():
        counts = hop_counts(preds, chain, args.hi)
        label = " -> ".join(name(k) for k in chain)
        print(f"\n  {sheet}: {label}")
        for hop, block in counts.groupby("hop", sort=True):
            t = block.pivot(index="group", columns="gold", values="n")
            first = block.iloc[0]
            cells = []
            for group, short in ((ROWS[0], "conf-correct"), (ROWS[1], "conf-wrong"),
                                 (UNSURE_ROWS[0], "under-correct"),
                                 (UNSURE_ROWS[1], "under-wrong")):
                s, c = int(t.loc[group, "stable"]), int(t.loc[group, "converter"])
                cells.append(f"{short} {s}/{c}/{s + c}")
            print(f"    hop {hop} {first['model']:<13} in {first['incoming_n']:>3}  "
                  + "   ".join(cells))
        tag = sheet.split()[0].lower()
        write_csv(counts, paths.root / f"hierarchy_{tag}_counts.csv")
        hop_tables[sheet] = (
            label, counts,
            f"Fixed {split_label(split_df)} split, test n={len(test)}. Saved "
            f"classifiers, no retraining. Hop 1 "
            f"sees every test patient; a model keeps patients at confidence >= "
            f"{args.hi:.2f} and hands the underconfident ones to the next model."
            + (f" Probabilities {calibration}-calibrated." if calibration else "")
            + (f" Probabilities prior-corrected (log-odds shift {shift:+.4f})."
               if shift else ""))
        for column, values in routing(preds, chain, args.hi).items():
            routes[f"{tag}_{column}"] = values
    routing_csv = paths.root / "hierarchy_routing.csv"
    write_csv(pd.DataFrame(routes), routing_csv)

    # the workbook is rebuilt around stage 14's own sheets, now with the hierarchies
    record = load_model(CHAIN[0], paths)
    config = argparse.Namespace(hi=args.hi, folds=record["folds"],
                                cv_seed=record["cv_seed"],
                                min_coverage=record["min_coverage"])
    xlsx = write_workbook(pd.read_csv(paths.counts_csv),
                          pd.read_csv(paths.results_csv), split_df,
                          pd.read_csv(paths.predictions_csv), config, paths, hop_tables,
                          shift=shift, calibration=calibration)
    print(f"\n  written to {paths.root}:")
    for path in ([paths.root / f"hierarchy_{s.split()[0].lower()}_counts.csv"
                  for s in HIERARCHIES] + [routing_csv, xlsx]):
        print(f"    {path.name}")


if __name__ == "__main__":
    main()
