"""Synthetic fixtures.

Nothing here is carved out of real output. RIDs are made up (9000-series,
outside ADNI's range) and every number is invented, because this repository is
public and `rid` is a subject identifier — see explorer/CLAUDE.md.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pandas as pd
import pytest

LOADER_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LOADER_DIR))

import load  # noqa: E402
import verify  # noqa: E402

SYNTHETIC_RID_BASE = 9000
N_SUBJECTS = 24


@pytest.fixture
def loader():
    return load


@pytest.fixture
def verifier():
    return verify


def _band(confidence: float) -> str:
    return "confident" if confidence >= 0.75 else "underconfident"


def make_wide_predictions(n: int = N_SUBJECTS, seed: int = 0) -> pd.DataFrame:
    """A synthetic test_predictions.csv, in the wide source layout."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        gold = "converter" if i % 3 == 0 else "stable"
        row = {"RID": SYNTHETIC_RID_BASE + i, "gold": gold, "y": int(gold == "converter")}
        for prefix in load.MODELS:
            p = round(rng.uniform(0.02, 0.98), 6)
            pred = "converter" if p >= 0.5 else "stable"
            row[f"{prefix}_p_converter"] = p
            row[f"{prefix}_confidence"] = round(abs(p - 0.5) * 2, 6)
            row[f"{prefix}_band"] = _band(abs(p - 0.5) * 2)
            row[f"{prefix}_pred"] = pred
            row[f"{prefix}_correct"] = int(pred == gold)
        rows.append(row)
    return pd.DataFrame(rows)


def make_wide_routing(predictions: pd.DataFrame) -> pd.DataFrame:
    """A synthetic hierarchy_routing.csv consistent with `predictions`."""
    rows = []
    for row in predictions.to_dict("records"):
        out = {"RID": row["RID"], "gold": row["gold"]}
        for hierarchy, chain in load.HIERARCHIES.items():
            prefixes = {v: k for k, v in load.MODELS.items()}
            decided_by, hop = "none (underconfident at every hop)", 0
            terminal = prefixes[chain[-1][1]]
            pred = row[f"{terminal}_pred"]
            for h, model in chain:
                prefix = prefixes[model]
                if row[f"{prefix}_band"] == "confident":
                    decided_by, hop, pred = model, h, row[f"{prefix}_pred"]
                    break
            out[f"{hierarchy}_decided_by"] = decided_by
            out[f"{hierarchy}_decided_at_hop"] = hop
            out[f"{hierarchy}_final_pred"] = pred
            out[f"{hierarchy}_final_correct"] = int(pred == row["gold"])
        rows.append(out)
    return pd.DataFrame(rows)


def write_variant(root: Path, dir_name: str, *, seed: int = 0, optional: bool = False) -> Path:
    """Write one synthetic variant directory, including the aggregate CSVs
    the verification gate uses as its oracle."""
    d = root / dir_name
    d.mkdir(parents=True, exist_ok=True)

    wide = make_wide_predictions(seed=seed)
    wide.to_csv(d / "test_predictions.csv", index=False)
    routing = make_wide_routing(wide)
    routing.to_csv(d / "hierarchy_routing.csv", index=False)

    pd.DataFrame(
        [
            {
                "model": name,
                "lam": 16.0,
                "n_features": 10 + i,
                "n_nonzero": 5 + i,
                "roc_auc": 0.60 + i / 100,
                "accuracy": 0.64,
                "max_confidence": 0.9,
            }
            for i, name in enumerate(load.MODELS.values())
        ]
    ).to_csv(d / "model_results.csv", index=False)

    split = pd.concat(
        [
            pd.DataFrame({"RID": wide["RID"], "split": "test", "y": wide["y"],
                          "gold": wide["gold"], "seed": 2026}),
            pd.DataFrame({"RID": wide["RID"] + 500, "split": "train", "y": 0,
                          "gold": "stable", "seed": 2026}),
        ]
    )
    split.to_csv(d / "fixed_split.csv", index=False)

    # confidence_counts.csv — the oracle for the predictions unpivot
    long = load.unpivot_predictions(wide)
    long["outcome"] = long["correct"].map({1: "correct", 0: "incorrect"})
    (
        long.groupby(["model", "band", "outcome", "gold"])
        .size()
        .reset_index(name="n")
        .to_csv(d / "confidence_counts.csv", index=False)
    )

    # hierarchy_*_counts.csv — the oracle for the routing unpivot
    prefixes = {v: k for k, v in load.MODELS.items()}
    for hierarchy, chain in load.HIERARCHIES.items():
        incoming = set(wide["RID"])
        rows = []
        for hop, model in chain:
            prefix = prefixes[model]
            block = wide[wide["RID"].isin(incoming)]
            for gold, g in block.groupby("gold"):
                conf = g[g[f"{prefix}_band"] == "confident"]
                und = g[g[f"{prefix}_band"] != "confident"]
                rows += [
                    (hop, model, "confident, correct", gold, int((conf[f"{prefix}_correct"] == 1).sum())),
                    (hop, model, "confident, incorrect", gold, int((conf[f"{prefix}_correct"] == 0).sum())),
                    (hop, model, "handed on", gold, len(und)),
                    (hop, model, "underconfident, correct", gold, int((und[f"{prefix}_correct"] == 1).sum())),
                    (hop, model, "underconfident, incorrect", gold, int((und[f"{prefix}_correct"] == 0).sum())),
                ]
            incoming = set(block[block[f"{prefix}_band"] != "confident"]["RID"])
        pd.DataFrame(rows, columns=["hop", "model", "group", "gold", "n"]).to_csv(
            d / f"hierarchy_{hierarchy}_counts.csv", index=False
        )

    if optional:
        pd.DataFrame(
            [
                {"model": name, "fpr": f / 2, "tpr": f, "threshold": t}
                for name in load.MODELS.values()
                for f, t in ((0.0, float("inf")), (0.5, 0.6), (1.0, 0.0))
            ]
        ).to_csv(d / "roc_all_models.csv", index=False)
        pd.DataFrame(
            [
                {"model": name, "roc_auc": 0.6, "auc_ci_lo": 0.55, "auc_ci_hi": 0.68,
                 "sensitivity": 0.26, "specificity": 0.86,
                 "TP": 3, "FP": 4, "FN": 5, "TN": 12}
                for name in load.MODELS.values()
            ]
        ).to_csv(d / "roc_summary.csv", index=False)
        pd.DataFrame(
            [
                {"model": name, "probabilities": kind, "platt_a": -1.2, "platt_b": -0.11,
                 "brier": 0.22, "log_loss": 0.64, "calibration_slope": 0.7,
                 "calibration_intercept": -0.18, "mean_p": 0.37, "observed_rate": 0.36}
                for name in load.MODELS.values()
                for kind in ("uncalibrated", "calibrated")
            ]
        ).to_csv(d / "calibration.csv", index=False)
    return d


@pytest.fixture
def source_tree(tmp_path: Path) -> Path:
    """A three-variant synthetic outputs/ tree."""
    root = tmp_path / "outputs"
    write_variant(root, "13_fixed_split", seed=1, optional=True)
    write_variant(root, "13_fixed_split_corrected", seed=2)
    write_variant(root, "13_fixed_split_calibrated_seed2029", seed=3, optional=True)
    return root


@pytest.fixture
def write_synthetic_variant():
    return write_variant
