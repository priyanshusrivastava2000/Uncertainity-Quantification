"""The two unpivots (PLAN.md §5.1 steps 3-4, §8.1).

The other place a silent bug hides. The trap is that "mmse_" also prefixes
"mmse_mri_" and "mmse_mri_csf_", so any prefix-matching implementation
silently mixes three models' columns together.
"""

import pandas as pd
import pytest

from conftest import make_wide_predictions, make_wide_routing


def test_shape_is_one_row_per_subject_and_model(loader):
    wide = make_wide_predictions(n=10)
    long = loader.unpivot_predictions(wide)
    assert len(long) == 10 * len(loader.MODELS)
    assert set(long["model"]) == set(loader.MODELS.values())
    assert long.groupby("model").size().unique().tolist() == [10]


def test_values_land_against_the_right_model(loader):
    """The prefix trap, stated as a test.

    Every model gets distinct sentinel values; if columns were matched by
    prefix, MMSE would pick up MMSE+MRI's or MMSE+MRI+CSF's.
    """
    wide = make_wide_predictions(n=1)
    sentinels = {}
    for i, prefix in enumerate(loader.MODELS):
        sentinels[prefix] = round(0.1 + i / 10, 4)
        wide.loc[0, f"{prefix}_p_converter"] = sentinels[prefix]
        wide.loc[0, f"{prefix}_band"] = f"band-{prefix}"

    long = loader.unpivot_predictions(wide).set_index("model")
    for prefix, display in loader.MODELS.items():
        assert long.loc[display, "p_converter"] == sentinels[prefix]
        assert long.loc[display, "band"] == f"band-{prefix}"


def test_subject_level_columns_are_repeated_not_reassigned(loader):
    wide = make_wide_predictions(n=6)
    long = loader.unpivot_predictions(wide)
    per_subject = long.groupby("rid")[["gold", "y"]].nunique()
    assert (per_subject == 1).all().all()


def test_missing_model_column_is_reported_by_name(loader):
    wide = make_wide_predictions(n=3).drop(columns=["mmse_mri_band"])
    with pytest.raises(loader.LoaderError, match="mmse_mri_band"):
        loader.unpivot_predictions(wide)


def test_routing_unpivot_gives_two_rows_per_subject(loader):
    wide = make_wide_predictions(n=8)
    long = loader.unpivot_routing(make_wide_routing(wide))
    assert len(long) == 8 * len(loader.HIERARCHIES)
    assert set(long["hierarchy"]) == set(loader.HIERARCHIES)
    assert long.groupby("rid").size().unique().tolist() == [len(loader.HIERARCHIES)]


def test_routing_values_land_against_the_right_hierarchy(loader):
    wide = make_wide_routing(make_wide_predictions(n=1))
    wide.loc[0, "modality_decided_by"] = "MODALITY-SENTINEL"
    wide.loc[0, "fusion_decided_by"] = "FUSION-SENTINEL"
    wide.loc[0, "modality_decided_at_hop"] = 1
    wide.loc[0, "fusion_decided_at_hop"] = 3

    long = loader.unpivot_routing(wide).set_index("hierarchy")
    assert long.loc["modality", "decided_by"] == "MODALITY-SENTINEL"
    assert long.loc["fusion", "decided_by"] == "FUSION-SENTINEL"
    assert long.loc["modality", "decided_at_hop"] == 1
    assert long.loc["fusion", "decided_at_hop"] == 3


def test_missing_routing_column_is_reported_by_name(loader):
    wide = make_wide_routing(make_wide_predictions(n=3)).drop(columns=["fusion_final_pred"])
    with pytest.raises(loader.LoaderError, match="fusion_final_pred"):
        loader.unpivot_routing(wide)


def test_roc_summary_is_left_joined_where_present(loader):
    results = pd.DataFrame(
        [{"model": name, "lam": 1.0, "n_features": 3, "n_nonzero": 2,
          "roc_auc": 0.6, "accuracy": 0.6, "max_confidence": 0.9}
         for name in loader.MODELS.values()]
    )
    summary = pd.DataFrame(
        [{"model": "MMSE", "roc_auc": 0.6, "auc_ci_lo": 0.5, "auc_ci_hi": 0.7,
          "sensitivity": 0.3, "specificity": 0.8, "TP": 1, "FP": 2, "FN": 3, "TN": 4}]
    )
    models = loader.build_models(results, summary).set_index("name")
    assert models.loc["MMSE", "tp"] == 1
    assert pd.isna(models.loc["CSF", "tp"])
    assert "roc_auc_summary" not in models.columns


def test_models_has_every_column_when_roc_summary_is_absent(loader):
    results = pd.DataFrame(
        [{"model": name, "lam": 1.0, "n_features": 3, "n_nonzero": 2,
          "roc_auc": 0.6, "accuracy": 0.6, "max_confidence": 0.9}
         for name in loader.MODELS.values()]
    )
    models = loader.build_models(results, None)
    for col in ("tp", "fp", "fn", "tn", "auc_ci_lo", "sensitivity"):
        assert col in models.columns
