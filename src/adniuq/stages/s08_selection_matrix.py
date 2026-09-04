from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from ..features import modality_of
from ..io import write_csv, write_excel
from ..paths import (
    SELECTION_MATRIX_CSV,
    SELECTION_MATRIX_PNG,
    SELECTION_MATRIX_XLSX,
    ensure_output_dirs,
    feature_selection_xlsx,
    require,
)
from .s06_individual_models import MODELS

# rows are ordered cheapest-first so the matrix reads in the order a clinic would
# buy the tests, not in the order the models happen to score
ROW_ORDER = ["mmse", "mri", "csf", "mmse_mri", "mmse_mri_csf"]
MODALITY_ORDER = {"MMSE": 0, "MRI": 1, "CSF": 2}


def selected_features() -> dict:
    """{display name -> ordered list of features the model kept}."""
    out = {}
    for key in ROW_ORDER:
        path = feature_selection_xlsx(key)
        require(path)
        kept = pd.read_excel(path, sheet_name="non_zero")
        out[MODELS[key]["display"]] = list(kept["feature"])
    return out


def build_matrix(kept: dict) -> pd.DataFrame:
    """Models on the rows, the union of retained features on the columns."""
    union = sorted({f for feats in kept.values() for f in feats})
    matrix = pd.DataFrame(
        {f: [1 if f in kept[m] else 0 for m in kept] for f in union},
        index=list(kept),
        dtype=int,
    )
    # columns: most widely shared first, then grouped by modality, then by name.
    # this puts the features several models agree on at the left-hand edge.
    shared = matrix.sum(axis=0)
    order = sorted(
        union,
        key=lambda f: (-int(shared[f]), MODALITY_ORDER.get(modality_of(f), 9), f),
    )
    return matrix[order]


def long_form(matrix: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature in matrix.columns:
        picks = [m for m in matrix.index if matrix.at[m, feature]]
        rows.append({
            "feature": feature,
            "modality": modality_of(feature),
            "n_models": len(picks),
            "models": ", ".join(picks),
        })
    return pd.DataFrame(rows)


def plot_matrix(matrix: pd.DataFrame, out_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    ink, surface = "#1a1a1a", "#ffffff"
    palette = {"MMSE": "#b8860b", "MRI": "#1f4e79", "CSF": "#0f7b6c"}

    # sized for a rotated full-page placement in the write-up: at roughly 9.4in the
    # figure needs almost no scaling, so the column labels stay legible on the page
    n_rows, n_cols = matrix.shape
    fig_w = max(7.5, 0.115 * n_cols + 2.5)
    fig = plt.figure(figsize=(fig_w, 2.9))
    fig.patch.set_facecolor(surface)
    ax = fig.add_subplot(111)
    ax.set_facecolor(surface)

    values = matrix.to_numpy()
    # one cell colour per modality so the blocks are readable without a legend lookup
    tinted = np.zeros_like(values, dtype=float)
    mods = [modality_of(c) for c in matrix.columns]
    for j, mod in enumerate(mods):
        tinted[:, j] = values[:, j] * (MODALITY_ORDER.get(mod, 9) + 1)

    cmap = ListedColormap([surface] + [palette[m] for m in ("MMSE", "MRI", "CSF")])
    ax.pcolormesh(tinted[::-1], cmap=cmap, vmin=0, vmax=3,
                  edgecolors="#dcdcdc", linewidth=0.6)

    ax.set_xticks(np.arange(n_cols) + 0.5)
    ax.set_xticklabels(matrix.columns, rotation=90, fontsize=6.4, color=ink)
    ax.set_yticks(np.arange(n_rows) + 0.5)
    ax.set_yticklabels(list(matrix.index)[::-1], fontsize=9, color=ink)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)

    for j, mod in enumerate(mods):
        ax.get_xticklabels()[j].set_color(palette.get(mod, ink))

    # legend sits above the grid: the rotated column labels below it are long enough
    # that anything anchored under the axes collides with them
    handles = [plt.Rectangle((0, 0), 1, 1, color=palette[m]) for m in ("MMSE", "MRI", "CSF")]
    ax.legend(handles, ["MMSE", "MRI", "CSF"], loc="lower left",
              bbox_to_anchor=(0, 1.01), ncol=3, frameon=False, fontsize=8.5,
              handlelength=1.1, columnspacing=1.4)

    ax.set_title(
        "Which features each model retains  -  "
        f"{n_cols} features selected by at least one model",
        fontsize=11, fontweight="bold", color=ink, pad=26,
    )

    fig.savefig(out_path, dpi=200, facecolor=surface,
                bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def main(argv: list | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="s08_selection_matrix",
        description="Cross-tabulate which features each of the five models retains.",
    )
    parser.parse_args(argv)

    ensure_output_dirs()

    print("=" * 90)
    print("SELECTION MATRIX  -  models on the rows, retained features on the columns")
    print("=" * 90)

    kept = selected_features()
    matrix = build_matrix(kept)
    detail = long_form(matrix)

    for model, feats in kept.items():
        print(f"  {model:<14} {len(feats):>3} retained")
    print(f"\n  union across models : {matrix.shape[1]}")
    print(f"  retained by 2+      : {int((detail.n_models >= 2).sum())}")
    print(f"  retained by 3+      : {int((detail.n_models >= 3).sum())}")

    core = detail[detail.n_models >= 3]
    if len(core):
        print("\n  retained by three or more models:")
        for row in core.itertuples():
            print(f"    {row.feature:<18} {row.modality:<5} {row.models}")

    out = matrix.copy()
    out.insert(0, "model", out.index)
    write_csv(out, SELECTION_MATRIX_CSV)
    write_excel(
        {
            "matrix": out,
            "by_feature": detail.sort_values(["n_models", "modality", "feature"],
                                             ascending=[False, True, True]),
            "totals": pd.DataFrame({
                "model": list(matrix.index),
                "n_retained": [int(matrix.loc[m].sum()) for m in matrix.index],
            }),
        },
        SELECTION_MATRIX_XLSX,
    )
    plot_matrix(matrix, SELECTION_MATRIX_PNG)

    print(f"\n  matrix  -> {SELECTION_MATRIX_CSV.name}")
    print(f"  excel   -> {SELECTION_MATRIX_XLSX.name}")
    print(f"  heatmap -> {SELECTION_MATRIX_PNG.name}")


if __name__ == "__main__":
    main()
