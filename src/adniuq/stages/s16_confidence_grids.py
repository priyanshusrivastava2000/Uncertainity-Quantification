from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from ..figures import plot_confidence_grid
from ..io import write_csv
from ..paths import require
from .s10_modality_handoff import name
from .s13_hop_outcome_maps import ROWS, UNSURE_ROWS, hop_counts
from .s14_fixed_split import split_label, split_paths
from .s15_fixed_split_hops import HIERARCHIES

# 2x2 heatmaps on a fixed split of stage 14: confident / underconfident against
# correct / incorrect. One figure for the standalone classifiers on the whole test
# set, and one per hierarchy with a panel for every hop (the patients who reached it).
# Every figure shares one shade scale, so a cell's darkness means the same count.

STANDALONE = ["csf", "mmse_mri_csf"]
GROUPS = (ROWS[0], ROWS[1], UNSURE_ROWS[0], UNSURE_ROWS[1])


def grid(block: pd.DataFrame) -> np.ndarray:
    """A hop's counts as [[conf correct, conf incorrect], [under correct, under incorrect]]."""
    n = block.groupby("group")["n"].sum()
    return np.array([int(n[g]) for g in GROUPS]).reshape(2, 2)


def main(argv: list | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="s16_confidence_grids",
        description="2x2 confident/underconfident x correct/incorrect heatmaps for the "
                    "standalone CSF and MMSE+MRI+CSF classifiers and every hop of both "
                    "hierarchies, on a fixed split of stage 14.",
    )
    parser.add_argument("--hi", type=float, default=0.70,
                        help="confidence a model must reach to keep a patient")
    parser.add_argument("--out", default=None,
                        help="the split's directory, as given to stage 14 "
                             "(default outputs/13_fixed_split, the 50-50)")
    args = parser.parse_args(argv)
    paths = split_paths(args.out)
    require(paths.split_csv, paths.predictions_csv)

    preds = pd.read_csv(paths.predictions_csv)
    split_df = pd.read_csv(paths.split_csv)
    out_dir = paths.root / "confidence_grids"
    out_dir.mkdir(parents=True, exist_ok=True)

    figures = {"standalone": [(f"{name(k)} alone",
                               grid(hop_counts(preds, [k], args.hi)))
                              for k in STANDALONE]}
    for sheet, chain in HIERARCHIES.items():
        counts = hop_counts(preds, chain, args.hi)
        figures[f"hierarchy_{sheet.split()[0].lower()}"] = [
            (f"hop {hop}: {block.iloc[0]['model']}", grid(block))
            for hop, block in counts.groupby("hop", sort=True)]

    print("=" * 92)
    print(f"CONFIDENCE GRIDS  -  {split_label(split_df)} split, test n={len(preds)}, "
          f"gate {args.hi:.2f}")
    print("=" * 92)
    peak = max(int(cells.max()) for panels in figures.values() for _, cells in panels)
    rows = []
    for stem, panels in figures.items():
        plot_confidence_grid(panels, peak, out_dir / f"{stem}.png")
        print(f"\n  {stem}")
        for label, cells in panels:
            (cc, ci), (uc, ui) = cells
            print(f"    {label:<30} confident {cc:>3} right {ci:>3} wrong   "
                  f"underconfident {uc:>3} right {ui:>3} wrong   (n={cells.sum()})")
            rows.append({"figure": stem, "panel": label, "n": int(cells.sum()),
                         "confident_correct": cc, "confident_incorrect": ci,
                         "underconfident_correct": uc, "underconfident_incorrect": ui})
    write_csv(pd.DataFrame(rows), out_dir / "confidence_grids.csv")
    print(f"\n  written to {out_dir}:")
    for stem in figures:
        print(f"    {stem}.png")
    print("    confidence_grids.csv")


if __name__ == "__main__":
    main()
