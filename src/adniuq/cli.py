from __future__ import annotations

import importlib
import sys

from .stages import STAGES


def _calibrated(seed: int) -> str:
    """The calibrated split's directory; seed 2026 is the original 50-50 split."""
    return "13_fixed_split_calibrated" + ("" if seed == 2026 else f"_seed{seed}")


PIPELINE = (
    ("s01_baseline_data", []),
    ("s02_trimodal_baseline", []),
    ("s03_conversion_labels", []),
    ("s04_mmse_conversion", []),
    ("s05_modality_conversion", ["--modality", "mri"]),
    ("s05_modality_conversion", ["--modality", "csf"]),
    ("s06_individual_models", []),
    ("s07_feature_selection", []),
    ("s08_selection_matrix", []),
    ("s09_cross_validation", []),
    ("s10_modality_handoff", []),
    ("s11_fusion_handoff", []),
    ("s12_confident_audit", []),
    ("s13_hop_outcome_maps", []),
    ("s14_fixed_split", []),
    ("s15_fixed_split_hops", []),
    ("s16_confidence_grids", []),
    # the same 50-50 split with the class imbalance taken out of the probabilities
    ("s14_fixed_split", ["--prior-correct", "--out", "13_fixed_split_corrected"]),
    ("s15_fixed_split_hops", ["--out", "13_fixed_split_corrected"]),
    ("s16_confidence_grids", ["--out", "13_fixed_split_corrected"]),
    # five more prior-corrected 50-50 splits, then everything across all six
    *[step for seed in range(2027, 2032) for step in (
        ("s14_fixed_split", ["--prior-correct", "--seed", str(seed),
                             "--out", f"13_fixed_split_corrected_seed{seed}"]),
        ("s15_fixed_split_hops", ["--out", f"13_fixed_split_corrected_seed{seed}"]),
    )],
    # the same six splits, Platt-calibrated before the prior correction
    *[step for seed in range(2026, 2032) for step in (
        ("s14_fixed_split", ["--calibrate", "sigmoid", "--prior-correct",
                             "--seed", str(seed), "--out", _calibrated(seed)]),
        ("s15_fixed_split_hops", ["--out", _calibrated(seed)]),
    )],
    ("s16_confidence_grids", ["--out", "13_fixed_split_calibrated"]),
    ("s17_robustness", []),
    ("s18_results", []),
)

USAGE = (
    "usage: adniuq <stage> [stage options]\n"
    "       adniuq all            run every stage in order\n"
    "       adniuq list           list the available stages\n\n"
    "stages:\n  " + "\n  ".join(STAGES)
)


def run_stage(name: str, argv: list) -> None:
    module = importlib.import_module(f".stages.{name}", package="adniuq")
    module.main(argv)


def main(argv: list | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(USAGE)
        return 0

    command, rest = argv[0], argv[1:]

    if command == "list":
        print("\n".join(STAGES))
        return 0

    if command == "all":
        if rest:
            print(f"[error] 'all' takes no options: {rest}", file=sys.stderr)
            return 2
        for name, stage_args in PIPELINE:
            print(f"\n{'#' * 92}\n### {name} {' '.join(stage_args)}\n{'#' * 92}")
            run_stage(name, stage_args)
        return 0

    if command not in STAGES:
        print(f"[error] unknown stage: {command}\n\n{USAGE}", file=sys.stderr)
        return 2

    run_stage(command, rest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
