#!/usr/bin/env python3
"""Load the 15 `outputs/13_fixed_split*` variants into explorer/data/adni.db.

Offline, idempotent, and never a running service. See explorer/PLAN.md §5.

Usage (from the repository root or from explorer/):
    python explorer/loader/load.py                 # load, then run the §5.2 gate
    python explorer/loader/load.py --no-verify     # load only
    python explorer/loader/load.py --source DIR --db FILE
"""

from __future__ import annotations

import argparse
import math
import re
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------
# Paths, resolved relative to this file so the loader works from anywhere
# (PLAN.md: paths are relative to explorer/, never absolute, never ~-rooted).
# --------------------------------------------------------------------------
LOADER_DIR = Path(__file__).resolve().parent
EXPLORER_DIR = LOADER_DIR.parent
REPO_ROOT = EXPLORER_DIR.parent

DEFAULT_SOURCE = REPO_ROOT / "outputs"
DEFAULT_DB = EXPLORER_DIR / "data" / "adni.db"

# The schema lives in exactly one place: the SQL that drizzle-kit generates from
# web/src/db/schema.ts (PLAN.md §9.2). There is no second hand-written
# schema.sql for this loader, because two copies of a schema drift. Applying the
# generated file needs no Node — just the committed .sql.
MIGRATIONS_DIR = EXPLORER_DIR / "web" / "src" / "db" / "migrations"

SOURCE_GLOB = "13_fixed_split*"

# --------------------------------------------------------------------------
# The five models, as column prefix -> display name.
#
# These prefixes are NOT safe to match with str.startswith: "mmse_" also
# prefixes "mmse_mri_" and "mmse_mri_csf_". Every column name is therefore
# constructed explicitly as f"{prefix}_{field}" (PLAN.md §5.1 step 3).
# --------------------------------------------------------------------------
MODELS: dict[str, str] = {
    "mmse": "MMSE",
    "mri": "MRI",
    "csf": "CSF",
    "mmse_mri": "MMSE+MRI",
    "mmse_mri_csf": "MMSE+MRI+CSF",
}
PREDICTION_FIELDS = ("p_converter", "confidence", "band", "pred", "correct")

# hierarchy name -> ordered (hop, model display name) chain
HIERARCHIES: dict[str, tuple[tuple[int, str], ...]] = {
    "modality": ((1, "MMSE"), (2, "MRI"), (3, "CSF")),
    "fusion": ((1, "MMSE"), (2, "MMSE+MRI"), (3, "MMSE+MRI+CSF")),
}
ROUTING_FIELDS = ("decided_by", "decided_at_hop", "final_pred", "final_correct")

REQUIRED_FILES = (
    "model_results.csv",
    "test_predictions.csv",
    "hierarchy_routing.csv",
    "fixed_split.csv",
)

# bare name, then the three optional suffix groups, in a fixed order
SLUG_RE = re.compile(
    r"^13_fixed_split"
    r"(?:_(?P<method>corrected|calibrated))?"
    r"(?:_(?P<split>60_40|70_30))?"
    r"(?:_seed(?P<seed>\d{4}))?$"
)

DEFAULT_METHOD = "baseline"
DEFAULT_SPLIT = "50/50"
DEFAULT_SEED = 2026


class LoaderError(RuntimeError):
    """Raised for anything that should stop the load with a clear message."""


@dataclass(frozen=True)
class Variant:
    """One source directory, parsed."""

    source_dir: str
    method: str
    train_split: str
    seed: int

    @property
    def slug(self) -> str:
        return f"{self.method}-{self.train_split.replace('/', '-')}-{self.seed}"


# --------------------------------------------------------------------------
# Directory-name parsing (PLAN.md §3.2)
# --------------------------------------------------------------------------
def parse_variant(dir_name: str) -> Variant:
    """Parse `13_fixed_split[_method][_split][_seedNNNN]` into its three axes.

    Unrecognised names raise rather than being silently defaulted: a directory
    this parser does not understand is a directory whose data would be filed
    under the wrong experiment.
    """
    match = SLUG_RE.match(dir_name)
    if match is None:
        raise LoaderError(
            f"cannot parse variant directory name {dir_name!r}. Expected "
            "13_fixed_split with optional _corrected|_calibrated, "
            "_60_40|_70_30 and _seedNNNN suffixes, in that order."
        )
    split = match.group("split")
    return Variant(
        source_dir=dir_name,
        method=match.group("method") or DEFAULT_METHOD,
        train_split=split.replace("_", "/") if split else DEFAULT_SPLIT,
        seed=int(match.group("seed")) if match.group("seed") else DEFAULT_SEED,
    )


def discover_variants(source: Path) -> list[Variant]:
    """Find and parse every source directory, sorted by name for stable ids."""
    if not source.is_dir():
        raise LoaderError(
            f"source directory {source} does not exist. The explorer reads this "
            "repository's outputs/ tree, which is untracked by design (see "
            "explorer/CLAUDE.md) — run the pipeline, or pass --source."
        )
    dirs = sorted(p for p in source.glob(SOURCE_GLOB) if p.is_dir())
    if not dirs:
        raise LoaderError(
            f"no directories matching {SOURCE_GLOB!r} under {source}. Refusing "
            "to build an empty database."
        )
    variants = [parse_variant(p.name) for p in dirs]
    for variant in variants:
        missing = [f for f in REQUIRED_FILES if not (source / variant.source_dir / f).is_file()]
        if missing:
            raise LoaderError(
                f"{variant.source_dir} is missing required file(s): {', '.join(missing)}"
            )
    slugs = [v.slug for v in variants]
    duplicates = sorted({s for s in slugs if slugs.count(s) > 1})
    if duplicates:
        raise LoaderError(f"two source directories parse to the same slug: {duplicates}")
    return variants


# --------------------------------------------------------------------------
# Unpivots (PLAN.md §5.1 steps 3-4)
# --------------------------------------------------------------------------
def unpivot_predictions(wide: pd.DataFrame) -> pd.DataFrame:
    """Wide test_predictions.csv -> one row per (rid, model).

    Columns are named explicitly; nothing is matched by prefix.
    """
    missing = [
        col
        for prefix in MODELS
        for field in PREDICTION_FIELDS
        if (col := f"{prefix}_{field}") not in wide.columns
    ]
    for col in ("RID", "gold", "y"):
        if col not in wide.columns:
            missing.append(col)
    if missing:
        raise LoaderError(f"test_predictions.csv is missing column(s): {', '.join(missing)}")

    frames = []
    for prefix, display in MODELS.items():
        block = pd.DataFrame(
            {
                "rid": wide["RID"],
                "model": display,
                "gold": wide["gold"],
                "y": wide["y"],
                **{field: wide[f"{prefix}_{field}"] for field in PREDICTION_FIELDS},
            }
        )
        frames.append(block)
    out = pd.concat(frames, ignore_index=True)
    return out[["rid", "model", "gold", "y", *PREDICTION_FIELDS]]


def unpivot_routing(wide: pd.DataFrame) -> pd.DataFrame:
    """Wide hierarchy_routing.csv -> one row per (rid, hierarchy)."""
    missing = [
        col
        for hierarchy in HIERARCHIES
        for field in ROUTING_FIELDS
        if (col := f"{hierarchy}_{field}") not in wide.columns
    ]
    for col in ("RID", "gold"):
        if col not in wide.columns:
            missing.append(col)
    if missing:
        raise LoaderError(f"hierarchy_routing.csv is missing column(s): {', '.join(missing)}")

    frames = []
    for hierarchy in HIERARCHIES:
        block = pd.DataFrame(
            {
                "rid": wide["RID"],
                "hierarchy": hierarchy,
                "gold": wide["gold"],
                **{field: wide[f"{hierarchy}_{field}"] for field in ROUTING_FIELDS},
            }
        )
        frames.append(block)
    out = pd.concat(frames, ignore_index=True)
    return out[["rid", "hierarchy", "gold", *ROUTING_FIELDS]]


def build_models(results: pd.DataFrame, roc_summary: pd.DataFrame | None) -> pd.DataFrame:
    """model_results.csv, left-joined with roc_summary.csv where present."""
    models = results.rename(columns={"model": "name"})
    if roc_summary is not None:
        extra = roc_summary.rename(
            columns={
                "model": "name",
                "TP": "tp",
                "FP": "fp",
                "FN": "fn",
                "TN": "tn",
                "roc_auc": "roc_auc_summary",
            }
        )
        models = models.merge(extra, on="name", how="left")
        # model_results.csv is authoritative for roc_auc; roc_summary agrees to
        # 4dp but we do not want two columns of the same thing.
        models = models.drop(columns=["roc_auc_summary"])
    for col in (
        "lam",
        "n_features",
        "n_nonzero",
        "roc_auc",
        "accuracy",
        "max_confidence",
        "auc_ci_lo",
        "auc_ci_hi",
        "sensitivity",
        "specificity",
        "tp",
        "fp",
        "fn",
        "tn",
    ):
        if col not in models.columns:
            models[col] = None
    return models


# --------------------------------------------------------------------------
# Database
# --------------------------------------------------------------------------
def _clean(value):
    """SQLite-safe scalar: NaN/inf -> NULL, numpy scalars -> Python scalars."""
    if value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if pd.isna(value):
        return None
    item = getattr(value, "item", None)
    return item() if callable(item) else value


def _rows(frame: pd.DataFrame, columns: list[str], experiment_id: int) -> list[tuple]:
    return [
        (experiment_id, *(_clean(row[c]) for c in columns))
        for row in frame.to_dict("records")
    ]


def migration_files() -> list[Path]:
    """The generated migrations, in the order drizzle-kit numbers them."""
    if not MIGRATIONS_DIR.is_dir():
        raise LoaderError(
            f"no migrations directory at {MIGRATIONS_DIR}. The schema is generated "
            "from web/src/db/schema.ts — run `npm run db:generate` in explorer/web."
        )
    files = sorted(MIGRATIONS_DIR.glob("*.sql"))
    if not files:
        raise LoaderError(f"no .sql migrations in {MIGRATIONS_DIR}")
    return files


def create_schema(conn: sqlite3.Connection) -> None:
    """Apply every generated migration in order.

    `--> statement-breakpoint` is a SQL comment, so executescript handles the
    files as drizzle-kit writes them, with no parsing on our side.
    """
    conn.executescript("PRAGMA journal_mode = WAL;")
    for path in migration_files():
        conn.executescript(path.read_text())


def _read_optional(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.is_file() else None


def load_variant(
    conn: sqlite3.Connection, source: Path, variant: Variant, experiment_id: int
) -> dict[str, int]:
    """Load one variant. Idempotent: deletes this experiment's rows first."""
    d = source / variant.source_dir

    predictions = unpivot_predictions(pd.read_csv(d / "test_predictions.csv"))
    routing = unpivot_routing(pd.read_csv(d / "hierarchy_routing.csv"))
    models = build_models(
        pd.read_csv(d / "model_results.csv"), _read_optional(d / "roc_summary.csv")
    )
    split = pd.read_csv(d / "fixed_split.csv")
    test_n = int((split["split"] == "test").sum())
    roc_points = _read_optional(d / "roc_all_models.csv")
    calibration = _read_optional(d / "calibration.csv")

    if len(predictions) != test_n * len(MODELS):
        raise LoaderError(
            f"{variant.source_dir}: unpivot produced {len(predictions)} prediction rows, "
            f"expected {test_n} test subjects x {len(MODELS)} models = {test_n * len(MODELS)}"
        )

    for table in ("predictions", "routing", "roc_points", "calibration", "models"):
        conn.execute(f"DELETE FROM {table} WHERE experiment_id = ?", (experiment_id,))
    conn.execute("DELETE FROM experiments WHERE id = ?", (experiment_id,))

    conn.execute(
        "INSERT INTO experiments (id, slug, method, train_split, seed, test_n, source_dir)"
        " VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            experiment_id,
            variant.slug,
            variant.method,
            variant.train_split,
            variant.seed,
            test_n,
            variant.source_dir,
        ),
    )
    conn.executemany(
        "INSERT INTO models (experiment_id, name, lam, n_features, n_nonzero, roc_auc,"
        " accuracy, max_confidence, auc_ci_lo, auc_ci_hi, sensitivity, specificity,"
        " tp, fp, fn, tn) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        _rows(
            models,
            [
                "name",
                "lam",
                "n_features",
                "n_nonzero",
                "roc_auc",
                "accuracy",
                "max_confidence",
                "auc_ci_lo",
                "auc_ci_hi",
                "sensitivity",
                "specificity",
                "tp",
                "fp",
                "fn",
                "tn",
            ],
            experiment_id,
        ),
    )
    conn.executemany(
        "INSERT INTO predictions (experiment_id, rid, model, gold, y, p_converter,"
        " confidence, band, pred, correct) VALUES (?,?,?,?,?,?,?,?,?,?)",
        _rows(predictions, ["rid", "model", "gold", "y", *PREDICTION_FIELDS], experiment_id),
    )
    conn.executemany(
        "INSERT INTO routing (experiment_id, rid, hierarchy, gold, decided_by,"
        " decided_at_hop, final_pred, final_correct) VALUES (?,?,?,?,?,?,?,?)",
        _rows(routing, ["rid", "hierarchy", "gold", *ROUTING_FIELDS], experiment_id),
    )
    if roc_points is not None:
        conn.executemany(
            "INSERT INTO roc_points (experiment_id, model, fpr, tpr, threshold)"
            " VALUES (?,?,?,?,?)",
            _rows(roc_points, ["model", "fpr", "tpr", "threshold"], experiment_id),
        )
    if calibration is not None:
        conn.executemany(
            "INSERT INTO calibration (experiment_id, model, probabilities, platt_a,"
            " platt_b, brier, log_loss, calibration_slope, calibration_intercept,"
            " mean_p, observed_rate) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            _rows(
                calibration,
                [
                    "model",
                    "probabilities",
                    "platt_a",
                    "platt_b",
                    "brier",
                    "log_loss",
                    "calibration_slope",
                    "calibration_intercept",
                    "mean_p",
                    "observed_rate",
                ],
                experiment_id,
            ),
        )

    return {
        "models": len(models),
        "predictions": len(predictions),
        "routing": len(routing),
        "roc_points": 0 if roc_points is None else len(roc_points),
        "calibration": 0 if calibration is None else len(calibration),
    }


def load_all(source: Path, db_path: Path, *, fresh: bool = True) -> list[Variant]:
    variants = discover_variants(source)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if fresh:
        # The generated migrations are CREATE-only, so a rebuild starts from no
        # file at all rather than from DROP TABLE statements.
        for suffix in ("", "-wal", "-shm"):
            db_path.with_name(db_path.name + suffix).unlink(missing_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        if fresh:
            create_schema(conn)
        totals: dict[str, int] = {}
        for experiment_id, variant in enumerate(variants, start=1):
            counts = load_variant(conn, source, variant, experiment_id)
            for key, value in counts.items():
                totals[key] = totals.get(key, 0) + value
            print(
                f"  [{experiment_id:2d}/{len(variants)}] {variant.source_dir:38s} "
                f"{variant.slug:28s} {counts['predictions']:5d} predictions"
            )
        conn.commit()
    finally:
        conn.close()
    print(
        f"\n{len(variants)} experiments, "
        + ", ".join(f"{v} {k}" for k, v in sorted(totals.items()))
        + f"\n-> {db_path}"
    )
    return variants


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="skip the PLAN.md §5.2 reconciliation gate",
    )
    args = parser.parse_args(argv)

    try:
        load_all(args.source, args.db)
    except LoaderError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.no_verify:
        return 0
    from verify import verify  # local import: verification is optional at load time

    return 0 if verify(args.db, args.source) else 2


if __name__ == "__main__":
    sys.path.insert(0, str(LOADER_DIR))
    raise SystemExit(main())
