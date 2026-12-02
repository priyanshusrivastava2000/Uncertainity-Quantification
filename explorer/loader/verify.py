#!/usr/bin/env python3
"""The PLAN.md §5.2 verification gate.

Everything downstream of the loader trusts that the two unpivots are correct.
The only honest proof of that is to re-derive, in SQL over the loaded rows, the
three aggregate CSVs the pipeline wrote independently, and require an exact
match. Those CSVs are deliberately not loaded as tables (PLAN.md §4.1) — here
they are used as an oracle.

Usage:
    python explorer/loader/verify.py [--db FILE] [--source DIR]
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import pandas as pd

LOADER_DIR = Path(__file__).resolve().parent
EXPLORER_DIR = LOADER_DIR.parent
REPO_ROOT = EXPLORER_DIR.parent

DEFAULT_DB = EXPLORER_DIR / "data" / "adni.db"
DEFAULT_SOURCE = REPO_ROOT / "outputs"

EXPECTED_EXPERIMENTS = 15
MODELS_PER_EXPERIMENT = 5

HIERARCHIES: dict[str, tuple[tuple[int, str], ...]] = {
    "modality": ((1, "MMSE"), (2, "MRI"), (3, "CSF")),
    "fusion": ((1, "MMSE"), (2, "MMSE+MRI"), (3, "MMSE+MRI+CSF")),
}

KEY = ["hop", "model", "group", "gold"]


class Gate:
    """Collects pass/fail checks and prints them as they are decided."""

    def __init__(self) -> None:
        self.failures: list[str] = []

    def check(self, ok: bool, label: str, detail: str = "") -> bool:
        print(f"  {'PASS' if ok else 'FAIL'}  {label}")
        if not ok:
            if detail:
                print("\n".join(f"        {line}" for line in detail.splitlines()))
            self.failures.append(label)
        return ok


def _frame(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> pd.DataFrame:
    return pd.read_sql_query(sql, conn, params=params)


def _compare(got: pd.DataFrame, expected: pd.DataFrame, key: list[str]) -> str:
    """Return '' when the two frames agree on `key` + n, else a diff report.

    A key absent from one side counts as zero, not as a mismatch: the source
    CSVs carry explicit zero rows (`confident, incorrect` with n = 0, say)
    where a SQL GROUP BY simply yields no row. Both say the same thing.
    """
    merged = got.merge(expected, on=key, how="outer", suffixes=("_got", "_csv"))
    merged[["n_got", "n_csv"]] = merged[["n_got", "n_csv"]].fillna(0).astype(int)
    bad = merged[merged["n_got"] != merged["n_csv"]]
    if bad.empty:
        return ""
    return bad[[*key, "n_got", "n_csv"]].to_string(index=False)


def confidence_bands(conn: sqlite3.Connection, experiment_id: int) -> pd.DataFrame:
    """Re-derive confidence_counts.csv: model x band x outcome x gold."""
    return _frame(
        conn,
        """
        SELECT model,
               band,
               CASE correct WHEN 1 THEN 'correct' ELSE 'incorrect' END AS outcome,
               gold,
               COUNT(*) AS n
        FROM predictions
        WHERE experiment_id = ?
        GROUP BY model, band, outcome, gold
        """,
        (experiment_id,),
    )


def hierarchy_flow(
    conn: sqlite3.Connection, experiment_id: int, hierarchy: str
) -> pd.DataFrame:
    """Re-derive hierarchy_{modality,fusion}_counts.csv from predictions + routing.

    At hop 1 every test subject is incoming. A subject confident at a hop is
    decided there; an underconfident one is handed on, so the incoming set at
    hop k is exactly the subjects underconfident at every earlier hop.
    """
    chain = HIERARCHIES[hierarchy]
    rows: list[dict] = []
    incoming_sql = ""
    incoming_params: list = []

    for hop, model in chain:
        grouped = _frame(
            conn,
            f"""
            SELECT p.gold,
                   p.band,
                   p.correct,
                   COUNT(*) AS n
            FROM predictions p
            WHERE p.experiment_id = ? AND p.model = ? {incoming_sql}
            GROUP BY p.gold, p.band, p.correct
            """,
            (experiment_id, model, *incoming_params),
        )
        for gold, block in grouped.groupby("gold"):
            confident = block[block["band"] == "confident"]
            under = block[block["band"] != "confident"]

            def total(frame: pd.DataFrame, correct: int | None = None) -> int:
                if correct is not None:
                    frame = frame[frame["correct"] == correct]
                return int(frame["n"].sum())

            rows += [
                {"hop": hop, "model": model, "group": "confident, correct",
                 "gold": gold, "n": total(confident, 1)},
                {"hop": hop, "model": model, "group": "confident, incorrect",
                 "gold": gold, "n": total(confident, 0)},
                {"hop": hop, "model": model, "group": "handed on",
                 "gold": gold, "n": total(under)},
                {"hop": hop, "model": model, "group": "underconfident, correct",
                 "gold": gold, "n": total(under, 1)},
                {"hop": hop, "model": model, "group": "underconfident, incorrect",
                 "gold": gold, "n": total(under, 0)},
            ]

        incoming_sql += (
            " AND p.rid IN (SELECT rid FROM predictions WHERE experiment_id = ?"
            " AND model = ? AND band != 'confident')"
        )
        incoming_params += [experiment_id, model]

    return pd.DataFrame(rows, columns=KEY + ["n"])


def routing_hops(conn: sqlite3.Connection, experiment_id: int, hierarchy: str) -> pd.DataFrame:
    """Hop at which each subject was decided, as the routing table records it."""
    return _frame(
        conn,
        """
        SELECT decided_at_hop AS hop,
               gold,
               CASE final_correct WHEN 1 THEN 'correct' ELSE 'incorrect' END AS outcome,
               COUNT(*) AS n
        FROM routing
        WHERE experiment_id = ? AND hierarchy = ?
        GROUP BY hop, gold, outcome
        """,
        (experiment_id, hierarchy),
    )


def routing_hops_from_counts(counts: pd.DataFrame, chain) -> pd.DataFrame:
    """The same thing, read out of the counts CSV.

    A subject decided at hop k is one the hop-k model was confident about; a
    subject confident at no hop falls through and is recorded as hop 0, which
    is the terminal model's underconfident rows.
    """
    last_model = chain[-1][1]
    rows = []
    for hop, model in chain:
        block = counts[(counts["hop"] == hop) & (counts["model"] == model)]
        for outcome in ("correct", "incorrect"):
            for gold, n in (
                block[block["group"] == f"confident, {outcome}"]
                .groupby("gold")["n"]
                .sum()
                .items()
            ):
                rows.append({"hop": hop, "gold": gold, "outcome": outcome, "n": int(n)})
    terminal = counts[(counts["hop"] == chain[-1][0]) & (counts["model"] == last_model)]
    for outcome in ("correct", "incorrect"):
        for gold, n in (
            terminal[terminal["group"] == f"underconfident, {outcome}"]
            .groupby("gold")["n"]
            .sum()
            .items()
        ):
            rows.append({"hop": 0, "gold": gold, "outcome": outcome, "n": int(n)})
    return pd.DataFrame(rows, columns=["hop", "gold", "outcome", "n"])


def verify(db_path: Path, source: Path) -> bool:
    gate = Gate()
    if not db_path.is_file():
        print(f"error: no database at {db_path}", file=sys.stderr)
        return False

    conn = sqlite3.connect(db_path)
    try:
        print(f"\nverification gate (PLAN.md §5.2)\n  db: {db_path}")

        experiments = _frame(
            conn, "SELECT id, slug, source_dir, test_n FROM experiments ORDER BY id"
        )
        gate.check(
            len(experiments) == EXPECTED_EXPERIMENTS,
            f"experiments table has {EXPECTED_EXPERIMENTS} rows",
            f"found {len(experiments)}",
        )
        n_models = _frame(conn, "SELECT COUNT(*) AS n FROM models")["n"][0]
        expected_models = len(experiments) * MODELS_PER_EXPERIMENT
        gate.check(
            n_models == expected_models,
            f"models table has {expected_models} rows",
            f"found {n_models}",
        )

        for row in experiments.itertuples():
            src = source / row.source_dir
            label = f"{row.source_dir}"

            n_pred = _frame(
                conn,
                "SELECT COUNT(*) AS n FROM predictions WHERE experiment_id = ?",
                (row.id,),
            )["n"][0]
            want = row.test_n * MODELS_PER_EXPERIMENT
            gate.check(
                n_pred == want,
                f"{label}: predictions = {row.test_n} x {MODELS_PER_EXPERIMENT} = {want}",
                f"found {n_pred}",
            )

            n_routing = _frame(
                conn, "SELECT COUNT(*) AS n FROM routing WHERE experiment_id = ?", (row.id,)
            )["n"][0]
            gate.check(
                n_routing == row.test_n * len(HIERARCHIES),
                f"{label}: routing = {row.test_n} x {len(HIERARCHIES)} hierarchies",
                f"found {n_routing}",
            )

            expected = pd.read_csv(src / "confidence_counts.csv")
            gate.check(
                not (
                    diff := _compare(
                        confidence_bands(conn, row.id),
                        expected,
                        ["model", "band", "outcome", "gold"],
                    )
                ),
                f"{label}: predictions reconcile with confidence_counts.csv",
                diff,
            )

            for hierarchy, chain in HIERARCHIES.items():
                counts_path = src / f"hierarchy_{hierarchy}_counts.csv"
                if not counts_path.is_file():
                    continue
                counts = pd.read_csv(counts_path)
                gate.check(
                    not (
                        diff := _compare(hierarchy_flow(conn, row.id, hierarchy), counts, KEY)
                    ),
                    f"{label}: {hierarchy} flow reconciles with {counts_path.name}",
                    diff,
                )
                gate.check(
                    not (
                        diff := _compare(
                            routing_hops(conn, row.id, hierarchy),
                            routing_hops_from_counts(counts, chain),
                            ["hop", "gold", "outcome"],
                        )
                    ),
                    f"{label}: {hierarchy} decided-at-hop reconciles with {counts_path.name}",
                    diff,
                )
    finally:
        conn.close()

    if gate.failures:
        print(f"\nGATE FAILED — {len(gate.failures)} check(s) failed")
        return False
    print("\nGATE PASSED")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    args = parser.parse_args(argv)
    return 0 if verify(args.db, args.source) else 2


if __name__ == "__main__":
    raise SystemExit(main())
