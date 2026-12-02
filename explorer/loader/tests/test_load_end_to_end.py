"""Load a synthetic tree, then run the §5.2 gate over it.

CI has no access to the real outputs/ (PLAN.md §3.1, §8.2) and must never be
given it, so the gate is exercised here against fixtures whose aggregate CSVs
are built independently of the loader's unpivots.
"""

import sqlite3


def _count(db, table):
    conn = sqlite3.connect(db)
    try:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    finally:
        conn.close()


def test_load_then_gate_passes(loader, verifier, source_tree, tmp_path, monkeypatch):
    db = tmp_path / "data" / "adni.db"
    variants = loader.load_all(source_tree, db)

    assert db.is_file()
    assert len(variants) == 3
    assert _count(db, "experiments") == 3
    assert _count(db, "models") == 15
    assert _count(db, "predictions") == 3 * 24 * 5
    assert _count(db, "routing") == 3 * 24 * 2
    assert _count(db, "calibration") == 2 * 10   # two variants carry calibration.csv
    assert _count(db, "roc_points") == 2 * 15

    # The gate expects 15 experiments against the real tree; here there are 3.
    monkeypatch.setattr(verifier, "EXPECTED_EXPERIMENTS", 3)
    assert verifier.verify(db, source_tree) is True


def test_loader_creates_the_data_directory(loader, source_tree, tmp_path):
    db = tmp_path / "nested" / "data" / "adni.db"
    loader.load_all(source_tree, db)
    assert db.parent.is_dir()


def test_reload_is_idempotent(loader, source_tree, tmp_path):
    db = tmp_path / "adni.db"
    loader.load_all(source_tree, db)
    before = {t: _count(db, t) for t in
              ("experiments", "models", "predictions", "routing", "calibration", "roc_points")}

    # fresh=False skips the schema rebuild, so this re-insert relies entirely on
    # delete-by-experiment_id to stay duplicate-free (PLAN.md §5.1 step 7).
    loader.load_all(source_tree, db, fresh=False)
    assert {t: _count(db, t) for t in before} == before


def test_gate_fails_when_a_prediction_row_is_tampered_with(
    loader, verifier, source_tree, tmp_path, monkeypatch, capsys
):
    db = tmp_path / "adni.db"
    loader.load_all(source_tree, db)
    monkeypatch.setattr(verifier, "EXPECTED_EXPERIMENTS", 3)

    conn = sqlite3.connect(db)
    try:
        # UPDATE ... LIMIT needs SQLITE_ENABLE_UPDATE_DELETE_LIMIT, which the
        # stdlib build does not have; the rowid subquery is portable.
        conn.execute(
            "UPDATE predictions SET band = 'confident' WHERE rowid = ("
            " SELECT rowid FROM predictions WHERE band = 'underconfident'"
            " AND experiment_id = 1 AND model = 'MMSE' LIMIT 1)"
        )
        conn.commit()
    finally:
        conn.close()

    assert verifier.verify(db, source_tree) is False
    assert "confidence_counts.csv" in capsys.readouterr().out


def test_wrong_row_count_is_caught_at_load_time(loader, source_tree, tmp_path):
    """A truncated fixed_split.csv means test_n disagrees with the unpivot."""
    import pandas as pd

    path = source_tree / "13_fixed_split" / "fixed_split.csv"
    split = pd.read_csv(path)
    split[split["split"] == "test"].head(5).to_csv(path, index=False)

    try:
        loader.load_all(source_tree, tmp_path / "adni.db")
    except loader.LoaderError as exc:
        assert "expected" in str(exc)
    else:
        raise AssertionError("expected a LoaderError")
