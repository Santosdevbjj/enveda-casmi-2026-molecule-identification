from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from casmi import training_audit as audit


@pytest.fixture
def parquet_file(tmp_path: Path) -> Path:
    table = pa.table({
        "inchikey14": ["AAAA", "AAAA", "BBBB", None],
        "normalized_smiles": ["CC", "CC", "CO", "N"],
        "molecular_formula": ["C2H6", "C2H6", "CH4O", None],
        "ionization_mode": ["positive", "positive", "negative", "positive"],
        "instrument_type": ["Orbitrap", "Orbitrap", None, "QTOF"],
        "adduct": ["[M+H]+", "[M+H]+", "[M-H]-", "[M+H]+"],
        "ingest_lib": ["lib_a", "lib_a", "lib_b", "lib_a"],
        "collision_energy_ev": [[10, 20], [10.0, None], [], None],
    })
    path = tmp_path / "train.parquet"
    pq.write_table(table, path, row_group_size=2)
    return path


def test_is_null():
    assert audit.is_null(None)
    assert audit.is_null(float("nan"))
    assert audit.is_null(np.float64("nan"))
    assert not audit.is_null(np.int64(1))
    assert not audit.is_null([None])
    assert not audit.is_null(False)


def test_scalar_text_preserves_scalar_values():
    assert audit.scalar_text(0) == "0"
    assert audit.scalar_text(False) == "False"
    assert audit.scalar_text(" value ") == "value"
    assert audit.scalar_text(" ") is None
    assert audit.scalar_text(None) is None


@pytest.mark.parametrize("value", [[1], (1,), {"x": 1}, np.array([1])])
def test_scalar_text_rejects_containers(value):
    with pytest.raises(TypeError):
        audit.scalar_text(value)


def test_as_sequence():
    assert audit.as_sequence([1, 2]) == [1, 2]
    assert audit.as_sequence((1, 2)) == [1, 2]
    assert audit.as_sequence(np.array([1, 2])) == [1, 2]
    assert audit.as_sequence(np.array(4)) == [4]
    assert audit.as_sequence(np.array([[1, 2]])) is None
    assert audit.as_sequence("1,2") is None
    assert audit.as_sequence(None) is None


@pytest.mark.parametrize(("value", "expected"), [
    (10, "10"), (10.0, "10"), (12.5, "12.5"), (" 20 ", "20"),
    (float("nan"), None), (float("inf"), None), ("x", None),
    (None, None), (True, None), (np.bool_(True), None),
])
def test_energy_text(value, expected):
    assert audit.energy_text(value) == expected


def test_top_items_and_validation():
    assert audit.top_items(Counter({"a": 3, "b": 1}), 1) == [
        {"value": "a", "count": 3}
    ]
    assert audit.top_items(Counter(), 0) == []
    with pytest.raises(TypeError):
        audit.top_items(Counter(), True)
    with pytest.raises(ValueError):
        audit.top_items(Counter(), -1)


def test_sqlite_counter_deduplicates_and_closes(tmp_path):
    db = tmp_path / "db" / "unique.sqlite"
    counter = audit.SQLiteUniqueCounter(db)
    counter.add("inchikey14", ["A", "A", None, " B "])
    counter.add("normalized_smiles", ["CC", "CO"])
    counter.commit()
    assert counter.counts() == {"inchikey14": 2, "normalized_smiles": 2}
    counter.close()
    assert db.exists()
    with pytest.raises(RuntimeError):
        counter.counts()


def test_sqlite_counter_resets_old_rows(tmp_path):
    db = tmp_path / "unique.sqlite"
    first = audit.SQLiteUniqueCounter(db)
    first.add("inchikey14", ["OLD"])
    first.close()
    second = audit.SQLiteUniqueCounter(db)
    assert second.counts() == {"inchikey14": 0, "normalized_smiles": 0}
    second.close()


def test_sqlite_counter_rejects_unknown_column(tmp_path):
    counter = audit.SQLiteUniqueCounter(tmp_path / "db.sqlite")
    try:
        with pytest.raises(ValueError):
            counter.add("unexpected", ["x"])
    finally:
        counter.close()


def test_audit_counts_correctly_and_preserves_database(parquet_file, tmp_path):
    db = tmp_path / "persisted.sqlite"
    report = audit.audit_training(parquet_file, batch_size=2, top_k=10,
                                  sqlite_path=db)
    assert report["metadata"]["rows_processed"] == 4
    assert report["metadata"]["parquet_row_groups"] == 2
    assert report["metadata"]["sqlite_database_preserved"] is True
    assert report["null_counts"]["inchikey14"] == 1
    assert report["null_counts"]["collision_energy_ev"] == 1
    assert report["unique_counts_exact_text"] == {
        "inchikey14": 2, "normalized_smiles": 3
    }
    assert report["categorical_distributions"]["molecular_formula"][
        "distinct_values_observed"
    ] == 2
    energy = report["collision_energy_ev"]
    assert energy["rows_with_at_least_one_valid_energy"] == 2
    assert energy["rows_with_null_empty_or_unusable_sequence"] == 2
    assert energy["individual_energy_values_counted"] == 3
    assert energy["energy_value_counts"] == [
        {"energy_ev": "10", "count": 2}, {"energy_ev": "20", "count": 1}
    ]
    assert db.is_file()


def test_audit_can_skip_exact_uniques(parquet_file):
    report = audit.audit_training(parquet_file, exact_uniques=False)
    assert report["unique_counts_exact_text"] is None
    assert report["metadata"]["sqlite_database_preserved"] is False


def test_sqlite_path_rejected_when_uniques_disabled(parquet_file, tmp_path):
    with pytest.raises(ValueError, match="sqlite_path"):
        audit.audit_training(parquet_file, exact_uniques=False,
                             sqlite_path=tmp_path / "db.sqlite")


@pytest.mark.parametrize(("kwargs", "error"), [
    ({"batch_size": 0}, ValueError), ({"batch_size": True}, TypeError),
    ({"batch_size": 1.5}, TypeError), ({"top_k": 0}, ValueError),
    ({"top_k": False}, TypeError), ({"exact_uniques": 1}, TypeError),
])
def test_option_validation(parquet_file, kwargs, error):
    with pytest.raises(error):
        audit.audit_training(parquet_file, **kwargs)


def test_missing_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        audit.audit_training(tmp_path / "missing.parquet")


def test_missing_columns(tmp_path):
    path = tmp_path / "incomplete.parquet"
    pq.write_table(pa.table({"inchikey14": ["A"]}), path)
    with pytest.raises(ValueError, match="Colunas ausentes"):
        audit.audit_training(path)


def test_duplicate_schema_columns(tmp_path):
    path = tmp_path / "duplicate.parquet"
    schema = pa.schema([("duplicate", pa.string()), ("duplicate", pa.string())])
    table = pa.Table.from_arrays([pa.array(["A"]), pa.array(["B"])], schema=schema)
    pq.write_table(table, path)
    with pytest.raises(ValueError, match="duplicados"):
        audit.audit_training(path)


def test_empty_parquet(tmp_path):
    schema = pa.schema([
        ("inchikey14", pa.string()), ("normalized_smiles", pa.string()),
        ("molecular_formula", pa.string()), ("ionization_mode", pa.string()),
        ("instrument_type", pa.string()), ("adduct", pa.string()),
        ("ingest_lib", pa.string()), ("collision_energy_ev", pa.list_(pa.float64())),
    ])
    path = tmp_path / "empty.parquet"
    pq.write_table(pa.Table.from_batches([], schema=schema), path)
    report = audit.audit_training(path)
    assert report["metadata"]["rows_processed"] == 0
    assert all(value == 0 for value in report["null_counts"].values())
    assert report["collision_energy_ev"][
        "rows_with_null_empty_or_unusable_sequence"
    ] == 0


def test_main_writes_json_atomically(parquet_file, tmp_path, capsys):
    output = tmp_path / "reports" / "audit.json"
    result = audit.main(["--input", str(parquet_file), "--output", str(output),
                         "--batch-size", "2", "--top-k", "3"])
    assert result == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["metadata"]["rows_processed"] == 4
    assert "AUDITORIA CONCLUÍDA" in capsys.readouterr().out
    assert not output.with_suffix(".json.tmp").exists()


def test_main_returns_one_for_invalid_input(tmp_path):
    assert audit.main(["--input", str(tmp_path / "absent.parquet")]) == 1


def test_main_rejects_incompatible_sqlite_arguments(parquet_file, tmp_path):
    assert audit.main([
        "--input", str(parquet_file), "--skip-exact-uniques",
        "--sqlite-path", str(tmp_path / "db.sqlite")
    ]) == 1


def test_report_states_scope_limitations(parquet_file):
    report = audit.audit_training(parquet_file, exact_uniques=False)
    notes = " ".join(report["interpretation_notes"])

    assert "não valida SMILES" in notes
    assert "nem detecta vazamento" in notes
    assert "entre treino e teste" in notes