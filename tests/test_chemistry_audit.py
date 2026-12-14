from __future__ import annotations

import csv
import json
import math
import sqlite3
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors, inchi

from casmi.chemistry_audit import (
    AUDIT_FIELDS,
    _clean_optional_text,
    _normalize_expected_key,
    _iter_parquet_batches,
    audit_parquet,
    audit_smiles,
    build_parser,
    main,
)


def valid_values(smiles: str = "CCO") -> tuple[str, str, str]:
    mol = Chem.MolFromSmiles(smiles)
    return smiles, rdMolDescriptors.CalcMolFormula(mol), inchi.MolToInchiKey(mol)[:14]


def make_parquet(path: Path, rows: list[dict] | None = None) -> Path:
    if rows is None:
        a = valid_values("CCO")
        b = valid_values("CC")
        rows = [
            {"normalized_smiles": a[0], "molecular_formula": a[1], "inchikey14": a[2]},
            {"normalized_smiles": b[0], "molecular_formula": "ERRADA", "inchikey14": b[2]},
            {"normalized_smiles": "not-a-smiles", "molecular_formula": None, "inchikey14": None},
            {"normalized_smiles": None, "molecular_formula": None, "inchikey14": None},
        ]
    if rows:
        table = pa.Table.from_pylist(rows)
    else:
        # Um Parquet vazio ainda precisa preservar o esquema esperado.
        # Table.from_pylist([]) produz uma tabela sem colunas, que não
        # representa um conjunto vazio válido para esta auditoria.
        table = pa.table({
            "normalized_smiles": pa.array([], type=pa.string()),
            "molecular_formula": pa.array([], type=pa.string()),
            "inchikey14": pa.array([], type=pa.string()),
        })
    pq.write_table(table, path)
    return path


def test_clean_optional_text():
    assert _clean_optional_text(None) is None
    assert _clean_optional_text(float("nan")) is None
    assert _clean_optional_text("  abc  ") == "abc"
    assert _clean_optional_text("  ") is None
    with pytest.raises(TypeError):
        _clean_optional_text(["x"])


def test_normalize_expected_key_accepts_key14_and_full_key():
    key = valid_values()[2]
    assert _normalize_expected_key(key) == key
    assert _normalize_expected_key(key + "-UHFFFAOYSA-N") == key
    assert _normalize_expected_key(None) is None


@pytest.mark.parametrize("bad", ["abc", "12345678901234", "ABCDEFGHIJKLMNO", "ABCDEFGHIJKLMN-X"])
def test_normalize_expected_key_rejects_invalid_values(bad):
    with pytest.raises(ValueError):
        _normalize_expected_key(bad)


def test_audit_smiles_valid_and_matches_expected():
    smiles, formula, key = valid_values()
    result = audit_smiles(smiles, formula, key)
    assert result["status"] == "ok"
    assert result["formula_match"] is True
    assert result["inchikey14_match"] is True
    assert result["tautomer_inchikey14"] == key


def test_audit_smiles_detects_mismatches():
    smiles, formula, key = valid_values()
    result = audit_smiles(smiles, "WRONG", "AAAAAAAAAAAAAA", False)
    assert result["status"] == "ok"
    assert result["formula_match"] is False
    assert result["inchikey14_match"] is False
    assert result["tautomer_inchikey14"] is None


def test_audit_smiles_invalid_and_missing():
    assert audit_smiles(None)["status"] == "missing_smiles"
    invalid = audit_smiles("not-a-smiles")
    assert invalid["status"] == "invalid_smiles"
    assert invalid["error"]


def test_audit_smiles_requires_boolean_flag():
    with pytest.raises(TypeError):
        audit_smiles("CCO", calculate_tautomer_identity=1)


def test_audit_parquet_writes_reports_incrementally(tmp_path):
    source = make_parquet(tmp_path / "tiny.parquet")
    out = tmp_path / "out"
    summary = audit_parquet(source, out, batch_size=2, sample_limit=5)
    assert summary["rows_processed"] == 4
    assert summary["batches_processed"] == 2
    assert summary["counters"]["formula_mismatches"] == 1
    assert summary["counters"]["missing_smiles"] == 1
    assert summary["status_counts"]["invalid_smiles"] == 1
    assert summary["status_counts"]["missing_smiles"] == 1
    assert summary["distinct_expected_values"]["smiles"] == 3
    assert (out / "chemistry_audit_summary.json").is_file()
    with (out / "chemistry_audit_rows.csv").open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    assert len(records) == 4
    assert list(records[0]) == AUDIT_FIELDS
    assert [int(r["row_number"]) for r in records] == [1, 2, 3, 4]
    saved = json.loads((out / "chemistry_audit_summary.json").read_text())
    assert saved["rows_processed"] == 4


def test_summary_only_does_not_create_csv(tmp_path):
    source = make_parquet(tmp_path / "tiny.parquet", [])
    out = tmp_path / "out"
    summary = audit_parquet(source, out, keep_row_details=False)
    assert summary["rows_processed"] == 0
    assert summary["batches_processed"] == 0
    assert summary["row_details_csv"] is None
    assert not (out / "chemistry_audit_rows.csv").exists()
    assert (out / "chemistry_audit_summary.json").exists()


def test_preexisting_sqlite_file_is_never_modified_or_deleted(tmp_path):
    source = make_parquet(tmp_path / "tiny.parquet")
    persistent = tmp_path / ".chemistry_audit_distinct.sqlite"
    connection = sqlite3.connect(persistent)
    connection.execute("CREATE TABLE sentinel(value TEXT)")
    connection.execute("INSERT INTO sentinel VALUES ('keep-me')")
    connection.commit()
    connection.close()
    audit_parquet(source, tmp_path / "out", batch_size=3)
    connection = sqlite3.connect(persistent)
    assert connection.execute("SELECT value FROM sentinel").fetchone()[0] == "keep-me"
    connection.close()


def test_invalid_batch_and_sample_sizes_rejected(tmp_path):
    source = make_parquet(tmp_path / "tiny.parquet")
    for kwargs in ({"batch_size": 0}, {"batch_size": True}, {"sample_limit": -1}, {"sample_limit": False}):
        with pytest.raises(ValueError):
            audit_parquet(source, tmp_path / "out", **kwargs)


def test_duplicate_column_names_rejected(tmp_path):
    source = tmp_path / "duplicate.parquet"
    table = pa.Table.from_arrays([pa.array(["CC"]), pa.array(["CCO"]), pa.array(["C2H6O"]), pa.array(["C2H6O"]), pa.array(["ABCDEFGHIJKLMN"])], names=["normalized_smiles", "normalized_smiles", "molecular_formula", "molecular_formula2", "inchikey14"])
    # Arrow/Parquet permite nomes duplicados; validar via iterador.
    pq.write_table(table, source)
    # Caso o backend normalize nomes duplicados, a validação de colunas exigidas
    # ainda deve produzir erro claro; não há leitura silenciosa de outra coluna.
    with pytest.raises(ValueError):
        list(_iter_parquet_batches(source, 10, ["normalized_smiles", "molecular_formula", "inchikey14"]))


def test_missing_required_column_rejected(tmp_path):
    source = tmp_path / "missing.parquet"
    pq.write_table(pa.table({"normalized_smiles": ["CCO"]}), source)
    with pytest.raises(ValueError, match="Colunas ausentes"):
        list(_iter_parquet_batches(source, 10, ["normalized_smiles", "molecular_formula", "inchikey14"]))


def test_missing_file_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        audit_parquet(tmp_path / "absent.parquet", tmp_path / "out")


def test_duplicate_column_arguments_rejected(tmp_path):
    source = make_parquet(tmp_path / "tiny.parquet")
    with pytest.raises(ValueError, match="distintos"):
        audit_parquet(source, tmp_path / "out", formula_column="normalized_smiles")


def test_boolean_options_must_be_boolean(tmp_path):
    source = make_parquet(tmp_path / "tiny.parquet")
    with pytest.raises(TypeError):
        audit_parquet(source, tmp_path / "out", keep_row_details=1)
    with pytest.raises(TypeError):
        audit_parquet(source, tmp_path / "out", calculate_tautomer_identity="yes")


def test_failed_run_preserves_previous_json_and_csv(tmp_path, monkeypatch):
    source = make_parquet(tmp_path / "tiny.parquet")
    out = tmp_path / "out"
    out.mkdir()
    csv_path = out / "chemistry_audit_rows.csv"
    json_path = out / "chemistry_audit_summary.json"
    csv_path.write_text("old csv", encoding="utf-8")
    json_path.write_text('{"old": true}', encoding="utf-8")

    def fail(*args, **kwargs):
        raise RuntimeError("simulated failure")

    monkeypatch.setattr("casmi.chemistry_audit._iter_parquet_batches", fail)
    with pytest.raises(RuntimeError, match="simulated failure"):
        audit_parquet(source, out)
    assert csv_path.read_text(encoding="utf-8") == "old csv"
    assert json_path.read_text(encoding="utf-8") == '{"old": true}'


def test_parser_help_and_cli_summary_only(tmp_path, capsys):
    source = make_parquet(tmp_path / "tiny.parquet")
    parser = build_parser()
    assert parser.parse_args(["--input", str(source)]).batch_size == 50_000
    assert main(["--input", str(source), "--output-dir", str(tmp_path / "cli"), "--summary-only"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["rows_processed"] == 4
    assert Path(output["summary_json"]).is_file()


def test_cli_reports_invalid_input(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["--input", str(tmp_path / "does-not-exist.parquet")])
    assert exc.value.code == 2