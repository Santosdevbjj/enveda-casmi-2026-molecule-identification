from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import pytest

from casmi import tautomer_analysis as ta


def _write_csv(
    path: Path,
    rows: list[dict[str, object]],
    fieldnames: list[str],
    *,
    compress: bool = False,
) -> Path:
    if compress:
        with gzip.open(path, "wt", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    else:
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    return path


def test_resolve_columns_with_aliases_and_missing_required() -> None:
    resolved = ta._resolve_columns(
        [
            "row",
            "input_smiles",
            "inchikey14",
            "rdkit_tautomer_inchikey14",
            "canonical_tautomer_smiles",
        ]
    )
    assert resolved["row_number"] == "row"
    assert resolved["smiles"] == "input_smiles"
    assert resolved["expected_inchikey14"] == "inchikey14"
    assert resolved["tautomer_inchikey14"] == "rdkit_tautomer_inchikey14"
    assert (
        resolved["tautomer_canonical_smiles"] == "canonical_tautomer_smiles"
    )
    assert resolved["error"] is None

    with pytest.raises(ValueError, match="Colunas obrigatórias ausentes"):
        ta._resolve_columns(["smiles", "expected_inchikey14"])


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("true", True),
        ("TRUE", True),
        ("1", True),
        ("yes", True),
        ("sim", True),
        ("false", False),
        ("FALSE", False),
        ("0", False),
        ("no", False),
        ("não", False),
        ("nao", False),
        ("", None),
        ("nan", None),
        ("maybe", None),
        (None, None),
    ],
)
def test_as_bool_variants(raw: object, expected: bool | None) -> None:
    assert ta._as_bool(raw) is expected


def test_sort_row_numbers_numeric_and_mixed() -> None:
    assert ta._sort_row_numbers({"10", "2", "1", "b", "a"}) == [
        "1",
        "2",
        "10",
        "a",
        "b",
    ]


def test_molecule_info_valid_and_invalid() -> None:
    info = ta._molecule_info("CCO")
    assert info["parse_ok"] is True
    assert info["canonical_smiles_no_stereo"] == "CCO"
    assert info["formula"] == "C2H6O"
    assert info["heavy_atoms"] == 3
    assert info["formal_charge"] == 0
    assert info["ring_count"] == 0
    assert info["hetero_atoms"] == 1
    assert info["aromatic_atoms"] == 0
    assert info["_fp"] is not None

    invalid = ta._molecule_info("NOT_A_VALID_SMILES")
    assert invalid["parse_ok"] is False
    assert invalid["canonical_smiles_no_stereo"] == ""
    assert invalid["_fp"] is None

    empty = ta._molecule_info("")
    assert empty["parse_ok"] is False


def test_molecule_info_handles_descriptor_exception(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def _boom(_smiles: str):
        raise RuntimeError("falha simulada no RDKit")

    monkeypatch.setattr(ta.Chem, "MolFromSmiles", _boom)

    with caplog.at_level("WARNING", logger="casmi.tautomer_analysis"):
        info = ta._molecule_info("CCO")

    assert info["parse_ok"] is False
    assert info["_fp"] is None
    assert "Falha no cálculo de descritores" in caplog.text


def test_add_group_and_empty_optional_fields(tmp_path: Path) -> None:
    group = ta._new_group()
    ta._add_group(group, "", "", "")
    assert group["records"] == 1
    assert group["smiles"] == set()
    assert group["formulas"] == set()
    assert group["row_numbers"] == set()

    fieldnames = [
        "smiles",
        "expected_inchikey14",
        "tautomer_inchikey14",
        "tautomer_canonical_smiles",
    ]
    rows = [
        {
            "smiles": "",
            "expected_inchikey14": "ORIG_EMPTY_1",
            "tautomer_inchikey14": "TAUT_EMPTY_1",
            "tautomer_canonical_smiles": "",
        },
        {
            "smiles": "",
            "expected_inchikey14": "ORIG_EMPTY_2",
            "tautomer_inchikey14": "TAUT_EMPTY_1",
            "tautomer_canonical_smiles": "",
        },
    ]
    csv_path = _write_csv(tmp_path / "empty_fields.csv", rows, fieldnames)
    summary = ta.analyze(csv_path, tmp_path / "out_empty")

    assert summary["counts"]["convergent_groups"] == 1
    with (tmp_path / "out_empty" / "convergent_groups.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as handle:
        conv_rows = list(csv.DictReader(handle))
        assert conv_rows[0]["representative_tautomer_smiles"] == ""
        assert conv_rows[0]["tautomer_parse_ok"] == "False"


def test_analyze_convergent_and_internal_divergence_csv_gz(
    tmp_path: Path,
) -> None:
    fieldnames = [
        "row_number",
        "smiles",
        "expected_formula",
        "expected_inchikey14",
        "tautomer_inchikey14",
        "tautomer_canonical_smiles",
        "valid_smiles",
        "formula_match",
        "standard_inchikey_match",
        "tautomer_inchikey_match",
        "error",
    ]
    rows = [
        {
            "row_number": "10",
            "smiles": "CCO",
            "expected_formula": "C2H6O",
            "expected_inchikey14": "ORIGAAAAAAAAAAAAAAAA",
            "tautomer_inchikey14": "TAUTSHARED1111",
            "tautomer_canonical_smiles": "CCO",
            "valid_smiles": "true",
            "formula_match": "true",
            "standard_inchikey_match": "false",
            "tautomer_inchikey_match": "false",
            "error": "",
        },
        {
            "row_number": "2",
            "smiles": "C=O",
            "expected_formula": "CH2O",
            "expected_inchikey14": "ORIGBBBBBBBBBBBBBBBB",
            "tautomer_inchikey14": "TAUTSHARED1111",
            "tautomer_canonical_smiles": "C=O",
            "valid_smiles": "true",
            "formula_match": "false",
            "standard_inchikey_match": "false",
            "tautomer_inchikey_match": "false",
            "error": "",
        },
        {
            "row_number": "3",
            "smiles": "CCO",
            "expected_formula": "C2H6O",
            "expected_inchikey14": "ORIGAAAAAAAAAAAAAAAA",
            "tautomer_inchikey14": "TAUTALT2222",
            "tautomer_canonical_smiles": "OCC",
            "valid_smiles": "true",
            "formula_match": "true",
            "standard_inchikey_match": "false",
            "tautomer_inchikey_match": "false",
            "error": "minor warning",
        },
        {
            "row_number": "4",
            "smiles": "O",
            "expected_formula": "H2O",
            "expected_inchikey14": "",
            "tautomer_inchikey14": "TAUTSHARED1111",
            "tautomer_canonical_smiles": "O",
            "valid_smiles": "false",
            "formula_match": "false",
            "standard_inchikey_match": "false",
            "tautomer_inchikey_match": "false",
            "error": "missing key",
        },
    ]

    input_gz = _write_csv(
        tmp_path / "mismatches.csv.gz",
        rows,
        fieldnames,
        compress=True,
    )
    out_dir = tmp_path / "out"

    summary = ta.analyze(input_gz, out_dir, max_pairwise_per_group=10)

    counts = summary["counts"]
    assert counts["input_records"] == 4
    assert counts["records_without_both_identities"] == 1
    assert counts["mismatch_records_with_both_identities"] == 3
    assert counts["convergent_groups"] == 1
    assert counts["convergent_group_members"] == 2
    assert counts["convergent_pairwise_comparisons"] == 1
    assert counts["pairwise_comparisons_omitted_by_limit"] == 0
    assert counts["internal_divergence_cases"] == 1
    assert counts["internal_divergence_branches"] == 2

    assert summary["input_flag_checks"]["valid_smiles_true"] == 3
    assert summary["input_flag_checks"]["tautomer_match_false"] == 4
    assert summary["input_flag_checks"]["nonempty_error"] == 2

    for filename in summary["output_files"]:
        assert (out_dir / filename).is_file()

    with (out_dir / "internal_divergence_members.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as handle:
        member_rows = list(csv.DictReader(handle))
        orig_a_rows = [
            r
            for r in member_rows
            if r["expected_inchikey14"] == "ORIGAAAAAAAAAAAAAAAA"
            and r["tautomer_inchikey14"] == "TAUTSHARED1111"
        ]
        assert len(orig_a_rows) == 1
        assert orig_a_rows[0]["row_numbers"] == "10"

    loaded_summary = json.loads(
        (out_dir / "tautomer_analysis_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert loaded_summary["counts"] == counts


def test_pairwise_tanimoto_none_when_fp_missing(tmp_path: Path) -> None:
    fieldnames = [
        "smiles",
        "expected_inchikey14",
        "tautomer_inchikey14",
        "tautomer_canonical_smiles",
    ]
    rows = [
        {
            "smiles": "CCO",
            "expected_inchikey14": "ORIG_VALID",
            "tautomer_inchikey14": "TAUT_MIXED",
            "tautomer_canonical_smiles": "CCO",
        },
        {
            "smiles": "INVALID_SMILES_XXX",
            "expected_inchikey14": "ORIG_INVALID",
            "tautomer_inchikey14": "TAUT_MIXED",
            "tautomer_canonical_smiles": "CCO",
        },
    ]
    csv_path = _write_csv(tmp_path / "mixed_fp.csv", rows, fieldnames)
    out_dir = tmp_path / "out_mixed_fp"
    summary = ta.analyze(csv_path, out_dir)

    assert summary["counts"]["convergent_pairwise_comparisons"] == 1
    with (out_dir / "convergent_pairwise_comparison.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as handle:
        pair_rows = list(csv.DictReader(handle))
        assert len(pair_rows) == 1
        assert pair_rows[0]["morgan_r2_tanimoto"] == ""
        assert pair_rows[0]["canonical_smiles_equal"] == ""


def test_analyze_pairwise_limit_omits_excess_pairs(tmp_path: Path) -> None:
    fieldnames = [
        "smiles",
        "expected_inchikey14",
        "tautomer_inchikey14",
        "tautomer_canonical_smiles",
    ]
    rows = [
        {
            "smiles": "CCO",
            "expected_inchikey14": "ORIG1",
            "tautomer_inchikey14": "TAUT1",
            "tautomer_canonical_smiles": "CCO",
        },
        {
            "smiles": "CCCO",
            "expected_inchikey14": "ORIG2",
            "tautomer_inchikey14": "TAUT1",
            "tautomer_canonical_smiles": "CCCO",
        },
        {
            "smiles": "CCCCO",
            "expected_inchikey14": "ORIG3",
            "tautomer_inchikey14": "TAUT1",
            "tautomer_canonical_smiles": "CCCCO",
        },
    ]
    csv_path = _write_csv(tmp_path / "pairs.csv", rows, fieldnames)
    summary = ta.analyze(
        csv_path, tmp_path / "out", max_pairwise_per_group=1
    )

    assert summary["counts"]["convergent_pairwise_comparisons"] == 1
    assert summary["counts"]["pairwise_comparisons_omitted_by_limit"] == 2


def test_analyze_error_conditions(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ta.analyze(tmp_path / "missing.csv", tmp_path / "out")

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="vazio ou sem cabeçalho"):
        ta.analyze(empty_csv, tmp_path / "out")

    header_only = tmp_path / "header_only.csv"
    header_only.write_text(
        "smiles,expected_inchikey14,tautomer_inchikey14,tautomer_canonical_smiles\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="não contém registros"):
        ta.analyze(header_only, tmp_path / "out")

    with pytest.raises(ValueError, match="max_pairwise_per_group"):
        ta.analyze(header_only, tmp_path / "out", max_pairwise_per_group=-1)

    with pytest.raises(ValueError, match="max_pairwise_per_group"):
        ta.analyze(
            header_only, tmp_path / "out", max_pairwise_per_group=True
        )


def test_cli_main_success_and_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv_path = _write_csv(
        tmp_path / "cli.csv",
        [
            {
                "smiles": "CCO",
                "expected_inchikey14": "ORIG1",
                "tautomer_inchikey14": "TAUT1",
                "tautomer_canonical_smiles": "CCO",
            }
        ],
        [
            "smiles",
            "expected_inchikey14",
            "tautomer_inchikey14",
            "tautomer_canonical_smiles",
        ],
    )
    out_dir = tmp_path / "cli_out"

    rc = ta.main(
        [
            "--input",
            str(csv_path),
            "--output-dir",
            str(out_dir),
            "--verbose",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "ANÁLISE DE TAUTOMERIA CONCLUÍDA" in captured.out

    rc_err = ta.main(
        [
            "--input",
            str(tmp_path / "does_not_exist.csv"),
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc_err == 1
    captured_err = capsys.readouterr()
    assert "ERRO:" in captured_err.err

    def _unexpected_failure(*_args, **_kwargs):
        raise RuntimeError("erro inesperado no motor")

    monkeypatch.setattr(ta, "analyze", _unexpected_failure)
    rc_unexpected = ta.main(
        [
            "--input",
            str(csv_path),
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc_unexpected == 1
    captured_unexpected = capsys.readouterr()
    assert "erro inesperado no motor" in captured_unexpected.err