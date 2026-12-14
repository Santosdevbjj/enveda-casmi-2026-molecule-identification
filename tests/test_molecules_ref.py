from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from casmi import molecules_ref as mr


def test_canonicalize_tautomer_and_key14_valid_and_tautomers() -> None:
    smi_1, key_1, formula_1, mass_1 = mr.canonicalize_tautomer_and_key14("CCO")
    smi_2, key_2, formula_2, mass_2 = mr.canonicalize_tautomer_and_key14("OCC")

    assert smi_1 == smi_2
    assert key_1 == key_2 and len(key_1) == 14
    assert formula_1 == formula_2 == "C2H6O"
    assert mass_1 is not None and mass_2 is not None
    assert pytest.approx(mass_1, rel=1e-6) == mass_2
    assert pytest.approx(mass_1, rel=1e-4) == 46.041865


@pytest.mark.parametrize(
    "bad_smiles",
    [None, "", "   ", "nan", "None", "INVALID_SMILES_@@@", "C1CC", True],
)
def test_canonicalize_tautomer_and_key14_invalid_inputs(bad_smiles: object) -> None:
    smi, key14, formula, mass = mr.canonicalize_tautomer_and_key14(bad_smiles)  # type: ignore[arg-type]
    assert smi == ""
    assert key14 == ""
    assert formula == ""
    assert mass is None


def test_build_molecules_ref_and_load(tmp_path: Path) -> None:
    train_path = tmp_path / "train_chunk.parquet"
    out_path = tmp_path / "molecules_ref.parquet"

    df = pd.DataFrame(
        [
            {
                "normalized_smiles": "CCO",
                "inchikey14": "LFQSCWFLJHTTHZ",
                "molecular_formula": "C2H6O",
            },
            {
                "normalized_smiles": "OCC",
                "inchikey14": "LFQSCWFLJHTTHZ",
                "molecular_formula": "C2H6O",
            },
            {
                "normalized_smiles": "c1ccccc1",
                "inchikey14": "UHOVQNZJYSORNB",
                "molecular_formula": "C6H6",
            },
            {
                "normalized_smiles": "INVALID_@@@",
                "inchikey14": None,
                "molecular_formula": None,
            },
        ]
    )
    df.to_parquet(train_path, index=False)

    built = mr.build_molecules_ref(train_path, out_path, batch_size=2)
    assert out_path.is_file()
    assert len(built) == 2
    assert list(built.columns) == [
        "inchikey14",
        "raw_inchikey14",
        "smiles",
        "molecular_formula",
        "raw_molecular_formula",
        "exact_mass",
    ]
    assert built["inchikey14"].is_monotonic_increasing

    loaded = mr.load_molecules_ref(out_path)
    assert len(loaded) == 2
    assert set(loaded["inchikey14"]) == {"LFQSCWFLJHTTHZ", "UHOVQNZJYSORNB"}


def test_build_molecules_ref_max_rows_and_errors(tmp_path: Path) -> None:
    missing_train = tmp_path / "nao_existe.parquet"
    with pytest.raises(FileNotFoundError):
        mr.build_molecules_ref(missing_train, tmp_path / "out.parquet")

    train_path = tmp_path / "train_small.parquet"
    pd.DataFrame(
        [
            {"normalized_smiles": "CCO", "inchikey14": "LFQSCWFLJHTTHZ", "molecular_formula": "C2H6O"},
            {"normalized_smiles": "c1ccccc1", "inchikey14": "UHOVQNZJYSORNB", "molecular_formula": "C6H6"},
            {"normalized_smiles": "CC(=O)O", "inchikey14": "QTBSBXVTEAMEQO", "molecular_formula": "C2H4O2"},
        ]
    ).to_parquet(train_path, index=False)

    limited = mr.build_molecules_ref(
        train_path,
        tmp_path / "limited.parquet",
        batch_size=1,
        max_rows=2,
    )
    assert len(limited) == 2

    with pytest.raises(ValueError):
        mr.build_molecules_ref(train_path, tmp_path / "bad_bs.parquet", batch_size=0)
    with pytest.raises(ValueError):
        mr.build_molecules_ref(train_path, tmp_path / "bad_bs_bool.parquet", batch_size=True)
    with pytest.raises(ValueError):
        mr.build_molecules_ref(train_path, tmp_path / "bad_mr.parquet", max_rows=-5)
    with pytest.raises(FileNotFoundError):
        mr.load_molecules_ref(tmp_path / "missing_ref.parquet")