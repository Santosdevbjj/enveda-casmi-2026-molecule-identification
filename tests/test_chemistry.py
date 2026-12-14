import pytest

from casmi.chemistry import (
    canonical_smiles,
    inchikey14,
    molecular_formula,
)


# ============================================================
# SMILES canônico
# ============================================================

def test_ethanol_canonical():
    assert canonical_smiles("CCO") == "CCO"


def test_canonical_smiles_is_consistent():
    smiles_a = canonical_smiles("OCC")
    smiles_b = canonical_smiles("CCO")

    assert smiles_a == smiles_b


def test_canonical_smiles_preserves_stereochemistry():
    smiles_r = canonical_smiles("N[C@@](C)(O)C(=O)O")
    smiles_s = canonical_smiles("N[C@](C)(O)C(=O)O")

    assert smiles_r is not None
    assert smiles_s is not None
    assert smiles_r != smiles_s


@pytest.mark.parametrize(
    "smiles",
    [
        None,
        "",
        "   ",
        "INVALID_SMILES",
        "C1CC",
    ],
)
def test_canonical_smiles_invalid_input(smiles):
    assert canonical_smiles(smiles) is None


# ============================================================
# InChIKey14
# ============================================================

def test_inchikey14_exists():
    key = inchikey14("CCO")

    assert isinstance(key, str)
    assert len(key) == 14


def test_inchikey14_is_consistent_for_equivalent_smiles():
    assert inchikey14("CCO") == inchikey14("OCC")


@pytest.mark.parametrize(
    "smiles",
    [
        None,
        "",
        "   ",
        "INVALID_SMILES",
        "C1CC",
    ],
)
def test_inchikey14_invalid_input(smiles):
    assert inchikey14(smiles) is None


# ============================================================
# Fórmula molecular
# ============================================================

def test_molecular_formula_ethanol():
    assert molecular_formula("CCO") == "C2H6O"


def test_molecular_formula_water():
    assert molecular_formula("O") == "H2O"


def test_molecular_formula_is_consistent_for_equivalent_smiles():
    assert molecular_formula("CCO") == molecular_formula("OCC")


@pytest.mark.parametrize(
    "smiles",
    [
        None,
        "",
        "   ",
        "INVALID_SMILES",
        "C1CC",
    ],
)
def test_molecular_formula_invalid_input(smiles):
    assert molecular_formula(smiles) is None
