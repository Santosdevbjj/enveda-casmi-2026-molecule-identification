from __future__ import annotations

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors


def _parse_molecule(smiles: str) -> Chem.Mol | None:
    """
    Parse and validate a SMILES string.

    Returns
    -------
    rdkit.Chem.Mol | None
        A valid RDKit molecule, or None when the input is invalid.

    Notes
    -----
    This function does not perform tautomer normalization,
    salt removal, or additional chemical standardization.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None

    try:
        mol = Chem.MolFromSmiles(smiles.strip())
    except (ValueError, TypeError, RuntimeError):
        return None

    if mol is None:
        return None

    return mol


def canonical_smiles(smiles: str) -> str | None:
    """
    Generate a canonical SMILES representation.

    Isomeric SMILES are enabled to preserve stereochemical
    information when it is present in the input.

    This function does not perform tautomer normalization
    or comprehensive molecular standardization.
    """
    mol = _parse_molecule(smiles)

    if mol is None:
        return None

    try:
        result = Chem.MolToSmiles(
            mol,
            canonical=True,
            isomericSmiles=True,
        )
    except (ValueError, TypeError, RuntimeError):
        return None

    return result or None


def inchikey14(smiles: str) -> str | None:
    """
    Generate the first 14 characters of an InChIKey.

    The returned value corresponds to the connectivity block
    of the InChIKey.

    It must not be interpreted as a universal guarantee of
    chemical equivalence, especially when stereochemistry,
    protonation, salts, or tautomerism are relevant.
    """
    mol = _parse_molecule(smiles)

    if mol is None:
        return None

    try:
        key = Chem.MolToInchiKey(mol)
    except (ValueError, TypeError, RuntimeError):
        return None

    if not isinstance(key, str):
        return None

    parts = key.split("-")

    if len(parts) != 3 or len(parts[0]) != 14:
        return None

    return parts[0]


def molecular_formula(smiles: str) -> str | None:
    """
    Calculate the molecular formula from a valid SMILES string.

    The formula is calculated from the parsed molecular
    structure and is not inferred from an external field.
    """
    mol = _parse_molecule(smiles)

    if mol is None:
        return None

    try:
        formula = rdMolDescriptors.CalcMolFormula(mol)
    except (ValueError, TypeError, RuntimeError):
        return None

    return formula or None
