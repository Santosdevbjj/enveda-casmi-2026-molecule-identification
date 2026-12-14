"""Construção e leitura da tabela de referência de moléculas únicas por InChIKey14."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

try:
    from rdkit import Chem, rdBase
    from rdkit.Chem import Descriptors, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "RDKit não encontrado. Ative a .venv e execute: pip install rdkit"
    ) from exc

LOGGER = logging.getLogger("casmi.molecules_ref")

DEFAULT_TRAIN_PATH = Path("data/raw/train.parquet")
DEFAULT_OUTPUT_PATH = Path("data/interim/molecules_ref.parquet")
PROGRESS_LOG_INTERVAL = 500_000

_TAUTOMER_ENUMERATOR = rdMolStandardize.TautomerEnumerator()


def _clean_optional_str(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value).strip()
    if not text or text.lower() in {"none", "nan", "null"}:
        return ""
    return text


def canonicalize_tautomer_and_key14(smiles: str | None) -> tuple[str, str, str, float | None]:
    """Canonicaliza tautômero no RDKit e retorna (tautomer_smiles, inchikey14, formula, exact_mass)."""
    cleaned = _clean_optional_str(smiles)
    if not cleaned:
        return "", "", "", None

    try:
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(cleaned)
            if mol is None:
                return "", "", "", None

            taut_mol = _TAUTOMER_ENUMERATOR.Canonicalize(mol)
            if taut_mol is None:
                taut_mol = mol

            taut_smiles = Chem.MolToSmiles(taut_mol, canonical=True, isomericSmiles=True)
            inchikey_full = Chem.MolToInchiKey(taut_mol)
            inchikey14 = inchikey_full.split("-")[0] if inchikey_full else ""
            formula = rdMolDescriptors.CalcMolFormula(taut_mol)
            exact_mass = float(Descriptors.ExactMolWt(taut_mol))

            if not taut_smiles or not inchikey14 or not math.isfinite(exact_mass) or exact_mass <= 0.0:
                return "", "", "", None

            return taut_smiles, inchikey14, formula, exact_mass
    except Exception as exc:  # pragma: no cover
        LOGGER.debug("Falha ao canonicalizar SMILES '%s': %s", cleaned, exc)
        return "", "", "", None


def build_molecules_ref(
    train_path: Path = DEFAULT_TRAIN_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    *,
    batch_size: int = 100_000,
    max_rows: int | None = None,
) -> pd.DataFrame:
    """Lê train.parquet em lotes e gera tabela deduplicada por tautomer inchikey14."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size deve ser um inteiro positivo.")
    if max_rows is not None and (
        isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows <= 0
    ):
        raise ValueError("max_rows deve ser None ou um inteiro positivo.")

    resolved_train = Path(train_path).expanduser().resolve()
    resolved_output = Path(output_path).expanduser().resolve()

    if not resolved_train.is_file():
        raise FileNotFoundError(f"Arquivo de treino não encontrado: {resolved_train}")

    pf = pq.ParquetFile(resolved_train)
    available_cols = set(pf.schema_arrow.names)
    read_cols = [
        c for c in ("normalized_smiles", "inchikey14", "molecular_formula") if c in available_cols
    ]
    if "normalized_smiles" not in read_cols:
        raise ValueError("Coluna 'normalized_smiles' ausente em train.parquet.")

    seen_keys: set[str] = set()
    records: list[dict[str, Any]] = []
    processed_rows = 0
    last_logged_row = 0

    for batch in pf.iter_batches(batch_size=batch_size, columns=read_cols):
        batch_dict = batch.to_pydict()
        smiles_list = batch_dict.get("normalized_smiles", [])
        raw_keys = batch_dict.get("inchikey14", [])
        raw_formulas = batch_dict.get("molecular_formula", [])

        for idx, smi in enumerate(smiles_list):
            if max_rows is not None and processed_rows >= max_rows:
                break
            processed_rows += 1

            taut_smiles, taut_key14, rdkit_formula, exact_mass = canonicalize_tautomer_and_key14(smi)
            if not taut_key14 or exact_mass is None or taut_key14 in seen_keys:
                continue

            seen_keys.add(taut_key14)
            raw_key_val = raw_keys[idx] if idx < len(raw_keys) else None
            raw_formula_val = raw_formulas[idx] if idx < len(raw_formulas) else None

            raw_key14 = _clean_optional_str(raw_key_val) or taut_key14
            raw_formula = _clean_optional_str(raw_formula_val) or rdkit_formula

            records.append(
                {
                    "inchikey14": taut_key14,
                    "raw_inchikey14": raw_key14,
                    "smiles": taut_smiles,
                    "molecular_formula": rdkit_formula or raw_formula,
                    "raw_molecular_formula": raw_formula,
                    "exact_mass": exact_mass,
                }
            )

        if processed_rows - last_logged_row >= PROGRESS_LOG_INTERVAL:
            LOGGER.info(
                "Processadas %d linhas | %d moléculas únicas (InChIKey14) até o momento.",
                processed_rows,
                len(records),
            )
            last_logged_row = processed_rows

        if max_rows is not None and processed_rows >= max_rows:
            break

    ref_df = pd.DataFrame(
        records,
        columns=[
            "inchikey14",
            "raw_inchikey14",
            "smiles",
            "molecular_formula",
            "raw_molecular_formula",
            "exact_mass",
        ],
    )
    if not ref_df.empty:
        ref_df = ref_df.sort_values("inchikey14", kind="mergesort").reset_index(drop=True)

    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    ref_df.to_parquet(resolved_output, index=False)
    LOGGER.info(
        "Tabela de referência salva em %s (%d moléculas únicas em %d linhas lidas).",
        resolved_output,
        len(ref_df),
        processed_rows,
    )
    return ref_df


def load_molecules_ref(path: Path = DEFAULT_OUTPUT_PATH) -> pd.DataFrame:
    """Carrega a tabela de referência em memória."""
    if path is None or isinstance(path, bool):
        raise ValueError("Caminho da tabela de referência inválido.")
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Tabela de referência não encontrada: {resolved}")
    return pd.read_parquet(resolved)