"""Investigação diagnóstica de identidades tautomerizadas — Enveda CASMI 2026.

Analisa CSV/CSV.GZ sem modificar as identidades originais.

Grupo convergente:
    Um tautomer_inchikey14 associado a pelo menos dois expected_inchikey14.

Divergência interna:
    Um expected_inchikey14 associado a pelo menos dois tautomer_inchikey14.

Morgan/Tanimoto é descritivo; não comprova tautomeria nem paridade com
o avaliador oficial da competição.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import itertools
import json
import logging
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
    from rdkit.DataStructs import TanimotoSimilarity
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "RDKit não encontrado. Ative a .venv e execute: pip install rdkit"
    ) from exc

LOGGER = logging.getLogger("casmi.tautomer_analysis")

DEFAULT_INPUT = Path(
    "artifacts/chemistry_audit/chemistry_audit_tautomer_mismatches.csv.gz"
)
DEFAULT_OUTPUT = Path("artifacts/chemistry_audit/tautomer_analysis")

FP_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=2048,
)

ALIASES: dict[str, tuple[str, ...]] = {
    "row_number": ("row_number", "row", "index", "record_index"),
    "smiles": ("smiles", "normalized_smiles", "input_smiles"),
    "expected_formula": ("expected_formula", "molecular_formula", "formula"),
    "expected_inchikey14": (
        "expected_inchikey14",
        "inchikey14",
        "original_inchikey14",
    ),
    "tautomer_inchikey14": (
        "tautomer_inchikey14",
        "rdkit_tautomer_inchikey14",
    ),
    "tautomer_canonical_smiles": (
        "tautomer_canonical_smiles",
        "canonical_tautomer_smiles",
        "rdkit_tautomer_smiles",
    ),
    "valid_smiles": ("valid_smiles", "smiles_valid"),
    "formula_match": ("formula_match", "molecular_formula_match"),
    "standard_inchikey_match": (
        "standard_inchikey_match",
        "inchikey14_match",
    ),
    "tautomer_inchikey_match": (
        "tautomer_inchikey_match",
        "tautomer_match",
    ),
    "error": ("error", "error_message"),
}

CONVERGENT_GROUPS_FIELDS = [
    "tautomer_inchikey14",
    "record_count",
    "original_identity_count",
    "original_inchikey14s",
    "formula_count",
    "formulas",
    "tautomer_smiles_count",
    "representative_tautomer_smiles",
    "tautomer_formula_rdkit",
    "tautomer_parse_ok",
]

CONVERGENT_MEMBERS_FIELDS = [
    "tautomer_inchikey14",
    "expected_inchikey14",
    "record_count",
    "distinct_original_smiles_count",
    "original_smiles",
    "expected_formulas",
    "representative_smiles",
    "canonical_smiles_no_stereo",
    "rdkit_formula",
    "heavy_atoms",
    "formal_charge",
    "ring_count",
    "hetero_atoms",
    "aromatic_atoms",
    "parse_ok",
]

CONVERGENT_PAIRWISE_FIELDS = [
    "tautomer_inchikey14",
    "original_inchikey14_a",
    "original_inchikey14_b",
    "records_a",
    "records_b",
    "formulas_a",
    "formulas_b",
    "formula_sets_equal",
    "smiles_a",
    "smiles_b",
    "canonical_smiles_a",
    "canonical_smiles_b",
    "canonical_smiles_equal",
    "morgan_r2_tanimoto",
    "heavy_atoms_a",
    "heavy_atoms_b",
    "formal_charge_a",
    "formal_charge_b",
    "ring_count_a",
    "ring_count_b",
]

INTERNAL_CASES_FIELDS = [
    "expected_inchikey14",
    "record_count",
    "distinct_original_smiles_count",
    "tautomer_identity_count",
    "tautomer_inchikey14s",
    "expected_formulas",
    "representative_original_smiles",
]

INTERNAL_MEMBERS_FIELDS = [
    "expected_inchikey14",
    "tautomer_inchikey14",
    "record_count",
    "distinct_input_smiles_count",
    "input_smiles",
    "distinct_tautomer_smiles_count",
    "tautomer_canonical_smiles",
    "tautomer_formula_rdkit",
    "tautomer_parse_ok",
    "row_numbers",
]


def _open_csv(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8-sig", newline="")
    return path.open("r", encoding="utf-8-sig", newline="")


def _resolve_columns(fieldnames: list[str]) -> dict[str, str | None]:
    available = set(fieldnames)

    mapping = {
        canonical: next(
            (name for name in aliases if name in available),
            None,
        )
        for canonical, aliases in ALIASES.items()
    }

    required = (
        "smiles",
        "expected_inchikey14",
        "tautomer_inchikey14",
        "tautomer_canonical_smiles",
    )

    missing = [name for name in required if mapping[name] is None]

    if missing:
        raise ValueError(
            "Colunas obrigatórias ausentes: "
            + ", ".join(missing)
            + ". Cabeçalho: "
            + ", ".join(fieldnames)
        )

    return mapping


def _s(value: Any) -> str:
    if value is None:
        return ""

    text = str(value).strip()

    if text.lower() in {"nan", "none", "null", "<na>"}:
        return ""

    return text


def _as_bool(value: Any) -> bool | None:
    text = _s(value).lower()

    if text in {"true", "1", "yes", "sim"}:
        return True

    if text in {"false", "0", "no", "não", "nao"}:
        return False

    return None


def _sort_row_numbers(row_numbers: set[str]) -> list[str]:
    return sorted(
        row_numbers,
        key=lambda item: (0, int(item), item) if item.isdigit() else (1, 0, item),
    )


def _molecule_info(smiles: str) -> dict[str, Any]:
    result: dict[str, Any] = {
        "parse_ok": False,
        "canonical_smiles_no_stereo": "",
        "formula": "",
        "heavy_atoms": None,
        "formal_charge": None,
        "ring_count": None,
        "hetero_atoms": None,
        "aromatic_atoms": None,
        "_fp": None,
    }

    if not smiles:
        return result

    try:
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(smiles)

            if mol is None:
                return result

            result.update(
                {
                    "parse_ok": True,
                    "canonical_smiles_no_stereo": Chem.MolToSmiles(
                        mol,
                        canonical=True,
                        isomericSmiles=False,
                    ),
                    "formula": rdMolDescriptors.CalcMolFormula(mol),
                    "heavy_atoms": int(mol.GetNumHeavyAtoms()),
                    "formal_charge": int(
                        sum(atom.GetFormalCharge() for atom in mol.GetAtoms())
                    ),
                    "ring_count": int(rdMolDescriptors.CalcNumRings(mol)),
                    "hetero_atoms": int(
                        sum(
                            atom.GetAtomicNum() not in (1, 6)
                            for atom in mol.GetAtoms()
                        )
                    ),
                    "aromatic_atoms": int(
                        sum(atom.GetIsAromatic() for atom in mol.GetAtoms())
                    ),
                    "_fp": FP_GENERATOR.GetFingerprint(mol),
                }
            )

    except Exception as exc:
        LOGGER.warning("Falha no cálculo de descritores: %s", exc)

    return result


def _new_group() -> dict[str, Any]:
    return {
        "records": 0,
        "smiles": set(),
        "formulas": set(),
        "row_numbers": set(),
    }


def _add_group(
    group: dict[str, Any],
    smiles: str,
    formula: str,
    row_number: str,
) -> None:
    group["records"] += 1

    if smiles:
        group["smiles"].add(smiles)

    if formula:
        group["formulas"].add(formula)

    if row_number:
        group["row_numbers"].add(row_number)


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""

    if isinstance(value, (dict, list, tuple, set)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)

    return value


def _write_csv(
    path: Path,
    records: list[dict[str, Any]],
    empty_fields: list[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(records[0]) if records else empty_fields

    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            extrasaction="ignore",
        )
        writer.writeheader()

        for record in records:
            writer.writerow(
                {key: _csv_value(value) for key, value in record.items()}
            )


def _validate_pairwise_limit(max_pairwise_per_group: int) -> None:
    if (
        isinstance(max_pairwise_per_group, bool)
        or not isinstance(max_pairwise_per_group, int)
        or max_pairwise_per_group < 0
    ):
        raise ValueError(
            "max_pairwise_per_group precisa ser inteiro não negativo."
        )


def analyze(
    input_path: Path,
    output_dir: Path,
    *,
    max_pairwise_per_group: int = 10_000,
) -> dict[str, Any]:
    started = time.perf_counter()

    input_path = Path(input_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Arquivo de entrada não encontrado: {input_path}"
        )

    _validate_pairwise_limit(max_pairwise_per_group)

    by_original = defaultdict(_new_group)
    by_tautomer = defaultdict(_new_group)
    relation_groups = defaultdict(_new_group)

    originals_per_tautomer = defaultdict(set)
    tautomers_per_original = defaultdict(set)

    flag_checks = Counter()
    input_records = 0
    skipped_missing_identity = 0

    with _open_csv(input_path) as handle:
        reader = csv.DictReader(handle)

        if not reader.fieldnames:
            raise ValueError("CSV vazio ou sem cabeçalho.")

        column_map = _resolve_columns(reader.fieldnames)

        for raw in reader:
            input_records += 1

            row = {
                key: _s(raw.get(source)) if source else ""
                for key, source in column_map.items()
            }

            flag_checks["valid_smiles_true"] += (
                _as_bool(row["valid_smiles"]) is True
            )
            flag_checks["formula_match_true"] += (
                _as_bool(row["formula_match"]) is True
            )
            flag_checks["standard_inchikey_match_true"] += (
                _as_bool(row["standard_inchikey_match"]) is True
            )
            flag_checks["tautomer_match_false"] += (
                _as_bool(row["tautomer_inchikey_match"]) is False
            )
            flag_checks["nonempty_error"] += bool(row["error"])

            original_key = row["expected_inchikey14"]
            tautomer_key = row["tautomer_inchikey14"]

            if not original_key or not tautomer_key:
                skipped_missing_identity += 1
                continue

            originals_per_tautomer[tautomer_key].add(original_key)
            tautomers_per_original[original_key].add(tautomer_key)

            _add_group(
                by_original[original_key],
                row["smiles"],
                row["expected_formula"],
                row["row_number"],
            )

            _add_group(
                by_tautomer[tautomer_key],
                row["tautomer_canonical_smiles"],
                row["expected_formula"],
                row["row_number"],
            )

            _add_group(
                relation_groups[(original_key, tautomer_key)],
                row["smiles"],
                row["expected_formula"],
                row["row_number"],
            )

            if input_records % 100_000 == 0:
                LOGGER.info("%s registros lidos", f"{input_records:,}")

    if input_records == 0:
        raise ValueError("O CSV não contém registros.")

    original_info: dict[str, dict[str, Any]] = {}
    for key, group in by_original.items():
        smiles = sorted(group["smiles"])
        representative = smiles[0] if smiles else ""

        original_info[key] = {
            "representative_smiles": representative,
            "distinct_smiles": smiles,
            "formulas": sorted(group["formulas"]),
            "record_count": group["records"],
            "row_numbers": _sort_row_numbers(group["row_numbers"]),
            "molecule": _molecule_info(representative),
        }

    tautomer_info: dict[str, dict[str, Any]] = {}
    for key, group in by_tautomer.items():
        smiles = sorted(group["smiles"])
        representative = smiles[0] if smiles else ""

        tautomer_info[key] = {
            "representative_smiles": representative,
            "distinct_smiles": smiles,
            "record_count": group["records"],
            "row_numbers": _sort_row_numbers(group["row_numbers"]),
            "molecule": _molecule_info(representative),
        }

    convergent_groups: list[dict[str, Any]] = []
    convergent_members: list[dict[str, Any]] = []
    pairwise: list[dict[str, Any]] = []
    pairwise_omitted = 0

    convergence_distribution = Counter()
    internal_distribution = Counter()

    for tautomer_key, original_set in sorted(originals_per_tautomer.items()):
        original_keys = sorted(original_set)

        if len(original_keys) < 2:
            continue

        taut = tautomer_info[tautomer_key]

        formulas = sorted(
            {
                formula
                for key in original_keys
                for formula in original_info[key]["formulas"]
            }
        )

        convergent_groups.append(
            {
                "tautomer_inchikey14": tautomer_key,
                "record_count": taut["record_count"],
                "original_identity_count": len(original_keys),
                "original_inchikey14s": ";".join(original_keys),
                "formula_count": len(formulas),
                "formulas": ";".join(formulas),
                "tautomer_smiles_count": len(taut["distinct_smiles"]),
                "representative_tautomer_smiles": taut["representative_smiles"],
                "tautomer_formula_rdkit": taut["molecule"]["formula"],
                "tautomer_parse_ok": taut["molecule"]["parse_ok"],
            }
        )

        convergence_distribution[len(original_keys)] += 1

        for original_key in original_keys:
            original = original_info[original_key]
            relation = relation_groups[(original_key, tautomer_key)]
            molecule = original["molecule"]

            convergent_members.append(
                {
                    "tautomer_inchikey14": tautomer_key,
                    "expected_inchikey14": original_key,
                    "record_count": relation["records"],
                    "distinct_original_smiles_count": len(relation["smiles"]),
                    "original_smiles": " || ".join(sorted(relation["smiles"])),
                    "expected_formulas": ";".join(
                        sorted(relation["formulas"])
                    ),
                    "representative_smiles": original["representative_smiles"],
                    "canonical_smiles_no_stereo": molecule[
                        "canonical_smiles_no_stereo"
                    ],
                    "rdkit_formula": molecule["formula"],
                    "heavy_atoms": molecule["heavy_atoms"],
                    "formal_charge": molecule["formal_charge"],
                    "ring_count": molecule["ring_count"],
                    "hetero_atoms": molecule["hetero_atoms"],
                    "aromatic_atoms": molecule["aromatic_atoms"],
                    "parse_ok": molecule["parse_ok"],
                }
            )

        possible_pairs = len(original_keys) * (len(original_keys) - 1) // 2
        pair_limit = min(possible_pairs, max_pairwise_per_group)
        pairwise_omitted += possible_pairs - pair_limit

        for key_a, key_b in itertools.islice(
            itertools.combinations(original_keys, 2),
            pair_limit,
        ):
            a = original_info[key_a]
            b = original_info[key_b]
            ma = a["molecule"]
            mb = b["molecule"]

            fpa = ma["_fp"]
            fpb = mb["_fp"]

            similarity = (
                float(TanimotoSimilarity(fpa, fpb))
                if fpa is not None and fpb is not None
                else None
            )

            smiles_a = ma["canonical_smiles_no_stereo"]
            smiles_b = mb["canonical_smiles_no_stereo"]

            pairwise.append(
                {
                    "tautomer_inchikey14": tautomer_key,
                    "original_inchikey14_a": key_a,
                    "original_inchikey14_b": key_b,
                    "records_a": a["record_count"],
                    "records_b": b["record_count"],
                    "formulas_a": ";".join(a["formulas"]),
                    "formulas_b": ";".join(b["formulas"]),
                    "formula_sets_equal": (
                        set(a["formulas"]) == set(b["formulas"])
                    ),
                    "smiles_a": a["representative_smiles"],
                    "smiles_b": b["representative_smiles"],
                    "canonical_smiles_a": smiles_a,
                    "canonical_smiles_b": smiles_b,
                    "canonical_smiles_equal": (
                        smiles_a == smiles_b if smiles_a and smiles_b else None
                    ),
                    "morgan_r2_tanimoto": similarity,
                    "heavy_atoms_a": ma["heavy_atoms"],
                    "heavy_atoms_b": mb["heavy_atoms"],
                    "formal_charge_a": ma["formal_charge"],
                    "formal_charge_b": mb["formal_charge"],
                    "ring_count_a": ma["ring_count"],
                    "ring_count_b": mb["ring_count"],
                }
            )

    internal_cases: list[dict[str, Any]] = []
    internal_members: list[dict[str, Any]] = []

    for original_key, tautomer_set in sorted(tautomers_per_original.items()):
        tautomer_keys = sorted(tautomer_set)

        if len(tautomer_keys) < 2:
            continue

        original = original_info[original_key]

        internal_cases.append(
            {
                "expected_inchikey14": original_key,
                "record_count": original["record_count"],
                "distinct_original_smiles_count": len(
                    original["distinct_smiles"]
                ),
                "tautomer_identity_count": len(tautomer_keys),
                "tautomer_inchikey14s": ";".join(tautomer_keys),
                "expected_formulas": ";".join(original["formulas"]),
                "representative_original_smiles": original[
                    "representative_smiles"
                ],
            }
        )

        internal_distribution[len(tautomer_keys)] += 1

        for tautomer_key in tautomer_keys:
            taut = tautomer_info[tautomer_key]
            relation = relation_groups[(original_key, tautomer_key)]

            internal_members.append(
                {
                    "expected_inchikey14": original_key,
                    "tautomer_inchikey14": tautomer_key,
                    "record_count": relation["records"],
                    "distinct_input_smiles_count": len(relation["smiles"]),
                    "input_smiles": " || ".join(sorted(relation["smiles"])),
                    "distinct_tautomer_smiles_count": len(
                        taut["distinct_smiles"]
                    ),
                    "tautomer_canonical_smiles": " || ".join(
                        taut["distinct_smiles"]
                    ),
                    "tautomer_formula_rdkit": taut["molecule"]["formula"],
                    "tautomer_parse_ok": taut["molecule"]["parse_ok"],
                    "row_numbers": ";".join(
                        _sort_row_numbers(relation["row_numbers"])
                    ),
                }
            )

    output_dir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, tuple[list[dict[str, Any]], list[str]]] = {
        "convergent_groups.csv": (
            convergent_groups,
            CONVERGENT_GROUPS_FIELDS,
        ),
        "convergent_group_members.csv": (
            convergent_members,
            CONVERGENT_MEMBERS_FIELDS,
        ),
        "convergent_pairwise_comparison.csv": (
            pairwise,
            CONVERGENT_PAIRWISE_FIELDS,
        ),
        "internal_divergence_cases.csv": (
            internal_cases,
            INTERNAL_CASES_FIELDS,
        ),
        "internal_divergence_members.csv": (
            internal_members,
            INTERNAL_MEMBERS_FIELDS,
        ),
    }

    for filename, (records, fields) in outputs.items():
        _write_csv(output_dir / filename, records, fields)

    summary = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "input_file": str(input_path),
            "output_directory": str(output_dir),
            "rdkit_version": rdBase.rdkitVersion,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "scope": (
                "Análise diagnóstica; não demonstra paridade com "
                "o avaliador oficial."
            ),
            "columns_detected": column_map,
            "max_pairwise_per_group": max_pairwise_per_group,
        },
        "counts": {
            "input_records": input_records,
            "records_without_both_identities": skipped_missing_identity,
            "mismatch_records_with_both_identities": (
                input_records - skipped_missing_identity
            ),
            "distinct_original_inchikey14": len(by_original),
            "distinct_rdkit_tautomer_inchikey14": len(by_tautomer),
            "convergent_groups": len(convergent_groups),
            "convergent_group_members": len(convergent_members),
            "convergent_pairwise_comparisons": len(pairwise),
            "pairwise_comparisons_omitted_by_limit": pairwise_omitted,
            "internal_divergence_cases": len(internal_cases),
            "internal_divergence_branches": len(internal_members),
        },
        "input_flag_checks": dict(flag_checks),
        "convergence_distribution_original_keys_per_tautomer_key": {
            str(key): count
            for key, count in sorted(convergence_distribution.items())
        },
        "internal_distribution_tautomer_keys_per_original_key": {
            str(key): count
            for key, count in sorted(internal_distribution.items())
        },
        "internal_divergence_cases": internal_cases,
        "largest_convergent_groups": sorted(
            convergent_groups,
            key=lambda item: (
                -item["record_count"],
                item["tautomer_inchikey14"],
            ),
        )[:25],
        "interpretation": [
            "Grupo convergente: uma identidade tautomerizada ligada a pelo menos duas identidades originais.",
            "Divergência interna: uma identidade original ligada a pelo menos duas identidades tautomerizadas.",
            "Tanimoto Morgan radius 2 mede similaridade de fingerprints; não prova tautomeria.",
            "Fórmula molecular igual não comprova identidade estrutural.",
            "Nenhum registro é removido, corrigido, mesclado ou reclassificado.",
            "A chave RDKit não foi validada como equivalente ao avaliador oficial.",
            "Comparações par a par acima do limite são omitidas e contabilizadas.",
        ],
        "output_files": list(outputs) + ["tautomer_analysis_summary.json"],
    }

    summary_path = output_dir / "tautomer_analysis_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    LOGGER.info("Análise concluída: %s", summary_path)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Investiga convergências e divergências de identidade tautomerizada."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--max-pairwise-per-group",
        type=int,
        default=10_000,
    )
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    try:
        result = analyze(
            args.input,
            args.output_dir,
            max_pairwise_per_group=args.max_pairwise_per_group,
        )
    except (FileNotFoundError, ValueError) as exc:
        LOGGER.error("Falha na validação da análise: %s", exc)
        print(f"ERRO: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        LOGGER.exception("Falha inesperada na análise.")
        print(f"ERRO: {exc}", file=sys.stderr)
        return 1

    counts = result["counts"]

    print("\nANÁLISE DE TAUTOMERIA CONCLUÍDA")
    print(f"Registros lidos: {counts['input_records']:,}")
    print(
        "Registros sem as duas identidades: "
        f"{counts['records_without_both_identities']:,}"
    )
    print(f"Grupos convergentes: {counts['convergent_groups']:,}")
    print(
        "Comparações par a par realizadas: "
        f"{counts['convergent_pairwise_comparisons']:,}"
    )
    print(
        "Comparações omitidas pelo limite: "
        f"{counts['pairwise_comparisons_omitted_by_limit']:,}"
    )
    print(
        "Casos de divergência interna: "
        f"{counts['internal_divergence_cases']:,}"
    )
    print(
        "Ramos de divergência interna: "
        f"{counts['internal_divergence_branches']:,}"
    )
    print(f"Relatórios: {args.output_dir.resolve()}")

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())