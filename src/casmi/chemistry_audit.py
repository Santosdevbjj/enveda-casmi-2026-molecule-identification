"""Auditoria química incremental de arquivos Parquet do projeto CASMI.

O módulo compara SMILES, fórmula molecular e identidade InChIKey14 informados
no conjunto de dados com valores recalculados pelo RDKit. A leitura é feita em
lotes com PyArrow; valores distintos são contabilizados em SQLite temporário.

Exemplo:
    python -m casmi.chemistry_audit --input data/train.parquet \
        --output-dir reports/chemistry --batch-size 50000

Os arquivos de dados da competição não devem ser versionados no repositório.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import re
import sqlite3
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem import inchi
import rdkit

LOGGER = logging.getLogger("casmi.chemistry_audit")

AUDIT_FIELDS = [
    "row_number", "smiles", "status", "calculated_formula", "expected_formula",
    "formula_match", "calculated_inchikey14", "expected_inchikey14",
    "inchikey14_match", "tautomer_inchikey14", "error",
]


def _is_int(value: Any) -> bool:
    """True para int, mas não para bool (subclasse de int)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _clean_optional_text(value: Any) -> str | None:
    """Normaliza texto escalar; valores nulos/NaN/vazios viram None.

    Não converte listas, dicionários ou arrays em strings, pois isso esconderia
    problemas de esquema na origem.
    """
    if value is None:
        return None
    # Converte escalares NumPy sem tornar NumPy uma dependência obrigatória.
    if hasattr(value, "item") and callable(value.item):
        try:
            scalar = value.item()
        except (ValueError, TypeError):
            scalar = value
        if scalar is not value:
            value = scalar
    if isinstance(value, bool):
        text = str(value)
    elif isinstance(value, (str, int, float)):
        if isinstance(value, float) and math.isnan(value):
            return None
        text = str(value).strip()
    else:
        raise TypeError(f"Esperado valor textual escalar; recebido {type(value).__name__}")
    return text or None


def _normalize_expected_key(value: Any) -> str | None:
    """Extrai o bloco de conectividade (14 caracteres) de um InChIKey válido."""
    text = _clean_optional_text(value)
    if text is None:
        return None
    candidate = text.upper()
    # Um InChIKey completo tem três blocos no formato 14-10-1.
    # Se houver hífen, validamos a estrutura inteira; não basta validar
    # somente o primeiro bloco, pois isso aceitaria entradas truncadas.
    if "-" in candidate:
        if re.fullmatch(r"[A-Z]{14}-[A-Z]{10}-[A-Z]", candidate) is None:
            raise ValueError(f"InChIKey/InChIKey14 inválido: {text!r}")
        return candidate[:14]
    if re.fullmatch(r"[A-Z]{14}", candidate) is None:
        raise ValueError(f"InChIKey/InChIKey14 inválido: {text!r}")
    return candidate


def _inchi_key14(mol: Chem.Mol) -> str:
    key = inchi.MolToInchiKey(mol)
    if not key or len(key) < 14:
        raise ValueError("RDKit não conseguiu calcular um InChIKey válido")
    return key[:14]


def _tautomer_key14(mol: Chem.Mol) -> str:
    canonicalizer = rdMolStandardize.TautomerEnumerator()
    tautomer = canonicalizer.Canonicalize(Chem.Mol(mol))
    return _inchi_key14(tautomer)


def audit_smiles(
    smiles: Any,
    expected_formula: Any = None,
    expected_inchikey14: Any = None,
    calculate_tautomer_identity: bool = True,
) -> dict[str, Any]:
    """Audita um SMILES e compara fórmula e InChIKey14 esperados.

    `status` distingue ausência, erro de parsing e falha em cálculo posterior.
    Falha no cálculo de tautômero é registrada em `error`, sem invalidar a
    estrutura que já foi interpretada com sucesso.
    """
    if not isinstance(calculate_tautomer_identity, bool):
        raise TypeError("calculate_tautomer_identity deve ser bool")
    raw_smiles = _clean_optional_text(smiles)
    formula_expected = _clean_optional_text(expected_formula)
    key_expected = _normalize_expected_key(expected_inchikey14)
    result: dict[str, Any] = {
        "smiles": raw_smiles,
        "status": "missing_smiles" if raw_smiles is None else "ok",
        "calculated_formula": None,
        "expected_formula": formula_expected,
        "formula_match": None,
        "calculated_inchikey14": None,
        "expected_inchikey14": key_expected,
        "inchikey14_match": None,
        "tautomer_inchikey14": None,
        "error": None,
    }
    if raw_smiles is None:
        return result

    try:
        mol = Chem.MolFromSmiles(raw_smiles)
    except Exception as exc:  # RDKit pode lançar exceções específicas por entrada
        result.update(status="invalid_smiles", error=f"parse: {type(exc).__name__}: {exc}")
        return result
    if mol is None:
        result.update(status="invalid_smiles", error="parse: RDKit não conseguiu interpretar o SMILES")
        return result

    errors: list[str] = []
    try:
        formula = rdMolDescriptors.CalcMolFormula(mol)
        result["calculated_formula"] = formula
        if formula_expected is not None:
            result["formula_match"] = formula == formula_expected
    except Exception as exc:
        errors.append(f"formula: {type(exc).__name__}: {exc}")
    try:
        key14 = _inchi_key14(mol)
        result["calculated_inchikey14"] = key14
        if key_expected is not None:
            result["inchikey14_match"] = key14 == key_expected
    except Exception as exc:
        errors.append(f"inchikey: {type(exc).__name__}: {exc}")
    if calculate_tautomer_identity:
        try:
            result["tautomer_inchikey14"] = _tautomer_key14(mol)
        except Exception as exc:
            errors.append(f"tautomer: {type(exc).__name__}: {exc}")
    if errors:
        result["status"] = "calculation_error"
        result["error"] = " | ".join(errors)
    return result


def _iter_parquet_batches(
    input_path: str | Path,
    batch_size: int,
    columns: Sequence[str],
) -> Iterator[Any]:
    """Itera batches do Parquet e valida esquema antes de iniciar a leitura."""
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo Parquet não encontrado: {path}")
    parquet = pq.ParquetFile(path)
    names = parquet.schema_arrow.names
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"O Parquet contém nomes de coluna duplicados: {duplicates}")
    missing = [name for name in columns if name not in names]
    if missing:
        raise ValueError(f"Colunas ausentes no Parquet: {missing}")
    yield from parquet.iter_batches(batch_size=batch_size, columns=list(columns), use_threads=False)


def _validate_options(
    input_path: str | Path,
    output_dir: str | Path,
    smiles_column: str,
    formula_column: str,
    inchikey_column: str,
    batch_size: int,
    sample_limit: int,
    calculate_tautomer_identity: bool,
    keep_row_details: bool,
) -> None:
    if not isinstance(input_path, (str, Path)) or not str(input_path).strip():
        raise TypeError("input_path deve ser str ou Path não vazio")
    if not isinstance(output_dir, (str, Path)) or not str(output_dir).strip():
        raise TypeError("output_dir deve ser str ou Path não vazio")
    for name, value in (("smiles_column", smiles_column), ("formula_column", formula_column), ("inchikey_column", inchikey_column)):
        if not isinstance(value, str) or not value.strip():
            raise TypeError(f"{name} deve ser uma string não vazia")
    if len({smiles_column, formula_column, inchikey_column}) != 3:
        raise ValueError("Os nomes das três colunas devem ser distintos")
    if not _is_int(batch_size) or batch_size <= 0:
        raise ValueError("batch_size deve ser inteiro positivo")
    if not _is_int(sample_limit) or sample_limit < 0:
        raise ValueError("sample_limit deve ser inteiro não negativo")
    if not isinstance(calculate_tautomer_identity, bool):
        raise TypeError("calculate_tautomer_identity deve ser bool")
    if not isinstance(keep_row_details, bool):
        raise TypeError("keep_row_details deve ser bool")


def _atomic_json(data: Mapping[str, Any], destination: Path) -> None:
    """Publica JSON por substituição atômica, preservando relatório anterior."""
    fd, temp_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, destination)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def audit_parquet(
    input_path: str | Path,
    output_dir: str | Path,
    smiles_column: str = "normalized_smiles",
    formula_column: str = "molecular_formula",
    inchikey_column: str = "inchikey14",
    batch_size: int = 50_000,
    sample_limit: int = 20,
    calculate_tautomer_identity: bool = True,
    keep_row_details: bool = True,
    progress: bool = True,
) -> dict[str, Any]:
    """Executa auditoria incremental e grava CSV opcional + resumo JSON.

    O SQLite é criado em diretório temporário exclusivo desta execução; nunca
    abre, limpa ou remove um banco persistente preexistente do usuário.
    """
    _validate_options(input_path, output_dir, smiles_column, formula_column,
                     inchikey_column, batch_size, sample_limit,
                     calculate_tautomer_identity, keep_row_details)
    source = Path(input_path)
    if not source.is_file():
        raise FileNotFoundError(f"Arquivo Parquet não encontrado: {source}")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    csv_destination = destination / "chemistry_audit_rows.csv"
    json_destination = destination / "chemistry_audit_summary.json"
    columns = [smiles_column, formula_column, inchikey_column]
    started = time.monotonic()
    counters: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    formula_mismatches: list[dict[str, Any]] = []
    key_mismatches: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    batch_count = 0
    row_count = 0

    with tempfile.TemporaryDirectory(prefix="casmi-chem-audit-", dir=destination) as temp_dir:
        db_path = Path(temp_dir) / "distinct.sqlite3"
        connection = sqlite3.connect(db_path)
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute("CREATE TABLE distinct_values (kind TEXT NOT NULL, value TEXT NOT NULL, PRIMARY KEY(kind, value)) WITHOUT ROWID")

        csv_temp_name: str | None = None
        csv_stream = None
        writer = None
        try:
            if keep_row_details:
                fd, csv_temp_name = tempfile.mkstemp(prefix=f".{csv_destination.name}.", suffix=".tmp", dir=destination)
                csv_stream = os.fdopen(fd, "w", encoding="utf-8", newline="")
                writer = csv.DictWriter(csv_stream, fieldnames=AUDIT_FIELDS, extrasaction="ignore")
                writer.writeheader()

            for batch in _iter_parquet_batches(source, batch_size, columns):
                batch_count += 1
                data = batch.to_pydict()
                for offset, (smiles, formula, key) in enumerate(zip(
                    data[smiles_column], data[formula_column], data[inchikey_column]
                )):
                    row_number = row_count + 1
                    result = audit_smiles(smiles, formula, key, calculate_tautomer_identity)
                    result["row_number"] = row_number
                    row_count += 1
                    counters["rows"] += 1
                    statuses[result["status"]] += 1
                    if result["smiles"] is None:
                        counters["missing_smiles"] += 1
                    if result["expected_formula"] is None:
                        counters["missing_expected_formula"] += 1
                    if result["expected_inchikey14"] is None:
                        counters["missing_expected_inchikey14"] += 1
                    if result["formula_match"] is False:
                        counters["formula_mismatches"] += 1
                        if len(formula_mismatches) < sample_limit:
                            formula_mismatches.append({k: result[k] for k in ("row_number", "smiles", "calculated_formula", "expected_formula")})
                    if result["inchikey14_match"] is False:
                        counters["inchikey14_mismatches"] += 1
                        if len(key_mismatches) < sample_limit:
                            key_mismatches.append({k: result[k] for k in ("row_number", "smiles", "calculated_inchikey14", "expected_inchikey14")})
                    for kind, value in (("smiles", result["smiles"]),
                                        ("formula", result["expected_formula"]),
                                        ("inchikey14", result["expected_inchikey14"])):
                        if value is not None:
                            connection.execute("INSERT OR IGNORE INTO distinct_values(kind, value) VALUES (?, ?)", (kind, value))
                    if result["status"] != "ok" and len(samples) < sample_limit:
                        samples.append({k: result[k] for k in ("row_number", "smiles", "status", "error")})
                    if writer is not None:
                        writer.writerow(result)
                connection.commit()
                if progress:
                    LOGGER.info("Lote %d concluído; %d linhas processadas", batch_count, row_count)

            distinct_counts = {
                kind: int(connection.execute("SELECT COUNT(*) FROM distinct_values WHERE kind=?", (kind,)).fetchone()[0])
                for kind in ("smiles", "formula", "inchikey14")
            }
            if csv_stream is not None:
                csv_stream.flush()
                os.fsync(csv_stream.fileno())
                csv_stream.close()
                csv_stream = None
                os.replace(csv_temp_name, csv_destination)
                csv_temp_name = None
        except Exception:
            if csv_stream is not None:
                csv_stream.close()
            if csv_temp_name:
                try:
                    os.unlink(csv_temp_name)
                except FileNotFoundError:
                    pass
            raise
        finally:
            connection.close()

    elapsed = time.monotonic() - started
    rates = {
        name: (count / row_count if row_count else 0.0)
        for name, count in statuses.items()
    }
    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": str(source.resolve()),
        "input_size_bytes": source.stat().st_size,
        "rdkit_version": rdkit.__version__,
        "rows_processed": row_count,
        "batches_processed": batch_count,
        "batch_size": batch_size,
        "elapsed_seconds": round(elapsed, 3),
        "columns": {"smiles": smiles_column, "formula": formula_column, "inchikey14": inchikey_column},
        "calculate_tautomer_identity": calculate_tautomer_identity,
        "row_details_csv": str(csv_destination) if keep_row_details else None,
        "counters": dict(counters),
        "status_counts": dict(statuses),
        "status_rates": rates,
        "distinct_expected_values": distinct_counts,
        "formula_mismatch_samples": formula_mismatches,
        "inchikey14_mismatch_samples": key_mismatches,
        "diagnostic_samples": samples,
        "interpretation_notes": [
            "A auditoria compara os valores declarados com cálculos RDKit; não prova ausência de vazamento entre treino e teste.",
            "InChIKey14 representa o bloco de conectividade; não substitui uma política de identidade química definida pelo avaliador.",
            "A identidade por tautômero é um diagnóstico separado e não deve ser assumida como regra oficial da competição.",
            "Valores distintos são calculados sobre textos normalizados (trim) dos campos esperados.",
        ],
    }
    _atomic_json(summary, json_destination)
    LOGGER.info("Auditoria concluída: %d linhas em %.2f s", row_count, elapsed)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Auditoria química incremental de dados Parquet usando RDKit.")
    parser.add_argument("--input", required=True, help="Arquivo Parquet de entrada.")
    parser.add_argument("--output-dir", default="reports/chemistry_audit", help="Diretório dos relatórios CSV/JSON.")
    parser.add_argument("--smiles-column", default="normalized_smiles", help="Nome da coluna de SMILES.")
    parser.add_argument("--formula-column", default="molecular_formula", help="Nome da coluna de fórmula molecular.")
    parser.add_argument("--inchikey-column", default="inchikey14", help="Nome da coluna de InChIKey14.")
    parser.add_argument("--batch-size", type=int, default=50_000, help="Número de linhas por lote.")
    parser.add_argument("--sample-limit", type=int, default=20, help="Máximo de exemplos por categoria.")
    parser.add_argument("--no-tautomer", action="store_true", help="Não calcular identidade canônica por tautômero.")
    parser.add_argument("--summary-only", action="store_true", help="Não gerar CSV detalhado por linha.")
    parser.add_argument("--rdkit-logs", action="store_true", help="Mantém mensagens de diagnóstico do RDKit.")
    parser.add_argument("--verbose", action="store_true", help="Ativa logs detalhados.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not args.rdkit_logs:
        RDLogger.DisableLog("rdApp.*")
    try:
        summary = audit_parquet(
            input_path=args.input,
            output_dir=args.output_dir,
            smiles_column=args.smiles_column,
            formula_column=args.formula_column,
            inchikey_column=args.inchikey_column,
            batch_size=args.batch_size,
            sample_limit=args.sample_limit,
            calculate_tautomer_identity=not args.no_tautomer,
            keep_row_details=not args.summary_only,
            progress=args.verbose,
        )
    except (OSError, ValueError, TypeError, sqlite3.Error, pa.ArrowException) as exc:
        parser.exit(2, f"Erro na auditoria: {exc}\n")
    print(json.dumps({
        "rows_processed": summary["rows_processed"],
        "batches_processed": summary["batches_processed"],
        "summary_json": str(Path(args.output_dir) / "chemistry_audit_summary.json"),
        "row_details_csv": summary["row_details_csv"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())