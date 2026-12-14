"""Auditoria incremental de train.parquet para Enveda CASMI 2026.

Processa Parquet em lotes, contabilizando nulos, distribuições categóricas,
collision_energy_ev e cardinalidade textual exata via SQLite.

Um sqlite_path informado é persistido, mas sua tabela unique_values é
reinicializada a cada execução. Sem sqlite_path, o banco é temporário.
Esta auditoria não valida estruturas químicas nem detecta vazamento por si só.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import numbers
import sqlite3
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

try:
    import numpy as np
    import pyarrow.parquet as pq
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Dependências necessárias: pip install numpy pyarrow") from exc

LOGGER = logging.getLogger("casmi.training_audit")
COLUMNS = [
    "inchikey14", "normalized_smiles", "molecular_formula",
    "ionization_mode", "instrument_type", "adduct", "ingest_lib",
    "collision_energy_ev",
]
CATEGORICAL = [
    "molecular_formula", "ionization_mode", "instrument_type",
    "adduct", "ingest_lib",
]
UNIQUE = ["inchikey14", "normalized_smiles"]


def is_null(value: Any) -> bool:
    """Detecta nulos escalares sem avaliar listas/arrays como booleanos."""
    if value is None:
        return True
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        try:
            return math.isnan(float(value))
        except (TypeError, ValueError, OverflowError):
            return False
    return False


def scalar_text(value: Any) -> str | None:
    """Converte escalares em texto; contêineres são rejeitados."""
    if is_null(value):
        return None
    if isinstance(value, (list, tuple, dict, set, frozenset, np.ndarray)):
        raise TypeError(f"Esperado valor escalar, recebido {type(value).__name__}.")
    text = str(value).strip()
    return text or None


def as_sequence(value: Any) -> list[Any] | None:
    """Converte listas/tuplas/arrays 1D em lista; texto não é sequência."""
    if is_null(value) or isinstance(value, (str, bytes, bytearray)):
        return None
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return [value.item()]
        return value.tolist() if value.ndim == 1 else None
    if hasattr(value, "tolist"):
        try:
            converted = value.tolist()
        except (TypeError, ValueError):
            return None
        return converted if isinstance(converted, list) else [converted]
    return None


def energy_text(value: Any) -> str | None:
    """Normaliza energia numérica finita; rejeita booleanos, NaN e infinito."""
    if is_null(value) or isinstance(value, (bool, np.bool_)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number):
        return None
    return str(int(number)) if number.is_integer() else f"{number:g}"


def top_items(counter: Counter, limit: int) -> list[dict[str, Any]]:
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise TypeError("limit precisa ser inteiro.")
    if limit < 0:
        raise ValueError("limit não pode ser negativo.")
    return [{"value": key, "count": int(count)}
            for key, count in counter.most_common(limit)]


class SQLiteUniqueCounter:
    """Conta valores textuais distintos via SQLite, sem grandes sets em RAM."""
    def __init__(self, path: Path):
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection: sqlite3.Connection | None = None
        try:
            self.connection = sqlite3.connect(str(self.path))
            self.connection.execute("PRAGMA journal_mode=WAL")
            self.connection.execute("PRAGMA synchronous=NORMAL")
            self.connection.execute("""
                CREATE TABLE IF NOT EXISTS unique_values (
                    column_name TEXT NOT NULL,
                    value TEXT NOT NULL,
                    PRIMARY KEY (column_name, value)
                ) WITHOUT ROWID
            """)
            # Uma execução = uma auditoria independente.
            self.connection.execute("DELETE FROM unique_values")
            self.connection.commit()
        except Exception:
            if self.connection is not None:
                self.connection.close()
                self.connection = None
            raise

    def _connection(self) -> sqlite3.Connection:
        if self.connection is None:
            raise RuntimeError("O contador SQLite já foi fechado.")
        return self.connection

    def add(self, column: str, values: Iterable[Any]) -> None:
        if column not in UNIQUE:
            raise ValueError(f"Coluna de unicidade não permitida: {column}")
        rows = [(column, text) for item in values
                if (text := scalar_text(item)) is not None]
        if rows:
            self._connection().executemany(
                "INSERT OR IGNORE INTO unique_values VALUES (?, ?)", rows
            )

    def counts(self) -> dict[str, int]:
        connection = self._connection()
        result = {}
        for column in UNIQUE:
            row = connection.execute(
                "SELECT COUNT(*) FROM unique_values WHERE column_name = ?",
                (column,),
            ).fetchone()
            result[column] = int(row[0])
        return result

    def commit(self) -> None:
        self._connection().commit()

    def close(self) -> None:
        if self.connection is not None:
            try:
                self.connection.commit()
            finally:
                self.connection.close()
                self.connection = None


def _validate_options(batch_size: int, top_k: int,
                      exact_uniques: bool, sqlite_path: Path | None) -> None:
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError("batch_size precisa ser inteiro.")
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise TypeError("top_k precisa ser inteiro.")
    if batch_size <= 0 or top_k <= 0:
        raise ValueError("batch_size e top_k precisam ser maiores que zero.")
    if not isinstance(exact_uniques, bool):
        raise TypeError("exact_uniques precisa ser booleano.")
    if sqlite_path is not None and not exact_uniques:
        raise ValueError("sqlite_path não pode ser usado quando exact_uniques=False.")


def audit_training(input_path: Path, batch_size: int = 100_000,
                   top_k: int = 30, exact_uniques: bool = True,
                   sqlite_path: Path | None = None) -> dict[str, Any]:
    """Executa auditoria incremental do conjunto de treinamento."""
    _validate_options(batch_size, top_k, exact_uniques, sqlite_path)
    input_path = Path(input_path).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {input_path}")

    parquet = pq.ParquetFile(input_path)
    schema_names = list(parquet.schema_arrow.names)
    duplicates = sorted(name for name, count in Counter(schema_names).items()
                        if count > 1)
    if duplicates:
        raise ValueError("Nomes de colunas duplicados no Parquet: " + ", ".join(duplicates))
    missing = [name for name in COLUMNS if name not in set(schema_names)]
    if missing:
        raise ValueError("Colunas ausentes no Parquet: " + ", ".join(missing))

    nulls: Counter = Counter()
    categories = {column: Counter() for column in CATEGORICAL}
    energy_values: Counter = Counter()
    energy_patterns: Counter = Counter()
    energy_rows_empty = energy_rows_valid = energy_items = processed = 0
    temp_dir: tempfile.TemporaryDirectory | None = None
    unique_counter: SQLiteUniqueCounter | None = None
    unique_counts: dict[str, int] | None = None

    try:
        if exact_uniques:
            if sqlite_path is None:
                temp_dir = tempfile.TemporaryDirectory(prefix="casmi_training_audit_")
                db_path = Path(temp_dir.name) / "unique_values.sqlite"
            else:
                db_path = Path(sqlite_path).expanduser().resolve()
            unique_counter = SQLiteUniqueCounter(db_path)

        for batch_number, batch in enumerate(
            parquet.iter_batches(batch_size=batch_size, columns=COLUMNS,
                                 use_threads=True), start=1
        ):
            rows = batch.to_pylist()
            processed += len(rows)
            for row in rows:
                for column in COLUMNS:
                    if is_null(row.get(column)):
                        nulls[column] += 1
                for column in CATEGORICAL:
                    value = scalar_text(row.get(column))
                    if value is not None:
                        categories[column][value] += 1

                sequence = as_sequence(row.get("collision_energy_ev"))
                if sequence is None:
                    energy_rows_empty += 1
                    continue
                cleaned = []
                for item in sequence:
                    value = energy_text(item)
                    if value is not None:
                        energy_values[value] += 1
                        energy_items += 1
                        cleaned.append(value)
                if cleaned:
                    energy_rows_valid += 1
                    energy_patterns["(" + ", ".join(cleaned) + ")"] += 1
                else:
                    energy_rows_empty += 1

            if unique_counter is not None:
                unique_counter.add("inchikey14", (r.get("inchikey14") for r in rows))
                unique_counter.add("normalized_smiles",
                                   (r.get("normalized_smiles") for r in rows))
                unique_counter.commit()
            LOGGER.info("Lote %d concluído; %s linhas processadas",
                        batch_number, f"{processed:,}")

        if unique_counter is not None:
            unique_counts = unique_counter.counts()
    finally:
        if unique_counter is not None:
            unique_counter.close()
        # Não apagar banco fornecido pelo usuário.
        if temp_dir is not None:
            temp_dir.cleanup()

    declared_rows = int(parquet.metadata.num_rows)
    if processed != declared_rows:
        raise RuntimeError(
            f"Linhas processadas ({processed}) diferem do total "
            f"declarado pelo Parquet ({declared_rows})."
        )

    file_size = input_path.stat().st_size
    return {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "input_file": str(input_path),
            "file_size_bytes": file_size,
            "file_size_gb": round(file_size / 1024**3, 4),
            "parquet_declared_rows": declared_rows,
            "parquet_row_groups": int(parquet.num_row_groups),
            "rows_processed": processed,
            "batch_size": batch_size,
            "exact_unique_counts_enabled": exact_uniques,
            "sqlite_database_preserved": bool(exact_uniques and sqlite_path is not None),
        },
        "schema": {"available_columns": schema_names, "audited_columns": COLUMNS},
        "null_counts": {column: int(nulls[column]) for column in COLUMNS},
        "unique_counts_exact_text": unique_counts,
        "categorical_distributions": {
            column: {"distinct_values_observed": len(counter),
                     "top_values": top_items(counter, top_k)}
            for column, counter in categories.items()
        },
        "collision_energy_ev": {
            "rows_with_null_empty_or_unusable_sequence": energy_rows_empty,
            "rows_with_at_least_one_valid_energy": energy_rows_valid,
            "individual_energy_values_counted": energy_items,
            "energy_value_counts": [
                {"energy_ev": key, "count": int(count)}
                for key, count in sorted(
                    energy_values.items(), key=lambda item: (float(item[0]), item[0])
                )
            ],
            "top_energy_sequences": top_items(energy_patterns, top_k),
        },
        "interpretation_notes": [
            "Cardinalidades são exatas em relação ao texto armazenado.",
            "SMILES textualmente distintos não significam necessariamente estruturas distintas.",
            "InChIKey14 é um identificador textual útil, mas deve ser validado conforme a metodologia da competição.",
            "Cada lista collision_energy_ev pertence a uma linha; seus elementos são contados individualmente.",
            "collision_energy_orig não é interpretado por este script.",
            "Esta auditoria não valida SMILES nem detecta vazamento entre treino e teste.",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Auditoria incremental do train.parquet da Enveda CASMI 2026."
    )
    parser.add_argument("--input", type=Path, default=Path("data/raw/train.parquet"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/training_audit.json"))
    parser.add_argument("--batch-size", type=int, default=100_000)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--skip-exact-uniques", action="store_true")
    parser.add_argument(
        "--sqlite-path", type=Path, default=None,
        help=("Banco SQLite persistente. A tabela unique_values é limpa no início "
              "e o arquivo é preservado ao final."),
    )
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    try:
        report = audit_training(
            input_path=args.input, batch_size=args.batch_size, top_k=args.top_k,
            exact_uniques=not args.skip_exact_uniques, sqlite_path=args.sqlite_path,
        )
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        try:
            temporary.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)

        print("\nAUDITORIA CONCLUÍDA")
        print("=" * 68)
        print(f"Arquivo: {report['metadata']['input_file']}")
        print(f"Linhas processadas: {report['metadata']['rows_processed']:,}")
        print(f"Row groups: {report['metadata']['parquet_row_groups']}")
        print("\nValores ausentes:")
        total = report["metadata"]["rows_processed"]
        for column, count in report["null_counts"].items():
            percentage = count / total * 100 if total else 0
            print(f"  {column:26s} {count:>12,} ({percentage:8.4f}%)")
        print("\nValores únicos exatos (texto):")
        uniques = report["unique_counts_exact_text"]
        if uniques is None:
            print("  Não calculados (--skip-exact-uniques).")
        else:
            for column, count in uniques.items():
                print(f"  {column:26s} {count:>12,}")
        print("\nDistribuições categóricas:")
        for column, details in report["categorical_distributions"].items():
            print(f"\n  {column} | distintos: {details['distinct_values_observed']:,}")
            for item in details["top_values"][:10]:
                print(f"    {str(item['value']):28s} {item['count']:>12,}")
        energy = report["collision_energy_ev"]
        print("\ncollision_energy_ev:")
        print("  Linhas sem energia válida: "
              f"{energy['rows_with_null_empty_or_unusable_sequence']:,}")
        print("  Linhas com energia válida: "
              f"{energy['rows_with_at_least_one_valid_energy']:,}")
        print(f"  Valores individuais: {energy['individual_energy_values_counted']:,}")
        for item in energy["energy_value_counts"]:
            print(f"    {item['energy_ev']:>8s} eV {item['count']:>12,}")
        print("\nRelatório JSON:", output)
        return 0
    except (FileNotFoundError, ValueError, TypeError, OSError,
            sqlite3.Error, RuntimeError):
        LOGGER.exception("Falha na auditoria do treinamento.")
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())