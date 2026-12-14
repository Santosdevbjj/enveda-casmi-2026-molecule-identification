from __future__ import annotations

import math
import os
import uuid
from numbers import Real
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from sklearn.model_selection import GroupShuffleSplit

from .io import (
    _validate_batch_size,
    _validate_file,
    iter_parquet_record_batches,
)


def _validate_split_parameters(
    group_col: str,
    test_size: float,
    random_state: int,
) -> None:
    """Validate parameters shared by the DataFrame and Parquet splitters."""
    if not isinstance(group_col, str) or not group_col.strip():
        raise ValueError("group_col precisa ser uma string não vazia.")

    if (
        isinstance(test_size, bool)
        or not isinstance(test_size, Real)
        or not math.isfinite(float(test_size))
        or not 0.0 < float(test_size) < 1.0
    ):
        raise ValueError(
            "test_size precisa ser um número entre 0 e 1, "
            "sem incluir os extremos."
        )

    if isinstance(random_state, bool) or not isinstance(random_state, int):
        raise TypeError("random_state precisa ser um número inteiro.")

    # sklearn.utils.check_random_state accepts seeds in this interval.
    if not 0 <= random_state <= (2**32 - 1):
        raise ValueError(
            "random_state precisa estar entre 0 e 2**32 - 1."
        )


def _split_molecular_groups(
    unique_groups: list[str],
    test_size: float,
    random_state: int,
) -> tuple[set[str], set[str]]:
    """
    Split unique molecular identities into disjoint train/validation sets.

    The splitter operates on unique identities, not on spectrum rows. Thus,
    all records belonging to one identity are assigned to the same partition.
    """
    if len(unique_groups) < 2:
        raise ValueError(
            "São necessárias pelo menos duas identidades "
            "moleculares para realizar a divisão."
        )

    if len(unique_groups) != len(set(unique_groups)):
        raise ValueError("unique_groups não pode conter identidades repetidas.")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=float(test_size),
        random_state=random_state,
    )

    # Each row represents one already-unique molecular identity. Supplying
    # the same values as groups makes the group-level intent explicit.
    groups_series = pd.Series(unique_groups, name="molecular_identity")
    train_idx, valid_idx = next(
        splitter.split(
            X=groups_series,
            groups=groups_series,
        )
    )

    train_groups = {unique_groups[int(index)] for index in train_idx}
    valid_groups = {unique_groups[int(index)] for index in valid_idx}

    if not train_groups or not valid_groups:
        raise ValueError(
            "A divisão resultou em partição vazia para treino ou validação."
        )

    overlap = train_groups & valid_groups
    if overlap:
        raise AssertionError(
            f"Vazamento de identidade: {len(overlap)} chaves."
        )

    if train_groups | valid_groups != set(unique_groups):
        raise AssertionError(
            "A divisão não classificou todas as identidades moleculares."
        )

    return train_groups, valid_groups


def _validate_dataframe_groups(
    groups: pd.Series,
    group_col: str,
) -> list[str]:
    """Validate and return the molecular identities from a DataFrame column."""
    if groups.isna().any():
        raise ValueError(
            f"A coluna {group_col} contém identidades ausentes. "
            "Trate esses registros antes de realizar a divisão."
        )

    is_text = groups.map(lambda value: isinstance(value, str))
    if not bool(is_text.all()):
        raise TypeError(
            f"A coluna {group_col} precisa conter exclusivamente "
            "identidades textuais."
        )

    is_blank = groups.map(lambda value: not value.strip())
    if bool(is_blank.any()):
        raise ValueError(f"A coluna {group_col} contém identidades vazias.")

    return sorted(groups.unique().tolist())


def molecular_holdout(
    df: pd.DataFrame,
    group_col: str = "inchikey14",
    test_size: float = 0.15,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split a DataFrame by molecular identity.

    All rows sharing the same value in ``group_col`` are kept in one partition.
    The values in ``group_col`` must already represent normalized molecular
    identities consistently. This function validates text values but does not
    canonicalize SMILES, tautomers, or InChIKeys.

    Original columns, row values, and index labels are preserved.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df precisa ser um pandas DataFrame.")

    if df.empty:
        raise ValueError("O DataFrame não pode estar vazio.")

    _validate_split_parameters(
        group_col=group_col,
        test_size=test_size,
        random_state=random_state,
    )

    if group_col not in df.columns:
        raise KeyError(f"Coluna de agrupamento ausente: {group_col}")

    unique_groups = _validate_dataframe_groups(df[group_col], group_col)

    train_groups, valid_groups = _split_molecular_groups(
        unique_groups=unique_groups,
        test_size=float(test_size),
        random_state=random_state,
    )

    groups = df[group_col]
    train_mask = groups.isin(train_groups)
    valid_mask = groups.isin(valid_groups)

    if not bool((train_mask | valid_mask).all()):
        raise AssertionError("A divisão deixou registros sem classificação.")

    if bool((train_mask & valid_mask).any()):
        raise AssertionError(
            "Um ou mais registros foram atribuídos simultaneamente "
            "ao treino e à validação."
        )

    train = df.loc[train_mask].copy()
    valid = df.loc[valid_mask].copy()

    if len(train) + len(valid) != len(df):
        raise AssertionError(
            "A divisão não preservou a quantidade original de registros."
        )

    if set(train[group_col].unique()) & set(valid[group_col].unique()):
        raise AssertionError("Foi detectada sobreposição de identidades.")

    return train, valid


def _validate_parquet_output_paths(
    source_path: Path,
    train_output_path: str | Path,
    valid_output_path: str | Path,
) -> tuple[Path, Path]:
    """Validate, normalize, and cross-check Parquet input/output paths."""
    for name, value in (
        ("train_output_path", train_output_path),
        ("valid_output_path", valid_output_path),
    ):
        if not isinstance(value, (str, Path)):
            raise TypeError(f"{name} precisa ser uma string ou pathlib.Path.")

    train_path = Path(train_output_path).expanduser()
    valid_path = Path(valid_output_path).expanduser()

    if train_path.suffix.lower() != ".parquet":
        raise ValueError("train_output_path precisa terminar com .parquet.")

    if valid_path.suffix.lower() != ".parquet":
        raise ValueError("valid_output_path precisa terminar com .parquet.")

    train_path = train_path.resolve()
    valid_path = valid_path.resolve()
    source_path = source_path.resolve()

    if train_path == valid_path:
        raise ValueError(
            "Os caminhos de treino e validação precisam ser diferentes."
        )

    if source_path in (train_path, valid_path):
        raise ValueError(
            "Os arquivos de saída não podem sobrescrever o arquivo original."
        )

    return train_path, valid_path


def _remove_if_exists(path: Path) -> None:
    """Remove a temporary/installed file without masking an active exception."""
    try:
        if path.exists():
            path.unlink()
    except OSError:
        # The caller handles/report rollback failures where data preservation
        # matters. Temporary-file cleanup is best-effort.
        pass


def molecular_holdout_parquet(
    input_path: str | Path,
    train_output_path: str | Path,
    valid_output_path: str | Path,
    group_col: str = "inchikey14",
    test_size: float = 0.15,
    random_state: int = 42,
    batch_size: int = 50_000,
    overwrite: bool = False,
) -> dict[str, Any]:
    """
    Split a Parquet dataset by molecular identity using bounded row batches.

    The complete source table is never loaded into Pandas. The distinct
    molecular identities are held in memory because the group-level split
    must be determined before the full records can be routed to output files.

    Identity values must already be normalized consistently. This function
    does not perform chemical canonicalization.
    """
    _validate_split_parameters(
        group_col=group_col,
        test_size=test_size,
        random_state=random_state,
    )
    _validate_batch_size(batch_size)

    if not isinstance(overwrite, bool):
        raise TypeError("overwrite precisa ser um valor booleano.")

    source_path = _validate_file(input_path).resolve()
    train_path, valid_path = _validate_parquet_output_paths(
        source_path=source_path,
        train_output_path=train_output_path,
        valid_output_path=valid_output_path,
    )

    for output_path in (train_path, valid_path):
        if output_path.exists() and not output_path.is_file():
            raise ValueError(
                f"O caminho de saída não é um arquivo regular: {output_path}"
            )

    if not overwrite:
        existing = [
            path for path in (train_path, valid_path) if path.exists()
        ]
        if existing:
            raise FileExistsError(
                f"Arquivo(s) de saída já existente(s): {existing}. "
                "Utilize overwrite=True para permitir substituição."
            )

    source_parquet = pq.ParquetFile(source_path)
    source_schema = source_parquet.schema_arrow

    if len(source_schema.names) != len(set(source_schema.names)):
        raise ValueError(
            "O schema do Parquet contém nomes de colunas duplicados."
        )

    if group_col not in source_schema.names:
        raise KeyError(f"Coluna de agrupamento ausente no Parquet: {group_col}")

    group_field = source_schema.field(group_col)
    if not (
        pa.types.is_string(group_field.type)
        or pa.types.is_large_string(group_field.type)
    ):
        raise TypeError(
            f"A coluna {group_col} precisa possuir tipo textual. "
            f"Tipo encontrado: {group_field.type}"
        )

    # 1. Read only the identity column and collect distinct identities.
    unique_groups_set: set[str] = set()

    for batch in iter_parquet_record_batches(
        path=source_path,
        batch_size=batch_size,
        columns=[group_col],
    ):
        values = batch.column(0)

        if values.null_count:
            raise ValueError(
                f"A coluna {group_col} contém identidades ausentes."
            )

        batch_values = values.to_pylist()

        if any(not isinstance(value, str) for value in batch_values):
            raise TypeError(
                f"A coluna {group_col} precisa conter exclusivamente "
                "identidades textuais."
            )

        if any(not value.strip() for value in batch_values):
            raise ValueError(
                f"A coluna {group_col} contém identidades vazias."
            )

        unique_groups_set.update(batch_values)

    unique_groups = sorted(unique_groups_set)
    train_groups, valid_groups = _split_molecular_groups(
        unique_groups=unique_groups,
        test_size=float(test_size),
        random_state=random_state,
    )

    valid_group_array = pa.array(
        sorted(valid_groups),
        type=group_field.type,
    )
    group_column_index = source_schema.get_field_index(group_col)

    if group_column_index < 0:
        raise AssertionError(
            f"Não foi possível localizar a coluna {group_col} no schema."
        )

    # 2. Prepare unique temporary and backup paths.
    train_path.parent.mkdir(parents=True, exist_ok=True)
    valid_path.parent.mkdir(parents=True, exist_ok=True)

    suffix = f".{uuid.uuid4().hex}"
    train_temp = train_path.with_name(
        f"{train_path.stem}{suffix}.tmp.parquet"
    )
    valid_temp = valid_path.with_name(
        f"{valid_path.stem}{suffix}.tmp.parquet"
    )
    train_backup = train_path.with_name(
        f"{train_path.stem}{suffix}.backup.parquet"
    )
    valid_backup = valid_path.with_name(
        f"{valid_path.stem}{suffix}.backup.parquet"
    )

    train_rows = 0
    valid_rows = 0
    total_rows = 0

    train_backup_created = False
    valid_backup_created = False
    train_installed = False
    valid_installed = False
    committed = False

    try:
        # 3. Stream source rows and route each batch to its partition.
        with (
            pq.ParquetWriter(
                train_temp,
                schema=source_schema,
                compression="snappy",
            ) as train_writer,
            pq.ParquetWriter(
                valid_temp,
                schema=source_schema,
                compression="snappy",
            ) as valid_writer,
        ):
            for batch in iter_parquet_record_batches(
                path=source_path,
                batch_size=batch_size,
            ):
                total_rows += batch.num_rows
                identity_values = batch.column(group_column_index)

                if identity_values.null_count:
                    raise ValueError(
                        f"A coluna {group_col} contém identidades ausentes "
                        "durante a leitura dos registros."
                    )

                validation_mask = pc.is_in(
                    identity_values,
                    value_set=valid_group_array,
                )
                validation_mask = pc.fill_null(validation_mask, False)
                train_mask = pc.invert(validation_mask)

                valid_batch = pc.filter(batch, validation_mask)
                train_batch = pc.filter(batch, train_mask)

                if valid_batch.num_rows + train_batch.num_rows != batch.num_rows:
                    raise AssertionError(
                        "A divisão de um lote não preservou a quantidade "
                        "original de registros."
                    )

                if valid_batch.num_rows:
                    valid_writer.write_batch(valid_batch)
                    valid_rows += valid_batch.num_rows

                if train_batch.num_rows:
                    train_writer.write_batch(train_batch)
                    train_rows += train_batch.num_rows

        # 4. Verify counts and schemas before replacing any existing output.
        if train_rows + valid_rows != total_rows:
            raise AssertionError(
                "A quantidade de registros dos arquivos gerados não "
                "corresponde à quantidade original."
            )

        train_parquet = pq.ParquetFile(train_temp)
        valid_parquet = pq.ParquetFile(valid_temp)

        if train_parquet.metadata.num_rows != train_rows:
            raise AssertionError(
                "A contagem de registros do arquivo de treino não "
                "corresponde ao processamento."
            )

        if valid_parquet.metadata.num_rows != valid_rows:
            raise AssertionError(
                "A contagem de registros do arquivo de validação não "
                "corresponde ao processamento."
            )

        if not train_parquet.schema_arrow.equals(
            source_schema,
            check_metadata=True,
        ):
            raise AssertionError("O schema do arquivo de treino foi alterado.")

        if not valid_parquet.schema_arrow.equals(
            source_schema,
            check_metadata=True,
        ):
            raise AssertionError(
                "O schema do arquivo de validação foi alterado."
            )

        # 5. Back up existing outputs and install both new files.
        # If any operation fails, the except block attempts to restore the
        # previous state rather than leaving only one new partition installed.
        if not overwrite and (train_path.exists() or valid_path.exists()):
            raise FileExistsError(
                "Um arquivo de saída foi criado durante o processamento. "
                "Nenhum arquivo será substituído."
            )

        if overwrite:
            if train_path.exists():
                os.replace(train_path, train_backup)
                train_backup_created = True

            if valid_path.exists():
                os.replace(valid_path, valid_backup)
                valid_backup_created = True

        os.replace(train_temp, train_path)
        train_installed = True

        os.replace(valid_temp, valid_path)
        valid_installed = True
        committed = True

    except BaseException as original_error:
        rollback_errors: list[str] = []

        for installed, target_path in (
            (valid_installed, valid_path),
            (train_installed, train_path),
        ):
            if installed:
                try:
                    if target_path.exists():
                        target_path.unlink()
                except OSError as exc:
                    rollback_errors.append(
                        f"não foi possível remover {target_path}: {exc}"
                    )

        for backup_created, backup_file, target_path in (
            (valid_backup_created, valid_backup, valid_path),
            (train_backup_created, train_backup, train_path),
        ):
            if backup_created:
                try:
                    if backup_file.exists():
                        os.replace(backup_file, target_path)
                except OSError as exc:
                    rollback_errors.append(
                        f"não foi possível restaurar {backup_file} "
                        f"para {target_path}: {exc}"
                    )

        _remove_if_exists(train_temp)
        _remove_if_exists(valid_temp)

        if rollback_errors:
            details = "; ".join(rollback_errors)
            raise RuntimeError(
                "A operação falhou e o rollback não foi totalmente concluído. "
                f"Verifique os arquivos de backup. Detalhes: {details}"
            ) from original_error

        raise

    finally:
        if committed:
            for backup_path in (train_backup, valid_backup):
                _remove_if_exists(backup_path)
        else:
            _remove_if_exists(train_temp)
            _remove_if_exists(valid_temp)

    return {
        "source_path": str(source_path),
        "train_path": str(train_path),
        "valid_path": str(valid_path),
        "total_rows": total_rows,
        "train_rows": train_rows,
        "valid_rows": valid_rows,
        "total_molecular_identities": len(unique_groups),
        "train_molecular_identities": len(train_groups),
        "valid_molecular_identities": len(valid_groups),
        "test_size": float(test_size),
        "random_state": random_state,
        "batch_size": batch_size,
        "group_column": group_col,
        "identity_overlap": 0,
    }