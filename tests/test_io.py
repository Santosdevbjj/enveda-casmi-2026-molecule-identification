from pathlib import Path

import pandas as pd
import pyarrow as pa
import pytest

from casmi.io import (
    REQUIRED_TEST,
    REQUIRED_TRAIN,
    _validate_file,
    inspect_frame,
    iter_parquet_batches,
    iter_parquet_record_batches,
    read_parquet,
    validate_schema,
)


# ---------------------------------------------------------
# Fixture: arquivo Parquet sintético
# ---------------------------------------------------------

@pytest.fixture
def parquet_file(tmp_path: Path) -> Path:
    """
    Cria um pequeno arquivo Parquet temporário para os testes.

    O arquivo contém cinco registros e três colunas.
    Não utiliza os dados reais da competição.
    """
    path = tmp_path / "sample.parquet"

    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "value": [10.5, 20.5, 30.5, 40.5, 50.5],
            "category": ["A", "B", "A", "C", "B"],
        }
    )

    df.to_parquet(
        path,
        index=False,
    )

    return path


# ---------------------------------------------------------
# Testes de validação de caminhos e arquivos
# ---------------------------------------------------------

def test_validate_file_accepts_valid_parquet(parquet_file):
    """Aceita um arquivo Parquet existente."""
    result = _validate_file(parquet_file)

    assert result == parquet_file
    assert result.exists()
    assert result.is_file()


def test_validate_file_rejects_missing_file(tmp_path):
    """Rejeita um caminho para arquivo inexistente."""
    missing_file = tmp_path / "missing.parquet"

    with pytest.raises(FileNotFoundError):
        _validate_file(missing_file)


def test_validate_file_rejects_directory(tmp_path):
    """Rejeita um caminho que aponta para um diretório."""
    with pytest.raises(ValueError, match="não aponta para um arquivo"):
        _validate_file(tmp_path)


def test_validate_file_rejects_invalid_extension(tmp_path):
    """Rejeita arquivos que não possuem extensão Parquet."""
    invalid_file = tmp_path / "sample.csv"

    invalid_file.write_text(
        "id,value\n1,10",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Esperado .parquet"):
        _validate_file(invalid_file)


# ---------------------------------------------------------
# Testes de leitura de arquivos Parquet
# ---------------------------------------------------------

def test_read_parquet_reads_complete_file(parquet_file):
    """Lê todos os registros e todas as colunas do arquivo."""
    df = read_parquet(parquet_file)

    assert len(df) == 5

    assert list(df.columns) == [
        "id",
        "value",
        "category",
    ]

    assert df["id"].tolist() == [1, 2, 3, 4, 5]


def test_read_parquet_reads_selected_columns(parquet_file):
    """Lê somente as colunas solicitadas."""
    df = read_parquet(
        parquet_file,
        columns=["id", "category"],
    )

    assert len(df) == 5
    assert list(df.columns) == ["id", "category"]
    assert df["id"].tolist() == [1, 2, 3, 4, 5]


def test_read_parquet_rejects_string_as_columns(parquet_file):
    """Impede que uma string seja usada no lugar de uma sequência de colunas."""
    with pytest.raises(TypeError, match="sequência de nomes"):
        read_parquet(
            parquet_file,
            columns="id",
        )


# ---------------------------------------------------------
# Testes de leitura em lotes com Pandas
# ---------------------------------------------------------

def test_iter_parquet_batches_reads_all_records(parquet_file):
    """Lê o arquivo em lotes e preserva todos os registros."""
    batches = list(
        iter_parquet_batches(
            parquet_file,
            batch_size=2,
        )
    )

    assert len(batches) == 3

    assert [
        len(batch)
        for batch in batches
    ] == [2, 2, 1]

    total_records = sum(
        len(batch)
        for batch in batches
    )

    assert total_records == 5


def test_iter_parquet_batches_reads_selected_columns(parquet_file):
    """Lê em lotes somente as colunas solicitadas."""
    batches = list(
        iter_parquet_batches(
            parquet_file,
            batch_size=2,
            columns=["id"],
        )
    )

    assert len(batches) == 3

    for batch in batches:
        assert list(batch.columns) == ["id"]


def test_iter_parquet_batches_preserves_all_values(parquet_file):
    """Preserva os valores originais ao percorrer os lotes."""
    batches = list(
        iter_parquet_batches(
            parquet_file,
            batch_size=2,
        )
    )

    resulting_df = pd.concat(
        batches,
        ignore_index=True,
    )

    original_df = pd.read_parquet(parquet_file)

    pd.testing.assert_frame_equal(
        resulting_df,
        original_df,
    )


def test_iter_parquet_batches_rejects_zero_batch_size(parquet_file):
    """Rejeita tamanho de lote igual a zero."""
    with pytest.raises(ValueError, match="maior que zero"):
        list(
            iter_parquet_batches(
                parquet_file,
                batch_size=0,
            )
        )


def test_iter_parquet_batches_rejects_negative_batch_size(parquet_file):
    """Rejeita tamanho de lote negativo."""
    with pytest.raises(ValueError, match="maior que zero"):
        list(
            iter_parquet_batches(
                parquet_file,
                batch_size=-1,
            )
        )


def test_iter_parquet_batches_rejects_boolean_batch_size(parquet_file):
    """Rejeita valores booleanos como tamanho de lote."""
    with pytest.raises(TypeError, match="número inteiro"):
        list(
            iter_parquet_batches(
                parquet_file,
                batch_size=True,
            )
        )


def test_iter_parquet_batches_rejects_string_columns(parquet_file):
    """Impede que uma string seja usada no lugar de uma sequência de colunas."""
    with pytest.raises(TypeError, match="sequência de nomes"):
        list(
            iter_parquet_batches(
                parquet_file,
                columns="id",
            )
        )


def test_iter_parquet_batches_rejects_missing_column(parquet_file):
    """Rejeita colunas que não existem no arquivo Parquet."""
    with pytest.raises(ValueError, match="Colunas inexistentes"):
        list(
            iter_parquet_batches(
                parquet_file,
                columns=["column_that_does_not_exist"],
            )
        )


# ---------------------------------------------------------
# Testes de leitura em lotes com Arrow RecordBatch
# ---------------------------------------------------------

def test_iter_parquet_record_batches_returns_arrow_batches(
    parquet_file,
):
    """Retorna objetos PyArrow RecordBatch."""
    batches = list(
        iter_parquet_record_batches(
            parquet_file,
            batch_size=2,
        )
    )

    assert len(batches) == 3

    for batch in batches:
        assert isinstance(batch, pa.RecordBatch)


def test_iter_parquet_record_batches_reads_all_records(
    parquet_file,
):
    """Preserva todos os registros durante a leitura Arrow."""
    batches = list(
        iter_parquet_record_batches(
            parquet_file,
            batch_size=2,
        )
    )

    assert [
        batch.num_rows
        for batch in batches
    ] == [2, 2, 1]

    assert sum(
        batch.num_rows
        for batch in batches
    ) == 5


def test_iter_parquet_record_batches_reads_selected_columns(
    parquet_file,
):
    """Lê somente as colunas solicitadas usando Arrow."""
    batches = list(
        iter_parquet_record_batches(
            parquet_file,
            batch_size=2,
            columns=["id"],
        )
    )

    assert len(batches) == 3

    for batch in batches:
        assert batch.schema.names == ["id"]


def test_iter_parquet_record_batches_preserves_values(
    parquet_file,
):
    """Preserva os valores originais na leitura Arrow."""
    batches = list(
        iter_parquet_record_batches(
            parquet_file,
            batch_size=2,
        )
    )

    resulting_ids = []

    for batch in batches:
        resulting_ids.extend(
            batch.column(
                batch.schema.get_field_index("id")
            ).to_pylist()
        )

    assert resulting_ids == [1, 2, 3, 4, 5]


def test_iter_parquet_record_batches_rejects_zero_batch_size(
    parquet_file,
):
    """Rejeita tamanho de lote igual a zero."""
    with pytest.raises(ValueError, match="maior que zero"):
        list(
            iter_parquet_record_batches(
                parquet_file,
                batch_size=0,
            )
        )


def test_iter_parquet_record_batches_rejects_negative_batch_size(
    parquet_file,
):
    """Rejeita tamanho de lote negativo."""
    with pytest.raises(ValueError, match="maior que zero"):
        list(
            iter_parquet_record_batches(
                parquet_file,
                batch_size=-1,
            )
        )


def test_iter_parquet_record_batches_rejects_boolean_batch_size(
    parquet_file,
):
    """Rejeita valores booleanos como tamanho de lote."""
    with pytest.raises(TypeError, match="número inteiro"):
        list(
            iter_parquet_record_batches(
                parquet_file,
                batch_size=True,
            )
        )


def test_iter_parquet_record_batches_rejects_string_columns(
    parquet_file,
):
    """Rejeita uma string no lugar de uma sequência de colunas."""
    with pytest.raises(TypeError, match="sequência de nomes"):
        list(
            iter_parquet_record_batches(
                parquet_file,
                columns="id",
            )
        )


def test_iter_parquet_record_batches_rejects_missing_column(
    parquet_file,
):
    """Rejeita colunas inexistentes no arquivo Parquet."""
    with pytest.raises(ValueError, match="Colunas inexistentes"):
        list(
            iter_parquet_record_batches(
                parquet_file,
                columns=["column_that_does_not_exist"],
            )
        )


# ---------------------------------------------------------
# Testes de validação dos esquemas
# ---------------------------------------------------------

def test_required_schema_column_counts():
    """Confere a quantidade de colunas obrigatórias de cada conjunto."""
    assert len(REQUIRED_TRAIN) == 18
    assert len(REQUIRED_TEST) == 12


def test_validate_schema_accepts_train():
    """Aceita um DataFrame com todas as colunas obrigatórias de treino."""
    df = pd.DataFrame(
        columns=sorted(REQUIRED_TRAIN)
    )

    validate_schema(df, "train")


def test_validate_schema_accepts_test():
    """Aceita um DataFrame com todas as colunas obrigatórias de teste."""
    df = pd.DataFrame(
        columns=sorted(REQUIRED_TEST)
    )

    validate_schema(df, "test")


def test_validate_schema_rejects_missing_train_column():
    """Rejeita um DataFrame de treino com coluna obrigatória ausente."""
    columns = sorted(
        REQUIRED_TRAIN - {"normalized_smiles"}
    )

    df = pd.DataFrame(columns=columns)

    with pytest.raises(ValueError, match="Colunas ausentes em train"):
        validate_schema(df, "train")


def test_validate_schema_rejects_missing_test_column():
    """Rejeita um DataFrame de teste com coluna obrigatória ausente."""
    columns = sorted(
        REQUIRED_TEST - {"spectrum_id"}
    )

    df = pd.DataFrame(columns=columns)

    with pytest.raises(ValueError, match="Colunas ausentes em test"):
        validate_schema(df, "test")


def test_validate_schema_rejects_invalid_kind():
    """Rejeita tipos de conjunto diferentes de train e test."""
    df = pd.DataFrame()

    with pytest.raises(ValueError, match="Tipo inválido"):
        validate_schema(df, "invalid")


def test_validate_schema_rejects_non_dataframe():
    """Rejeita objetos que não sejam pandas DataFrame."""
    with pytest.raises(TypeError, match="pandas DataFrame"):
        validate_schema([], "train")


# ---------------------------------------------------------
# Testes de inspeção de DataFrames
# ---------------------------------------------------------

def test_inspect_frame_identifies_training_data():
    """Identifica corretamente a chave molecular no conjunto de treino."""
    df = pd.DataFrame(
        {
            "inchikey14": ["AAAA", "BBBB", "AAAA"],
            "molecular_formula": ["C2H6O", None, "C2H6O"],
            "precursor_mz": [46.0, 60.0, 46.0],
        }
    )

    result = inspect_frame(
        df,
        "train_sample",
    )

    assert result["name"] == "train_sample"
    assert result["rows"] == 3
    assert result["identity_column"] == "inchikey14"
    assert result["molecule_count"] == 2
    assert result["spectrum_count"] is None
    assert result["nulls"]["molecular_formula"] == 1


def test_inspect_frame_identifies_test_data():
    """Identifica corretamente molecule_id e spectrum_id no conjunto de teste."""
    df = pd.DataFrame(
        {
            "molecule_id": ["M1", "M1", "M2"],
            "spectrum_id": ["S1", "S2", "S3"],
            "precursor_mz": [100.0, 101.0, 200.0],
        }
    )

    result = inspect_frame(
        df,
        "test_sample",
    )

    assert result["name"] == "test_sample"
    assert result["rows"] == 3
    assert result["identity_column"] == "molecule_id"
    assert result["molecule_count"] == 2
    assert result["spectrum_count"] == 3


def test_inspect_frame_rejects_non_dataframe():
    """Rejeita objetos que não sejam pandas DataFrame."""
    with pytest.raises(TypeError, match="pandas DataFrame"):
        inspect_frame(
            [],
            "invalid_sample",
        )
