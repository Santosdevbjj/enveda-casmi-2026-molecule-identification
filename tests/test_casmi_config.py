from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from casmi.config import (
    RetrievalConfig,
    SpectrumCleaningConfig,
    load_retrieval_config,
    load_yaml,
)


def test_load_yaml_success(tmp_path: Path) -> None:

    config_file = tmp_path / "config.yaml"

    payload = {
        "value": 123,
    }

    config_file.write_text(
        yaml.safe_dump(payload),
        encoding="utf-8",
    )

    result = load_yaml(config_file)

    assert result == payload


def test_load_yaml_missing_file() -> None:

    with pytest.raises(FileNotFoundError):
        load_yaml("arquivo_inexistente.yaml")


def test_load_yaml_requires_mapping(tmp_path: Path) -> None:

    config_file = tmp_path / "config.yaml"

    config_file.write_text(
        yaml.safe_dump(
            [
                1,
                2,
                3,
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_yaml(config_file)


def test_load_retrieval_config_success(
    tmp_path: Path,
) -> None:

    config_file = tmp_path / "retrieval.yaml"

    payload = {
        "top_k_submission": 25,
        "candidate_pool_size": 500,
        "spectrum_cleaning": {
            "relative_floor": 0.005,
            "max_peaks": 128,
            "precursor_tolerance_da": 2.0,
            "intensity_transform": "sqrt",
        },
    }

    config_file.write_text(
        yaml.safe_dump(payload),
        encoding="utf-8",
    )

    config = load_retrieval_config(
        config_file
    )

    assert isinstance(
        config,
        RetrievalConfig,
    )

    assert config.top_k_submission == 25

    assert config.candidate_pool_size == 500

    assert isinstance(
        config.cleaning,
        SpectrumCleaningConfig,
    )

    assert (
        config.cleaning.relative_floor
        == 0.005
    )

    assert (
        config.cleaning.max_peaks
        == 128
    )

    assert (
        config.cleaning.precursor_tolerance_da
        == 2.0
    )

    assert (
        config.cleaning.intensity_transform
        == "sqrt"
    )


@pytest.mark.parametrize(
    "top_k",
    [
        0,
        -1,
        26,
        100,
    ],
)
def test_load_retrieval_config_invalid_top_k(
    tmp_path: Path,
    top_k: int,
) -> None:

    config_file = tmp_path / "retrieval.yaml"

    config_file.write_text(
        yaml.safe_dump(
            {
                "top_k_submission": top_k,
                "candidate_pool_size": 500,
                "spectrum_cleaning": {
                    "relative_floor": 0.005,
                    "max_peaks": 128,
                    "precursor_tolerance_da": 2.0,
                    "intensity_transform": "sqrt",
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_retrieval_config(
            config_file
        )


def test_load_retrieval_config_pool_smaller_than_top_k(
    tmp_path: Path,
) -> None:

    config_file = tmp_path / "retrieval.yaml"

    config_file.write_text(
        yaml.safe_dump(
            {
                "top_k_submission": 25,
                "candidate_pool_size": 10,
                "spectrum_cleaning": {
                    "relative_floor": 0.005,
                    "max_peaks": 128,
                    "precursor_tolerance_da": 2.0,
                    "intensity_transform": "sqrt",
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_retrieval_config(
            config_file
        )


def test_load_retrieval_config_preserves_raw_payload(
    tmp_path: Path,
) -> None:

    payload = {
        "top_k_submission": 25,
        "candidate_pool_size": 500,
        "spectrum_cleaning": {
            "relative_floor": 0.005,
            "max_peaks": 128,
            "precursor_tolerance_da": 2.0,
            "intensity_transform": "sqrt",
        },
    }

    config_file = tmp_path / "retrieval.yaml"

    config_file.write_text(
        yaml.safe_dump(payload),
        encoding="utf-8",
    )

    config = load_retrieval_config(
        config_file
    )

    assert config.raw == payload