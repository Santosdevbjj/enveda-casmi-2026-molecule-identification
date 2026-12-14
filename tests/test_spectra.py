from __future__ import annotations

import numpy as np
import pytest

from casmi.spectra import clean_spectrum, cosine_similarity_tolerance


class TestCleanSpectrum:
    """Testes da limpeza e normalização de espectros MS/MS."""

    def test_normalizes_intensities_by_maximum(self) -> None:
        mz, intensity = clean_spectrum([50, 100, 150], [10, 50, 100])
        np.testing.assert_allclose(mz, [50, 100, 150])
        np.testing.assert_allclose(intensity, [0.1, 0.5, 1.0])

    def test_returns_float32_arrays(self) -> None:
        mz, intensity = clean_spectrum([50, 100], [10, 20])
        assert mz.dtype == intensity.dtype == np.float32

    def test_preserves_alignment_between_mz_and_intensity(self) -> None:
        mz, intensity = clean_spectrum(
            [100, 200, 300], [10, 50, 100], relative_floor=0.4
        )
        np.testing.assert_allclose(mz, [200, 300])
        np.testing.assert_allclose(intensity, [0.5, 1.0])

    def test_removes_non_finite_values(self) -> None:
        mz, intensity = clean_spectrum(
            [100, np.nan, 200, np.inf, 300],
            [10, 20, np.inf, 30, 50],
            relative_floor=0,
        )
        np.testing.assert_allclose(mz, [100, 300])
        np.testing.assert_allclose(intensity, [0.2, 1.0])

    def test_removes_non_positive_mz_and_intensities(self) -> None:
        mz, intensity = clean_spectrum(
            [-10, 0, 100, 200], [10, 20, 0, 50], relative_floor=0
        )
        np.testing.assert_allclose(mz, [200])
        np.testing.assert_allclose(intensity, [1.0])

    def test_applies_relative_intensity_threshold(self) -> None:
        mz, intensity = clean_spectrum(
            [100, 200, 300], [1, 10, 100], relative_floor=0.1
        )
        np.testing.assert_allclose(mz, [200, 300])
        np.testing.assert_allclose(intensity, [0.1, 1.0])

    def test_relative_floor_zero_keeps_all_positive_peaks(self) -> None:
        mz, intensity = clean_spectrum(
            [100, 200, 300], [1, 10, 100], relative_floor=0
        )
        assert len(mz) == len(intensity) == 3

    def test_relative_floor_one_keeps_maximum_peaks(self) -> None:
        mz, intensity = clean_spectrum(
            [100, 200, 300], [10, 100, 100], relative_floor=1
        )
        np.testing.assert_allclose(mz, [200, 300])
        np.testing.assert_allclose(intensity, [1, 1])

    def test_applies_precursor_mass_filter(self) -> None:
        mz, intensity = clean_spectrum(
            [100, 200, 300],
            [10, 50, 100],
            precursor_mz=200,
            precursor_tolerance_da=2,
            relative_floor=0,
        )
        np.testing.assert_allclose(mz, [100, 200])
        np.testing.assert_allclose(intensity, [0.2, 1])

    def test_precursor_filter_accepts_exact_boundary(self) -> None:
        mz, _ = clean_spectrum(
            [100, 102, 102.001],
            [10, 20, 30],
            precursor_mz=100,
            precursor_tolerance_da=2,
            relative_floor=0,
        )
        np.testing.assert_allclose(mz, [100, 102])

    def test_returns_empty_when_precursor_filter_removes_every_peak(self) -> None:
        mz, intensity = clean_spectrum(
            [150, 200, 250],
            [10, 20, 30],
            precursor_mz=100,
            precursor_tolerance_da=2,
            relative_floor=0,
        )
        assert mz.size == intensity.size == 0
        assert mz.dtype == intensity.dtype == np.float32

    def test_limits_number_of_peaks(self) -> None:
        mz, intensity = clean_spectrum(
            [100, 200, 300, 400],
            [10, 40, 20, 100],
            max_peaks=2,
            relative_floor=0,
        )
        np.testing.assert_allclose(mz, [200, 400])
        np.testing.assert_allclose(intensity, [0.4, 1])

    def test_max_peaks_larger_than_peak_count_keeps_all(self) -> None:
        mz, intensity = clean_spectrum(
            [100, 200], [50, 100], max_peaks=10, relative_floor=0
        )
        np.testing.assert_allclose(mz, [100, 200])
        np.testing.assert_allclose(intensity, [0.5, 1.0])

    def test_stable_tie_selection_preserves_input_order(self) -> None:
        mz, _ = clean_spectrum(
            [300, 100, 200], [10, 10, 10], max_peaks=2, relative_floor=0
        )
        np.testing.assert_allclose(mz, [100, 300])

    def test_sorts_output_by_mz(self) -> None:
        mz, intensity = clean_spectrum(
            [300, 100, 200], [30, 10, 20], relative_floor=0
        )
        np.testing.assert_allclose(mz, [100, 200, 300])
        np.testing.assert_allclose(intensity, [1 / 3, 2 / 3, 1])

    def test_empty_input_returns_independent_float32_arrays(self) -> None:
        mz, intensity = clean_spectrum([], [])
        assert mz.size == intensity.size == 0
        assert mz.dtype == intensity.dtype == np.float32
        assert not np.shares_memory(mz, intensity)

    @pytest.mark.parametrize(
        "mzs,intensities",
        [(None, [10]), ([100], None), (None, None)],
    )
    def test_missing_spectrum_returns_empty_arrays(self, mzs, intensities) -> None:
        mz, intensity = clean_spectrum(mzs, intensities)
        assert mz.size == intensity.size == 0

    def test_rejects_mismatched_lengths(self) -> None:
        with pytest.raises(ValueError, match="mesmo tamanho"):
            clean_spectrum([100, 200], [10])

    @pytest.mark.parametrize(
        "mzs,intensities",
        [([[100, 200]], [10]), ([100], [[10, 20]])],
    )
    def test_rejects_multidimensional_vectors(self, mzs, intensities) -> None:
        with pytest.raises(ValueError, match="unidimensional"):
            clean_spectrum(mzs, intensities)

    @pytest.mark.parametrize("value", [-0.1, 1.1, np.nan, np.inf, -np.inf])
    def test_rejects_invalid_relative_floor(self, value) -> None:
        with pytest.raises(ValueError):
            clean_spectrum([100], [10], relative_floor=value)

    @pytest.mark.parametrize("value", [True, False, "0.1", None])
    def test_rejects_non_numeric_relative_floor(self, value) -> None:
        with pytest.raises(TypeError):
            clean_spectrum([100], [10], relative_floor=value)

    @pytest.mark.parametrize("value", [0, -1])
    def test_rejects_non_positive_max_peaks(self, value) -> None:
        with pytest.raises(ValueError):
            clean_spectrum([100], [10], max_peaks=value)

    @pytest.mark.parametrize("value", [True, False, 1.5, "10"])
    def test_rejects_non_integer_max_peaks(self, value) -> None:
        with pytest.raises(TypeError):
            clean_spectrum([100], [10], max_peaks=value)

    @pytest.mark.parametrize("value", [-1, np.nan, np.inf, -np.inf])
    def test_rejects_invalid_precursor_tolerance(self, value) -> None:
        with pytest.raises(ValueError):
            clean_spectrum([100], [10], precursor_tolerance_da=value)

    @pytest.mark.parametrize("value", [True, False, "2.0", None])
    def test_rejects_non_numeric_precursor_tolerance(self, value) -> None:
        with pytest.raises(TypeError):
            clean_spectrum([100], [10], precursor_tolerance_da=value)

    @pytest.mark.parametrize("value", [0, -1, np.nan, np.inf, -np.inf])
    def test_rejects_invalid_precursor_mz(self, value) -> None:
        with pytest.raises(ValueError):
            clean_spectrum([100], [10], precursor_mz=value)

    @pytest.mark.parametrize("value", [True, False])
    def test_rejects_boolean_precursor_mz(self, value) -> None:
        with pytest.raises(TypeError):
            clean_spectrum([100], [10], precursor_mz=value)

    def test_rejects_non_numeric_precursor_mz(self) -> None:
        with pytest.raises(ValueError):
            clean_spectrum([100], [10], precursor_mz="invalid")


class TestCosineSimilarityTolerance:
    """Testes do pareamento guloso e da similaridade por cosseno."""

    def test_identical_spectra_return_one(self) -> None:
        mz, intensity = [100, 150, 200], [0.5, 0.8, 1]
        assert cosine_similarity_tolerance(mz, intensity, mz, intensity) == pytest.approx(1)

    def test_intensity_scale_invariance(self) -> None:
        mz = [100, 150, 200]
        assert cosine_similarity_tolerance(
            mz, [1, 2, 3], mz, [10, 20, 30]
        ) == pytest.approx(1)

    @pytest.mark.parametrize("scale", [1e-200, 1e200, 1e300])
    def test_handles_extreme_intensity_scales(self, scale: float) -> None:
        mz = [100, 150]
        assert cosine_similarity_tolerance(
            mz, [scale, 2 * scale], mz, [3 * scale, 6 * scale]
        ) == pytest.approx(1)

    def test_no_matching_peaks_returns_zero(self) -> None:
        assert cosine_similarity_tolerance(
            [100, 200], [1, 1], [300, 400], [1, 1]
        ) == 0

    def test_accepts_exact_tolerance_boundary(self) -> None:
        assert cosine_similarity_tolerance(
            [100], [1], [100.02], [1], tolerance_da=0.02
        ) == pytest.approx(1)

    def test_rejects_peak_outside_tolerance(self) -> None:
        assert cosine_similarity_tolerance(
            [100], [1], [100.021], [1], tolerance_da=0.02
        ) == 0

    def test_empty_query_returns_zero(self) -> None:
        assert cosine_similarity_tolerance([], [], [100], [1]) == 0

    def test_empty_reference_returns_zero(self) -> None:
        assert cosine_similarity_tolerance([100], [1], [], []) == 0

    def test_zero_query_intensities_return_zero(self) -> None:
        assert cosine_similarity_tolerance(
            [100, 200], [0, 0], [100, 200], [1, 1]
        ) == 0

    def test_zero_reference_intensities_return_zero(self) -> None:
        assert cosine_similarity_tolerance(
            [100, 200], [1, 1], [100, 200], [0, 0]
        ) == 0

    def test_input_order_does_not_change_matching(self) -> None:
        assert cosine_similarity_tolerance(
            [200, 100], [1, 0.5], [100, 200], [0.5, 1]
        ) == pytest.approx(1)

    def test_query_peak_is_matched_at_most_once(self) -> None:
        score = cosine_similarity_tolerance(
            [100], [1], [100, 100.01], [1, 1], tolerance_da=0.02
        )
        assert score == pytest.approx(1 / np.sqrt(2))

    def test_reference_peak_is_matched_at_most_once(self) -> None:
        score = cosine_similarity_tolerance(
            [100, 100.01], [1, 1], [100], [1], tolerance_da=0.02
        )
        assert score == pytest.approx(1 / np.sqrt(2))

    def test_prefers_smallest_mass_error(self) -> None:
        score = cosine_similarity_tolerance(
            [100], [1], [100.01, 100.001], [1, 0.5], tolerance_da=0.02
        )
        assert score == pytest.approx(0.5 / np.sqrt(1 + 0.25))

    def test_intensity_product_breaks_mass_error_ties(self) -> None:
        score = cosine_similarity_tolerance(
            [100], [1], [100.01, 99.99], [0.5, 1], tolerance_da=0.02
        )
        assert score == pytest.approx(1 / np.sqrt(0.25 + 1))

    def test_zero_tolerance_matches_exact_mass(self) -> None:
        assert cosine_similarity_tolerance(
            [100], [1], [100], [1], tolerance_da=0
        ) == pytest.approx(1)

    def test_zero_tolerance_rejects_different_mass(self) -> None:
        assert cosine_similarity_tolerance(
            [100], [1], [100.0001], [1], tolerance_da=0
        ) == 0

    @pytest.mark.parametrize(
        "qm,qi,rm,ri",
        [([100, 200], [1], [100], [1]), ([100], [1], [100, 200], [1])],
    )
    def test_rejects_mismatched_lengths(self, qm, qi, rm, ri) -> None:
        with pytest.raises(ValueError, match="mesmo tamanho"):
            cosine_similarity_tolerance(qm, qi, rm, ri)

    @pytest.mark.parametrize("values", [[np.nan], [np.inf], [-np.inf]])
    def test_rejects_non_finite_query_values(self, values) -> None:
        with pytest.raises(ValueError, match="NaN ou infinito"):
            cosine_similarity_tolerance(values, [1], [100], [1])

    @pytest.mark.parametrize("values", [[np.nan], [np.inf], [-np.inf]])
    def test_rejects_non_finite_reference_values(self, values) -> None:
        with pytest.raises(ValueError, match="NaN ou infinito"):
            cosine_similarity_tolerance([100], [1], values, [1])

    @pytest.mark.parametrize(
        "qm,qi,rm,ri",
        [
            ([0], [1], [100], [1]),
            ([-1], [1], [100], [1]),
            ([100], [-1], [100], [1]),
            ([100], [1], [0], [1]),
            ([100], [1], [-1], [1]),
            ([100], [1], [100], [-1]),
        ],
    )
    def test_rejects_non_positive_mz_or_negative_intensity(self, qm, qi, rm, ri) -> None:
        with pytest.raises(ValueError):
            cosine_similarity_tolerance(qm, qi, rm, ri)

    @pytest.mark.parametrize("value", [-0.01, np.nan, np.inf, -np.inf])
    def test_rejects_invalid_tolerance(self, value) -> None:
        with pytest.raises(ValueError):
            cosine_similarity_tolerance([100], [1], [100], [1], tolerance_da=value)

    @pytest.mark.parametrize("value", [True, False, "0.02", None])
    def test_rejects_non_numeric_tolerance(self, value) -> None:
        with pytest.raises(TypeError):
            cosine_similarity_tolerance([100], [1], [100], [1], tolerance_da=value)

    def test_rejects_non_numeric_query_values(self) -> None:
        with pytest.raises(ValueError):
            cosine_similarity_tolerance(["invalid"], [1], [100], [1])

    def test_rejects_non_numeric_reference_values(self) -> None:
        with pytest.raises(ValueError):
            cosine_similarity_tolerance([100], [1], ["invalid"], [1])

    @pytest.mark.parametrize(
        "qm,qi,rm,ri",
        [
            ([[100, 200]], [1], [100], [1]),
            ([100], [[1, 2]], [100], [1]),
            ([100], [1], [[100, 200]], [1]),
            ([100], [1], [100], [[1, 2]]),
        ],
    )
    def test_rejects_multidimensional_vectors(self, qm, qi, rm, ri) -> None:
        with pytest.raises(ValueError, match="unidimensional"):
            cosine_similarity_tolerance(qm, qi, rm, ri)

    def test_greedy_matching_is_deterministic(self) -> None:
        args = ([100, 100], [1, 1], [100, 100], [1, 1])
        first = cosine_similarity_tolerance(*args)
        second = cosine_similarity_tolerance(*args)
        assert first == pytest.approx(1)
        assert second == pytest.approx(first)

    def test_score_is_between_zero_and_one(self) -> None:
        score = cosine_similarity_tolerance(
            [100, 150, 200],
            [0.2, 0.5, 1],
            [100.01, 150.01, 300],
            [0.3, 0.4, 1],
            tolerance_da=0.02,
        )
        assert 0 <= score <= 1