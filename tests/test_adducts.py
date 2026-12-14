from __future__ import annotations

import math

import pytest

from casmi import adducts


def test_normalize_adduct_label_and_specs() -> None:
    assert adducts.normalize_adduct_label("[M + H]+") == "[M+H]+"
    assert adducts.normalize_adduct_label(" [M - H]- ") == "[M-H]-"
    assert adducts.normalize_adduct_label("[M+2H]++") == "[M+2H]2+"
    assert adducts.normalize_adduct_label("[M-2H]--") == "[M-2H]2-"
    assert adducts.normalize_adduct_label("[M]++") == "[M]+"
    assert adducts.normalize_adduct_label("[M]--") == "[M]-"
    assert adducts.normalize_adduct_label(None) == ""
    assert adducts.normalize_adduct_label("") == ""
    assert adducts.normalize_adduct_label("   ") == ""
    assert adducts.normalize_adduct_label(True) == ""  # type: ignore[arg-type]

    neg_fallback = adducts.get_adduct_spec("[M+UNKNOWN]-", ionization_mode="positive")
    assert neg_fallback.offset == pytest.approx(-adducts.PROTON_MASS)

    mode_neg = adducts.get_adduct_spec(None, ionization_mode="negative")
    assert mode_neg.offset == pytest.approx(-adducts.PROTON_MASS)

    mode_pos = adducts.get_adduct_spec(None, ionization_mode="positive")
    assert mode_pos.offset == pytest.approx(adducts.PROTON_MASS)


def test_precursor_mz_to_neutral_mass_common_adducts() -> None:
    neutral_base = 180.063388

    mh_mz = neutral_base + adducts.PROTON_MASS
    assert adducts.precursor_mz_to_neutral_mass(mh_mz, "[M+H]+") == pytest.approx(neutral_base, rel=1e-7)

    m_minus_h_mz = neutral_base - adducts.PROTON_MASS
    assert adducts.precursor_mz_to_neutral_mass(m_minus_h_mz, "[M-H]-") == pytest.approx(neutral_base, rel=1e-7)

    mna_mz = neutral_base + adducts.NA_MASS
    assert adducts.precursor_mz_to_neutral_mass(mna_mz, "[M+Na]+") == pytest.approx(neutral_base, rel=1e-7)

    dimer_h_mz = 2.0 * neutral_base + adducts.PROTON_MASS
    assert adducts.precursor_mz_to_neutral_mass(dimer_h_mz, "[2M+H]+") == pytest.approx(neutral_base, rel=1e-7)

    formate_mz = neutral_base + adducts.FORMIC_ACID_MASS - adducts.PROTON_MASS
    assert adducts.precursor_mz_to_neutral_mass(formate_mz, "[M+CH2O2-H]-") == pytest.approx(neutral_base, rel=1e-7)

    doubly_charged_mz = (neutral_base + 2.0 * adducts.PROTON_MASS) / 2.0
    assert adducts.precursor_mz_to_neutral_mass(doubly_charged_mz, "[M+2H]2+") == pytest.approx(neutral_base, rel=1e-7)


@pytest.mark.parametrize("bad_mz", [None, False, True, 0.0, -10.0, float("nan"), float("inf"), "abc"])
def test_precursor_mz_to_neutral_mass_invalid(bad_mz: object) -> None:
    assert adducts.precursor_mz_to_neutral_mass(bad_mz, "[M+H]+") is None  # type: ignore[arg-type]


def test_ppm_window_and_error() -> None:
    low, high = adducts.ppm_mass_window(200.0, 10.0)
    assert low == pytest.approx(200.0 * (1.0 - 1e-5))
    assert high == pytest.approx(200.0 * (1.0 + 1e-5))
    assert adducts.mass_error_ppm(200.002, 200.0) == pytest.approx(10.0)
    assert math.isinf(adducts.mass_error_ppm(200.0, 0.0))
    assert math.isinf(adducts.mass_error_ppm(float("nan"), 200.0))

    with pytest.raises(ValueError):
        adducts.ppm_mass_window(0.0, 10.0)
    with pytest.raises(ValueError):
        adducts.ppm_mass_window(200.0, -1.0)