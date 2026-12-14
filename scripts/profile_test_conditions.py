from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

BASE = Path("data/raw")
test = pd.read_parquet(BASE / "test.parquet")

def distinct_count(series):
    return series.nunique(dropna=True)

def print_distribution(title, series):
    print(f"\n=== {title} ===")
    print(series.value_counts(dropna=False).sort_index().to_string())

print("\n========== ADUTOS ==========")

adduct_counts = test.groupby("molecule_id")["adduct"].nunique()
print_distribution("Número de adutos por molécula", adduct_counts)

print("\nCombinações de adutos mais frequentes:")
adduct_combinations = (
    test.groupby("molecule_id")["adduct"]
    .agg(lambda x: " | ".join(sorted(set(x.dropna()))))
)
print(adduct_combinations.value_counts().head(20).to_string())

print("\n========== IONIZAÇÃO ==========")

mode_counts = test.groupby("molecule_id")["ionization_mode"].nunique()
print_distribution("Modos de ionização por molécula", mode_counts)

print("\nModos encontrados:")
print(test["ionization_mode"].value_counts(dropna=False).to_string())

print("\n========== INSTRUMENTOS ==========")

print(test["instrument_type"].value_counts(dropna=False).to_string())

print("\n========== PRECURSOR M/Z ==========")

precursor_counts = test.groupby("molecule_id")["precursor_mz"].nunique()
print_distribution("Valores distintos de precursor por molécula", precursor_counts)

print("\n========== ENERGIA ORIGINAL ==========")

energy_original_counts = (
    test.groupby("molecule_id")["collision_energy_orig"].nunique()
)

print_distribution(
    "Valores originais distintos por molécula",
    energy_original_counts
)

print("\nValores originais mais frequentes:")
print(
    test["collision_energy_orig"]
    .value_counts(dropna=False)
    .head(30)
    .to_string()
)

print("\n========== ENERGIA NUMÉRICA ==========")

def normalize_energy(value):
    if value is None:
        return tuple()

    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return tuple()

    if isinstance(value, (list, tuple, np.ndarray)):
        return tuple(
            float(v)
            for v in value
            if v is not None and not pd.isna(v)
        )

    return (float(value),)

print("\n========== ENERGIA NUMÉRICA CORRIGIDA ==========")

test["energy_values"] = test["collision_energy_ev"].apply(
    normalize_energy
)

energy_patterns = Counter(test["energy_values"])

print("Combinações mais frequentes:")

for pattern, count in energy_patterns.most_common(30):
    print(f"{pattern}: {count}")

print("\nQuantidade de valores por espectro:")

test["energy_count"] = test["energy_values"].apply(len)

print(test["energy_count"].value_counts().sort_index().to_string())

print("\nValores numéricos individuais:")

individual_energies = Counter(
    energy
    for values in test["energy_values"]
    for energy in values
)

for energy, count in sorted(individual_energies.items()):
    print(f"{energy}: {count}")


print("\n========== GRUPOS COM MAIOR DIVERSIDADE ==========")

summary = test.groupby("molecule_id").agg(
    spectra=("spectrum_id", "count"),
    adducts=("adduct", "nunique"),
    modes=("ionization_mode", "nunique"),
    precursor_values=("precursor_mz", "nunique"),
    original_energies=("collision_energy_orig", "nunique"),
)

print(
    summary.sort_values(
        ["original_energies", "spectra"],
        ascending=False
    ).head(20).to_string()
)

print("\nPerfil experimental concluído.")