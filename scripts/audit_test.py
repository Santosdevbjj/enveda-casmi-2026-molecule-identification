from pathlib import Path

import pandas as pd

BASE = Path("data/raw")

test = pd.read_parquet(BASE / "test.parquet")
sample = pd.read_csv(BASE / "sample_submission.csv")

def list_length(value):
    if value is None:
        return 0
    try:
        return len(value)
    except TypeError:
        return 0

print("\n========== IDENTIFICADORES ==========")

test_ids = set(test["molecule_id"].dropna())
sample_ids = set(sample["molecule_id"].dropna())

print("IDs distintos no teste:", len(test_ids))
print("IDs distintos na submission:", len(sample_ids))
print("IDs ausentes:", len(test_ids - sample_ids))
print("IDs extras:", len(sample_ids - test_ids))

print(
    "Mesma ordem dos IDs:",
    test["molecule_id"].drop_duplicates().tolist()
    == sample["molecule_id"].tolist()
)

print("\n========== DIVERSIDADE POR MOLÉCULA ==========")

fields = [
    "adduct",
    "ionization_mode",
    "instrument_type",
    "collision_energy_orig",
    "collision_energy_orig_units",
]

for field in fields:
    if field in test.columns:
        diversity = test.groupby("molecule_id")[field].nunique(
            dropna=True
        )

        print(f"\n{field}")
        print("Média de valores distintos:", round(diversity.mean(), 3))
        print("Moléculas com mais de um valor:", int((diversity > 1).sum()))
        print("Máximo de valores distintos:", int(diversity.max()))

print("\n========== ESPECTROS ==========")

print("Espectros totais:", len(test))
print("Spectrum IDs distintos:", test["spectrum_id"].nunique())
print("Spectrum IDs duplicados:", int(test["spectrum_id"].duplicated().sum()))

test["mz_count"] = test["ms2_mzs"].apply(list_length)
test["intensity_count"] = test[
    "ms2_normalized_intensities"
].apply(list_length)

print(
    "Espectros com quantidades diferentes de massas e intensidades:",
    int((test["mz_count"] != test["intensity_count"]).sum())
)

print("Espectros sem picos:", int((test["mz_count"] == 0).sum()))

print("\n========== DISTRIBUIÇÃO POR MOLÉCULA ==========")

groups = test.groupby("molecule_id").agg(
    spectra=("spectrum_id", "count"),
    adducts=("adduct", "nunique"),
    ionization_modes=("ionization_mode", "nunique"),
    instruments=("instrument_type", "nunique"),
    precursor_mz_values=("precursor_mz", "nunique"),
)

print(groups.describe().round(3).to_string())

print("\nMoléculas com maior diversidade de adutos:")
print(
    groups.sort_values(
        ["adducts", "spectra"],
        ascending=False
    ).head(15).to_string()
)

print("\n========== ENERGIA DE COLISÃO ==========")

test["collision_energy_count"] = test[
    "collision_energy_ev"
].apply(list_length)

print(test["collision_energy_count"].describe().to_string())

print("\n========== CONCLUSÃO ==========")
print("Auditoria exploratória do teste concluída.")