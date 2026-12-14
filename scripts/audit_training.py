from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

TRAIN_FILE = Path("data/raw/train.parquet")

BATCH_SIZE = 100_000

columns = [
    "inchikey14",
    "normalized_smiles",
    "molecular_formula",
    "ionization_mode",
    "instrument_type",
    "adduct",
    "ingest_lib",
    "collision_energy_ev",
]

parquet = pq.ParquetFile(TRAIN_FILE)

total_rows = 0

unique_keys = set()
unique_smiles = set()

counters = {
    column: Counter()
    for column in columns
    if column not in {
        "inchikey14",
        "normalized_smiles",
    }
}

missing = Counter()

print("Iniciando auditoria do treinamento...")

for batch_number, batch in enumerate(
    parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=columns,
    ),
    start=1,
):
    frame = batch.to_pydict()

    rows = len(frame["inchikey14"])
    total_rows += rows

    unique_keys.update(
        value
        for value in frame["inchikey14"]
        if value is not None
    )

    unique_smiles.update(
        value
        for value in frame["normalized_smiles"]
        if value is not None
    )

    for column, counter in counters.items():
        if column == "collision_energy_ev":
            values = [
                str(value)
                for group in frame[column]
                if group is not None
                for value in group
            ]
        else:
            values = frame[column]

        counter.update(
            value for value in values
            if value is not None
        )

    for column in columns:
        missing[column] += sum(
            value is None
            for value in frame[column]
        )

    print(
        f"Lote {batch_number}: "
        f"{total_rows:,} registros processados"
    )

print("\n========== RESULTADO ==========")

print("Total de espectros:", f"{total_rows:,}")

print("InChIKey14 distintos:", f"{len(unique_keys):,}")

print("SMILES distintos:", f"{len(unique_smiles):,}")

print("\n========== DISTRIBUIÇÕES ==========")

for column, counter in counters.items():
    print(f"\n{column}")

    for value, count in counter.most_common(20):
        print(f"  {value}: {count:,}")

print("\n========== VALORES AUSENTES ==========")

for column, count in missing.items():
    print(f"{column}: {count:,}")

print("\nAuditoria concluída.")