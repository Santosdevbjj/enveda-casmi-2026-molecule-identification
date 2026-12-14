import argparse
import pandas as pd
from rdkit import Chem

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", required=True)
    parser.add_argument("--sample", required=True)
    args = parser.parse_args()

    sub = pd.read_csv(args.submission, dtype=str)
    sample = pd.read_csv(args.sample, dtype=str)
    expected = set(sample["molecule_id"])
    assert list(sub.columns) == ["molecule_id", "smiles"], sub.columns.tolist()
    assert sub["molecule_id"].is_unique, "molecule_id duplicado"
    assert not sub.isna().any().any(), "Há valores nulos"
    assert set(sub["molecule_id"]) == expected, "IDs ausentes ou extras"

    invalid = []
    too_many = []
    for mid, cell in zip(sub["molecule_id"], sub["smiles"]):
        candidates = [x.strip() for x in cell.split(";") if x.strip()]
        if not candidates or len(candidates) > 25:
            too_many.append((mid, len(candidates)))
        for smi in candidates:
            if Chem.MolFromSmiles(smi) is None:
                invalid.append((mid, smi))
    if too_many:
        raise ValueError(f"Contagem de candidatos inválida: {too_many[:5]}")
    if invalid:
        raise ValueError(f"SMILES inválidos (amostra): {invalid[:5]}")
    print(f"OK: {len(sub)} moléculas; formato e SMILES válidos.")

if __name__ == "__main__":
    main()
