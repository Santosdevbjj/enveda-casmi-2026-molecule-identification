import argparse
import json
from casmi.io import read_parquet, validate_schema, inspect_frame

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    args = parser.parse_args()

    train = read_parquet(args.train)
    test = read_parquet(args.test)
    validate_schema(train, "train")
    validate_schema(test, "test")

    report = {
        "train": inspect_frame(train, "train"),
        "test": inspect_frame(test, "test"),
        "train_libraries": train["ingest_lib"].value_counts(dropna=False).to_dict()
            if "ingest_lib" in train else {},
        "unique_train_structures": int(train["inchikey14"].nunique()),
        "spectra_per_molecule_test": test.groupby("molecule_id").size()
            .describe().to_dict()
    }
    print(json.dumps(report, indent=2, default=str))

if __name__ == "__main__":
    main()
