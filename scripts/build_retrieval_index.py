from pathlib import Path

from casmi.retrieval_index import RetrievalIndex

index = RetrievalIndex.build_from_train_parquet(
    "data/raw/train.parquet"
)

Path(
    "artifacts/retrieval"
).mkdir(
    parents=True,
    exist_ok=True,
)

index.save(
    "artifacts/retrieval/full_index"
)

print(index.vectors.shape)