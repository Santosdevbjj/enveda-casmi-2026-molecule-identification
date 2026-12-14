import pandas as pd

df = pd.read_parquet(
    "artifacts/ranker/train.parquet"
)

features = [
    c
    for c in df.columns
    if c != "label"
]

X = df[features]

y = df["label"]

ranker = CandidateRanker()

ranker.fit(
    X**    y,
)

ranker.save(
    "artif**ts/ranker/model.joblib"
)