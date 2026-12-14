# Validation strategy

1. Do not use the public `test.parquet` snapshot as an independent validation set: the competition description says it is built from training examples and replaced during rerun.
2. Split by molecular identity (`inchikey14` or a verified tautomer-canonical identity), not by spectrum row.
3. Ensure every spectrum belonging to one structure is assigned to exactly one fold.
4. Report MRR@25 and candidate Recall@25; a reranker cannot recover a correct structure that candidate generation omitted.
5. Build a separate external holdout only from openly licensed, eligible data with verified provenance and no overlap with training structures.
6. Keep a final untouched holdout for model selection.
7. Treat public leaderboard changes cautiously; the public portion is a sample, not the private final evaluation.
