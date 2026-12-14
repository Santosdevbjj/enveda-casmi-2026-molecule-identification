# Architecture Decision Records

## ADR-001 — Prediction unit is `molecule_id`

**Decision:** Aggregate all available spectra associated with the same `molecule_id` before generating the final ranked candidate list.

**Reason:** The competition evaluates one ranked list per molecule, while multiple spectra may represent the same molecular structure. Treating each spectrum as an independent prediction would not reflect the competition's evaluation unit.

**Consequence:** Candidate evidence must be consolidated at the molecular level before submission serialization.

## ADR-002 — Validation split by molecular identity

**Decision:** Keep all spectra associated with the same molecular identity in a single partition during validation.

**Reason:** Random splitting by spectrum can place spectra from the same molecule in both training and validation sets, producing information leakage and artificially inflated performance estimates.

**Consequence:** Validation partitions must be created using a verified molecular identity key, such as the original `inchikey14` or a separately validated tautomer-canonical identity.

The equivalence between original and tautomer-canonical keys must not be assumed. The official evaluator's molecular equivalence rules take precedence over the project's internal conventions.

## ADR-003 — Competition data are not committed

**Decision:** Competition-provided datasets are not included in the public repository. They must be stored locally or accessed through the official Kaggle environment.

**Reason:** Data access, usage, storage, and redistribution must comply with the official competition rules and the applicable dataset license.

**Consequence:** Raw competition files, derived competition data, and restricted pretrained model weights must not be committed or uploaded to the public repository.

Before using external datasets, pretrained models, or third-party resources, their provenance, licensing terms, redistribution rights, and commercial-use restrictions must be verified.

## ADR-004 — Retrieval and ranking are evaluated separately

**Decision:** Measure candidate retrieval quality independently from ranking quality.

**Reason:** A ranking model cannot recover a correct molecular structure that candidate generation failed to retrieve. Combining both stages into a single metric can hide retrieval limitations and make ranking improvements difficult to interpret.

**Consequence:** Report candidate Recall@K separately from ranking metrics such as MRR@25 and NDCG@25. Any ranking improvement must be evaluated against the same candidate set and validation split as the baseline.