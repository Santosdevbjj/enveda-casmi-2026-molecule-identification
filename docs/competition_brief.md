# Competition brief

## Objective
Predict up to 25 ranked 2D molecular structures as SMILES for every test `molecule_id` using LC-MS/MS evidence.

## Prediction unit
Molecule, not spectrum. Aggregate evidence from all spectra associated with the same molecule.

## Novelty regimes
1. Structure has public reference MS/MS spectra.
2. Structure is known in chemical databases but has no public reference spectrum.
3. Structure is novel and requires de novo inference.

## Submission
CSV columns: `molecule_id,smiles`; candidates separated by semicolons; at most 25.
