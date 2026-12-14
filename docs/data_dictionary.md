# Data dictionary (competition-provided fields)

## Shared fields
- `molecule_id`: compound identifier; prediction grouping key.
- `spectrum_id`: unique spectrum identifier.
- `ms2_mzs`: fragment mass-to-charge values.
- `ms2_normalized_intensities`: aligned normalized fragment intensities.
- `base_peak_intensity`: raw base-peak intensity where available.
- `adduct`: precursor adduct.
- `ionization_mode`: positive/negative.
- `instrument_type`: instrument label; test uses Bruker timsTOF.
- `precursor_mz`: measured precursor m/z.
- `collision_energy_ev`: energy values harmonized toward test convention.

## Training-only labels/metadata
- `normalized_smiles`: standardized molecular structure.
- `inchikey`, `inchikey14`: chemical identity keys.
- `molecular_formula`: neutral molecular formula.
- `ingest_lib`: source library.
- `precursor_error_ppm`: precursor mass error; possible label-quality signal.
- `num_peaks`: peak count.

Always verify the actual schema from the downloaded files before modeling.
