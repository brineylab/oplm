# Fold data fixtures

`structures.parquet` holds six real wwPDB protein structures (wwPDB data is CC0 1.0) stored in the
canonical 32-column pre-tokenized all-atom `STRUCTURE_SCHEMA` v2 (`oplm.fold.data.complex`),
written in three 2-row Parquet row groups:

| Entry ID | Why it is here |
| --- | --- |
| `1crn` | Crambin, 46-residue X-ray monomer, every residue resolved. |
| `1ejg` | Crambin at 0.54 Å (same fold as `1crn`, residue 25 `L` vs `I`). |
| `1jb6` | Homodimer (chains A, B, 33 residues each) with `MSE`→`MET` and unmodeled termini on chain B. |
| `1l2y` | Trp-cage, 20-residue NMR monomer (model 1). |
| `2ds7` | 51-residue monomer with unmodeled residues 1–11 (masked coordinates) and `MSE`→`MET` at position 42. |
| `4hhb` | Hemoglobin heterotetramer: 2 entities × 2 copies (chains A–D, 141/146 residues). |
