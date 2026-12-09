# OPLM.fold Dataset Curation, Shard Formatting & Training Strategy (Draft)

**Date:** 2026-12-06  
**Status:** Working draft specification for cross-session pickup (data downloading, processing,
formatting, codebase upgrades, and pilot/production training).

Architecture & runtime reference: [`../FOLD.md`](../FOLD.md) (*Training data*, *Losses and
training*, *Inference memory and maximum length*).  
Core sequence/Parquet loader architecture: [`../data.md`](../data.md) (*Dataset formats*, *Why the
data is shuffled*).  
Config reference: [`../config.md`](../config.md#fold-fields-fold).  
Pilot width-256 baseline config: [`../../configs/fold/proof-w256.yaml`](../../configs/fold/proof-w256.yaml).

---

## Locked Context & Goals

1. **Model target:** Single-sequence, frozen-OPLM-conditioned all-atom folding head
   (`pair_width: 256`; 24 trunk blocks for fast pilot ablations, 48 blocks for v1 production).
   Phase 3 B200 measurements ([`../FOLD.md`](../FOLD.md#inference-memory-and-maximum-length))
   verify single-GPU inference to `5632` tokens (`167.8 GiB`, 11 pair units, identical for `S=1`
   and `S=5`) and single-GPU checkpointed training up to `crop=2048` (`154.3 GiB`, `30.84 s/step`).
2. **External high-storage data prep:** All raw archive downloads, biological assembly expansion,
   homology/interface clustering, anti-leakage screening, and Parquet shard construction happen in
   a separate high-storage environment. That pipeline emits self-contained `STRUCTURE_SCHEMA`
   Parquet shard directories consumed directly by `oplm.fold.data.StructureDataset` with zero
   runtime mmCIF/CCD dependencies.
3. **Antibody–antigen (Ab–Ag) distillation trajectory:** ~30k ASD complexes already folded with
   **OpenDDE (v1 and v2)** and **ESMFold2** serve as the immediate testing and threshold-calibration
   sandbox (`abag_distill_asd_pilot/`) while ongoing literature mining constructs a larger
   sequence-pair Ab–Ag corpus (`abag_distill_lit/`). Because the literature-mined corpus is expected
   to exceed ASD in size and replace it completely before final open release, CC-BY-NC partitioning
   is deferred for now while retaining explicit per-row `source_dataset` provenance.
4. **Checkpoint target:** Primary goal is **one unified `oplm-fold` checkpoint** that performs
   strongly on monomers, general multimers, and Ab–Ag complexes via early multi-modal mixing and
   late fidelity annealing. Maintain an explicit Stage-5 decision gate to also release an
   `oplm-fold-abag` specialist checkpoint if specialization produces a meaningful Ab–Ag DockQ gain
   over replay-protected unified training.

---

## 1. Self-Contained Parquet Shard Contract (`STRUCTURE_SCHEMA`)

Every training corpus and held-out evaluation suite is a directory of `*.parquet` shards (or a
single `.parquet` file) conforming to `STRUCTURE_SCHEMA` in
[`src/oplm/fold/data/complex.py`](../../src/oplm/fold/data/complex.py). One Parquet row represents
one protein entry (monomer or multi-chain complex).

### 1.1 Core 9-Column Arrow Schema

| Column | Arrow Type | Contract & Invariants |
|---|---|---|
| `id` | `string` | Required. Stable unique entry identifier (e.g., `8abc_asm1`, `afdb_P12345`, `abag_lit_000421`). |
| `is_distillation` | `bool` | Required (`False` when experimental PDB/SAbDab; `True` for teacher-predicted / distilled structures). Gates `fold.min_distillation_plddt` masking and suppresses `resolved_loss` on synthetic teachers. |
| `chain_ids` | `list<string>` | Required, length `C`. Label chain IDs (e.g., `["A"]`, `["H", "L", "A"]`). |
| `entity_ids` | `list<int32>` | Required, length `C`, values `0..E-1`. Chains with identical polymer sequence within the complex **must** share the same `entity_id` (drives `same_entity` relative-position features and symmetric-chain permutation loss). |
| `sym_ids` | `list<int32>` | Required, length `C`, values `0..k-1`. Copy index within each `entity_id` (`0` for unique chains; `0, 1, ...` for homomer copies). |
| `sequences` | `list<string>` | Required, length `C`. Full construct sequence per chain using uppercase canonical 20 amino acids + `X` for unknown/unmapped non-standard residues. **No `<cls>`/`<eos>`, no gaps, no trailing `*`. Keep unresolved residues in `sequences` so the frozen LM sees the unbroken full chain.** |
| `atom_coords` | `list<float32>` | Required, flat length `3 * N_atoms` in Å (`[x0, y0, z0, x1, y1, z1, ...]`), concatenated across `chains[0..C-1]`, residues `0..len(seq)-1`, and canonical template heavy atoms below. **Must be `0.0` (never `NaN` or `Inf`) wherever `atom_resolved` is `False`.** |
| `atom_resolved` | `list<bool>` | Required, length `N_atoms`. `True` where the heavy atom has valid coordinates. |
| `atom_plddt` | `list<float32>` (nullable) | Nullable, length `N_atoms`, **scaled strictly to `[0.0, 1.0]`**. Set to `None`/null on experimental rows (loader defaults to `1.0` where `atom_resolved` and `0.0` otherwise). |

> **CRITICAL — pLDDT scale (`[0.0, 1.0]`, NOT `[0, 100]`):** AF2, AFDB, OpenFold3, OpenDDE, and
> ESMFold2 mmCIF/PDB B-factor fields store pLDDT on `0..100`. Converters **must divide by `100.0`**
> and clamp to `[0.0, 1.0]` before writing `atom_plddt` (`fold.min_distillation_plddt` defaults to
> `0.7`).

### 1.2 Exact Canonical Heavy-Atom Order (`reference_conformers.json`)

`oplm.fold` derives atom counts, center atoms (`CA`), representative atoms (`CB`, or `CA` for
`GLY`/`UNK`), and atom-name encodings deterministically from `sequences` via
[`src/oplm/fold/data/reference_conformers.json`](../../src/oplm/fold/data/reference_conformers.json)
and [`src/oplm/fold/data/ccd.py`](../../src/oplm/fold/data/ccd.py). External converters running
without `oplm` installed **must** emit heavy atoms in this exact order:

```python
CANONICAL_HEAVY_ATOMS: dict[str, tuple[str, ...]] = {
    "A": ("N", "CA", "C", "O", "CB"),                                                          # ALA (5)
    "R": ("N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"),                    # ARG (11); C2 swap (9, 10)
    "N": ("N", "CA", "C", "O", "CB", "CG", "OD1", "ND2"),                                      # ASN (8)
    "D": ("N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"),                                      # ASP (8); C2 swap (6, 7)
    "C": ("N", "CA", "C", "O", "CB", "SG"),                                                    # CYS (6)
    "Q": ("N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2"),                                # GLN (9)
    "E": ("N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2"),                                # GLU (9); C2 swap (7, 8)
    "G": ("N", "CA", "C", "O"),                                                                # GLY (4); rep=CA
    "H": ("N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2"),                        # HIS (10)
    "I": ("N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1"),                                     # ILE (8)
    "L": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"),                                      # LEU (8)
    "K": ("N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"),                                  # LYS (9)
    "M": ("N", "CA", "C", "O", "CB", "CG", "SD", "CE"),                                        # MET (8)
    "F": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"),                  # PHE (11); C2 swaps (6, 7)+(8, 9)
    "P": ("N", "CA", "C", "O", "CB", "CG", "CD"),                                              # PRO (7)
    "S": ("N", "CA", "C", "O", "CB", "OG"),                                                    # SER (6)
    "T": ("N", "CA", "C", "O", "CB", "OG1", "CG2"),                                            # THR (7)
    "W": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"),  # TRP (14)
    "Y": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"),            # TYR (12); C2 swaps (6, 7)+(8, 9)
    "V": ("N", "CA", "C", "O", "CB", "CG1", "CG2"),                                            # VAL (7)
    "X": ("N", "CA", "C", "O"),                                                                # UNK (4); rep=CA, NO CB!
}
```

**Converter edge cases:**
- **`X` (`UNK`) has exactly 4 heavy atoms (`N, CA, C, O`), NOT 5:** Unlike AF2 `atom14`/`atom37`
  conventions, `UNK` has no `CB`. Any mismatch causes `row_to_complex` to raise `ValueError`.
- **Drop all hydrogens (`H*`, `D*`) and terminal `OXT` atoms.**
- **Modified residues:** Map non-standard L-peptide residues to their CCD parent
  (`_chem_comp.mon_nstd_parent_comp_id`, e.g., `MSE -> M`, `SEP -> S`, `TPO -> T`, `PTR -> Y`)
  when the parent is one of the 20 standard L-amino acids, copying matching heavy-atom coordinates
  and leaving missing parent side-chain atoms unresolved (`atom_resolved=False, coords=0.0`). Map
  all other non-standard residues (and D-peptides if retained in sequence) to `X`, keeping backbone
  `N, CA, C, O` if present.
- **Alternative conformations & models:** Keep the first model and highest-occupancy altloc per
  atom (breaking ties alphabetically).

### 1.3 Optional Provenance Columns (Zero Runtime Cost)

Append auditing and sampling metadata after the 9 core columns so every shard directory is
self-documenting for filtering, re-weighting, and paper methods tables:

| Optional Column | Arrow Type | Purpose |
|---|---|---|
| `source_dataset` | `string` | Corpus label (e.g., `pdb_bioassemblies`, `mgnify_long`, `afdb_heterodimers`, `abag_distill_lit`). |
| `release_date` | `string` | ISO date `YYYY-MM-DD` (PDB/SAbDab cutoff verification). |
| `resolution` | `float32` | Experimental resolution in Å (`null` for distillation). |
| `method` | `string` | `X-RAY DIFFRACTION`, `ELECTRON MICROSCOPY`, or teacher family name. |
| `cluster_id` | `string` | 40%-identity chain or interface cluster ID. |
| `cluster_size` | `int32` | Number of retained entries in `cluster_id`. |
| `sampling_weight` | `float32` | Precomputed AF3-style inverse-cluster weight (`(0, 1]` normalized for stochastic acceptance). |
| `teacher_model` | `string` | Teacher checkpoint/version (e.g., `opendde_v2+esmfold2_consensus`). |
| `teacher_iptm` | `float32` | Teacher interface pTM (`null` for monomers). |
| `teacher_ipsae` | `float32` | Teacher `ipSAE` (`null` for monomers). |
| `teacher_pdockq2` | `float32` | Teacher `pDockQ2` (`null` for monomers). |
| `consensus_dockq` | `float32` | Cross-family ensemble DockQ agreement (Ab–Ag distillation). |
| `has_dropped_nonprotein` | `bool` | `True` if ligands or nucleic acids were stripped (for future Milestone 5 re-ingestion). |

*(Note: Section 3.4 updates `StructureDataset._read_unit` to project only the required training
columns via `pq.ParquetFile.read_row_group(rg_idx, columns=...)`, making extra provenance columns
completely free at training time.)*

### 1.4 Directory Layout (`shards/` + `catalog.parquet` + `views/`), Row-Group Sizing & Global Shuffle

- **Three-part corpus layout (zero-copy ablations):** Every training corpus lives in its own
  directory (`corpora/<name>/`) containing:
  1. `shards/shard-00000.parquet` … `shard-NNNNN.parquet`: Pure 9-column `STRUCTURE_SCHEMA`
     (`compression="zstd"`, `row_group_size <= 512`). Outer `Seq40`/`Seq50` (or
     `(Antigen_40, Epitope)`) clusters are globally shuffled (`seed = 0`) and each cluster's
     retained members (`1..M_cap`) are written **contiguously within a single row group** (flushed
     before 512 rows so no cluster straddles a row-group boundary).
  2. `catalog.parquet`: Mutable metadata table (`(shard_idx, rg_idx, rg_offset, local_row, id)` +
     quality metrics, multi-tier cluster IDs, structural-delta FPS ranks, and anti-leakage flags).
     Adding new clusterings or filter criteria never rewrites heavy coordinate shards.
  3. `views/<ablation>.parquet`: Lightweight `structure_view_v1` manifests (`~1–25 MB`, built via
     `oplm.fold.data.views.write_view`) consumed natively by `StructureDataset` with `< 0.1 s`
     startup, `1x` sequential column-pruned row-group reads, and deterministic splitmix64 nested
     per-epoch redraws (`reps`, `flat`/`top-K`, `uniform_member`, or 2/3-tier `nested`).
     Ultra-sparse `< 5%` anneal views can optionally be compacted via `materialize_view_flat()`.
  4. `summary.json`: Build provenance and filter survival record.
  Mix sources exclusively via `data.train` YAML fractions in `InterleavedDataset`.
- **Row-group size = `256–512` structures (NOT `10,000`):** Sequence shards in
  [`../data.md`](../data.md) use 10,000-row groups because raw ASCII sequences are ~0.3 KB/row. A
  1,000-residue structure holds ~8,000 atoms (~135 KB/row of `float32`/`bool` lists). At 10,000
  rows/group, `read_row_group()` allocates **~1.35 GB per DataLoader worker** (~43 GB/node across
  8 ranks × 4 workers). Keeping **256–512 structures per row group** (`5,000–25,000` rows per
  shard file, ~200–800 MB compressed with `compression="zstd"`) bounds worker RAM to ~35–70 MB
  while preserving sequential `1×` read amplification.
- **Mandatory post-build seeded global shuffle:** Never leave final training shards sorted by
  sequence length, PDB ID, UniProt accession, or fold supercluster (`ShardedProteinDataset` streams
  contiguous shard slices per `(rank, worker)`; see
  [`../data.md`, *Why the data is shuffled*](../data.md#why-the-data-is-shuffled)). Shuffle outer
  `Seq40`/`Seq50` (or interface/epitope) clusters globally before writing `shards/`.

### 1.5 Standalone Writer & `oplm` Round-Trip Validation Snippet

Run this gate check on the first emitted shard of every new corpus before launching multi-TB
conversions:

```python
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

CORE_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("is_distillation", pa.bool_()),
        ("chain_ids", pa.list_(pa.string())),
        ("entity_ids", pa.list_(pa.int32())),
        ("sym_ids", pa.list_(pa.int32())),
        ("sequences", pa.list_(pa.string())),
        ("atom_coords", pa.list_(pa.float32())),
        ("atom_resolved", pa.list_(pa.bool_())),
        ("atom_plddt", pa.list_(pa.float32())),
    ]
)


def write_structure_shard(rows: list[dict], out_path: Path, *, row_group_size: int = 512) -> None:
    """Write validated STRUCTURE_SCHEMA rows to a zstd-compressed Parquet shard."""
    table = pa.Table.from_pylist(rows, schema=CORE_SCHEMA)
    pq.write_table(table, out_path, compression="zstd", row_group_size=row_group_size)


def validate_shard_with_oplm(shard_or_dir: Path, *, crop_size: int = 384) -> None:
    """End-to-end check against oplm.fold.data (run in an env with oplm installed)."""
    from oplm.fold.data.collate import collate_rows
    from oplm.fold.data.dataset import StructureDataset

    pf = pq.ParquetFile(shard_or_dir if shard_or_dir.is_file() else sorted(shard_or_dir.glob("*.parquet"))[0])
    assert pf.metadata.row_group(0).num_rows <= 1024, "row groups too large for structure workers"
    sample = pf.read_row_group(0, columns=CORE_SCHEMA.names).slice(0, 16).to_pylist()
    for row in sample:
        coords = np.asarray(row["atom_coords"], dtype=np.float32)
        resolved = np.asarray(row["atom_resolved"], dtype=np.bool_)
        assert np.isfinite(coords).all(), f"{row['id']}: non-finite atom_coords"
        assert (coords.reshape(-1, 3)[~resolved] == 0.0).all(), f"{row['id']}: non-zero unresolved coords"
        if row["atom_plddt"] is not None:
            plddt = np.asarray(row["atom_plddt"], dtype=np.float32)
            assert (plddt >= 0.0).all() and (plddt <= 1.0).all(), f"{row['id']}: pLDDT not in [0, 1]"

    ds = StructureDataset(shard_or_dir, crop_size=crop_size)
    rows = [item for _, item in zip(range(4), ds)]
    batch = collate_rows(rows, crop_size=crop_size, atoms_per_token_budget=14)
    print(
        "OK:",
        f"total_rows={ds.total_length}",
        f"batch_tokens={tuple(batch.features.res_type.shape)}",
        f"batch_atoms={tuple(batch.targets.coords.shape)}",
        f"distill_frac={batch.targets.is_distillation.float().mean().item():.2f}",
    )
```

---

## 2. Dataset Catalog, Acquisition & Curation Specifications

Synthesized from **ESMFold2** (Biohub, May 2026), **OpenFold3** (AWS Open Data / AF3), **OpenDDE
v1 & v2** (Aureka Research), **TorchFold** (Changping Lab), **SimpleFold** (Apple ML Research), and
the **AFDB Proteome-Scale Quaternary Release** (`bioRxiv 2026.03.27.714458`).

### Summary Table

| Directory | Modality | Primary Source | Target Retained Volume | Key Quality / Bias Filter |
|---|---|---|---:|---|
| `pdb_bioassemblies/` | Experimental monomers + multimers | wwPDB mmCIF (`_pdbx_struct_assembly`) | ~180k–220k assemblies (~35k clusters) | X-ray/cryo-EM `≤ 4.5 Å`, no NMR, bioassembly expanded, clash filtered, 40% cluster weights |
| `sabdab/` | Experimental Ab–Ag (`VH+VL`, `VHH`) | SAbDab + wwPDB bioassemblies | ~6k–9k complexes (~2k clusters) | `≤ 3.5 Å`, verified Ab–Ag interface `< 5 Å`, IMGT boundaries for stochastic `Fab -> Fv` truncation |
| `pdb_peptides/` *(opt.)* | Experimental peptide–receptor | PDB / BioLiP peptide interfaces | ~15k–25k complexes | Peptide chain `5–35` aa with `≥ 5` heavy-atom contacts `< 5 Å` to receptor |
| `mgnify_long/` | Monomer distillation (`L ≥ 200`) | OpenFold3 AWS Open Data (`CC-BY 4.0`) | ~8M–13M monomers | `200 ≤ L ≤ 1022`, mean `pLDDT ≥ 0.70`, `pTM ≥ 0.75`, globularity `> 0.5`, 3-tier `Foldseek → Seq50 → Seq90/Delta` |
| `mgnify_short/` | Monomer distillation (`L < 200`) | OpenFold3 AWS Open Data (`CC-BY 4.0`) | ~400k monomers | `50 ≤ L < 200`, mean `pLDDT ≥ 0.70`, `pTM ≥ 0.75`, globularity `> 0.5` |
| `afdb_swissprot/` | Lossless high-fidelity monomer anneal | AFDB v4 SwissProt mmCIF (`CC-BY 4.0`) | ~270k–500k monomers | Lossless mmCIF tar, mean `pLDDT ≥ 0.85`, `std(pLDDT) < 0.15`, `pTM ≥ 0.75`, globularity `> 0.5` |
| `pdb_disordered/` | Disordered cross-distillation | OpenFold3 AWS Open Data (`CC-BY 4.0`) | ~27k–44k structures | AF2-Multimer v2.3 extended IDR targets (`L ≤ 1022`); **per-source `min_distillation_plddt = 0.0`** |
| `afdb_heterodimers/` | Heterodimer distillation | AFDB Quaternary (`10.64898/2026.03.27.714458`) | ~100k–500k heterodimers | Joint `ipSAE_max ≥ 0.60` + `pDockQ2 ≥ 0.23` (`ipSAE ≥ 0.75, pDockQ2 ≥ 0.50` clean tier), clash-free, 3-tier interface-patch clustered |
| `afdb_homodimers/` | Homodimer distillation | AFDB Quaternary (`10.64898/2026.03.27.714458`) | ~500k–1M (capped/clustered) | Joint `ipSAE_max ≥ 0.60` + `pDockQ2 ≥ 0.23`, separate directory, 3-tier dimer-face patch clustered |
| `teddymer/` | Synthetic domain-domain heterodimers | AFDB v4 + TED domain boundaries | ~500k–2M cleaved dimers | Strictly contiguous single-segment TED domains only, inter-domain `PAE < 5 Å`, `≥ 12` contacts `< 5 Å`, `≥ 6–8` aa linker excised |
| `abag_distill_asd_pilot/` | Pilot Ab–Ag distillation *(temporary)* | ~30k ASD complexes (OpenDDE v1/v2 + ESMFold2) | ~10k–20k consensus complexes | Cross-family `DockQ ≥ 0.50` (OpenDDE vs ESMFold2) + CDR contact & clash gates |
| `abag_distill_lit/` | Production Ab–Ag distillation *(replaces ASD)* | Literature-mined Ab–Ag pairs + ensemble folding | Target `> 30k–100k+` pairs | Signal-peptide/TM strip + IMGT trim $\to$ OpenDDE v2 + ESMFold2 consensus + Round-2 expansion |
| *(dynamic)* | Negative non-interacting pairs | On-the-fly pairing in `StructureDataset` | `3–5%` of multimer steps | Unrelated cluster pairs; inter-chain distogram/PAE supervised to max non-contact bin |

---

### 2.1 `pdb_bioassemblies/` — Experimental PDB Biological Assemblies

- **Biological assemblies, NEVER raw asymmetric units (ASU):** Roughly 40–50% of X-ray homodimers
  crystallize with one chain in the ASU (the biological dimer partner is a crystallographic symmetry
  mate), while many biological monomers crystallize with 2–4 crystal-packing copies in the ASU.
  Expand the preferred biological assembly (`_pdbx_struct_assembly` / `_pdbx_struct_assembly_gen`
  via `gemmi.make_assembly`, preferring author-defined assembly `1`, falling back to software
  assembly `1`).
- **Filtering:**
  - Methods: X-ray diffraction and cryo-EM with resolution **`≤ 4.5 Å`** (exclude NMR, fiber
    diffraction, and entries missing resolution).
  - Chains: keep L-peptide polymer chains with `≥ 4` resolved residues. Strip waters, ions,
    small-molecule ligands, and nucleic acids (record `has_dropped_nonprotein: bool`).
  - Clashes & corrupt geometry: drop assemblies where any pair of distinct chains has `> 30%` of
    heavy atoms within `1.7 Å` of each other (AF3/Protenix artifact filter), or backbone chains with
    severe coordinate corruption.
  - Giant assemblies (`> 64` protein chains, e.g., viral capsids / ribosomes): rather than dropping
    all coordinates or emitting a multi-megabyte 300-chain row, sub-select a spatially contiguous
    interacting neighborhood of `≤ 32–64` chains around distinct interface clusters (or cap at 64
    chains, following ESMFold2/AF3 conventions).
  - Date cutoff: record exact `release_date` on every row. Maintain a clean cutoff matching the
    benchmark protocol (e.g., `≤ 2021-09-30` for strict AF3/FoldBench-v1 comparisons, or a later
    cutoff paired with strictly post-cutoff `2024–2026` held-out validation splits—see Section 2.8).
- **Cluster weighting ($1 / N_{\text{cluster}}$):**
  - Cluster all distinct polymer entity sequences with MMseqs2 at 40% identity:
    ```bash
    mmseqs easy-cluster entities.fasta pdb_clu40 tmp \
      --min-seq-id 0.4 -c 0.8 --cov-mode 0 -s 7.5 --dbtype 1
    ```
  - Compute AF3-style per-complex sampling weights summing inverse cluster counts over chains and
    chain-pair interfaces (`w_chain * (1 / N_chain_cluster) + w_interface * (1 / N_iface_cluster)`),
    normalized into `sampling_weight ∈ (0, 1]`. Because `ShardedProteinDataset` streams rows
    uniformly, unclustered PDB rows would let lysozyme, SARS-CoV-2 Spike, hemoglobin, and Cas9
    dominate training. Either consume `sampling_weight` via epoch-seeded stochastic acceptance in
    `StructureDataset` (Section 3.4) or cap/group clusters per row matching `uniref70/train`.

### 2.2 `sabdab/` (and optional `pdb_peptides/`) — Experimental Ab–Ag & Peptide Interfaces

- **SAbDab curation:** Pull all paired `VH+VL+Ag` and nanobody `VHH+Ag` biological assemblies from
  SAbDab/wwPDB (`≤ 3.5 Å`, verified protein antigen with `≥ 5` heavy-atom contacts `< 5 Å` to the
  antibody). Store in a dedicated `sabdab/` shard directory so Ab–Ag frequency is tuned cleanly in
  YAML across Stages 1–5 without perturbing general PDB cluster weights.
- **Preventing the `Fab` vs `Fv` shortcut:** Experimental SAbDab complexes are mostly `Fab`
  (`VH-CH1` + `VL-CL`), whereas repertoire/literature distillation pairs—and almost all real-world
  inference inputs—are **`Fv`-only (`VH` + `VL`)** or `VHH`. Annotate IMGT/ANARCI variable-domain
  end indices on `sabdab/` rows (or emit both `Fab` and `Fv`-trimmed views / apply 50% stochastic
  `Fab -> Fv` truncation in `StructureDataset`) so the model never learns `"Fv = distillation,
  Fab = experimental"`.
- **Optional `pdb_peptides/`:** Extract protein–peptide complexes (`5–35` aa peptide chain with
  `≥ 5` heavy-atom contacts `< 5 Å` to a receptor chain). Linear peptide-into-pocket binding shares
  close physical geometry with CDR-H3 loop recognition.

### 2.3 `mgnify_long/`, `mgnify_short/`, and `afdb_swissprot_clean/` — Monomer Distillation

- **Primary open source:** **OpenFold3 AWS Open Data** (`https://registry.opendata.aws/openfold3/`,
  CC-BY 4.0) provides pre-folded MGnify monomer distillation sets (~13–16M long monomers
  `L ≥ 200` and ~400k short monomers `L < 200`). Download structure files only (skip raw MSA
  archives, since `oplm.fold` is single-sequence).
- **Length stratification (OpenFold3/AF3 lesson):** Keep `mgnify_long/` (`200 ≤ L ≤ 1022`,
  preserving `L + 2 ≤ 1024` for `OplmModel` `max_position_embeddings`) and `mgnify_short/`
  (`50 ≤ L < 200`) as separate shard directories (roughly `95:5` to `99:1` long:short sampling
  ratio) so short single-domain folds do not flood fixed-size crops and starve multi-domain packing.
- **Quality, multi-domain PAE coherence, globularity & 3-tier structural clustering:**
  1. Mean `pLDDT ≥ 0.70` (or `≥ 0.80` for multi-member cluster expansion) **plus** multi-domain
     coherence (`teacher_ptm ≥ 0.75` or inter-domain `PAE < 10 Å` where PAE is available, preventing
     arbitrary floating-domain orientations from injecting global Kabsch MSE noise).
  2. **Globularity & rod-hallucination filter:** require ESMFold2 contact ratio
     `(CA–CA pairs < 8 Å with |i - j| > 4) / L > 0.5`, paired with Flory $R_g$ scaling
     ($R_g \le 2.2 L^{0.38}$ Å) and long-range contacts (`|i - j| ≥ 24`, `≥ L / 5`) tracked in
     `catalog.parquet` to catch coiled-coil / α-solenoid hallucinations.
  3. **3-tier `Foldseek → Seq50 → Seq90/Delta` clustering & zero-copy views:** Store multi-member
     `Seq40`/`Seq50` clusters co-located inside row groups and expose `seq40_reps`, `afesme_topK`,
     `seq40_nested`, and `foldseek_3tier_delta` (farthest-3D-point `1.2–10 Å` structural-delta
     cousins) as `views/*.parquet` manifests.
- **`afdb_swissprot/` (~270k–500k monomers, lossless mmCIF):** High-confidence AFDB v4 SwissProt
  parsed directly from lossless `swissprot_cif_v4.tar` (avoiding Foldcomp torsion compression noise
  during Stage-3 stereochemical annealing) with Stage-B view `mean pLDDT ≥ 0.85`,
  `std(pLDDT) < 0.15`, `pTM ≥ 0.75`, and `globularity > 0.5`.

### 2.4 `pdb_disordered/` — Disordered Protein Cross-Distillation

- **Source:** OpenFold3 AWS Open Data Disordered PDB distillation set (~27k–44k AF2-Multimer v2.3
  predictions on PDB entries containing unresolved/disordered loops or tails).
- **Why mandatory for diffusion heads:** Experimental PDB structures leave IDRs unresolved
  (`atom_resolved = False`), and standard monomer distillation masks out atoms with `pLDDT < 0.7`.
  With zero coordinate supervision on disordered stretches, EDM diffusion heads hallucinate
  compact, spurious $\alpha$-helices in flexible loops, `scFv` linkers, and antigen terminal tails.
- **Critical masking rule:** Standard distillation masking (`fold.min_distillation_plddt = 0.7`)
  would zero out 100% of disordered atoms (`pLDDT < 0.5`). `pdb_disordered/` **must** use a
  per-source override (`min_distillation_plddt = 0.0`) for coordinate/diffusion supervision while
  gating `ConfidenceHead` pLDDT supervision so disordered segments still calibrate to *low* pLDDT
  (Section 3.4).

### 2.5 `afdb_heterodimers/`, `afdb_homodimers/`, and `teddymer/` — Multimer Distillation

- **AFDB Proteome-Scale Quaternary Release (`bioRxiv 2026.03.27.714458`, CC-BY 4.0):**
  - ~19.1M candidate homodimers and ~7.6M candidate heterodimers from EMBL-EBI / DeepMind / NVIDIA /
    Seoul National University.
  - **Filter by `ipSAE_max ≥ 0.60` + `pDockQ2 ≥ 0.23` (NOT raw `ipTM`):** Raw `ipTM` penalizes
    valid complexes carrying disordered N/C termini and passes spurious tail-to-core contacts. Store
    a `0.45 / 0.20` permissive master pool in `catalog.parquet` for threshold ablations, apply
    `ipSAE_max ≥ 0.60, pDockQ2 ≥ 0.23` as the Stage-1/2 default view (`ipSAE_max ≥ 0.75,
    pDockQ2 ≥ 0.50` clean tier for Stage 3), and verify zero inter-chain heavy-atom clashes.
  - **Separate directories & 3-tier interface-patch clustering:** Store `afdb_heterodimers/` and
    `afdb_homodimers/` in **separate directories** so 10–20× more abundant obligate symmetric
    homodimers never drown asymmetric heterodimers (sample roughly `2:1` or `1:1` hetero:homo within
    the multimer-distillation budget). Cluster in 3 tiers (`Fold/Fold-Pair → 3D Interface Patch
    Jaccard IoU ≥ 0.40 → Paired Seq50/90`) so promiscuous hub patches cannot monopolize capacity
    and alternative homodimer quaternary modes are preserved.
  - **Hard prerequisite:** Never mix `afdb_homodimers/` (or PDB homomers) into training until
    symmetric-chain permutation alignment is implemented in `losses.py` (Section 3.2).
- **`teddymer/` — Cleaved Multi-Domain AFDB Interfaces (OpenDDE / Proteina-Complexa):**
  - Take high-confidence multi-domain AFDB v4 monomers (`mean pLDDT ≥ 0.80`) segmented with **TED**
    (The Encyclopedia of Domains), **strictly restricting to contiguous single-segment TED domains**
    (rejecting discontinuous multi-segment domains so fake covalent bonds are never introduced across
    spatial gaps).
  - Identify domain pairs `(D_a, D_b)` within the same protein that form a genuine packed interface:
    `≥ 12` heavy-atom contacts `< 5 Å`, mean inter-domain `PAE < 5 Å`, each domain `≥ 50` residues
    with local domain `pLDDT ≥ 0.80`.
  - **Excise the connecting linker** (trim `≥ 6–8` residues on each side of the cleavage boundary so
    the two severed chain termini do not sit at a fake 1.3 Å covalent peptide bond distance!) and
    write `(D_a, D_b)` as a two-chain heterodimer (`entity_ids = [0, 1]`, `sym_ids = [0, 0]`,
    `is_distillation = True`).
  - Why high-value: zero extra folding GPU cost, and covers diverse asymmetric **eukaryotic**
    interfaces that complement the prokaryotic operon bias of AFDB heterodimers.

### 2.6 `abag_distill_asd_pilot/` $\to$ `abag_distill_lit/` — Ensemble-Consensus Ab–Ag Distillation

- **Phase A (`abag_distill_asd_pilot/`, immediate sandbox):** The ~30k ASD complexes already folded
  with **OpenDDE (v1 & v2)** and **ESMFold2**. Use immediately to calibrate consensus filters, build
  the Parquet pipeline, and run Pilot Ablations 1–2 while literature parsing proceeds.
- **Phase B (`abag_distill_lit/`, production replacement):** Literature-mined known Ab–Ag binder
  sequence pairs (Ab sequence + Ag sequence, no experimental structure), expected to exceed ASD in
  volume and **completely replace** `abag_distill_asd_pilot/` for final open checkpoints.
- **Mandatory preprocessing before folding literature-mined pairs:**
  1. **Antigen construct trimming (highest-ROI cleanup):** Papers typically cite a full-length
     UniProt accession (e.g., a 1,100-aa transmembrane receptor). Folding `VH + VL + full-length
     UniProt` frequently induces high-confidence teacher false positives docked onto the greasy
     N-terminal signal peptide or transmembrane helix. Automatically strip signal peptides and
     transmembrane/cytoplasmic segments (via UniProt feature annotations, SignalP, and DeepTMHMM),
     and trim to the soluble ectodomain (or annotated binding domain when reported in the paper).
  2. **Antibody normalization:** Run ANARCI/IMGT numbering to extract clean `VH` + `VL` (2 chains)
     or `VHH` (1 chain), rejecting truncated/frame-shifted sequences lacking conserved Cys23/Cys104
     or complete CDR-H3.
- **Cross-family ensemble consensus filter (OpenDDE v1/v2 + ESMFold2):**
  Because OpenDDE (Pairformer-based co-folding) and ESMFold2 (frozen ESMC-6B + pair-only recurrent
  trunk) come from **independent model families**, requiring cross-family structural agreement
  eliminates single-model "sticky-patch" memorized epitope false positives far more reliably than a
  single-teacher `ipTM` cut:
  1. **Cross-family DockQ consensus:** Compute DockQ between the top-ranked OpenDDE (v2, or best of
     v1/v2) prediction and the top-ranked ESMFold2 prediction; require **`consensus_dockq ≥ 0.50`**
     (sweep `0.40 / 0.50 / 0.65` in Pilot Ablation 1; optionally keep the higher-confidence or
     OpenDDE-v2 structure as the emitted coordinates).
  2. **Confidence floor:** Teacher interface score (`ipSAE` / `ipTM`) above threshold (`≥ 0.65–0.75`)
     and mean heavy-atom `pLDDT ≥ 0.75` across IMGT CDR loops.
  3. **CDR-mediated paratope verification:** Require `≥ 70%` of antibody interface residues
     (`< 5 Å` heavy-atom contact to antigen) to lie within IMGT CDR1/2/3 loops, with **CDR-H3
     contributing `≥ 3` contacting residues** (drops framework-to-antigen docking artifacts).
  4. **Clash gate:** Zero severe inter-chain backbone clashes (`CA–CA < 3.0 Å`) and `< 2%` heavy-atom
     clash rate (`< 2.0 Å` across chains).
  5. **3-tier epitope-aware clustering & deduplication:** Cluster accepted complexes as
     `Antigen_Seq40 → 3D Epitope Patch (contact-residue Jaccard IoU ≥ 0.40) → Clonotype (CDR-H3_85%)`
     so a single immunodominant patch on a heavily studied antigen (e.g., SARS-CoV-2 RBD, influenza
     HA) cannot crowd out cryptic/subdominant epitopes.
- **Round-2 expansion (TorchFold-style):** After Stage 5 produces a strong `oplm-fold` checkpoint,
  re-fold/re-score rejected or single-teacher-ambiguous literature pairs with `oplm-fold` added to
  the consensus vote to produce a versioned Round-2 distillation release.

### 2.7 Synthetic Negative / Non-Interacting Multi-Chain Pairs

- **Why essential:** If 100% of multi-chain training crops are bound complexes, the folding trunk
  learns a hard prior *"two chains in input $\implies$ smash into an interface"*, severely degrading
  binder vs. non-binder discrimination and inflating false-positive `ipTM`.
- **Format & generation:** Prefer **on-the-fly dynamic negative pairing** inside `StructureDataset`
  / `FoldTask` (`3–5%` of multimer training draws, pairing two chains drawn from distinct 40%
  clusters in `pdb_bioassemblies/` or `mgnify_long/`) rather than static negative Parquet shards
  (`O(N²)` pair diversity at zero disk footprint).
- **Loss semantics:**
  - Keep intra-chain coordinate supervision active (per-chain rigid alignment for `diffusion_mse`,
    intra-chain `smooth_lddt`, `plddt_loss`, and intra-chain `distogram`/`pae`/`pde`).
  - **Mask out inter-chain coordinate MSE** (no arbitrary penalty on relative rigid translation of
    non-binding chains).
  - **Supervise inter-chain `distogram_loss`, `pae_loss`, and `pde_loss` to the maximum
    distance/error bin** (`> 22 Å` distogram bin, `> 32 Å` PAE bin $\implies \text{ipTM} \to 0$).

### 2.8 Held-Out Evaluation Suites & Mandatory Pre-Sharding Leakage Screen

Build and freeze **all evaluation Parquet sets first** (Step 1 of the Section 5 runbook) so every
training and distillation corpus passes through the exact same screening database once.

- **Monomer benchmarks (`fold_monomer`):** `cameo`, `casp14`, `casp15_16` (all in
  `STRUCTURE_SCHEMA` Parquet).
- **Multimer & Ab–Ag benchmarks (`fold_complex`):**
  - `foldbench_pp` (general protein–protein interfaces).
  - `foldbench_abag` (standard FoldBench Ab–Ag split).
  - **`sabdab_post_cutoff` (critical for indirect teacher-leakage control):** Experimental SAbDab
    complexes deposited strictly *after* the latest training cutoff among OpenDDE v2, ESMFold2, and
    our PDB training snapshot (e.g., post-2024/2025 deposits). Report both overall DockQ and the
    **strictly unseen-antigen (`< 40%` antigen identity)** stratum so teacher memorization of older
    SAbDab epitopes cannot masquerade as genuine generalization.
- **Screening rules applied to EVERY training & distillation source before writing final shards:**
  - **General chains / interfaces:** Run MMseqs2 search (`--min-seq-id 0.4 -c 0.8 --cov-mode 0 -s 7.5
    --dbtype 1`) against all held-out monomer and multimer chains; drop matching monomer rows and
    any multimer sharing a homologous interface (PINDER-style paired-chain hit where both chains
    hit an eval complex at `≥ 40%` identity, or either chain hits a monomer eval target at `≥ 40%`).
  - **Ab–Ag exclusion:** Drop any training/distilled Ab–Ag complex (`sabdab/`,
    `abag_distill_asd_pilot/`, `abag_distill_lit/`) if **either**:
    1. Its antigen hits any held-out Ab–Ag eval antigen at **`≥ 70%` sequence identity** (also tag
       `40–70%` hits in metadata so strict `< 40%` unseen-antigen ablations are instant), **OR**
    2. Its heavy-chain **CDR-H3 has `≥ 85%` sequence identity at matched length** to any held-out
       eval antibody (matching `oplm-antibody-sequences v2.0.0` in
       [`../data.md`](../data.md#antibody-sequences)).

---

## 3. Required `oplm.fold` Codebase Upgrades Before Multi-Chain Runs

What is **already merged on `main` (`66dc2aa`)**:
- Multi-chain `STRUCTURE_SCHEMA`, `MolecularComplex`, `featurize_complex`, `OplmForFolding`
  (`entity_id`/`sym_id`/`asym_id` relpos, multi-chain LM rows), `ConfidenceHead` (`iptm`,
  `pair_chains_iptm`), planar $C_2$ side-chain symmetry resolution, `fold.min_distillation_plddt`,
  `fold.freeze_trunk`, cross-stage `train.init_from` overrides, in-loop EMA evaluation, and Phase 3
  single-B200 memory optimization (`5632` inference tokens / `2048` training crop).

Five focused code additions are needed in `src/oplm/fold/` before launching multi-chain / multimer
training (can be built in parallel while the high-storage environment prepares shards):

1. **Multi-chain cropping (`src/oplm/fold/data/crop.py`, `dataset.py`):**
   - `StructureDataset._read_unit` currently selects one chain uniformly and calls `crop_chain`.
   - Add `spatial_interface_crop` (pick center token uniformly from interface residues within
     `10–15 Å` of another chain, then take nearest `crop_size` tokens across all chains) and
     `crop_complex` accepting per-source `(contiguous_prob, spatial_prob, interface_prob)` weights
     (e.g., `0.25 / 0.75 / 0.0` for monomers per ESMFold2; `0.20 / 0.30 / 0.50` for multimers;
     `0.0 / 0.15 / 0.85` for Ab–Ag complexes so the epitope–paratope interface is almost always
     centered in the crop).
2. **Symmetric-chain permutation alignment (`src/oplm/fold/losses.py`):**
   - **Hard blocker before training on any homodimer/homomer.** Implement AF3 Algorithm 27 / Boltz-2
     chain-permutation alignment over interchangeable chains sharing `entity_id` (greedy anchor
     assignment or exact Hungarian matching for small copy counts) before `diffusion_mse`,
     `smooth_lddt`, `pae_loss`, and `pde_loss`. Without this, a physically perfect homodimer
     predicted with chains A and B swapped incurs catastrophic gradient spikes.
3. **Interface-weighted coordinate MSE (`src/oplm/fold/losses.py`, `src/oplm/config.py`):**
   - Add a configurable `interface_mse_weight` (default `0.0` in Stage 1, swept `1.0–2.0` in
     Stages 2–5, following TorchFold): compute the pre-crop interface atom mask (valid reference
     atoms within `10 Å` of a valid atom on another chain), perform standard global rigid
     alignment, and add `interface_mse_weight * interface_weighted_MSE` under the EDM noise weight.
4. **Per-source masking, column pruning, cluster weights & augmentations (`dataset.py`,
   `modeling_fold.py`, `losses.py`):**
   - **Column projection:** Pass `columns=list(STRUCTURE_SCHEMA.names)` (plus `sampling_weight`
     when present) to `ParquetFile.read_row_group` in `StructureDataset._read_unit` so optional
     provenance columns incur zero disk/RAM overhead.
   - **Per-source `min_distillation_plddt` + disorder confidence gating:** Allow `pdb_disordered/`
     to supervise coordinates down to `pLDDT = 0.0` without disabling `0.7` filtering on
     `mgnify_*` / `afdb_*`, and gate `ConfidenceHead` targets on disordered cross-distillation rows
     so IDRs remain low-pLDDT.
   - **Cluster-aware sampling (`sampling_weight`):** Support deterministic epoch-seeded acceptance
     from `sampling_weight` (or 1-cluster-per-row sampling) on skewed experimental sources
     (`pdb_bioassemblies/`, `sabdab/`).
   - **Augmentations:** Stochastic 50% `Fab -> Fv` truncation on `sabdab/`, and on-the-fly
     dynamic negative non-binder pairing with inter-chain distogram/PAE non-contact supervision.
5. **Complex evaluation harness (`src/oplm/fold/eval/`):**
   - Add `fold_complex` eval task (using the `DockQ` package for interface mapping and symmetric
     chain matching) reporting mean/median DockQ, `% DockQ ≥ 0.23` (acceptable), `% DockQ ≥ 0.49`
     (medium), `% DockQ ≥ 0.80` (high), `ipTM` / `ipSAE` ranking calibration, and binder vs.
     non-binder AUROC.

---

## 4. Staged Training Curriculum, Repetition Budget & Pilot Ablations

### 4.1 Repetition Math (Global Batch Size = `128`)

At global batch size `128` (`32` B200s × `batch_size=4`, matching
[`../../configs/fold/proof-w256.yaml`](../../configs/fold/proof-w256.yaml)), a `50k`-step Stage 1
sees **`6.4M` examples** (`80k` steps = `10.24M`):

| Source | Effective Unique Clusters | Share in Stage 1 | Draws in 50k Steps | Passes / Cluster | Risk Assessment |
|---|---:|---:|---:|---:|---|
| `pdb_bioassemblies/` | ~35k (40% id) | `30%` | `1.92M` | `~55×` | Healthy with random crops, 10% LM masking, `pair_dropout=0.25`, EDM noise |
| `mgnify_long/` + `short/` | ~8M–13M | `42%` | `2.69M` | `0.2–0.3×` | `< 1` epoch; zero memorization risk |
| `afdb_*dimers/` + `teddymer/` | ~1M–2M | `15%` | `0.96M` | `0.5–1.0×` | Broad interface coverage without over-repetition |
| `pdb_disordered/` | ~27k–44k | `5%` | `0.32M` | `~7–12×` | Sufficient to eliminate diffusion IDR helix hallucination |
| `sabdab/` + `abag_distill_*` | ~2k + ~15k–50k | `5%` | `0.32M` | `~6–18×` | Native trunk capacity for CDR interfaces **without** memorizing scaffolds (25% early would repeat SAbDab `>500×`!) |
| Dynamic negative pairs | `O(N²)` | `3%` | `0.19M` | `< 0.01×` | Calibrates non-contact PAE / `ipTM` |

### 4.2 Five-Stage Training Curriculum (48-Block Production Blueprint)

Stages chain cleanly through `train.init_from` with fresh optimizer/scheduler state at each stage
boundary (preserving ordinary + `hf_ema/` checkpoints at every stage boundary). Single-B200 memory
and timing anchors come from [`../FOLD.md`](../FOLD.md#inference-memory-and-maximum-length)
(`batch_size=1`, `diffusion_samples=8`, `diffusion_microbatch=4`): `crop=384` `8.1 GiB` (`1.24 s`),
`crop=768` `24.1 GiB` (`4.36 s`), `crop=1536` `88.0 GiB` (`17.59 s`), `crop=2048` `154.3 GiB`
(`30.84 s`).

| Stage | Crop | Steps (est.) | Data Mix Direction | Losses & Training Controls | Goal |
|---|---:|---:|---|---|---|
| **1 — Base Trunk & Geometry** | `384` | `50k–80k` | `30%` `pdb_bioassemblies`, `40%` `mgnify_long`, `2%` `mgnify_short`, `15%` multimer distill (`afdb_heterodimers` + `teddymer` + capped `afdb_homodimers`), `5%` `pdb_disordered`, `5%` Ab–Ag (`sabdab` + strict consensus distill), `3%` negative pairs | `loss_diffusion_mse: 4.0`, `loss_smooth_lddt: 1.0`, `loss_distogram: 0.03`, `loss_confidence: 1e-4`; `interface_mse_weight: 0.0`; `lr: 1e-3`, warmup linear | Build broad single-sequence fold, multimer, and nascent CDR-interface representations |
| **2 — Medium Context & Interfaces** | `768` | `15k–20k` | `35%` `pdb_bioassemblies`, `25%` `mgnify_long`, `22%` multimer distill (heavier hetero + `teddymer`), `5%` `pdb_disordered`, `8%` Ab–Ag, `5%` negative pairs | Enable `interface_mse_weight` (`1.0` from Ablation 5); test keeping/modulating `smooth_lddt`; `lr: 5e-4` | Learn full multi-domain & full `Fv`+antigen complex orientations |
| **3 — Long Context & Fidelity Anneal** | `1536` (or `2048`) | `5k–10k` | **Drop/sharply reduce noisy MGnify monomers** (SimpleFold/OpenDDE insight): `45%` `pdb_bioassemblies`, `10%` `afdb_swissprot_clean`, `20%` strict-tier multimer distill (`pDockQ2 ≥ 0.50` + `teddymer`), `5%` `pdb_disordered`, `15%` Ab–Ag, `5%` negative pairs | Lower LR (`2e-4` cosine decay); optional higher EDM noise `P_mean` for global complex docking | Snap local stereochemistry, side chains, and large-complex orientations to experimental fidelity |
| **4 — Confidence Calibration** | `1536` | `5k` | `60%` `pdb_bioassemblies`, `20%` `sabdab`, `10%` clean distill, `10%` **negative non-binder pairs** | **`fold.freeze_trunk: true`** (loads Stage-3 `hf_ema/`); trains `confidence_head` only (`pLDDT`, `PAE`, `PDE`, experimental `resolved`) | Calibrate `ipTM`, `ipSAE`, `pLDDT`, and binder vs. non-binder separation on deployment distribution |
| **5 — Ab–Ag Continuation (Decision Gate)** | `768–1536` | `3k–5k` | **Arm A (Unified candidate):** `50–60%` `sabdab` + Round-1/2 `abag_distill_lit`, `40–50%` general PDB + multimer + negative replay.<br>**Arm B (Specialist candidate):** `80%` Ab–Ag + `20%` general replay. | Unfreeze folding head from Stage-3/4 EMA; `interface_mse_weight: 2.0`; TorchFold higher-noise EDM schedule; optional quick Stage-4b confidence refresh | Resolve unified `oplm-fold` vs. dual `oplm-fold` + `oplm-fold-abag` release |

**Unified vs. `oplm-fold-abag` Specialist Decision Gate:**
- Ship **one unified checkpoint** (Stage 5 Arm A, or Stage 4 if Stage 5 adds negligible gain) if
  general folding stays within **`-0.005` monomer TM-score** and **`-0.01` FoldBench-PP DockQ
  success** of Stage 4 while capturing `≥ 90%` of Arm B's Ab–Ag DockQ gain.
- Ship **both** `oplm-fold` (Stage 4 general checkpoint) **and** `oplm-fold-abag` (Stage 5 Arm B)
  if Arm B beats Arm A by **`≥ +3–5` percentage points** on `% DockQ ≥ 0.23` over `foldbench_abag`
  and `sabdab_post_cutoff` (or if Arm A regresses general benchmarks beyond tolerance).

### 4.3 Five Pilot Ablations to Run First (24-Block `pair_width=256`, `crop=384 → 768`)

Run these cheap, controlled ablations on the 24-block head before committing 48-block multi-node
compute:

1. **Ab–Ag Ensemble Consensus Precision vs. Volume Curve:** Using `abag_distill_asd_pilot/` (your
   ~30k OpenDDE v1/v2 + ESMFold2 folds), sweep strict (`consensus_dockq ≥ 0.65`, top ~5k),
   medium (`≥ 0.50`, ~15k), and permissive (`≥ 0.35` or single-teacher `ipTM`, ~30k) cuts, scored
   on `foldbench_abag` and `sabdab_post_cutoff`. Single-sequence models have no MSA rescue, so false
   epitopes typically hurt faster than smaller volume.
2. **Early Ab–Ag Inclusion vs. Stage-5-Only Fine-Tuning + Replay Ratio:** Compare `5%` Ab–Ag from
   Stage 1 vs. `0%` until Stage 5, and sweep Stage-5 general replay (`20%` vs. `40%` vs. `60%`) to
   quantify the exact Ab–Ag vs. general-folding Pareto frontier.
3. **Multimer Distillation Source Value:** Compare PDB multimers only vs. `+ afdb_heterodimers /
   afdb_homodimers` vs. `+ teddymer`, plus `1:1` vs. `2:1` hetero:homo ratio, scored on
   `foldbench_pp` DockQ and monomer `cameo`/`casp15_16` TM-score.
4. **Disordered Cross-Distillation & Negative Pairs:** Compare `0%` vs. `5%` `pdb_disordered/`
   (measuring spurious secondary structure / $R_g$ on unresolved-loop targets + monomer lDDT) and
   `0%` vs. `3–5%` dynamic negative pairs (measuring binder vs. non-binder `ipTM` AUROC).
5. **Interface Loss, Noise Schedule & Crop Ratio:** Sweep `interface_mse_weight` (`0` vs. `1` vs.
   `2`), TorchFold higher-$P_{\text{mean}}$ EDM noise during multimer/Ab–Ag steps, and monomer
   `contiguous:spatial` crop probability (`0.25:0.75` per ESMFold2 vs. current `0.50:0.50`).

---

## 5. Ordered Execution Runbook (High-Storage Prep Session)

Execute in this exact order when starting data work in the high-storage environment:

1. **Freeze evaluation manifests & build the anti-leakage screening DB first.**
   - Convert `cameo`, `casp14`, `casp15_16`, `foldbench_pp`, `foldbench_abag`, and
     `sabdab_post_cutoff` into `STRUCTURE_SCHEMA` Parquet files.
   - Export all eval chain sequences (for MMseqs2 40%/70% screening) and eval heavy-chain CDR-H3
     sequences (for 85% CDR-H3 screening). Never change eval definitions after training starts.
2. **Process the small, high-leverage pilot corpora first (unblocks 24-block ablations immediately).**
   - Expand wwPDB biological assemblies $\to$ filter $\to$ 40% cluster $\to$ screen against Step 1
     evals $\to$ shuffle $\to$ write `pdb_bioassemblies/` (`256–512` rows/group, `zstd`).
   - Extract `sabdab/` (with IMGT `Fv` boundaries) and optional `pdb_peptides/`, screened against
     Step 1 Ab–Ag evals.
   - Run the OpenDDE (v1/v2) vs. ESMFold2 consensus DockQ + CDR-contact + clash pipeline over your
     existing ~30k folded ASD complexes $\to$ emit `abag_distill_asd_pilot/` (recording
     `consensus_dockq`, `teacher_iptm`, `teacher_ipsae` so Ablation 1 can slice thresholds cleanly).
   - Validate every emitted directory with `validate_shard_with_oplm()` (Section 1.5).
3. **Download & convert monomer distillation + disordered cross-distillation.**
   - Pull OpenFold3 AWS Open Data `pdb_disordered/` (~27k–44k) and MGnify `mgnify_long/` +
     `mgnify_short/` (structure files only, no MSAs).
   - Pull AFDB v4 SwissProt for `afdb_swissprot_clean/` (`pLDDT ≥ 0.85`, `std < 0.15`).
   - Apply globularity (`> 0.5`), 40% cluster capping (`K ≤ 5–10`), Step 1 leakage screening,
     `pLDDT / 100.0` normalization, seeded global shuffle, and `256–512` row-group sharding.
4. **Download & convert multimer distillation (`afdb_heterodimers/`, `afdb_homodimers/`, `teddymer/`).**
   - Pull AFDB Proteome-Scale Quaternary Release (`10.64898/2026.03.27.714458`), filter by joint
     `ipSAE` + `pDockQ2 ≥ 0.23`, interface-cluster, screen against Step 1 evals, and write
     heterodimers and homodimers to separate directories.
   - Run TED domain segmentation on high-confidence multi-domain AFDB monomers (`pLDDT ≥ 0.80`),
     excise `≥ 5–8` aa linkers on packed domain pairs (`PAE < 5 Å`, `≥ 12` contacts), screen, and
     emit `teddymer/`.
5. **Fold, consensus-filter, and swap in `abag_distill_lit/` to replace ASD.**
   - As literature mining finishes, apply UniProt/SignalP/DeepTMHMM ectodomain trimming + ANARCI
     `VH`/`VL`/`VHH` normalization, fold with OpenDDE v2 + ESMFold2, apply the Ablation-1-calibrated
     consensus filter + Step 1 leakage screen, and emit `abag_distill_lit/` to completely replace
     `abag_distill_asd_pilot/` for final production checkpoints.
