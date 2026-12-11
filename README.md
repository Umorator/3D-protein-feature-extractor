# 3D-protein-feature-extractor

**Proteome → localization filter → 3D structures → structural features**
(package name: `secretome3d`)

`secretome3d` takes a whole-proteome FASTA file, identifies putatively secreted
proteins by their N-terminal signal peptides (Sec and Tat routes), fetches their
AlphaFold-predicted structures, and extracts a set of structural descriptors
relevant to secretion competence and folding behavior.

Demo runs for the *Bacillus subtilis* 168, *Escherichia coli* K-12 and
*Saccharomyces cerevisiae* S288C reference proteomes are included in
`results/`.

![Rotating protein colored by relative solvent accessibility](results_survey/protein_rotation.gif)

*WprA (P54423), a secreted cell-wall protein of B. subtilis — Cα trace colored
by relative solvent accessibility, rendered and animated with matplotlib.*

## Quick start

```bash
pip install -e ".[dev]"

# Full pipeline on a UniProt proteome FASTA
secretome3d run --fasta data/bsubtilis.fasta --out results --label bsubtilis

# Demo mode: cap the number of processed proteins
secretome3d run --fasta data/ecoli.fasta --out results --label ecoli --max 25

# Sec-pathway only (exclude twin-arginine Tat substrates)
secretome3d run --fasta data/bsubtilis.fasta --out results --label bsubtilis --sec-only

# Localization survey: secreted vs membrane vs cytoplasmic, balanced sampling
secretome3d survey --fasta data/bsubtilis.fasta --out results_survey --label bsubtilis --per-class 300
python cluster_localization.py results_survey   # UMAP + k-means + per-class figures
```

## Localization survey (B. subtilis 168 + E. coli K-12 + S. cerevisiae S288C)

`survey` classifies the whole proteome into secreted / membrane / cytoplasmic
(`localization.py`: signal peptide detection, then multi-pass TM check — the
SP-vs-TM-anchor confounder — then single-pass TM), samples balanced classes,
and computes descriptors. `cluster_localization.py` merges curated UniProt
subcellular-location annotations (ground truth), benchmarks the heuristic
against them, and runs UMAP + k-means (UMAP via umap-learn, PCA fallback in
pure numpy).

Dataset per host (UniProt reviewed proteomes; annotation counts from the
UniProt subcellular-location + keyword parser in `annotations.py`, heuristic
class sizes from `localization.py`):

| Host | Proteome size | Annotated membrane | Annotated cytoplasmic | Annotated secreted | Heuristic secreted | Heuristic membrane | Heuristic cytoplasmic |
|---|---|---|---|---|---|---|---|
| *B. subtilis* 168 | 4,288 | 1,208 | 571 | 217 | 139 | 1,001 | 3,148 |
| *E. coli* K-12 | 4,403 | 1,294 | 654 | 308 | 148 | 1,023 | 3,232 |
| *S. cerevisiae* S288C | 6,067 | 1,874 | 1,532 | 198 | 35 | 1,493 | 4,539 |

The heuristic works well for bacterial Sec/Tat signal peptides but misses most
yeast secreted proteins (35 of 198 annotated): eukaryotic signal peptides are
more variable and the strict bacterial-tuned rules are conservative there.

## Localization classifier (ready to use)

A gradient-boosted classifier trained on the 20 structural descriptors predicts
secreted / membrane / cytoplasmic localization from a PDB file:

```bash
python train_classifier.py                          # train + 5-fold CV report
python predict_localization.py path/to/structure.pdb
```

5-fold stratified cross-validation on 1,412 UniProt-annotated proteins
(membrane 987 / cytoplasmic 256 / secreted 169) across the three hosts:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Secreted | 0.66 | 0.41 | 0.51 |
| Membrane | 0.85 | 0.91 | 0.88 |
| Cytoplasmic | 0.75 | 0.74 | 0.74 |
| **Accuracy** | | | **0.82** |

Top features: `largest_hydrophobic_patch_frac`, `surface_hydrophobic_frac`,
`nterm_exposure`, `mean_plddt`, `surface_charged_frac` — the interpretable
surface-chemistry descriptors dominate. The hard class is secreted vs
cytoplasmic (both are soluble globular folds), consistent with the biology.

Observed on ~1,400 annotated proteins with structures:

- Heuristic vs UniProt annotation agreement: ~71% overall (73% B. subtilis,
  69% E. coli, 72% S. cerevisiae). Main error mode: true signal peptides
  missed by the strict N-region rules — SignalP fixes this.
- Clear class differences in descriptor distributions: membrane proteins have
  ~2x the surface hydrophobic fraction (median 0.43 vs 0.19-0.22), ~3x larger
  contiguous hydrophobic patches, and half the surface charged fraction;
  secreted proteins have near-fully exposed N-termini (median rel. ASA 0.78
  vs 0.14 cytoplasmic) and higher RCO.
- Unsupervised k-means (k=3) reaches silhouette ~0.21 on 20 descriptors —
  separation is real but continuous, dominated by the protein-size axis.

## Learned structure embeddings (ESM-IF1)

`embeddings.py` extracts 512-dim structure embeddings with the ESM-IF1
inverse-folding encoder (GVP-GNN over backbone geometry), cached as `.npy`
per protein. `cluster_embeddings.py` runs the same UMAP + k-means analysis.

## Representation comparison (manual vs RCC vs ESM-IF1)

`compare_representations.py` aligns the three feature blocks on the annotated
subset (1,412 proteins) and evaluates each one, plus combinations, with UMAP,
silhouette, and a gradient-boosted classifier under 5-fold stratified CV:

| Representation | Dims | Silhouette | CV accuracy | Macro F1 |
|---|---|---|---|---|
| Manual descriptors | 20 | 0.042 | 0.819 | 0.711 |
| RCCs | 26 | −0.018 | 0.715 | 0.515 |
| ESM-IF1 embeddings | 512 | −0.003 | 0.800 | 0.685 |
| Manual + RCC | 46 | 0.018 | 0.816 | 0.707 |
| Combined | 558 | −0.002 | **0.835** | **0.737** |

Figures: `representations_umap.png` (one UMAP per representation, colored by
UniProt class) and `representations_importance.png`.

Feature importance of the combined model, grouped by source: **ESM-IF1 51%,
manual 45%, RCC 4%**. The top individual features are
`largest_hydrophobic_patch_frac` (0.159) and `surface_hydrophobic_frac`
(0.148), then `mean_plddt` and — notably — `rcc_5` (the class of 5
consecutive residues in a contact clique, 0.032), the single highest-ranked
RCC. Takeaways:

- Hand-crafted surface descriptors remain the strongest *interpretable*
  signal; ESM-IF1 embeddings contribute complementary fold information and
  push the combined model to 0.835 accuracy.
- RCCs alone carry moderate signal (0.715 accuracy with only 26 dimensions)
  and add a small orthogonal contribution — `rcc_5` ranks #4 overall — but
  most of their information is redundant with the manual descriptors.
- Unsupervised (k=3) silhouettes tell the same story: 0.21 for descriptors,
  0.28 for ESM-IF1 embeddings. The membrane-vs-soluble axis is the dominant
  structure in all representations; secreted vs cytoplasmic remain hard to
  separate without supervision, which matches the biology (translocation
  happens unfolded, so their mature folds look alike).

## Refinement (OpenMM / AMBER14)

`refinement.py` energy-minimizes predicted structures with AMBER14 in OpenMM
(the same Amber relaxation that ends the AlphaFold pipeline) and validates
before/after with pure-numpy proxies: heavy-atom clashes (MolProbity-style
0.4 Å overlap), Ramachandran favored fraction from backbone dihedrals,
potential energy, and Cα RMSD (fold-preservation check).

Demo run (`python refine_demo.py 3`, 17 representative proteins across the
three localization classes):

| Metric | Before | After |
|---|---|---|
| Potential energy (kJ/mol) | +15,146 | −3,880 |
| Heavy-atom clashes (total) | 11 | 25 |
| Ramachandran favored (mean) | 0.96 | 0.95 |
| Cα RMSD (fold drift) | — | 0.73 Å (max 1.25 Å) |

Interpretation: refinement removes the large unfavorable potential energy
(strained local geometry) while preserving the fold (RMSD < 1.3 Å). Clash
and Ramachandran proxies barely move because AlphaFold DB models already
include the Amber relax step from the original pipeline — so refinement
here acts as verification that the models are simulation-ready, which is
the honest story for raw predictions that have *not* been pre-relaxed.

## Pipeline stages

| Stage | Module | What it does |
|---|---|---|
| 1. Parse | `proteome.py` | Reads UniProt-style FASTA, extracts accessions |
| 2. Filter | `secretion.py` / `localization.py` | Rule-based signal peptide + TM helix detection (Sec / Tat / membrane) |
| 3. Structure | `structures.py` | Fetches AlphaFold DB models via the EBI API (pLDDT in B-factors) |
| 4. Describe | `descriptors.py` + `sasa.py` | 20 structural descriptors: geometry, SASA/surface chemistry, shape (pure numpy) |
| 4b. RCC | `rcc.py` | Residue Cluster Classes: 26 local-motif frequencies from maximal cliques of the Cα contact graph (pure numpy) |
| 5. Embed | `embeddings.py` | ESM-IF1 inverse-folding encoder embeddings (optional, needs torch + fair-esm) |
| 6. Refine | `refinement.py` | AMBER14 energy minimization + clash/Ramachandran validation (OpenMM) |
| 7. Analyze | `cluster_localization.py` / `cluster_embeddings.py` / `compare_representations.py` | UMAP + k-means + silhouette vs curated UniProt labels; per-representation benchmark with feature importance |

## Descriptors

| Descriptor | Rationale |
|---|---|
| `mean_plddt` | AlphaFold per-residue confidence; quality filter and disorder proxy |
| `relative_contact_order` (RCO) | Topological complexity; correlates with ln(folding rate) (Plaxco et al. 1998) |
| `absolute_contact_order` (ACO) | Size-corrected contact order (Ivankov et al. 2003) |
| `long_range_order` (LRO) | Fraction of long-range contacts; folding-rate predictor (Gromiha & Selvaraj 2001) |
| `radius_of_gyration` | Structural spread of the Cα trace |
| `compactness` | Rg / L^(1/3); folded globular proteins cluster around 2.2 |
| `nterm_exposure` | Centroid distance of the first 15 Cα atoms, normalized by Rg — proxy for exposure of the signal-peptide junction |
| `sasa_total` / `sasa_per_residue` | Solvent-accessible surface area (Shrake-Rupley, pure numpy, 1.4 Å probe) |
| `surface_hydrophobic_frac` | Fraction of surface residues (rel. ASA > 0.25) that are hydrophobic — expected high for membrane proteins (lipid-facing surfaces) |
| `surface_charged_frac` | Fraction of surface residues that are charged |
| `buried_hydrophobic_frac` | Fraction of hydrophobic residues that are buried — high for globular soluble proteins |
| `largest_hydrophobic_patch_frac` | Largest spatially contiguous hydrophobic surface patch (Cα ≤ 7 Å adjacency), fraction of surface — aggregation/membrane signature |
| `nterm_sasa` | Mean relative ASA of the first 15 residues — SASA-based N-terminal exposure |
| `surface_roughness` | Std of relative ASA across surface residues |
| `asphericity` / `acylindricity` / `shape_anisotropy` | Gyration-tensor shape descriptors (0 = sphere … 1 = rod) |
| `contact_density` | Cα contacts per residue — packing density |
| `dipole_moment` | Charge dipole of the fold (K/R = +1, D/E = −1 at Cα positions), normalized by Rg |

All descriptors are derived from the 3D structure (coordinates, atom
elements and residue identities read from the PDB); none is sequence-only.

## Feature representations and dimensions

Every protein with a structure is represented by three complementary feature
blocks, aligned per accession and usable independently or concatenated:

| Block | Dims | Source | What it encodes |
|---|---|---|---|
| Manual descriptors | 20 | `descriptors.py` + `sasa.py` (pure numpy) | Global geometry (Rg, compactness, gyration-tensor shape), topology (contact order/density), surface chemistry (SASA, hydrophobic/charged surface fractions, hydrophobic patches), N-terminal exposure |
| RCCs | 26 | `rcc.py` (pure numpy, Tomita clique enumeration) | Residue Cluster Classes — local structural motifs from the Cα contact graph (Smole et al., *Entropy* 2020, 22(4):472): all *maximal* cliques of sizes 3–6, classified by their sequence-adjacency run pattern into the 26 possible classes (integer partitions of 3, 4, 5, 6), e.g. `[2,2]` = two contacting sequence-adjacent pairs, `[3]` = three consecutive residues in a contact triangle. Stored as normalized frequencies |
| ESM-IF1 embeddings | 512 | `embeddings.py` (torch + fair-esm) | Mean-pooled encoder output of the ESM-IF1 inverse-folding GVP-GNN over backbone geometry — learned fold representation without hand-crafted assumptions |

The three blocks measure different things: manual descriptors are *global and
interpretable*, RCCs are *local topology counts*, ESM-IF1 is a *learned*
representation. `compare_representations.py` benchmarks each block (and their
concatenation) on localization with UMAP, silhouette and a cross-validated
classifier, and reports feature importance grouped by source.

### RCC approximation note

The paper's best-performing contact graph used 7–8 Å without side-chain
atoms; we approximate it with the Cα trace at 8 Å, which keeps the pipeline
dependency-free and consistent with the rest of the contact-based descriptors.
Class counts and enumeration follow the paper (maximal cliques via the Tomita
algorithm; reference code: https://github.com/C3-Consensus/RCC).

## Caveats

- The signal peptide filter is a transparent, dependency-free heuristic. For
  publication-grade filtering, replace it with SignalP 6.0 output (the filter
  step is a separate module to make this swap easy).
- UniProt annotations used as ground truth are **not exclusively
  experimental**: they mix evidence levels (ECO codes). Both reference
  proteomes are ~100% reviewed (Swiss-Prot), but reviewed ≠ experimentally
  validated — many annotations are propagated by homology (ECO:0000250) or
  sequence-model rules (ECO:0000255). Restricting the benchmark to
  experimental-only annotations (ECO:0000269; 365 and 803 proteins for
  B. subtilis / E. coli) drops heuristic agreement to ~50% / ~67% — partly
  because agreement with propagated labels measures agreement with *other
  predictors*, not with truth.
- Folding-rate predictors from the literature (FOLD-RATE, FoldRate, K-Fold)
  were trained on small sets of mostly cytosolic two-state folders; treat
  derived metrics as features, not absolute truth.
- Contact order measures topology, not kinetics per se; use it as a hypothesis
  input, not a conclusion.

## Tests

```bash
python -m pytest tests/ -v
```

## License

MIT
