# 3D-protein-feature-extractor

**Proteome → localization filter → 3D structures → structural features**
(package name: `secretome3d`)

`secretome3d` takes a whole-proteome FASTA file together with its UniProtKB
(Swiss-Prot) subcellular-location annotations — including the evidence
information (ECO codes) carried in each annotation — assigns localization
classes (secreted / membrane / cytoplasmic), fetches the proteins'
AlphaFold-predicted structures, and extracts a set of structural features
relevant to localization, secretion competence and folding behavior.

Demo runs for the *Bacillus subtilis* 168, *Escherichia coli* K-12 and
*Saccharomyces cerevisiae* S288C reference proteomes are included in
`results/`.

![Rotating protein colored by relative solvent accessibility](results_survey/protein_rotation.gif)

*WprA (P54423), a secreted cell-wall protein of B. subtilis — Cα trace colored
by relative solvent accessibility, rendered and animated with matplotlib.*

## Quick start

```bash
pip install -e ".[dev]"

# Localization survey: secreted vs membrane vs cytoplasmic, balanced sampling
# from UniProtKB annotations (see below for how to get the annotations TSV)
secretome3d survey --fasta data/bsubtilis.fasta \
    --annotations data/bsubtilis_annotations.tsv \
    --out results_survey --label bsubtilis --per-class 300

# Only experimentally-evidenced annotations (ECO:0000269)
secretome3d survey --fasta data/bsubtilis.fasta \
    --annotations data/bsubtilis_annotations.tsv \
    --out results_survey --label bsubtilis --experimental-only

python cluster_localization.py results_survey   # UMAP + k-means + per-class figures
```

The annotations TSV is a UniProt export of the reference proteome with the
fields *Entry*, *Entry Name*, *Subcellular location [CC]* and *Keywords*
(UniProt REST API, `uniprotkb` stream with `format=tsv&query=(proteome:XXXX)`);
both reviewed proteomes used here are ~100% Swiss-Prot curated.

## Localization survey (B. subtilis 168 + E. coli K-12 + S. cerevisiae S288C)

`survey` assigns each proteome entry to secreted / membrane / cytoplasmic
using the UniProtKB (Swiss-Prot) subcellular-location annotations parsed by
`annotations.py` (membrane wins over signal peptide, then secreted, then
cytoplasmic), samples balanced classes, fetches the AlphaFold DB structures
and computes the descriptors. `cluster_localization.py` runs UMAP + k-means
(UMAP via umap-learn, PCA fallback in pure numpy) on the result.

Dataset per host — how many proteins carry each subcellular-location
annotation (total annotated, and the subset with experimental evidence,
ECO:0000269, in parentheses):

| Host | Proteome size | Secreted | Membrane | Cytoplasmic |
|---|---|---|---|---|
| *B. subtilis* 168 | 4,288 | 217 (73) | 1,208 (183) | 571 (109) |
| *E. coli* K-12 | 4,403 | 308 (69) | 1,294 (601) | 654 (133) |
| *S. cerevisiae* S288C | 6,067 | 198 (66) | 1,874 (1,136) | 1,532 (1,113) |

Annotations without experimental evidence are still curated Swiss-Prot
assignments (propagated by homology, ECO:0000250; sequence-model rules,
ECO:0000255; or author statements). S. cerevisiae has markedly deeper
experimental coverage — it is a classic model organism.

## Localization classifier (ready to use)

A gradient-boosted classifier trained on the 20 structural descriptors predicts
secreted / membrane / cytoplasmic localization from a PDB file:

```bash
python train_classifier.py                          # train + 5-fold CV report
python predict_localization.py path/to/structure.pdb
```

5-fold stratified cross-validation on 2,510 UniProt-annotated proteins
(membrane 900 / cytoplasmic 898 / secreted 712) across the three hosts:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Secreted | 0.78 | 0.74 | 0.76 |
| Membrane | 0.80 | 0.71 | 0.75 |
| Cytoplasmic | 0.79 | 0.90 | 0.84 |
| **Accuracy** | | | **0.79** |

Top features: `surface_hydrophobic_frac`, `nterm_sasa`,
`largest_hydrophobic_patch_frac`, `surface_charged_frac`, `nterm_exposure` —
the interpretable surface-chemistry descriptors dominate.

Observed on the UniProt-annotated proteins with structures:

- Clear class differences in descriptor distributions: membrane proteins have
  ~1.8x the surface hydrophobic fraction (median 0.375 vs 0.21-0.27), ~3x
  larger contiguous hydrophobic patches than cytoplasmic proteins (0.075 vs
  0.027), and a lower surface charged fraction (0.27 vs 0.41); secreted
  proteins have near-fully exposed N-termini (median rel. ASA 0.78 vs 0.40
  cytoplasmic) and higher RCO (0.12).
- Unsupervised k-means (k=3) reaches silhouette ~0.18 on 20 descriptors —
  separation is real but continuous, dominated by the protein-size axis.

## Learned structure embeddings (ESM-IF1)

`embeddings.py` extracts 512-dim structure embeddings with the ESM-IF1
inverse-folding encoder (GVP-GNN over backbone geometry), cached as `.npy`
per protein. `cluster_embeddings.py` runs the same UMAP + k-means analysis.

## Representation comparison (manual vs RCC vs ESM-IF1)

`compare_representations.py` aligns the three feature blocks on the annotated
subset (2,510 proteins) and evaluates each one, plus combinations, with UMAP,
silhouette, and a gradient-boosted classifier under 5-fold stratified CV:

| Representation | Dims | Silhouette | CV accuracy | Macro F1 |
|---|---|---|---|---|
| Manual descriptors | 20 | 0.064 | 0.788 | 0.783 |
| RCCs | 26 | −0.003 | 0.658 | 0.656 |
| ESM-IF1 embeddings | 512 | 0.009 | 0.778 | 0.776 |
| Manual + RCC | 46 | 0.031 | 0.797 | 0.793 |
| Combined | 558 | 0.011 | **0.808** | **0.804** |

Figures: `representations_umap.png` (one UMAP per representation, colored by
UniProt class) and `representations_importance.png`.

Feature importance of the combined model, grouped by source: **manual 52%,
ESM-IF1 45%, RCC 3%**. The top individual features are
`surface_hydrophobic_frac` (0.133), `largest_hydrophobic_patch_frac` (0.126)
and `nterm_sasa` (0.091); `rcc_5` (the class of 5 consecutive residues in a
contact clique) is the highest-ranked RCC at #7. Takeaways:

- Hand-crafted surface descriptors are the strongest *interpretable* signal;
  ESM-IF1 embeddings contribute complementary fold information and push the
  combined model to 0.808 accuracy.
- RCCs alone carry moderate signal (0.658 accuracy with only 26 dimensions)
  and add a small orthogonal contribution — but most of their information is
  redundant with the manual descriptors.
- Unsupervised (k=3) silhouettes tell the same story: 0.18 for descriptors,
  0.25 for ESM-IF1 embeddings. The membrane-vs-soluble axis is the dominant
  structure in all representations; secreted vs cytoplasmic remain harder to
  separate, which matches the biology (translocation happens unfolded, so
  their mature folds look alike).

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
| 2. Label | `annotations.py` | UniProtKB (Swiss-Prot) subcellular-location annotations → secreted / membrane / cytoplasmic, with evidence parsing (ECO codes) |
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
| RCCs | 26 | `rcc.py` (pure numpy, Tomita clique enumeration) | Residue Cluster Classes — local structural motifs from the Cα contact graph (Corral-Corral, Chávez & Del Rio, *Comput. Biol. Chem.* 2015, doi:10.1016/j.compbiolchem.2015.07.010; enumeration and class counts per Smole et al., *Entropy* 2020, 22(4):472): all *maximal* cliques of sizes 3–6, classified by their sequence-adjacency run pattern into the 26 possible classes (integer partitions of 3, 4, 5, 6), e.g. `[2,2]` = two contacting sequence-adjacent pairs, `[3]` = three consecutive residues in a contact triangle. Stored as normalized frequencies |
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

- The localization labels come from UniProtKB subcellular-location
  annotations, which are **not exclusively experimental**: they mix evidence
  levels (ECO codes). All three reference proteomes are ~100% reviewed
  (Swiss-Prot), but reviewed ≠ experimentally validated — many annotations
  are propagated by homology (ECO:0000250) or sequence-model rules
  (ECO:0000255). Use `--experimental-only` to restrict to ECO:0000269
  annotations (counts per class are in the dataset table above).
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
