# VN-GAT-DOD v2 — anonymous code release

This repository contains the code, frozen data splits and result tables for the
manuscript **"VN-GAT-DOD v2: an inductive virtual-node graph network with
structured view dropout for cold-start drug response prediction"**, submitted for
double-blind review. It is released so that every number in the paper can be
re-derived from the shipped artifacts.

Nothing in this repository identifies the authors or their institutions. The
release contains no trained weights, no raw patient data and no internal
documents.

---

## 1. What the method does

VN-GAT-DOD v2 predicts the half-maximal inhibitory concentration (LN_IC50) of a
(drug, cell line) pair. A pair is represented by four cell-line views
(CRISPR knock-out, DNA methylation, proteomics, transcriptomics) and four drug
views (2D MACCS, 2D Morgan, 2D image, molecular graph).

* **Wide per-view encoder.** Each view is projected by a trainable encoder
  (`Linear -> LayerNorm -> GELU -> Dropout -> Linear -> LayerNorm`, `feat=128`,
  `enc_hidden=256`) optimised jointly with the regression objective. The z-score
  statistics are fitted on training entities only.
* **View-level structured dropout (DOD).** A gate predicts a drop probability per
  view; at least one view per side is always kept and the fusion weights are
  re-normalised over the kept views (`gate_reg_coef=0.25`). At inference a view
  whose raw input is identically zero receives an explicit zero weight, which is
  what makes missing-modality inference well defined.
* **Inductive VN-GAT.** A kNN graph is built over the *training* entities only and
  augmented with a virtual node; a gated cross-network bridge links the cell and
  drug graphs. Gradients flow to the graph encoder, but the graph itself never
  contains a test entity — this is what makes the model inductive (a transductive
  baseline such as MultiDRP cannot be evaluated in the cold-cell setting at all).
* **Pairwise interaction head.** `[z_c || z_d || z_c*z_d || s_c || s_d || per-view]`,
  with a width that does not depend on the number of entities, so `batch=1`
  inference is numerically equivalent to full-batch inference (max abs difference
  `4.5e-07`, see `results/tables/table4_ranking_deploy_gates.csv`).

## 2. Repository layout

```
.
├── src/
│   ├── model_v2.py            # VN-GAT-DOD v2 (encoder, DOD, VN-GAT, pairwise head)
│   ├── run_v2.py              # training + S0–S5 + batch-1 check + spectrum metrics
│   ├── splits.py              # frozen split generation and split_hash
│   ├── data_ind.py            # entity view encoding / cache layer
│   ├── data_loader.py         # the two feature readers used by the pipeline
│   ├── compat_patch.py        # optional stubs so the code runs without torch_sparse
│   ├── verify_preds.py        # independent re-derivation of every reported metric
│   ├── ctrp_seal.py           # CTRPv2 external validation (AUC regression)
│   ├── marker_v5.py           # tier-1 biomarker association test
│   ├── marker_testonly.py     # the same test restricted to unseen test cells
│   └── framework/             # attention, virtual-node GAT, small building blocks
├── splits/                    # frozen split indices (.npz) + split_manifest.json
│   └── ctrp_splits/           # CTRPv2 frozen splits
├── artifacts/
│   └── drug_view_cache.pt     # encoded image / graph drug views (no labels involved)
├── results/
│   ├── tables/                # Tables 1–4, split hashes
│   ├── ablation/              # graph-free ablation
│   ├── external_ctrp/         # CTRPv2 main / missing-modality / spectrum
│   ├── biomarkers/            # tier-1 marker tests (full panel and test-only)
│   ├── verification/          # prediction-table verification
│   ├── preds/                 # lossless prediction table (gzip)
│   └── INDEX.md               # file -> table map
├── tools/                     # scripts used to assemble the tables above
├── requirements.txt
└── LICENSE
```

## 3. Environment

Python 3.10+ with

```
pip install -r requirements.txt
```

`torch_sparse` / `torch_scatter` are **not** required: `src/compat_patch.py`
installs minimal pure-PyTorch stubs and is imported before any other local
module. A GPU is needed for training; gradients are accumulated in chunks, so
peak memory scales with the chunk size (`--chunk`) rather than with the number of
pairs. All verification and biomarker scripts run on CPU.

## 4. Data

The repository does not redistribute the raw resources. Download them from the
public sources and place them as follows:

```
data/
├── drug/
│   ├── new_drugresponse.csv      # (CELL_ID, DRUG_ID, value) LN_IC50, GDSC2
│   ├── 2dMACCS.csv               # drug fingerprints, indexed by DRUG_ID
│   └── 2dmorgan.csv
├── driver_crisprcas9.csv         # four cell-line views, indexed by CELL_ID
├── driver_methylation.csv
├── driver_proteomics.csv
├── driver_transcriptomics.csv
├── gdsc_drug_list.csv            # DRUG_ID -> DRUG_NAME
├── annotations/
│   └── mut_long.csv              # (cell_id, gene, protein_change) long table
└── external/
    └── ctrpv2_label.csv          # (ACH_ID, our_drug_id, value=AUC), CTRPv2
```

* GDSC2 / CCLE: <https://www.cancerrxgene.org/> and
  <https://depmap.org/portal/>. The four `driver_*` matrices are the
  GDSC-processed CCLE views restricted to the genes used by the baseline
  pre-processing.
* CTRPv2: <https://portals.broadinstitute.org/ctrp/>. The `value` column is the
  area under the dose-response curve; the binarised `label` column is never used.
* `mut_long.csv` is derived from the GDSC mutation table and is shipped for
  convenience (it contains no expression or response data).

Set `VNGAT_DATA=/path/to/data` if the directory lives elsewhere.

## 5. Quick checks (CPU only, a few minutes)

Re-derive every reported metric from the released prediction table:

```bash
python src/verify_preds.py            # -> runs/verify/verify_preds.json
```

This performs four checks: row order against the frozen `te` index, `y_true`
against the raw LN_IC50 values, an independent MSE / RMSE / MAE / R2 / PCC
recomputation, and a cold-cell leakage assertion (train ∩ test cell lines = 0 for
all five seeds).

Re-derive the strictly held-out biomarker table:

```bash
python src/marker_testonly.py         # -> runs/marker_v5_coldcell_testonly*.csv
```

## 6. Training and evaluation

One run (one variant, one scenario, one seed):

```bash
python src/run_v2.py --variant v2_Full --scenario random --seed 42 \
    --epochs 1000 --patience 150 --out-dir runs/random_s42
```

Five frozen seeds, both scenarios:

```bash
for s in 0 42 256 3407 114514; do
  for sc in random cold_cell; do
    python src/run_v2.py --variant v2_Full --scenario $sc --seed $s \
        --out-dir runs/v2_Full_${sc}_s${s}
  done
done
```

Ablation variants: `v2_Full`, `v2_RandomMask`, `v2_w/o_DOD`, `v2_w/o_Bridge`,
`v2_GraphFree_MLP`. Every run writes a JSON with the metrics, a `.pth` state
dict, a per-run prediction `.npz`, and the S0–S5 clinical-missingness results
(`S0_Full`, `S1_Drop1Omics_Random`, `S2_Drop2Omics_Random`, `S3_RNA_Only`,
`S4_Drop1Drug_Random`, `S5_Drop2Views_Cross`).

Each run also asserts that the loaded split matches `split_manifest.json` before
training starts, so a stale or mismatched index file cannot silently produce a
different number.

CTRPv2 external validation:

```bash
python src/ctrp_seal.py --model splits                       # freeze the splits
python src/ctrp_seal.py --model zero --scenario random --seed 0
python src/ctrp_seal.py --model v2   --scenario cold_cell --seed 42
```

## 7. Split hashes

`results/tables/split_hashes.csv` and `splits/split_manifest.json` list the
SHA256 of the sorted (CELL_ID, DRUG_ID) pairs of every test set. Regenerating the
splits from `data/drug/new_drugresponse.csv` must reproduce these hashes exactly:

```bash
python src/splits.py                      # rewrites splits/ and prints the hashes
```

| scenario | seed | split_hash (first 16) |
|---|---|---|
| random | 0 | `d708ad1ae312cc84` |
| random | 42 | `fe4f07bdd270aaee` |
| random | 256 | `0f33d8838beac730` |
| random | 3407 | `b66b735f4594cd4f` |
| random | 114514 | `0d9182f439be785a` |
| cold_cell | 0 | `f980bba9d936611f` |
| cold_cell | 42 | `5c69d1e4d86f1c44` |
| cold_cell | 256 | `f496b6331cce055e` |
| cold_cell | 3407 | `24c35f39dd066d75` |
| cold_cell | 114514 | `ff9f898443a64e17` |

## 8. Reported results

Five frozen seeds, mean ± SD. `random` splits pairs at random; `cold_cell` holds
out 20% of the cell lines (257 lines, zero overlap with training entities).

| model | params | random MSE | random R2 | cold-cell MSE | cold-cell R2 |
|---|---|---|---|---|---|
| zero-parameter bound | 0 | 0.7251 ± 0.0109 | — | 1.1417 ± 0.1180 | — |
| MultiDRP (transductive) | 16.15 M | 0.2258 ± 0.0152 | 0.9666 | n/a | — |
| DeepFusionCDR | 0.79 M | 0.8738 ± 0.0494 | 0.8706 | 0.9527 ± 0.1027 | 0.8583 |
| BANDRP | 6.31 M | 0.0994 ± 0.0047 | 0.9853 | 0.2088 ± 0.0151 | 0.9689 |
| **VN-GAT-DOD v2** | 4.27 M | **0.0652 ± 0.0034** | **0.9903** | **0.1630 ± 0.0159** | **0.9758** |

Ablation (random splits, paired t-test over the five seeds):

| variant | MSE | delta vs full | p | p (Holm) |
|---|---|---|---|---|
| v2_Full | 0.0652 | — | — | — |
| v2_w/o_DOD | 0.0681 | +4.4% | 0.4663 | 0.9326 |
| v2_w/o_Bridge | 0.0663 | +1.8% | 0.7445 | 0.9326 |
| v2_RandomMask | 0.0865 | +32.7% | 0.0048 | 0.0143 |
| v2_GraphFree_MLP | 0.0692 | +6.2% | 0.0833 | — |

`v2_GraphFree_MLP` removes the graph module but keeps the retrieval head; the
difference is not significant on random splits and becomes significant in the
cold-cell setting (0.0692 vs 0.0652, +21.5%, p = 0.0009), where the kNN graph
over training entities carries most of the information a new cell line lacks.

Clinical missingness (MSE under view dropout, random splits) shows why the
structured dropout matters: keeping RNA-seq only (S3) raises the error of the
full model to 0.2238, versus 11.2349 for BANDRP — the degradation factor is 3.4
against 113. Complete tables are in `results/tables/table3_*.csv`.

On the independent CTRPv2 resource (AUC regression, 27,433 pairs) the model
reaches 0.00472 ± 0.00030 (random) and 0.00828 ± 0.00062 (cold-cell). Random
splits improve over BANDRP by 13.5% (paired t = -5.04, p = 0.0073); cold-cell
accuracy is on par with BANDRP (p = 0.61), while the degradation under missing
modalities and the ranking quality are better.

## 9. Reproduction notes

* The frozen split indices are shipped, so training does not depend on the
  random-number generator of a particular PyTorch build. `run_v2.py` refuses to
  start if a split hash does not match the manifest.
* `artifacts/drug_view_cache.pt` holds the encoded image and graph drug views.
  They are produced by per-drug reconstruction models that never see response
  labels, so the cache carries no label information; it is shipped so that the
  reported numbers can be reproduced without the original image and graph assets.
  Regenerating it (`data_ind.build_views`) requires those assets, which are not
  redistributed.
* `src/data_loader.py` keeps only the two feature readers used here. Column
  handling, file naming and the z-scoring rule are identical to the upstream
  baseline loader; the two implementations were checked to return identical
  arrays on the released data.
* The BANDRP, MultiDRP and DeepFusionCDR implementations are third-party
  baselines and are not redistributed. Their per-run metrics are provided in
  `results/`, and `src/ctrp_seal.py --model banrp` expects a checkout of the
  baseline via `VNGAT_BANDRP_DIR`.

## 10. License

MIT, see `LICENSE`.
