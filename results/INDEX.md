# Result index

Every file below was produced by a script in `src/` and is copied verbatim from
the run directory of the reported experiments. Column names are kept as emitted
by those scripts; the two assembly tools in `tools/` only relabel category
strings and never touch a numeric cell (they assert this on write).

| file | paper item | produced by |
|---|---|---|
| `tables/table1_main.csv` | Table 1 — main comparison, 5 seeds | `src/run_v2.py`, baseline runs |
| `tables/table1_deepfusion_random.csv` | provenance of the DeepFusionCDR row (per-seed MSE / R2 / PCC / seconds / split hash) | `tools/fill_table1_deepfusion.py` |
| `tables/table2_v2_ablation.csv` | Table 2 — ablations, paired t-test + Holm | `src/run_v2.py` (5 variants) |
| `tables/table3_missing_random.csv` | Table 3 — S0–S5 clinical missingness, random splits | `src/run_v2.py` |
| `tables/table3_missing_cold_cell.csv` | Table 3 — S0–S5, cold-cell splits | `src/run_v2.py` |
| `tables/table3_tests_random.csv` | Table 3 — paired significance, random | `src/run_v2.py` |
| `tables/table3_tests_cold_cell.csv` | Table 3 — paired significance, cold-cell | `src/run_v2.py` |
| `tables/table4_ranking_deploy_gates.csv` | Table 4 — spectrum ranking (rho, NDCG@10) and batch-1 equivalence | `src/run_v2.py` |
| `tables/split_hashes.csv` | split integrity, all seeds and scenarios | `src/splits.py` |
| `ablation/seal_graphfree_main.csv` | Supplementary — graph-free ablation, per-seed MSE / R2 / PCC | `src/run_v2.py --variant v2_GraphFree_MLP` |
| `ablation/seal_graphfree_tests.csv` | Supplementary — graph-free paired test | `src/run_v2.py` |
| `external_ctrp/ctrp_c2_main.csv` | Supplementary — CTRPv2 zero-parameter bound | `src/ctrp_seal.py --model zero` |
| `external_ctrp/ctrp_c3_main.csv` | Supplementary — CTRPv2 main accuracy | `src/ctrp_seal.py --model v2` |
| `external_ctrp/ctrp_c3_tests.csv` | Supplementary — CTRPv2 paired tests | `src/ctrp_seal.py` |
| `external_ctrp/ctrp_c4_tests_random.csv` | Supplementary — CTRPv2 missing-modality degradation, random | `src/ctrp_seal.py` |
| `external_ctrp/ctrp_c4_tests_cold_cell.csv` | Supplementary — CTRPv2 missing-modality degradation, cold-cell | `src/ctrp_seal.py` |
| `external_ctrp/ctrp_c5_spectrum.csv` | Supplementary — CTRPv2 spectrum ranking | `src/ctrp_seal.py` |
| `biomarkers/seal_marker_tier1.csv` | Supplementary — tier-1 biomarker test, full panel | `src/marker_v5.py` |
| `biomarkers/marker_v5_coldcell_testonly.csv` | Supplementary — tier-1 test on unseen test cells only | `src/marker_testonly.py` |
| `biomarkers/marker_v5_coldcell_testonly_perseed.csv` | same, per-seed detail | `src/marker_testonly.py` |
| `biomarkers/marker_v5_coldcell_testonly_oof.csv` | same, 5-fold pooled out-of-fold reference | `src/marker_testonly.py` |
| `verification/seal_verify_preds.csv` | verification of the prediction table (row alignment, label truth, metric recomputation, leakage) | `src/verify_preds.py` |
| `preds/preds_v2_jbhi_verified.csv.gz` | lossless prediction table, 427,905 rows = 5 seeds × (28,527 random + 57,054 cold-cell) | `src/run_v2.py` + export step |

## Notes on column names

* `MSE`, `R2`, `PCC` are computed on the held-out test pairs of the frozen split.
* `rel_zero_pct` / `rel_bandrp_pct` are relative MSE changes against the
  zero-parameter bound and against BANDRP; negative values mean lower error.
* `ratio_v2` / `ratio_banrp` in the CTRPv2 missing-modality tables are
  `MSE(Sx) / MSE(S0)`; `ratio_of_ratio` is the ratio of those two degradation
  factors, so a value below 1 means the model degrades less than the baseline.
* `n_group` in `table4` is the number of held-out cell lines used for the
  within-cell ranking metric.
