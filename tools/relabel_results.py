# -*- coding: utf-8 -*-
"""Relabel result tables to English (labels only; numeric columns untouched).

Run from the repository root: python tools/relabel_results.py
The script asserts that every non-string column is bit-identical to the source
table, so the reported numbers cannot drift during relabelling.
"""
import os
import shutil
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "results")

LABELS = {
    "零参数主效应下界 μ+cell+drug": "Zero-parameter bound (mu + cell + drug)",
    "零参数主效应下界": "Zero-parameter bound",
    "零参数下界": "Zero-parameter bound",
    "MultiDRP（转导，不可归纳）": "MultiDRP (transductive)",
    "不可用（转导结构）": "n/a (transductive)",
    "**BANDRP**（全模态精度上界）": "BANDRP (full-modality upper bound)",
    "v1 VN-GAT-DOD（历史参考，feat=32 冻结 AE）": "v1 VN-GAT-DOD (frozen AE, feat=32)",
    "**v2_Full（本文终稿）**": "v2_Full (ours)",
    "S0 完整": "S0 full",
    "S1 缺1组学": "S1 drop-1-omics",
    "S2 缺2组学": "S2 drop-2-omics",
    "S3 仅 RNA": "S3 RNA-seq only",
    "S3 仅 RNA-seq": "S3 RNA-seq only",
    "S4 缺1药物视图": "S4 drop-1-drug-view",
    "S5 跨模态缺2视图": "S5 drop-2-views-cross",
    "未跑": "not run",
}

# Substring rules applied after the exact-match pass (order matters).
SUBS = [
    (" vs 零参数下界", " vs zero-parameter bound"),
    (" vs 零参数主效应下界", " vs zero-parameter bound"),
]

TARGETS = [
    "tables/table1_main.csv",
    "tables/table2_v2_ablation.csv",
    "tables/table3_missing_random.csv",
    "tables/table3_missing_cold_cell.csv",
    "tables/table3_tests_random.csv",
    "tables/table3_tests_cold_cell.csv",
    "tables/table4_ranking_deploy_gates.csv",
    "tables/split_hashes.csv",
    "ctrp_c2_main.csv",
    "ctrp_c3_main.csv",
    "ctrp_c3_tests.csv",
    "ctrp_c4_tests_random.csv",
    "ctrp_c4_tests_cold_cell.csv",
    "ctrp_c5_spectrum.csv",
    "seal_graphfree_main.csv",
    "seal_graphfree_tests.csv",
    "seal_marker_tier1.csv",
    "seal_verify_preds.csv",
]


def _relabel_str(v):
    v = LABELS.get(v, v)
    for a, b in SUBS:
        if a in v:
            v = v.replace(a, b)
    return v


def relabel(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    before = df.copy()
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].map(lambda v: _relabel_str(v) if isinstance(v, str) else v)
    # numeric columns must be identical after the label pass
    for col in before.columns:
        if before[col].dtype != object:
            assert (before[col].fillna(-1e30).to_numpy() == df[col].fillna(-1e30).to_numpy()).all(), \
                f"{path}:{col} changed"
    df.to_csv(path, index=False, encoding="utf-8")
    return df


if __name__ == "__main__":
    for rel in TARGETS:
        p = os.path.join(SRC, rel)
        if not os.path.exists(p):
            print(f"[skip] {rel}")
            continue
        relabel(p)
        print(f"[ok] {rel}")
