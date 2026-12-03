# -*- coding: utf-8 -*-
"""Fill the DeepFusionCDR / random cell of Table 1 from the five per-run JSON files.

Inputs : $VNGAT_DF_JSON_DIR/deepfusion_random_s{seed}.json  (5 seeds)
Outputs: results/tables/table1_deepfusion_random.csv  (per-run + mean/sd provenance)
         results/tables/table1_main.csv               (single cell updated in place)

All other rows of table1_main.csv are asserted to be unchanged.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JDIR = os.environ.get("VNGAT_DF_JSON_DIR", os.path.join(ROOT, "external", "deepfusion"))
TAB = os.path.join(ROOT, "results", "tables")
SEEDS = [0, 42, 256, 3407, 114514]


def main():
    rows = []
    for s in SEEDS:
        p = os.path.join(JDIR, f"deepfusion_random_s{s}.json")
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}")
        d = json.load(open(p, encoding="utf-8"))
        m = d["metrics"]
        rows.append(dict(seed=s, scenario=d["scenario"], MSE=m["MSE"], R2=m["R2"],
                         PCC=m["PCC"], secs=d.get("secs"), split_hash=d.get("split_hash")))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(TAB, "table1_deepfusion_random.csv"), index=False, float_format="%.6f")

    mse_m, mse_s = df.MSE.mean(), df.MSE.std(ddof=1)
    r2_m = df.R2.mean()
    secs = (df.secs.mean() / 60.0) if df.secs.notna().any() else np.nan

    p_main = os.path.join(TAB, "table1_main.csv")
    main = pd.read_csv(p_main, encoding="utf-8")
    before = main.copy()
    idx = main.index[main["model"] == "DeepFusionCDR"]
    assert len(idx) == 1, "DeepFusionCDR row not found"
    i = idx[0]
    main.loc[i, "random_MSE"] = f"{mse_m:.4f} ± {mse_s:.4f}"
    main.loc[i, "random_R2"] = f"{r2_m:.4f}"
    main.loc[i, "per_run_time"] = f"{secs:.1f} min"
    # every other cell must be untouched
    for c in main.columns:
        for j in main.index:
            if j == i:
                continue
            assert str(main.loc[j, c]) == str(before.loc[j, c]), f"{j},{c} changed"
    main.to_csv(p_main, index=False, encoding="utf-8")
    print(f"[ok] DeepFusionCDR random MSE={mse_m:.4f}±{mse_s:.4f} R2={r2_m:.4f} "
          f"time={secs:.1f} min (n={len(df)})")


if __name__ == "__main__":
    main()
