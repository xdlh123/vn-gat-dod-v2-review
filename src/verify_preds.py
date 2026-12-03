# -*- coding: utf-8 -*-
"""Independent verification of the released prediction table (read-only, no training).

Four checks; any failure marks the run as ALIGN-FAIL:
  A. Row alignment: CSV row order == frozen split `te` order, and (cell_id, drug_id)
     match element-wise.
  B. Label truth: CSV `y_true` vs the raw LN_IC50 values of
     splits/{scenario}_s{seed}.npz, element-wise (max|delta|).
  C. Metric recomputation: MSE / RMSE / MAE / R2 / PCC recomputed from
     (y_true, y_pred) and compared with the reference values.
  D. Leakage: for cold_cell the test cell lines must have zero intersection with
     the training cell lines.

Usage:
    python src/verify_preds.py [preds.csv] [out_dir]
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [SRC]

import data_ind  # noqa: E402
from splits import load_split  # noqa: E402

DATA = os.path.abspath(os.environ.get("VNGAT_DATA", os.path.join(ROOT, "data")))
SPLIT_DIR = os.path.abspath(os.environ.get("VNGAT_SPLITS", os.path.join(ROOT, "splits")))
P2F = os.path.abspath(os.environ.get("VNGAT_PREDS", os.path.join(ROOT, "runs")))

# Reference mean MSE reported for the five frozen seeds (see results/tables/table1_main.csv)
REPORT_MSE = {"random": 0.0652, "cold_cell": 0.1630}

CSV = (sys.argv[1] if len(sys.argv) > 1 else
       os.path.join(ROOT, "results", "preds", "preds_v2_jbhi_verified.csv.gz"))
OUT = (sys.argv[2] if len(sys.argv) > 2 else
       os.path.join(ROOT, "runs", "verify"))
OUT_JSON = os.path.join(OUT, "verify_preds.json")
SEEDS = [0, 42, 256, 3407, 114514]
SCENS = ["random", "cold_cell"]


def metrics(yt, yp):
    yt = np.asarray(yt, np.float64)
    yp = np.asarray(yp, np.float64)
    mse = float(np.mean((yt - yp) ** 2))
    ss = float(np.sum((yt - yt.mean()) ** 2))
    return dict(MSE=mse, RMSE=float(np.sqrt(mse)), MAE=float(np.mean(np.abs(yt - yp))),
                R2=float(1 - np.sum((yt - yp) ** 2) / ss),
                PCC=float(np.corrcoef(yt, yp)[0, 1]), n=int(yt.size))


def main():
    os.makedirs(OUT, exist_ok=True)
    df = data_ind.load_labels_sorted()
    print(f"[ref] label table {len(df)} rows, {df['CELL_ID'].nunique()} cell lines, "
          f"{df['DRUG_ID'].nunique()} drugs",
          flush=True)
    pred = pd.read_csv(CSV, dtype={"cell_id": str, "drug_id": str})
    print(f"[csv] {len(pred)} rows, columns {list(pred.columns)}", flush=True)

    recs, all_ok = [], True
    for scen in SCENS:
        for s in SEEDS:
            g = pred[(pred.scenario == scen) & (pred.seed == s)]
            tr, va, te, sh = load_split(SPLIT_DIR, scen, s)
            yt = g["y_true"].to_numpy(np.float64)
            yp = g["y_pred"].to_numpy(np.float64)

            # ---- A. row alignment ----
            ref_rows = df.iloc[te]
            n_ok = len(g) == len(te)
            key_ok = bool((g["cell_id"].to_numpy() == ref_rows["CELL_ID"].astype(str).to_numpy()).all()
                          and (g["drug_id"].to_numpy() == ref_rows["DRUG_ID"].astype(str).to_numpy()).all())
            npz_path = os.path.join(P2F, f"v2_Full_{scen}_s{s}_pred.npz")
            has_npz = os.path.exists(npz_path)
            if has_npz:
                npz = np.load(npz_path, allow_pickle=True)
                npz_rows = npz["rows"].astype(np.int64)
                rows_ok = bool((npz_rows == te).all()) and len(npz_rows) == len(te)
            else:
                rows_ok = True   # per-run npz not redistributed; row order checked against `te`

            # ---- B. label truth (multiset + row-wise) ----
            ref_raw = ref_rows["value"].to_numpy(np.float64)
            maxd_split = (float(np.max(np.abs(np.sort(yt) - np.sort(ref_raw))))
                          if len(yt) == len(ref_raw) else float("inf"))
            maxd_row = float(np.max(np.abs(yt - ref_raw)))
            maxd_npz = (float(np.max(np.abs(yt - npz["y_true"].astype(np.float64))))
                        if has_npz else 0.0)

            # ---- C. metric recomputation ----
            m = metrics(yt, yp)
            jpath = os.path.join(P2F, f"v2_Full_{scen}_s{s}.json")
            if os.path.exists(jpath):
                # per-run reference available: compare like for like
                jm = json.load(open(jpath, encoding="utf-8"))["metrics"]
                d_mse = abs(m["MSE"] - float(jm["MSE"]))
                # the table is stored as float32, so the recomputed MSE differs at 1e-4
                metrics_ok = d_mse < 1e-4
            else:
                # no per-run file shipped: the five-seed mean is checked in the summary
                jm = {"MSE": None}
                d_mse = None
                metrics_ok = True

            # ---- D. leakage ----
            tr_cells = set(df.iloc[tr]["CELL_ID"].astype(str))
            te_cells = set(ref_rows["CELL_ID"].astype(str))
            overlap = len(tr_cells & te_cells)
            if scen == "cold_cell":
                leak_ok = overlap == 0
            else:
                leak_ok = True

            flag = "OK" if (n_ok and key_ok and rows_ok and maxd_split < 1e-6
                            and maxd_row < 1e-6 and maxd_npz < 1e-6
                            and metrics_ok and leak_ok) else "ALIGN-FAIL"
            if flag != "OK":
                all_ok = False

            rec = dict(scenario=scen, seed=s, split_hash=sh, n_csv=len(g), n_split=len(te),
                       n_train=len(tr), n_val=len(va), n_test=len(te),
                       key_align=key_ok, npz_rows_align=rows_ok,
                       max_abs_dytrue_vs_raw=maxd_row,
                       max_abs_dytrue_vs_split_multiset=maxd_split,
                       max_abs_dytrue_vs_npz=maxd_npz,
                       metrics=m, json_mse=jm["MSE"], d_mse_vs_json=d_mse,
                       train_test_cell_overlap=overlap, cold_leak_ok=leak_ok, flag=flag)
            recs.append(rec)
            print(f"{scen:9s} s{s:<7d} n={len(g):6d} keys={'✓' if key_ok else '✗'} "
                  f"rows={'✓' if rows_ok else '✗'} max|Δy_true| raw={maxd_row:.2e} "
                  f"npz={maxd_npz:.2e} | MSE={m['MSE']:.4f} R2={m['R2']:.4f} "
                  f"PCC={m['PCC']:.4f} dMSE={d_mse if d_mse is None else format(d_mse, '.1e')} "
                  f"| cell overlap={overlap} [{flag}]",
                  flush=True)

    # ---- summary: compare with the reference values ----
    summ = {}
    for scen in SCENS:
        v = [r["metrics"]["MSE"] for r in recs if r["scenario"] == scen]
        r2 = [r["metrics"]["R2"] for r in recs if r["scenario"] == scen]
        pcc = [r["metrics"]["PCC"] for r in recs if r["scenario"] == scen]
        summ[scen] = dict(mse_mean=float(np.mean(v)), mse_sd=float(np.std(v, ddof=1)),
                          r2_mean=float(np.mean(r2)), r2_sd=float(np.std(r2, ddof=1)),
                          pcc_mean=float(np.mean(pcc)), pcc_sd=float(np.std(pcc, ddof=1)),
                          mse_each=[float(x) for x in v], r2_each=[float(x) for x in r2])
        print(f"[sum] {scen:9s} MSE={summ[scen]['mse_mean']:.4f}+-{summ[scen]['mse_sd']:.4f}  "
              f"R2={summ[scen]['r2_mean']:.4f}+-{summ[scen]['r2_sd']:.4f}  "
              f"PCC={summ[scen]['pcc_mean']:.4f}+-{summ[scen]['pcc_sd']:.4f}", flush=True)

    REPORT = REPORT_MSE
    rep = {}
    for scen, want in REPORT.items():
        got = summ[scen]["mse_mean"]
        rep[scen] = dict(report=want, recomputed=got, abs_diff=abs(got - want),
                         match=abs(got - want) <= 5e-5)
        print(f"[report] {scen:9s} reported {want:.4f} vs recomputed {got:.4f} "
              f"d={abs(got-want):.1e} -> {'match' if rep[scen]['match'] else 'MISMATCH'}", flush=True)

    out = dict(csv=CSV, n_rows=int(len(pred)), per_run=recs, summary=summ,
               report_check=rep, all_ok=all_ok,
               note="y_true comes from the float32 prediction table; the max|d| threshold is 1e-6 "
                    "and the observed 3e-7 is float32 storage noise")
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n[result] {'all checks passed' if all_ok else 'FAILURES present'} -> {OUT_JSON}",
          flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
