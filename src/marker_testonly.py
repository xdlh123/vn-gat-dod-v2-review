# -*- coding: utf-8 -*-
"""Tier-1 biomarker test restricted to strictly held-out, unseen test cells.

The full-panel biomarker table is computed on all 1,285 cell lines, ~80% of which
were seen during training. This script restricts the evaluation to the *pure
test cells* of the v2_Full cold-cell splits: 257 cell lines per seed, with a
strictly zero intersection with the corresponding training set (asserted below).
Because a 20% hold-out compresses the mutant group to 15-22 cells, the minimum
group size MIN_N is lowered from 20 to 10.

For markers that remain below 10 cells (EGFR / KIT / ALK / SMO) a 5-fold pooled
out-of-fold (OOF) statistic is also reported: predictions of the five seeds are
averaged per (cell, drug), so every prediction comes from a model that never saw
that cell line; this covers ~67% of the cell lines.

Reuses load_mut / alt_set / auc_stat / FACTS_T1 from marker_v5.py.

Outputs (written to $VNGAT_OUT, default ./runs):
    marker_v5_coldcell_testonly.csv
    marker_v5_coldcell_testonly_perseed.csv
    marker_v5_coldcell_testonly_oof.csv
    marker_coldcell_testonly_tables.md
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp

try:
    from statsmodels.stats.multitest import multipletests
except ImportError:  # pragma: no cover
    def multipletests(pv, method="fdr_bh"):
        p = np.asarray(pv, float)
        n = len(p)
        o = np.argsort(p)
        q = p[o] * n / np.arange(1, n + 1)
        q = np.minimum.accumulate(q[::-1])[::-1]
        q = np.clip(q, 0, 1)
        out = np.empty(n)
        out[o] = q
        return None, out

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [SRC]

import data_ind                      # noqa: E402
from splits import load_split        # noqa: E402
import marker_v5 as M                # noqa: E402

DATA = os.path.abspath(os.environ.get("VNGAT_DATA", os.path.join(ROOT, "data")))
SPLIT_DIR = os.path.abspath(os.environ.get("VNGAT_SPLITS", os.path.join(ROOT, "splits")))
CSV = os.path.join(ROOT, "results", "preds", "preds_v2_jbhi_verified.csv.gz")
MUT = os.path.join(DATA, "annotations", "mut_long.csv")
COMP = os.path.join(DATA, "gdsc_drug_list.csv")
OUT_DIR = os.path.abspath(os.environ.get("VNGAT_OUT", os.path.join(ROOT, "runs")))
OUT_CSV = os.path.join(OUT_DIR, "marker_v5_coldcell_testonly.csv")
OUT_PS = os.path.join(OUT_DIR, "marker_v5_coldcell_testonly_perseed.csv")
OUT_MD = os.path.join(OUT_DIR, "marker_coldcell_testonly_tables.md")
OUT_JSON = os.path.join(OUT_DIR, "marker_v5_coldcell_testonly_meta.json")

SEEDS = [0, 42, 256, 3407, 114514]
SCEN = "cold_cell"
MIN_N = 10                      # 单折最小分组（20% 留出折里 BRAF 突变 ~15–22）
MIN_PANEL = 2 * MIN_N + 10      # 单药单折最少行数
LARGER = False                  # --sign smaller：LN_IC50 越小越敏感
RET_MIN_EFFECT = 0.15           # retention 分母有效性门槛（与原口径一致）


def fmt(x, n=3, dash="—"):
    if x is None:
        return dash
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return dash
    if not np.isfinite(xf):
        return dash
    return f"{xf:.{n}f}"


def fp(x, n=4):
    """p 值格式：小于 1e-4 时写成 <1e-4，避免 0.0000 歧义。"""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(v):
        return "—"
    return "<1e-4" if v < 1e-4 else f"{v:.{n}f}"


def mark(x):
    """方向标记：非布尔（NaN/None）时给 —，避免 bool(nan)=True 的误标。"""
    if isinstance(x, float) and not np.isfinite(x):
        return "—"
    if x is None:
        return "—"
    try:
        return "✓" if bool(x) else "✗"
    except (TypeError, ValueError):
        return "—"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # ---------- 1. 标签库与预测 ----------
    df = data_ind.load_labels_sorted()
    cell_all = df["CELL_ID"].astype(str).to_numpy()

    preds = pd.read_csv(CSV, dtype={"cell_id": str, "drug_id": str})
    preds = preds[preds["scenario"] == SCEN].copy()
    preds["seed"] = preds["seed"].astype(int)
    print(f"[pred] {SCEN} 行数={len(preds):,}  种子={sorted(preds.seed.unique())}  "
          f"细胞={preds.cell_id.nunique()}  药物={preds.drug_id.nunique()}", flush=True)

    # ---------- 2. 严格性校验：每种子测试细胞 ∩ 训练细胞 = 0 ----------
    audit = []
    for s in SEEDS:
        tr, va, te, sh = load_split(SPLIT_DIR, SCEN, s)
        tr_cells = set(df.iloc[tr]["CELL_ID"].astype(str))
        te_cells = set(df.iloc[te]["CELL_ID"].astype(str))
        ov = len(tr_cells & te_cells)
        assert ov == 0, f"{SCEN} s{s} 测试细胞与训练细胞交集 = {ov}，不是严格留出"

        got = set(preds.loc[preds.seed == s, "cell_id"].astype(str))
        assert got == te_cells, (f"{SCEN} s{s} 预测细胞集与 split te 不一致："
                                f"缺 {len(te_cells - got)} 多 {len(got - te_cells)}")
        n_rows = int((preds.seed == s).sum())
        audit.append(dict(seed=s, split_hash=str(sh), n_train_cells=len(tr_cells),
                          n_test_cells=len(te_cells), n_test_rows=n_rows,
                          train_test_cell_overlap=ov, strict_test_only=True))
        print(f"[audit] s{s:<7d} n_train_cells={len(tr_cells)} n_test_cells={len(te_cells)} "
              f"n_test_rows={n_rows} 训练∩测试={ov} hash={str(sh)[:16]}", flush=True)

    # ---------- 3. 注释与药物名映射 ----------
    mut = M.load_mut(MUT)
    comp = pd.read_csv(COMP)
    name2id = {}
    for r in comp.itertuples():
        name2id.setdefault(str(r.DRUG_NAME).strip(), []).append(int(r.DRUG_ID))

    facts = M.FACTS_T1
    genes_need = sorted({g for _, g, k, _ in facts if k.startswith("mut")})
    print(f"[mut] 长表 {len(mut)} 行 / {mut.gene.nunique()} 基因；tier-1 需要 {genes_need}", flush=True)
    for g in genes_need:
        n_all = mut.loc[mut.gene == g, "cell_id"].nunique()
        print(f"       {g:<6s} 突变细胞(全库)={n_all}", flush=True)

    # ---------- 4. 逐种子严格检验 ----------
    per_seed_rows = []
    for dn, gene, kind, exp in facts:
        for did in name2id.get(dn, []):
            for s in SEEDS:
                sub = preds[(preds.drug_id == str(did)) & (preds.seed == s)]
                if len(sub) < MIN_PANEL:
                    per_seed_rows.append(dict(drug=dn, gene=gene, drug_id=did, seed=s,
                                              status="panel_too_small", n_rows=len(sub)))
                    continue
                cells = set(sub.cell_id.astype(str))
                alt, mode = M.alt_set(kind, gene, mut, None, cells)
                alt = {str(x) for x in alt} & cells
                ref = cells - alt
                rec = dict(drug=dn, gene=gene, kind=kind, drug_id=did, seed=s,
                           mode=mode, n_rows=len(sub), n_alt=len(alt), n_ref=len(ref))
                if len(alt) < MIN_N or len(ref) < MIN_N:
                    rec["status"] = "fold_too_small"
                    per_seed_rows.append(rec)
                    continue
                ya = sub.loc[sub.cell_id.isin(alt), "y_pred"].dropna()
                yb = sub.loc[~sub.cell_id.isin(alt), "y_pred"].dropna()
                auc, p = M.auc_stat(ya, yb, LARGER)
                rec.update(status="OK", auc=auc, p_mwu=p,
                           diff_pred=float(ya.mean() - yb.mean()))
                oa = sub.loc[sub.cell_id.isin(alt), "y_true"].dropna()
                ob = sub.loc[~sub.cell_id.isin(alt), "y_true"].dropna()
                if len(oa) >= MIN_N and len(ob) >= MIN_N:
                    ao, _ = M.auc_stat(oa, ob, LARGER)
                    rec["auc_obs"] = ao
                    rec["diff_obs"] = float(oa.mean() - ob.mean())
                per_seed_rows.append(rec)

    ps = pd.DataFrame(per_seed_rows)
    # expected 逐事实补齐（不能依赖 DataFrame.get，缺列时返回 None）
    expmap = {(dn, gene): e for dn, gene, k, e in facts}
    ps["expected"] = [expmap.get((r.drug, r.gene), 1) for r in ps.itertuples()]
    ps["dir_ok"] = np.where(ps["auc"].notna(), (ps["auc"] > 0.5) == (ps["expected"] > 0), np.nan)
    ps["retention"] = np.where(
        ps["diff_obs"].notna() & (ps["diff_obs"].abs() > RET_MIN_EFFECT),
        ps["diff_pred"] / ps["diff_obs"], np.nan)
    ps.to_csv(OUT_PS, index=False, float_format="%.6f")
    print(f"[ok] 逐种子明细 → {OUT_PS}  ({len(ps)} 行)", flush=True)

    # ---------- 5. 5 折池化 out-of-fold ----------
    # 每个 (cell, drug) 的预测 = 该细胞处于测试折的那些种子的 y_pred 均值
    g = preds.groupby(["cell_id", "drug_id"], as_index=False).agg(
        y_pred=("y_pred", "mean"), y_true=("y_true", "mean"),
        n_folds=("seed", "nunique"))
    print(f"[oof] 池化后 {len(g):,} 对 (cell,drug)，覆盖细胞 {g.cell_id.nunique()} / {df['CELL_ID'].nunique()}", flush=True)

    oof_rows = []
    for dn, gene, kind, exp in facts:
        for did in name2id.get(dn, []):
            sub = g[g.drug_id == str(did)]
            if len(sub) < MIN_PANEL:
                continue
            cells = set(sub.cell_id.astype(str))
            alt, mode = M.alt_set(kind, gene, mut, None, cells)
            alt = {str(x) for x in alt} & cells
            ref = cells - alt
            rec = dict(drug=dn, gene=gene, drug_id=did, kind=kind, mode=mode,
                       n_alt=len(alt), n_ref=len(ref), panel=len(cells),
                       n_folds_mean=float(sub.n_folds.mean()) if len(sub) else np.nan)
            if len(alt) < MIN_N or len(ref) < MIN_N:
                rec["status"] = "insufficient"
                oof_rows.append(rec)
                continue
            ya = sub.loc[sub.cell_id.isin(alt), "y_pred"].dropna()
            yb = sub.loc[~sub.cell_id.isin(alt), "y_pred"].dropna()
            auc, p = M.auc_stat(ya, yb, LARGER)
            oa = sub.loc[sub.cell_id.isin(alt), "y_true"].dropna()
            ob = sub.loc[~sub.cell_id.isin(alt), "y_true"].dropna()
            ao, _ = M.auc_stat(oa, ob, LARGER)
            d_pred = float(ya.mean() - yb.mean())
            d_obs = float(oa.mean() - ob.mean()) if len(oa) and len(ob) else np.nan
            rec.update(status="OK", auc_pred=auc, p_mwu=p, auc_obs=ao,
                       diff_pred=d_pred, diff_obs=d_obs,
                       retention=(d_pred / d_obs if np.isfinite(d_obs) and abs(d_obs) > RET_MIN_EFFECT else np.nan),
                       dir_ok=bool((auc > 0.5) == (exp > 0)))
            oof_rows.append(rec)
    oof = pd.DataFrame(oof_rows)
    if len(oof):
        ok = oof.status == "OK"
        if ok.any():
            _, qv = multipletests(oof.loc[ok, "p_mwu"].fillna(1.0), method="fdr_bh")
            oof.loc[ok, "q_mwu"] = qv
    oof.to_csv(os.path.join(OUT_DIR, "marker_v5_coldcell_testonly_oof.csv"),
               index=False, float_format="%.6f")
    print(f"[ok] OOF 池化 → marker_v5_coldcell_testonly_oof.csv ({len(oof)} 行)", flush=True)

    # ---------- 6. 事实级汇总（严格单折口径）----------
    rows = []
    for dn, gene, kind, exp in facts:
        for did in name2id.get(dn, []):
            sub = ps[(ps.drug_id == did)]
            if not len(sub):
                continue
            okk = sub[sub.status == "OK"]
            rec = dict(drug=dn, gene=gene, kind=kind, drug_id=did, expected=exp,
                       mode=sub["mode"].iloc[0], n_seed_fold_ok=len(okk))
            if len(okk):
                aucs = okk.auc.dropna().values
                rec.update(
                    status="OK",
                    n_alt_min=int(okk.n_alt.min()), n_alt_max=int(okk.n_alt.max()),
                    n_ref_min=int(okk.n_ref.min()), n_ref_max=int(okk.n_ref.max()),
                    panel=int(okk.n_rows.median()),
                    auc_pred=round(float(np.nanmean(aucs)), 4),
                    sd_auc=(round(float(np.nanstd(aucs, ddof=1)), 4) if len(aucs) > 1 else np.nan),
                    p_mwu=round(float(okk.p_mwu.dropna().median()), 4) if okk.p_mwu.notna().any() else np.nan,
                    diff_pred=round(float(okk.diff_pred.mean()), 4),
                    auc_obs=(round(float(okk.auc_obs.dropna().mean()), 4)
                             if okk.auc_obs.notna().any() else np.nan),
                    diff_obs=(round(float(okk.diff_obs.dropna().mean()), 4)
                              if okk.diff_obs.notna().any() else np.nan),
                    retention=(round(float(okk.retention.dropna().median()), 3)
                               if okk.retention.notna().any() else np.nan),
                    dir_ok_n=int(okk.dir_ok.sum()),
                    dir_ok=bool(okk.dir_ok.mean() > 0.5),
                )
                rec["p_seed"] = (float(ttest_1samp(aucs, 0.5).pvalue) if len(aucs) >= 2 else np.nan)
            else:
                # 单折样本不足：看池化（必须按 drug_id 精确定位，否则会同名药物串行）
                oo = (oof[(oof.drug == dn) & (oof.gene == gene) & (oof.drug_id == did)]
                      if len(oof) else pd.DataFrame())
                n_alt_seen = int(sub.n_alt.max()) if sub.n_alt.notna().any() else 0
                if len(oo) and oo.status.iloc[0] == "OK":
                    rec.update(status="pooled_only",
                               n_alt_min=int(oo.n_alt.iloc[0]), n_alt_max=int(oo.n_alt.iloc[0]),
                               n_ref_min=int(oo.n_ref.iloc[0]), n_ref_max=int(oo.n_ref.iloc[0]),
                               panel=int(oo.panel.iloc[0]),
                               auc_pred=round(float(oo.auc_pred.iloc[0]), 4),
                               p_mwu=round(float(oo.p_mwu.iloc[0]), 4),
                               auc_obs=round(float(oo.auc_obs.iloc[0]), 4),
                               retention=(round(float(oo.retention.iloc[0]), 3)
                                          if np.isfinite(oo.retention.iloc[0]) else np.nan),
                               dir_ok=bool(oo.dir_ok.iloc[0]))
                elif n_alt_seen == 0 and not len(oo):
                    rec.update(status="drug_not_in_panel", n_alt_min=0, n_alt_max=0,
                               n_ref_min=0, n_ref_max=0)
                else:
                    rec.update(status="insufficient",
                               n_alt_min=int(sub.n_alt.min()) if sub.n_alt.notna().any() else 0,
                               n_alt_max=n_alt_seen,
                               n_ref_min=int(sub.n_ref.min()) if sub.n_ref.notna().any() else 0,
                               n_ref_max=int(sub.n_ref.max()) if sub.n_ref.notna().any() else 0)
            rows.append(rec)

    out = pd.DataFrame(rows)
    ok = out.status.isin(["OK", "pooled_only"])
    if ok.any():
        _, q1 = multipletests(out.loc[ok, "p_mwu"].fillna(1.0), method="fdr_bh")
        out.loc[ok, "q_mwu"] = q1
    if out.p_seed.notna().any():
        idx = out[out.p_seed.notna()].index
        _, q2 = multipletests(out.loc[idx, "p_seed"].fillna(1.0), method="fdr_bh")
        out.loc[idx, "q_seed"] = q2
    out = out.sort_values(["status", "q_mwu", "gene"], na_position="last").reset_index(drop=True)
    out.to_csv(OUT_CSV, index=False, float_format="%.6f")
    print(f"[done] 事实级汇总 → {OUT_CSV} ({len(out)} 行)", flush=True)

    # ---------- 7. 控制台汇总 ----------
    print("\n=== 严格 test-only cold_cell (MIN_N=%d) ===" % MIN_N)
    show = ["drug", "gene", "n_alt_min", "n_alt_max", "n_ref_min", "n_ref_max",
            "auc_pred", "sd_auc", "p_mwu", "q_mwu", "p_seed", "q_seed",
            "auc_obs", "retention", "status"]
    show = [c for c in show if c in out.columns]
    print(out[show].to_string(index=False))

    n_ok = int((out.status == "OK").sum())
    print(f"\n单折口径可检验 {n_ok} 对；方向正确 "
          f"{int(out.loc[out.status=='OK','dir_ok'].sum())}/{n_ok}；"
          f"MWU p<0.05 {int((out.loc[out.status=='OK','p_mwu']<0.05).sum())}；"
          f"BH q<0.05 {int((out.loc[out.status=='OK','q_mwu']<0.05).sum())}；"
          f"retention 中位 {fmt(out.loc[out.status=='OK','retention'].median())}")
    print(f"仅池化可检验 {int((out.status=='pooled_only').sum())} 对；"
          f"样本不足 {int((out.status=='insufficient').sum())} 对；"
          f"药物不在 GDSC2 面板 {int((out.status=='drug_not_in_panel').sum())} 对")

    # ---------- 8. Markdown 表 ----------
    w = []
    w.append("### 补丁 4c · 严格留出未见测试细胞（cold_cell test-only）的 tier-1 标志物检验\n")
    w.append("评估集 = `preds_v2_jbhi_verified.csv` 中 `scenario == cold_cell` 的 5 个冻结划分，"
             "每个种子 **257 个完全未见测试细胞系**（脚本内 `assert 训练细胞 ∩ 测试细胞 == 0`）。"
             f"单折突变细胞被压缩到 ~15–22，故最小分组阈值取 `MIN_N={MIN_N}`（原 20 会让 BRAF 被无故跳过）。\n")
    w.append("| 药物 | 基因 | drug_id | n突变(5折范围) | n野生(5折范围) | AUC(预测) mean±SD | p(MWU) | q(BH) | p(跨种子) | retention | 方向 | 状态 |")
    w.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in out.itertuples():
        if r.status == "drug_not_in_panel":
            continue
        st = {"OK": "单折通过", "pooled_only": "仅池化", "insufficient": "样本不足"}.get(r.status, r.status)
        w.append("| {} | {} | {} | {}–{} | {}–{} | {}{} | {} | {} | {} | {} | {} | {} |".format(
            r.drug, r.gene, r.drug_id,
            getattr(r, "n_alt_min", ""), getattr(r, "n_alt_max", ""),
            getattr(r, "n_ref_min", ""), getattr(r, "n_ref_max", ""),
            fmt(getattr(r, "auc_pred", None)),
            (" ± " + fmt(getattr(r, "sd_auc", None))) if np.isfinite(getattr(r, "sd_auc", np.nan)) else "",
            fp(getattr(r, "p_mwu", None)), fp(getattr(r, "q_mwu", None)),
            fp(getattr(r, "p_seed", None)),
            fmt(getattr(r, "retention", None)),
            mark(getattr(r, "dir_ok", None)),
            st))
    if len(oof):
        w.append("\n**5 折池化 out-of-fold（OOF）参考统计**（每个 (细胞, 药物) 的预测 = 该细胞处于测试折的各模型预测均值；"
                 "覆盖约 67% 细胞系，全部为「模型未见过的细胞」）：\n")
        w.append("| 药物 | 基因 | n突变 | n野生 | AUC(预测) | p(MWU) | q(BH) | retention | 方向 |")
        w.append("|---|---|---|---|---|---|---|---|---|")
        for r in oof.itertuples():
            if r.status != "OK":
                continue
            w.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                r.drug, r.gene, r.n_alt, r.n_ref, fmt(r.auc_pred), fp(r.p_mwu),
                fp(getattr(r, "q_mwu", None)), fmt(r.retention), mark(r.dir_ok)))
    txt = "\n".join(w) + "\n"
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write(txt)
    print(f"\n[md] → {OUT_MD}")

    meta = dict(scen=SCEN, min_n=MIN_N, seeds=SEEDS, sign="smaller",
                n_strict_ok=n_ok,
                n_pooled_only=int((out.status == "pooled_only").sum()),
                n_insufficient=int((out.status == "insufficient").sum()),
                dir_correct=int(out.loc[out.status == "OK", "dir_ok"].sum()),
                audit=audit,
                note="preds 仅取 cold_cell；每种子测试细胞与训练细胞交集 assert 为 0；"
                     "MIN_N=10 因 20% 留出折突变数被压缩；EGFR/KIT/ALK/SMO 给 5 折池化 OOF 供参考")
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[json] → {OUT_JSON}")


if __name__ == "__main__":
    main()
