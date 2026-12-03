#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Task A (v5): Pointwise biomarker test
"""
import argparse
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, ttest_1samp, ttest_rel

try:
    from statsmodels.stats.multitest import multipletests
except ImportError:
    def multipletests(pvals, method="fdr_bh"):
        # Simple BH fallback
        p = np.asarray(pvals, float)
        n = len(p)
        order = np.argsort(p)
        ranked = p[order]
        q = ranked * n / np.arange(1, n+1)
        q = np.minimum.accumulate(q[::-1])[::-1]
        q = np.clip(q, 0, 1)
        out = np.empty(n)
        out[order] = q
        return None, out

MIN_N = 20
MIN_PANEL = 2 * MIN_N + 10

FACTS_T1 = [
    ("AZ628",       "BRAF",  "mut", 1),
    ("SB590885",    "BRAF",  "mut", 1),
    ("Dabrafenib",  "BRAF",  "mut", 1),
    ("PLX-4720",    "BRAF",  "mut", 1),
    ("HG6-64-1",    "BRAF",  "mut", 1),
    ("Selumetinib", "BRAF",  "mut", 1),
    ("PD0325901",   "BRAF",  "mut", 1),
    ("Trametinib",  "BRAF",  "mut", 1),
    ("Erlotinib",   "EGFR",  "mut", 1),
    ("Gefitinib",   "EGFR",  "mut", 1),
    ("Afatinib",    "EGFR",  "mut", 1),
    ("Imatinib",    "KIT",   "mut", 1),
    ("Dasatinib",   "KIT",   "mut", 1),
    ("Crizotinib",  "ALK",   "mut", 1),
    ("Vismodegib",  "SMO",   "mut", 1),
    ("Rapamycin",   "MTOR",  "mut", 1),
    ("AZD8055",     "MTOR",  "mut", 1),
]
FACTS_T2 = [
    ("Cetuximab",   "KRAS",  "mut",     -1),
    ("Erlotinib",   "KRAS",  "mut",     -1),
    ("Lapatinib",   "ERBB2", "cnv_amp",  1),
    ("Afatinib",    "ERBB2", "cnv_amp",  1),
    ("CP724714",    "ERBB2", "cnv_amp",  1),
    ("Nutlin-3a (-)", "TP53", "mut",    -1),
    ("Nutlin-3a (-)", "TP53", "cnv_del",-1),
    ("Olaparib",    "BRCA1", "mut",      1),
    ("Olaparib",    "BRCA2", "mut",      1),
    ("Palbociclib", "RB1",   "mut",     -1),
    ("Crizotinib",  "MET",   "cnv_amp",  1),
    ("Alpelisib",   "PIK3CA", "mut",     1),
]


def load_mut(path):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    # Check if wide format (gene.POS columns)
    if "Unnamed: 0" in df.columns and not "cell_id" in df.columns:
        df = df.set_index('Unnamed: 0')
        df.index.name = 'cell_id'
        # Convert wide to long
        gene_names = set()
        for col in df.columns:
            gene = col.split('.')[0]
            gene_names.add(gene)
        mut_long = []
        for gene in sorted(gene_names):
            gene_cols = [col for col in df.columns if col.startswith(gene + '.')]
            if len(gene_cols) > 0:
                mut_status = (df[gene_cols].sum(axis=1) > 0).astype(int)
                mutated_cells = mut_status[mut_status == 1].index
                for cell_id in mutated_cells:
                    mut_long.append({'cell_id': str(cell_id), 'gene': gene.upper(), 'protein_change': ''})
        return pd.DataFrame(mut_long)
    else:
        ren = {"hugo_symbol": "gene", "aa_change": "protein_change", "HGVSp": "protein_change",
               "gene_symbol": "gene", "variant_classification": "variant_class"}
        df = df.rename(columns={k: v for k, v in ren.items() if k in df.columns})
        if "gene" not in df.columns:
            raise SystemExit("Mutation table: no gene column found")
        if "protein_change" not in df.columns:
            print("[Note] No protein_change column - all mut groups fall back to gene level")
            df["protein_change"] = ""
        df["gene"] = df.gene.astype(str).str.strip().str.upper()
        df["protein_change"] = df.protein_change.fillna("").astype(str)
        return df[["cell_id", "gene", "protein_change"]].dropna(subset=["cell_id"])


def load_cnv(path):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    if "gene" in df.columns and "cn" in df.columns:
        pass
    else:
        first = df.columns[0]
        df = df.melt(id_vars=first, var_name="gene", value_name="cn").rename(columns={first: "cell_id"})
    df["gene"] = df.gene.astype(str).str.strip().str.upper()
    df["cn"] = pd.to_numeric(df.cn, errors="coerce")
    return df.dropna(subset=["cell_id", "cn"])


def alt_set(kind, gene, mut, cnv, cells, expr=None):
    cells = set(map(str, cells))
    if kind.startswith("mut"):
        m = mut[(mut.gene == gene) & (mut.cell_id.astype(str).isin(cells))]
        if len(m) == 0:
            return set(), "gene_missing:%s" % gene
        return set(m.cell_id.astype(str)), "mut(gene_level)"
    if kind == "cnv_amp":
        c = cnv[(cnv.gene == gene) & (cnv.cell_id.astype(str).isin(cells))]
        if len(c) == 0:
            return set(), "gene_missing:%s" % gene
        return set(c.loc[c.cn > 1.0, "cell_id"].astype(str)), "cnv_amp(cn>1.0)"
    if kind == "cnv_del":
        c = cnv[(cnv.gene == gene) & (cnv.cell_id.astype(str).isin(cells))]
        if len(c) == 0:
            return set(), "gene_missing:%s" % gene
        return set(c.loc[c.cn < -1.0, "cell_id"].astype(str)), "cnv_del(cn<-1.0)"
    return set(), "unknown_kind"


def auc_stat(a, b, larger):
    n1, n2 = len(a), len(b)
    if n1 < 5 or n2 < 5:
        return np.nan, np.nan
    U, p = mannwhitneyu(a, b, alternative="two-sided")
    auc = (U / (n1 * n2)) if larger else (1 - U / (n1 * n2))
    return float(auc), float(p)


def probe(preds, mut, cnv, comp, facts, sign):
    print("=" * 72)
    print("Probe 1: Prediction file")
    print("  seed list      :", sorted(preds["seed"].dropna().unique()))
    print("  scenario list  :", sorted(preds["scenario"].dropna().unique()))
    print("  total rows     :", len(preds))
    print("  cell lines     :", preds.cell_id.nunique())
    print("  drugs          :", preds.drug_id.nunique())
    print("  has y_true     :", "y_true" in preds.columns and preds["y_true"].notna().any())
    print("\nProbe 2: Annotation coverage")
    print("  mut genes      :", mut.gene.nunique(), "rows:", len(mut))
    need_mut = sorted({g for _, g, k, _ in facts if k.startswith("mut")})
    have = set(mut.gene)
    print("  mut needed     :", need_mut)
    print("  MUT MISSING    :", [g for g in need_mut if g not in have] or "none")
    need_cnv = sorted({g for _, g, k, _ in facts if k.startswith("cnv")})
    if need_cnv:
        hc = set(cnv.gene)
        print("  cnv needed     :", need_cnv)
        print("  CNV MISSING    :", [g for g in need_cnv if g not in hc] or "none")
        print("  CNV genes      :", len(hc), "rows:", len(cnv))
    else:
        print("  (no cnv facts this tier)")

    print("\nProbe 3: Per-fact feasibility")
    name2id = {}
    for r in comp.itertuples():
        name2id.setdefault(str(r.DRUG_NAME).strip(), []).append(int(r.DRUG_ID))
    okn, badn = [], []
    for dn, gene, kind, exp in facts:
        ids = name2id.get(dn, [])
        if not ids:
            badn.append((dn, gene, kind, "drug list no this name")); continue
        for did in ids:
            n = len(preds[(preds.drug_id == did)])
            if n < MIN_PANEL:
                badn.append((dn, gene, kind, "drug_id=%d rows=%d < %d" % (did, n, MIN_PANEL)))
                continue
            sub = preds[preds.drug_id == did]
            cells = set(sub.cell_id.astype(str))
            alt, why = alt_set(kind, gene, mut, cnv, cells)
            alt &= cells
            if len(alt) < MIN_N:
                badn.append((dn, gene, kind, "drug_id=%d %s (alt=%d)" % (did, why, len(alt))))
            else:
                okn.append((dn, gene, kind, did, len(alt), len(cells) - len(alt)))
    print("  OK %d facts:" % len(okn))
    for x in okn:
        print("     %-14s %-7s %-8s id=%-5d n_alt=%-4d n_ref=%d" % x)
    print("  FAIL %d facts:" % len(badn))
    for x in badn:
        print("     %-14s %-7s %-8s %s" % x)
    print("=" * 72)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default=None)
    ap.add_argument("--mut", required=True)
    ap.add_argument("--cnv", default=None)
    ap.add_argument("--comp", default="gdsc_drug_list.csv")
    ap.add_argument("--sign", choices=["larger", "smaller"], default="smaller")
    ap.add_argument("--out", default="marker_v5.csv")
    ap.add_argument("--seeds", default="0,42,256,3407,114514")
    ap.add_argument("--tier", choices=["1", "2", "all"], default="1")
    ap.add_argument("--probe", action="store_true")
    a = ap.parse_args()

    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    larger = (a.sign == "larger")
    mut = load_mut(a.mut)
    cnv = load_cnv(a.cnv) if a.cnv else pd.DataFrame(columns=["cell_id", "gene", "cn"])
    comp = pd.read_csv(a.comp)

    if a.tier == "1":
        facts = FACTS_T1
    elif a.tier == "2":
        facts = FACTS_T2
    else:
        facts = FACTS_T1 + FACTS_T2

    if a.probe:
        if not a.preds:
            raise SystemExit("--probe also needs --preds")
        preds = pd.read_csv(a.preds)
        preds["cell_id"] = preds.cell_id.astype(str)
        probe(preds, mut, cnv, comp, facts, a.sign)
        return

    preds = pd.read_csv(a.preds)
    preds["cell_id"] = preds.cell_id.astype(str)
    has_true = "y_true" in preds.columns and preds["y_true"].notna().any()
    avail_seeds = sorted(preds["seed"].dropna().unique())
    print("Pred seeds:", avail_seeds, " specified:", seeds)
    if len(avail_seeds) < len(seeds):
        print("WARNING: prediction file only has %d seeds, cross-seed t-test not available" % len(avail_seeds))

    name2id = {}
    for r in comp.itertuples():
        name2id.setdefault(str(r.DRUG_NAME).strip(), []).append(int(r.DRUG_ID))

    rows, calib, auc_by = [], [], {}
    for dn, gene, kind, exp in facts:
        for did in name2id.get(dn, []):
            for scen in sorted(preds["scenario"].dropna().unique()):
                per_seed = []
                for sd in seeds:
                    sub = preds[(preds.drug_id == did) & (preds.scenario == scen) &
                                (preds.seed == sd)]
                    if len(sub) < MIN_PANEL:
                        continue
                    cells = set(sub.cell_id)
                    alt, mode = alt_set(kind, gene, mut, cnv, cells)
                    alt = {str(x) for x in alt} & cells
                    ref = cells - alt
                    if len(alt) < MIN_N or len(ref) < MIN_N:
                        continue
                    ya = sub.loc[sub.cell_id.isin(alt), "y_pred"].dropna()
                    yb = sub.loc[sub.cell_id.isin(ref), "y_pred"].dropna()
                    rec = dict(seed=sd, n_alt=len(alt), n_ref=len(ref), mode=mode,
                               diff_pred=float(ya.mean() - yb.mean()))
                    rec["auc"], rec["p"] = auc_stat(ya, yb, larger)
                    auc_by[(dn, gene, scen, sd)] = rec["auc"]
                    if has_true:
                        oa = sub.loc[sub.cell_id.isin(alt), "y_true"].dropna()
                        ob = sub.loc[sub.cell_id.isin(ref), "y_true"].dropna()
                        if len(oa) >= MIN_N and len(ob) >= MIN_N:
                            rec["auc_obs"], _ = auc_stat(oa, ob, larger)
                            rec["diff_obs"] = float(oa.mean() - ob.mean())
                            u_l, _ = auc_stat(oa, ob, True)
                            calib.append((dn, gene, scen, exp, u_l))
                    per_seed.append(rec)
                if not per_seed:
                    rows.append(dict(drug=dn, gene=gene, kind=kind, drug_id=did,
                                     scenario=scen, expected=exp, status="no_valid_seed"))
                    continue
                g = pd.DataFrame(per_seed)
                aucs = g["auc"].dropna().values
                r = dict(drug=dn, gene=gene, kind=kind, drug_id=did, scenario=scen,
                         expected=exp, status="OK", mode=g["mode"].iloc[0],
                         n_seeds=len(g), n_alt=int(g.n_alt.median()),
                         n_ref=int(g.n_ref.median()),
                         panel=int(g.n_alt.median() + g.n_ref.median()),
                         auc_pred=round(float(np.nanmean(aucs)), 4),
                         sd_auc=round(float(np.nanstd(aucs, ddof=1)), 4) if len(aucs) > 1 else np.nan,
                         p_mwu=round(float(g["p"].dropna().iloc[len(g) // 2]), 4),
                         diff_pred=round(float(g.diff_pred.mean()), 4))
                r["p_seed"] = float(ttest_1samp(aucs, 0.5).pvalue) if len(aucs) >= 2 else np.nan
                if "auc_obs" in g.columns and g.auc_obs.notna().any():
                    r["auc_obs"] = round(float(g.auc_obs.mean()), 4)
                    r["diff_obs"] = round(float(g.diff_obs.mean()), 4)
                    r["retention_valid"] = bool(abs(r["diff_obs"]) > 0.15)
                    r["retention"] = (round(r["diff_pred"] / r["diff_obs"], 3)
                                     if r["retention_valid"] else np.nan)
                rows.append(r)

    out = pd.DataFrame(rows)
    ok = out.status == "OK"
    for sc, g in out[ok].groupby("scenario"):
        _, qvals = multipletests(g.p_mwu.fillna(1.0), method="fdr_bh")
        out.loc[g.index, "q_mwu"] = qvals
        if g.p_seed.notna().any():
            _, qvals2 = multipletests(g.p_seed.fillna(1.0), method="fdr_bh")
            out.loc[g.index, "q_seed"] = qvals2
    out["dir_ok"] = (out.auc_pred > 0.5) == (out.expected > 0)

    # random vs cold_drug paired t-test
    pair_rows = []
    for (dn, gene), g in out[ok].groupby(["drug", "gene"]):
        sub_r = [auc_by.get((dn, gene, "random", sd), np.nan) for sd in seeds]
        sub_c = [auc_by.get((dn, gene, "cold_drug", sd), np.nan) for sd in seeds]
        sub_r = [v for v in sub_r if not pd.isna(v)]
        sub_c = [v for v in sub_c if not pd.isna(v)]
        if len(sub_r) < 2 or len(sub_c) < 2 or len(sub_r) != len(sub_c):
            continue
        pt = ttest_rel(sub_c, sub_r)
        pair_rows.append((dn, gene, round(float(np.mean(sub_r)), 4),
                          round(float(np.mean(sub_c)), 4),
                          round(float(np.mean(sub_c) - np.mean(sub_r)), 4),
                          len(sub_c), round(float(pt.pvalue), 4)))
    print("\n=== Paired: random vs cold_drug ===")
    pr = pd.DataFrame(pair_rows, columns=["drug", "gene", "auc_random", "auc_cold",
                                          "delta", "n_seeds", "p_paired"])
    if len(pr):
        pr["cold_not_worse"] = pr.delta >= -0.05
        print(pr.sort_values("delta").to_string(index=False))
        print("cold not worse than random: %d/%d" % (pr.cold_not_worse.sum(), len(pr)))

    if calib:
        c = pd.DataFrame(calib, columns=["drug", "gene", "scenario", "expected", "auc_obs_L"])
        hit_L = ((c.auc_obs_L > 0.5) == (c.expected > 0)).mean()
        print("\n=== Global calibration (y_true) ===")
        print("L(larger=more sensitive) hit %.3f ; S(smaller=more sensitive) hit %.3f -> use --sign %s"
              % (hit_L, 1 - hit_L, a.sign))

    print("\n=== Task A results (--sign %s) ===" % a.sign)
    for sc, g in out[ok].groupby("scenario"):
        print("[%s] n=%d dir_correct %d/%d MWU p<0.05 %d  BH q_mwu<0.05 %d  retention median %.3f"
              % (sc, len(g), g.dir_ok.sum(), len(g), (g.p_mwu < 0.05).sum(),
                 (g.q_mwu < 0.05).sum(), g.retention.median()))
    cols = ["drug", "gene", "kind", "scenario", "n_alt", "n_ref", "panel", "n_seeds",
            "auc_pred", "sd_auc", "p_mwu", "q_mwu", "p_seed", "q_seed",
            "auc_obs", "diff_obs", "retention", "retention_valid", "mode", "dir_ok"]
    cols = [c for c in cols if c in out.columns]
    print(out[cols].dropna(subset=["auc_pred"]).sort_values(
        ["scenario", "q_mwu"]).to_string(index=False))
    out.to_csv(a.out, index=False)
    print("\nWritten to", a.out)


if __name__ == "__main__":
    main()
