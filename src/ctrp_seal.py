# -*- coding: utf-8 -*-
"""CTRPv2 external validation (AUC regression).

Data: ``$VNGAT_DATA/external/ctrpv2_label.csv`` with columns
      ACH_ID / our_drug_id / value (=AUC; the binarised ``label`` column is never used).
      After filtering to cell lines with all four omics views the table contains
      639 cell lines x 51 drugs = 27,433 pairs.

Splits: rows are sorted by (CELL_ID, DRUG_ID) and split with the *same* code used
        for the main experiments (splits.make_random / make_cold) for the five
        frozen seeds; the split_hash and the index arrays are saved.

Models:
  zero    zero-parameter main-effect lower bound mu + cell_mean + drug_mean
          (training-set statistics, unseen entities fall back to 0)
  v2      v2_Full (wide end-to-end encoder + structured DOD + VN-GAT bridge),
          identical configuration to the main experiments
  banrp   BANDRP strong baseline (needs the external baseline checkout, see README)

Every run also performs S0-S5 clinical-missingness inference (views zeroed,
mapped by view name with an assertion that S3 keeps transcriptomics only) and
reports spectrum-level metrics (within-group Spearman rho / NDCG@10).
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [SRC]

import compat_patch  # noqa: E402

compat_patch.install(verbose=False)

import data_ind  # noqa: E402
from data_loader import load_cell_features, load_drug_features  # noqa: E402
from splits import make_random, make_cold, split_hash  # noqa: E402
import run_v2 as R  # noqa: E402  reuse its train / predict / metric / mask / spectrum code
from model_v2 import InductiveVNGATDODv2  # noqa: E402

DATA = os.path.abspath(os.environ.get("VNGAT_DATA", os.path.join(ROOT, "data")))
DEV = torch.device(os.environ.get("VNGAT_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu"))
CTRP = os.path.abspath(os.environ.get(
    "VNGAT_CTRP", os.path.join(DATA, "external", "ctrpv2_label.csv")))
BAN_DIR = os.path.abspath(os.environ.get(
    "VNGAT_BANDRP_DIR", os.path.join(ROOT, "external", "bandrp")))
OUT = os.path.abspath(os.environ.get("VNGAT_OUT_CTRP", os.path.join(ROOT, "runs", "ctrp")))
SPLIT_OUT = os.path.join(os.environ.get("VNGAT_SPLITS", os.path.join(ROOT, "splits")),
                         "ctrp_splits")
SEEDS5 = [0, 42, 256, 3407, 114514]
MISSING = R.MISSING
SEM = R.CELL_VIEW_NAMES      # ["crispr","methylation","proteomics","transcriptomics"]
BAN_ORDER = ("transcriptomics", "crisprcas9", "methylation", "proteomics")
SEM2ORDER = [1, 2, 3, 0]
CACHE = os.path.join(ROOT, "artifacts", "drug_view_cache.pt")


# ------------------------------------------------------------------ 数据
def load_ctrp():
    """CTRPv2 AUC 标签，过滤到 4 路组学齐全的细胞，按 (CELL_ID, DRUG_ID) 排序。"""
    lab = pd.read_csv(CTRP)
    lab.columns = ["CELL_ID", "DRUG_ID", "value"]
    lab["CELL_ID"] = lab.CELL_ID.astype(str)
    lab["DRUG_ID"] = lab.DRUG_ID.astype(int)
    tx = pd.read_csv(os.path.join(DATA, "driver_transcriptomics.csv"), index_col=0)
    ok_cells = set(tx.index.astype(str))
    lab = lab[lab.CELL_ID.isin(ok_cells)]
    lab = lab.drop_duplicates(["CELL_ID", "DRUG_ID"])
    df = lab.sort_values(["CELL_ID", "DRUG_ID"]).reset_index(drop=True)
    print(f"[ctrp] {len(df)} 对 / {df.CELL_ID.nunique()} 细胞 × {df.DRUG_ID.nunique()} 药物；"
          f"AUC mean={df.value.mean():.4f} sd={df.value.std():.4f} "
          f"min={df.value.min():.3f} max={df.value.max():.3f}", flush=True)
    return df


def ctrp_split(df, scen, seed):
    if scen == "random":
        tr, va, te = make_random(df, seed)
    elif scen == "cold_cell":
        tr, va, te = make_cold(df, seed, side="CELL_ID", frac=0.2)
    else:
        raise SystemExit(f"未知场景 {scen}")
    sh = split_hash(df, te)
    return np.asarray(tr), np.asarray(va), np.asarray(te), sh


def save_splits(df):
    os.makedirs(SPLIT_OUT, exist_ok=True)
    rec = {}
    for scen in ("random", "cold_cell"):
        for s in SEEDS5:
            tr, va, te, sh = ctrp_split(df, scen, s)
            np.savez_compressed(os.path.join(SPLIT_OUT, f"{scen}_s{s}.npz"),
                                train=tr, val=va, test=te, split_hash=np.array([sh]))
            rec[f"{scen}_s{s}"] = dict(split_hash=sh, n_train=int(len(tr)),
                                       n_val=int(len(va)), n_test=int(len(te)),
                                       n_test_cell=int(len(set(df.iloc[te].CELL_ID))),
                                       n_test_drug=int(len(set(df.iloc[te].DRUG_ID))))
            print(f"[split] {scen:9s} s{s:<7d} hash={sh[:32]} n_tr={len(tr)} n_va={len(va)} "
                  f"n_te={len(te)}", flush=True)
    with open(os.path.join(SPLIT_OUT, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(dict(dataset="CTRPv2", target="AUC(value)", n_rows=int(len(df)),
                       n_cell=int(df.CELL_ID.nunique()), n_drug=int(df.DRUG_ID.nunique()),
                       seeds=SEEDS5, splits=rec), f, ensure_ascii=False, indent=2)
    print(f"[split] 写入 {SPLIT_OUT}/manifest.json", flush=True)


def ctrp_prepare(df, scen, seed, n_drug_views=4):
    """与 run_v2.prepare 同构，只把标签库与划分换成 CTRP。"""
    tr, va, te, sh = ctrp_split(df, scen, seed)
    print(f"[guard] CTRP {scen} s{seed} split_hash={sh} n_tr={len(tr)} n_va={len(va)} n_te={len(te)}",
          flush=True)

    cf, cl = load_cell_features(DATA, data_ind.CELL_TYPES)
    cmap = {n: d for n, d in zip(cl, cf)}
    cell_ids = [str(x) for x in cf[0].index]
    cpos = {c: i for i, c in enumerate(cell_ids)}

    tr_cells = sorted(df.iloc[tr]["CELL_ID"].astype(str).unique())
    fit_c = np.array([cpos[c] for c in tr_cells], dtype=np.int64)
    cv = []
    for name in R.CELL_FILES:
        X = np.nan_to_num(np.asarray(cmap[name].values, dtype=np.float32),
                          nan=0.0, posinf=0.0, neginf=0.0)
        mu = X[fit_c].mean(0)
        sd = X[fit_c].std(0)
        sd[sd < 1e-8] = 1.0
        cv.append(torch.from_numpy(((X - mu) / sd).astype(np.float32)).to(DEV))

    dfe, dl = load_drug_features(os.path.join(DATA, "drug"), data_ind.DRUG_TYPES)
    dmap = {n: d for n, d in zip(dl, dfe)}
    drug_ids = [int(x) for x in dfe[0].index]
    dpos = {d: i for i, d in enumerate(drug_ids)}
    tr_drugs = sorted(int(d) for d in df.iloc[tr]["DRUG_ID"].unique())
    fit_d = np.array([dpos[d] for d in tr_drugs], dtype=np.int64)

    cache = torch.load(CACHE, weights_only=False, map_location="cpu")
    cidx = {int(d): i for i, d in enumerate(cache["drug_ids"])}
    order = [cidx[d] for d in drug_ids]
    img = cache["drug_views"][:, 2][order]
    grp = cache["drug_views"][:, 3][order]

    dv = []
    for name in data_ind.DRUG_TYPES:
        X = np.nan_to_num(np.asarray(dmap[name].values, dtype=np.float32),
                          nan=0.0, posinf=0.0, neginf=0.0)
        mu = X[fit_d].mean(0)
        sd = X[fit_d].std(0)
        sd[sd < 1e-8] = 1.0
        dv.append(torch.from_numpy(((X - mu) / sd).astype(np.float32)).to(DEV))
    dv.append(img.to(DEV))
    dv.append(grp.to(DEV))
    if n_drug_views == 3:          # BANDRP 口径：3 路指纹
        dv = dv[:3]

    g2c = np.array([cpos[c] for c in df["CELL_ID"].astype(str)], dtype=np.int64)
    g2d = np.array([dpos[int(d)] for d in df["DRUG_ID"].values], dtype=np.int64)
    ref_c = np.array(sorted(cpos[c] for c in tr_cells), dtype=np.int64)
    ref_d = np.array(sorted(dpos[d] for d in tr_drugs), dtype=np.int64)
    l2c = {int(g): i for i, g in enumerate(ref_c)}
    l2d = {int(g): i for i, g in enumerate(ref_d)}

    y = df["value"].values.astype(np.float32)
    y_mu, y_sd = float(y[tr].mean()), float(y[tr].std())
    row_cidx = np.array([l2c.get(int(g), -1) for g in g2c], dtype=np.int64)
    row_didx = np.array([l2d.get(int(g), -1) for g in g2d], dtype=np.int64)
    hit_c = int((row_cidx[te] >= 0).sum())
    hit_d = int((row_didx[te] >= 0).sum())
    print(f"[data] AUC mean/std={y_mu:.4f}/{y_sd:.4f}  test 命中参考库: "
          f"cell {hit_c}/{len(te)}  drug {hit_d}/{len(te)}", flush=True)
    return dict(cv=cv, dv=dv, g2c=g2c, g2d=g2d, ref_c=ref_c, ref_d=ref_d, l2c=l2c, l2d=l2d,
                row_cidx=row_cidx, row_didx=row_didx, y=y, y_mu=y_mu, y_sd=y_sd,
                tr=tr, va=va, te=te, sh=sh, cell_ids=cell_ids, drug_ids=drug_ids,
                cell_dims=[int(v.shape[1]) for v in cv],
                drug_dims=[int(v.shape[1]) for v in dv])


# ------------------------------------------------------------------ zero 基线
def run_zero(df, scen, seed, out_dir):
    tr, va, te, sh = ctrp_split(df, scen, seed)
    y = df["value"].to_numpy(np.float64)
    mu = float(y[tr].mean())
    g = df.iloc[tr]
    cm = (g.groupby("CELL_ID")["value"].mean() - mu).to_dict()
    dm = (g.groupby("DRUG_ID")["value"].mean() - mu).to_dict()
    t = df.iloc[te]
    pred = mu + t["CELL_ID"].map(cm).fillna(0.0).to_numpy() + t["DRUG_ID"].map(dm).fillna(0.0).to_numpy()
    yt = t["value"].to_numpy(np.float64)
    m = R.metrics(yt, pred)
    ck = t["CELL_ID"].astype(str).to_numpy()
    dk = t["DRUG_ID"].astype(str).to_numpy()
    spec0 = dict(cell=R.spectrum(ck, yt, pred), drug=R.spectrum(dk, yt, pred))
    rec = dict(model="zero_params", scenario=scen, seed=seed, split_hash=sh,
               n_params=0, metrics=m,
               baseline_note="μ + cell_mean + drug_mean（训练集统计；未见细胞/药物回退 0）",
               cell_hit=float(t["CELL_ID"].isin(cm.keys()).mean()),
               drug_hit=float(t["DRUG_ID"].isin(dm.keys()).mean()),
               spectrum_S0=spec0)
    print(f"[zero] {scen:9s} s{seed:<7d} S0 MSE={m['MSE']:.4f} R2={m['R2']:.4f} "
          f"PCC={m['PCC']:.4f} cell_hit={rec['cell_hit']:.2f} drug_hit={rec['drug_hit']:.2f}", flush=True)
    with open(os.path.join(out_dir, f"zero_{scen}_s{seed}.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2)


# ------------------------------------------------------------------ v2
def run_v2_ctrp(df, scen, seed, out_dir, args):
    P = ctrp_prepare(df, scen, seed)
    R.assert_semantics(len(P["dv"]))
    model = InductiveVNGATDODv2(P["cell_dims"], P["drug_dims"], feat=args.feat,
                                enc_hidden=args.enc_hidden, bridge=True,
                                drop_mode="structured", use_graph=True, z_dim=64,
                                head_hidden=(1024, 512, 128), dropout=0.1,
                                gate_reg_coef=args.gate_reg_coef)
    from jbhi_upgrade_run.fixes.vn_norm_patch import install as b4
    b4(model)
    tag = f"v2_Full_{scen}_s{seed}"
    print(f"[{tag}] params={model.n_params():,} gcoef={args.gate_reg_coef}", flush=True)
    t0 = time.time()
    best, hist, info = R.train(model, P, args.epochs, args.patience, args.eval_every,
                               args.chunk, 2e-3, 0.01, tag, 0.0)
    refs = R.make_refs(model, P)
    te = P["te"]
    p = R.predict_rows(model, P, te, refs).cpu().numpy() * P["y_sd"] + P["y_mu"]
    yt = P["y"][te]
    m0 = R.metrics(yt, p)
    print(f"[{tag}] S0 MSE={m0['MSE']:.4f} R2={m0['R2']:.4f} PCC={m0['PCC']:.4f} "
          f"best_ep={best['ep']} {time.time()-t0:.0f}s", flush=True)

    ck = df.iloc[te]["CELL_ID"].astype(str).to_numpy()
    dk = df.iloc[te]["DRUG_ID"].astype(str).to_numpy()
    rows = []
    for si, sn in enumerate(MISSING):
        rng = np.random.RandomState(1000 + si)
        dc, dd = R.masks(sn, len(te), rng, len(P["dv"]))
        pm = R.predict_rows(model, P, te, refs, miss=(dc, dd)).cpu().numpy() * P["y_sd"] + P["y_mu"]
        mm = R.metrics(yt, pm)
        rec = dict(scenario=sn, **mm, ratio_vs_S0=mm["MSE"] / m0["MSE"])
        if sn in ("S0_Full", "S3_RNA_Only"):
            rec["spec_cell"] = R.spectrum(ck, yt, pm)
            rec["spec_drug"] = R.spectrum(dk, yt, pm)
        rows.append(rec)
        print(f"[{tag}] {sn:24s} MSE={mm['MSE']:.4f} R2={mm['R2']:.4f} "
              f"x{mm['MSE']/m0['MSE']:.2f}", flush=True)

    gates = None
    g = model.gate_summary()
    if g is not None:
        gates = {}
        for side, names in (("cell", R.CELL_VIEW_NAMES), ("drug", R.DRUG_VIEW_NAMES)):
            if side in g:
                v = g[side].cpu().numpy()
                gates[side + "_drop"] = [float(x) for x in v]
                gates[side + "_names"] = list(names)
    rec = dict(model="v2_Full", scenario=scen, seed=seed, split_hash=P["sh"],
               n_params=model.n_params(), best_ep=best["ep"], epochs_run=info.get("ep"),
               train_secs=info.get("secs"), metrics=m0, rows=rows, gates=gates,
               spectrum_S0=dict(cell=R.spectrum(ck, yt, p), drug=R.spectrum(dk, yt, p)),
               cell_view_semantics=R.CELL_VIEW_NAMES, drug_view_semantics=R.DRUG_VIEW_NAMES,
               gate_reg_coef=args.gate_reg_coef, epochs=args.epochs, patience=args.patience,
               loss_hist=hist[-200:])
    with open(os.path.join(out_dir, f"{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2)
    torch.save(model.state_dict(), os.path.join(out_dir, f"{tag}.pth"))
    np.savez_compressed(os.path.join(out_dir, f"{tag}_pred.npz"),
                        y_true=yt.astype(np.float32), y_pred=p.astype(np.float32),
                        cell_id=ck.astype("U40"), drug_id=dk.astype("U16"),
                        rows=te.astype(np.int64))
    print(f"[{tag}] done -> {out_dir}", flush=True)


# ------------------------------------------------------------------ BANDRP
def run_banrp(df, scen, seed, out_dir, args):
    if not os.path.isdir(BAN_DIR):
        raise SystemExit(
            "[BANDRP] the baseline implementation is not redistributed with this "
            "release. Set VNGAT_BANDRP_DIR to a checkout of the BANDRP baseline "
            "(see README). The reported BANDRP numbers are provided in results/.")
    sys.path.insert(0, BAN_DIR)
    import run_bandrp as B
    import run_baseline_coldcell as RB

    resp = df.rename(columns={"CELL_ID": "CELL_ID"})[["CELL_ID", "DRUG_ID", "value"]].copy()
    omics = {k: pd.read_csv(B.BAN_DIR + "/new_data/cells/driver_%s.csv" % k, index_col=0)
             for k in ("crisprcas9", "methylation", "proteomics", "transcriptomics")}
    fps = []
    for f in ("morgan_encoding", "espf_encoding", "pubchem_encoding"):
        with open(os.path.join(B.BAN_DIR, "new_data/drugs", f + ".pkl"), "rb") as fh:
            fps.append(pickle.load(fh))
    bundle = B.FPBundle(resp, omics, fps, DEV)
    tr, va, te, sh = ctrp_split(df, scen, seed)
    tag = f"BANDRP_{scen}_s{seed}"
    print(f"[{tag}] split_hash={sh} n_tr={len(tr)} n_te={len(te)} "
          f"dims={dict(zip(B.ORDER, bundle.cell_dims))} n_fp={len(fps)}", flush=True)

    dims = dict(zip(B.ORDER, bundle.cell_dims))
    cfg = B.get_cfg_defaults()
    model = B.BANDRP4(dims["crisprcas9"], dims["proteomics"], dims["transcriptomics"],
                      dims["methylation"], **cfg).to(DEV)
    t0 = time.time()
    tp, tt, info = RB.fit("BANDRP", model, bundle, (tr, va, te),
                          lambda mdl, cells, dfa, da: mdl(dfa, cells),
                          lr=float(cfg["model"]["lr"]), wd=float(cfg["model"]["weight_decay"]),
                          epochs=args.ban_epochs, batch=args.ban_batch,
                          patience=args.ban_patience, use_bf16=False)
    m0 = R.metrics(tt, tp)
    print(f"[{tag}] S0 MSE={m0['MSE']:.4f} R2={m0['R2']:.4f} PCC={m0['PCC']:.4f} "
          f"best_ep={info['best_epoch']} {time.time()-t0:.0f}s", flush=True)

    def predict(dc, dd):
        model.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, len(te), 4096):
                sl = te[i:i + 4096]
                cells, fpsb, _, _ = bundle.batch(sl)
                cells, fpsb = list(cells), list(fpsb)
                n = len(sl)
                for oi, si_ in enumerate(SEM2ORDER):
                    m = torch.as_tensor(dc[i:i + n, si_], device=DEV)
                    if bool(m.any()):
                        cells[oi] = cells[oi].clone()
                        cells[oi][m] = 0.0
                for k in range(len(fpsb)):
                    m = torch.as_tensor(dd[i:i + n, k], device=DEV)
                    if bool(m.any()):
                        fpsb[k] = fpsb[k].clone()
                        fpsb[k][m] = 0.0
                p, _ = model(fpsb, cells)
                outs.append(p.flatten().float().cpu().numpy())
        return np.concatenate(outs)

    ck = df.iloc[te]["CELL_ID"].astype(str).to_numpy()
    dk = df.iloc[te]["DRUG_ID"].astype(str).to_numpy()
    rows, p0 = [], None
    for si, sn in enumerate(MISSING):
        rng = np.random.RandomState(1000 + si)
        dc, dd = R.masks(sn, len(te), rng, len(fps))
        pm = predict(dc, dd)
        if sn == "S0_Full":
            p0 = pm
        mm = R.metrics(tt, pm)
        rec = dict(scenario=sn, **mm, ratio_vs_S0=mm["MSE"] / m0["MSE"])
        if sn in ("S0_Full", "S3_RNA_Only"):
            rec["spec_cell"] = R.spectrum(ck, tt, pm)
            rec["spec_drug"] = R.spectrum(dk, tt, pm)
        rows.append(rec)
        print(f"[{tag}] {sn:24s} MSE={mm['MSE']:.4f} R2={mm['R2']:.4f} "
              f"x{mm['MSE']/m0['MSE']:.2f}", flush=True)

    assert p0 is not None
    rec = dict(model="BANDRP", scenario=scen, seed=seed, split_hash=sh,
               n_params=int(sum(p.numel() for p in model.parameters())),
               best_ep=info["best_epoch"], epochs_run=info["epochs_run"],
               train_secs=info["secs"], metrics=m0, rows=rows,
               spectrum_S0=dict(cell=R.spectrum(ck, tt, p0), drug=R.spectrum(dk, tt, p0)),
               cell_view_semantics=SEM, banrp_order=list(BAN_ORDER), n_drug_views_banrp=len(fps),
               note="缺失视图置零；随机掩码 RandomState(1000+场景序号)，与主实验同源；"
                    "BANDRP 药物侧只有 3 路指纹（v2 为 4），故 S4/S5 在各自视图空间内丢弃")
    with open(os.path.join(out_dir, f"{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2)
    torch.save(model.state_dict(), os.path.join(out_dir, f"{tag}.pth"))
    np.savez_compressed(os.path.join(out_dir, f"{tag}_pred.npz"),
                        y_true=tt.astype(np.float32), y_pred=p0.astype(np.float32),
                        cell_id=ck.astype("U40"), drug_id=dk.astype("U16"),
                        rows=te.astype(np.int64))
    print(f"[{tag}] done -> {out_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["zero", "v2", "banrp", "splits"])
    ap.add_argument("--scenario", default="random")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--patience", type=int, default=150)
    ap.add_argument("--eval-every", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=65536)
    ap.add_argument("--feat", type=int, default=128)
    ap.add_argument("--enc-hidden", type=int, default=256)
    ap.add_argument("--gate-reg-coef", type=float, default=0.25)
    ap.add_argument("--ban-epochs", type=int, default=150)
    ap.add_argument("--ban-patience", type=int, default=25)
    ap.add_argument("--ban-batch", type=int, default=512)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    expect = os.environ.get("EXPECT_GPU_UUID", "")
    if DEV.type == "cuda":
        prop = torch.cuda.get_device_properties(0)
        print(f"[env] {prop.name} uuid={prop.uuid} "
              f"CVD={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
        if expect and expect not in str(prop.uuid):
            raise SystemExit("[DEVICE GUARD] unexpected GPU UUID "
                             f"{prop.uuid} (EXPECT_GPU_UUID={expect})")
    else:
        print("[env] running on CPU", flush=True)

    df = load_ctrp()
    if a.model == "splits":
        save_splits(df)
        return
    if a.model == "zero":
        run_zero(df, a.scenario, a.seed, OUT)
        return
    if a.model == "v2":
        run_v2_ctrp(df, a.scenario, a.seed, OUT, a)
        return
    run_banrp(df, a.scenario, a.seed, OUT, a)


if __name__ == "__main__":
    main()
