# -*- coding: utf-8 -*-
"""VN-GAT-DOD v2 · full-convergence runner for the five frozen seeds.

Variants
  v2_Full            structured DOD, bridge=True,  graph=True
  v2_RandomMask      random view drop r=0.3,      bridge=True,  graph=True
  v2_w/o_DOD         drop_mode=none,              bridge=True,  graph=True
  v2_w/o_Bridge      structured DOD, bridge=False, graph=True
  v2_GraphFree_MLP   structured DOD, bridge=False, graph=False

After every run the script performs the S0-S5 clinical-missingness inference
(view-name checked and asserted), a batch=1 equivalence / latency check, and,
for the cold-cell scenario, spectrum-level metrics (cell / drug, including S3).

Training is equivalent to full-batch training via chunked gradient
accumulation: the reference graph is rebuilt once per epoch and kept in the
autograd graph, and each chunk calls backward(retain_graph=True), so peak
memory depends only on the chunk size.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [SRC]

import compat_patch  # noqa: E402

compat_patch.install(verbose=False)

import data_ind  # noqa: E402
from data_loader import load_cell_features, load_drug_features  # noqa: E402
from splits import load_split  # noqa: E402
from model_v2 import InductiveVNGATDODv2, knn_edge  # noqa: E402

DATA = os.path.abspath(os.environ.get("VNGAT_DATA", os.path.join(ROOT, "data")))
SPLIT_DIR = os.path.abspath(os.environ.get("VNGAT_SPLITS", os.path.join(ROOT, "splits")))
OUT = os.path.abspath(os.environ.get("VNGAT_OUT", os.path.join(ROOT, "runs")))
CACHE = os.path.join(ROOT, "artifacts", "drug_view_cache.pt")
DEV = torch.device(os.environ.get("VNGAT_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu"))

# 视图语义：顺序必须与下面的 CELL_FILES / data_ind.DRUG_TYPES 一致
CELL_VIEW_NAMES = ["crispr", "methylation", "proteomics", "transcriptomics"]
CELL_FILES = ["driver_crisprcas9", "driver_methylation", "driver_proteomics",
              "driver_transcriptomics"]
DRUG_VIEW_NAMES = ["2dMACCS", "2dmorgan", "image", "graph"]

MANIFEST = os.path.join(SPLIT_DIR, "split_manifest.json")


def expected_hash(scen, seed):
    """以冻结 manifest 为唯一真值源：split_hash 逐 seed 不同，不可用场景级常量。"""
    with open(MANIFEST, encoding="utf-8") as f:
        m = json.load(f)
    return m["splits"][f"{scen}_s{seed}"]["split_hash"]
MISSING = ["S0_Full", "S1_Drop1Omics_Random", "S2_Drop2Omics_Random", "S3_RNA_Only",
           "S4_Drop1Drug_Random", "S5_Drop2Views_Cross"]

VARIANTS = {
    "v2_Full": dict(bridge=True, drop_mode="structured", use_graph=True),
    "v2_RandomMask": dict(bridge=True, drop_mode="random", use_graph=True),
    "v2_w/o_DOD": dict(bridge=True, drop_mode="none", use_graph=True),
    "v2_w/o_Bridge": dict(bridge=False, drop_mode="structured", use_graph=True),
    "v2_GraphFree_MLP": dict(bridge=False, drop_mode="structured", use_graph=False),
}


# ------------------------------------------------------------------ 数据
def prepare(scen, seed):
    df = data_ind.load_labels_sorted(os.path.join(DATA, "drug", "new_drugresponse.csv"))
    tr, va, te, sh = load_split(SPLIT_DIR, scen, seed)
    exp = expected_hash(scen, seed)
    if not sh.startswith(exp[:32]):
        raise SystemExit(f"[HASH GUARD] {scen} s{seed} split_hash={sh} "
                         f"does not match the manifest {exp}")
    print(f"[guard] {scen} s{seed} split_hash={sh}  n_tr={len(tr)} n_va={len(va)} n_te={len(te)}",
          flush=True)

    cf, cl = load_cell_features(DATA, data_ind.CELL_TYPES)
    cmap = {n: d for n, d in zip(cl, cf)}
    cell_ids = [str(x) for x in cf[0].index]
    cpos = {c: i for i, c in enumerate(cell_ids)}

    tr_cells = sorted(df.iloc[tr]["CELL_ID"].astype(str).unique())
    fit_c = np.array([cpos[c] for c in tr_cells], dtype=np.int64)
    cv = []
    for name in CELL_FILES:
        X = np.nan_to_num(np.asarray(cmap[name].values, dtype=np.float32),
                          nan=0.0, posinf=0.0, neginf=0.0)
        mu = X[fit_c].mean(0)
        sd = X[fit_c].std(0)
        sd[sd < 1e-8] = 1.0
        cv.append(torch.from_numpy(((X - mu) / sd).astype(np.float32)).to(DEV))
        print(f"[view] cell {name:26s} d={X.shape[1]:4d}", flush=True)

    dfe, dl = load_drug_features(os.path.join(DATA, "drug"), data_ind.DRUG_TYPES)
    dmap = {n: d for n, d in zip(dl, dfe)}
    drug_ids = [int(x) for x in dfe[0].index]
    dpos = {d: i for i, d in enumerate(drug_ids)}
    tr_drugs = sorted(int(d) for d in df.iloc[tr]["DRUG_ID"].unique())
    fit_d = np.array([dpos[d] for d in tr_drugs], dtype=np.int64)

    cache = torch.load(CACHE, weights_only=False, map_location="cpu")
    c_drug_ids = [int(x) for x in cache["drug_ids"]]
    cidx = {d: i for i, d in enumerate(c_drug_ids)}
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
        print(f"[view] drug {name:26s} d={X.shape[1]:4d}", flush=True)
    dv.append(img.to(DEV))
    dv.append(grp.to(DEV))
    print(f"[view] drug image/graph (cached coded) d={img.shape[1]}", flush=True)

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
    P = dict(cv=cv, dv=dv, g2c=g2c, g2d=g2d, ref_c=ref_c, ref_d=ref_d, l2c=l2c, l2d=l2d,
             row_cidx=row_cidx, row_didx=row_didx,
             y=y, y_mu=y_mu, y_sd=y_sd, tr=tr, va=va, te=te, sh=sh,
             cell_ids=cell_ids, drug_ids=drug_ids,
             cell_dims=[int(v.shape[1]) for v in cv], drug_dims=[int(v.shape[1]) for v in dv])
    hit_c = int((row_cidx[te] >= 0).sum())
    hit_d = int((row_didx[te] >= 0).sum())
    print(f"[data] label mean/std={y_mu:.4f}/{y_sd:.4f}  test 命中参考库: "
          f"cell {hit_c}/{len(te)}  drug {hit_d}/{len(te)}", flush=True)
    return P


def gather(P, rows):
    ci = torch.as_tensor(P["g2c"][rows], device=DEV)
    di = torch.as_tensor(P["g2d"][rows], device=DEV)
    return [v[ci] for v in P["cv"]], [v[di] for v in P["dv"]], ci, di


def ent_idx(P, rows):
    return (torch.as_tensor(P["row_cidx"][rows], dtype=torch.long, device=DEV),
            torch.as_tensor(P["row_didx"][rows], dtype=torch.long, device=DEV))


# ------------------------------------------------------------------ 前向
def ref_views(model, P):
    return model.encode_views([v[P["ref_c"]] for v in P["cv"]],
                              [v[P["ref_d"]] for v in P["dv"]])


@torch.no_grad()
def make_refs(model, P):
    C, D, pc, pd_ = ref_views(model, P)
    ce, de = knn_edge(C.mean(1), 15), knn_edge(D.mean(1), 5)
    return model.encode_ref(C, D, pc, pd_, ce, de)


@torch.no_grad()
def predict_rows(model, P, rows, refs, chunk=8192, miss=None):
    model.eval()
    H_c, H_d, _, _, S_c, S_d = refs
    ci, di = ent_idx(P, rows)
    outs = []
    for i in range(0, len(rows), chunk):
        sl = rows[i:i + chunk]
        c, d, _, _ = gather(P, sl)
        if miss is not None:
            dc, dd = miss
            for vi in range(len(c)):
                m = torch.as_tensor(dc[i:i + len(sl), vi], device=DEV)
                if bool(m.any()):
                    c[vi] = c[vi].clone()
                    c[vi][m] = 0.0
            for vi in range(len(d)):
                m = torch.as_tensor(dd[i:i + len(sl), vi], device=DEV)
                if bool(m.any()):
                    d[vi] = d[vi].clone()
                    d[vi][m] = 0.0
        C, D, pc, pd_ = model.encode_views(c, d)
        outs.append(model.predict(C, D, pc, pd_, H_c, H_d, ci[i:i + len(sl)],
                                  di[i:i + len(sl)], S_c, S_d))
    return torch.cat(outs, 0)


def metrics(yt, yp):
    yt = np.asarray(yt, np.float64).ravel()
    yp = np.asarray(yp, np.float64).ravel()
    mse = float(np.mean((yt - yp) ** 2))
    pcc = float(np.corrcoef(yt, yp)[0, 1]) if yp.std() > 1e-12 else 0.0
    return dict(MSE=mse, RMSE=float(np.sqrt(mse)), MAE=float(np.mean(np.abs(yt - yp))),
                R2=float(1 - np.sum((yt - yp) ** 2) / np.sum((yt - yt.mean()) ** 2)),
                PCC=pcc, n=int(yt.size))


def masks(scen_name, n, rng, n_dv):
    """Build the missingness mask by **index**; the index -> name mapping is
    verified by assert_semantics()."""
    dc = np.zeros((n, 4), bool)
    dd = np.zeros((n, n_dv), bool)
    if scen_name == "S0_Full":
        pass
    elif scen_name == "S1_Drop1Omics_Random":
        dc[np.arange(n), rng.randint(0, 4, n)] = True
    elif scen_name == "S2_Drop2Omics_Random":
        for i in range(n):
            dc[i, rng.choice(4, 2, replace=False)] = True
    elif scen_name == "S3_RNA_Only":
        dc[:, :3] = True          # keep index 3; assert_semantics checks it is transcriptomics
    elif scen_name == "S4_Drop1Drug_Random":
        dd[np.arange(n), rng.randint(0, n_dv, n)] = True
    elif scen_name == "S5_Drop2Views_Cross":
        dc[np.arange(n), rng.randint(0, 4, n)] = True
        dd[np.arange(n), rng.randint(0, n_dv, n)] = True
    return dc, dd


def assert_semantics(n_dv):
    """Hard check: S3 must keep transcriptomics and nothing else."""
    probe = masks("S3_RNA_Only", 4, np.random.RandomState(0), n_dv)
    kept = [CELL_VIEW_NAMES[i] for i in range(4) if not probe[0][0, i]]
    print(f"[VIEW GUARD] S3_RNA_Only keeps cell views = {kept}", flush=True)
    assert kept == ["transcriptomics"], f"[VIEW GUARD] S3 keeps {kept}, expected transcriptomics"
    for sn in MISSING:
        dc, dd = masks(sn, 3, np.random.RandomState(7), n_dv)
        kc = [CELL_VIEW_NAMES[i] for i in range(4) if not dc.min(0)[i]]
        kd = [DRUG_VIEW_NAMES[i] for i in range(n_dv) if not dd.min(0)[i]]
        print(f"[VIEW GUARD] {sn:24s} always visible cell={kc} drug={kd}", flush=True)


def spectrum(groups_key, yt, yp):
    """与 run_p0_inference.spectrum 完全同口径：二值相关性 + 按**预测**排序的 DCG@10。

    注意：早期版本误用 `argsort(-a)`（真值）排序，会使 NDCG 恒等于 1.0，已在此修正。
    """
    groups = {}
    for i, k in enumerate(groups_key):
        groups.setdefault(str(k), []).append(i)
    rhos, ndcgs = [], []
    for _, idx in groups.items():
        if len(idx) < 5:
            continue
        a, b = yt[idx], yp[idx]
        if np.std(a) < 1e-8:
            continue
        r = spearmanr(a, b).correlation
        if r is None or np.isnan(r):
            continue
        rhos.append(float(r))
        kk = min(10, len(a))
        ot, op = np.argsort(a)[:kk], np.argsort(b)[:kk]
        g = np.zeros(len(a))
        g[ot] = 1.0
        dcg = sum(g[o] / np.log2(i + 2) for i, o in enumerate(op[:kk]))
        idcg = sum(1.0 / np.log2(i + 2) for i in range(kk))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
    return dict(n_group=len(rhos), rho_median=float(np.median(rhos)) if rhos else None,
                rho_mean=float(np.mean(rhos)) if rhos else None,
                ndcg10=float(np.mean(ndcgs)) if ndcgs else None)


# ------------------------------------------------------------------ 训练
def train(model, P, epochs, patience, eval_every, chunk, lr, wd, tag, max_secs=0.0):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    tr, va = P["tr"], P["va"]
    ytr = torch.from_numpy((P["y"][tr] - P["y_mu"]) / P["y_sd"]).to(DEV)
    yva = torch.from_numpy((P["y"][va] - P["y_mu"]) / P["y_sd"]).to(DEV)
    best = dict(val=float("inf"), ep=0, state=None)
    bad, t0, hist = 0, time.time(), []
    ep = 0
    for ep in range(1, epochs + 1):
        model.train()
        model.reset_gate_stats()
        C, D, pc, pd_ = ref_views(model, P)
        ce, de = knn_edge(C.mean(1), 15), knn_edge(D.mean(1), 5)
        H_c, H_d, _, _, S_c, S_d = model.encode_ref(C, D, pc, pd_, ce, de)
        opt.zero_grad(set_to_none=True)
        perm = np.random.permutation(len(tr))
        nchunk = (len(tr) + chunk - 1) // chunk
        tot = 0.0
        for k in range(nchunk):
            sl = perm[k * chunk:(k + 1) * chunk]
            if len(sl) < 8:
                continue
            c, d, _, _ = gather(P, tr[sl])
            ci, di = ent_idx(P, tr[sl])
            Cc, Dc, pcc, pdd = model.encode_views(c, d)
            pred = model.predict(Cc, Dc, pcc, pdd, H_c, H_d, ci, di, S_c, S_d)
            loss = F.mse_loss(pred, ytr[sl]) + model.aux_loss() / nchunk
            loss.backward(retain_graph=(k < nchunk - 1))
            tot += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        hist.append(tot / nchunk)
        if not np.isfinite(hist[-1]):
            return best, hist, dict(status="nan", ep=ep, secs=time.time() - t0)
        if ep % eval_every == 0 or ep == 1:
            vm = float(F.mse_loss(predict_rows(model, P, va, make_refs(model, P)), yva))
            if vm < best["val"] - 1e-9:
                best = dict(val=vm, ep=ep,
                            state={k: v.detach().clone() for k, v in model.state_dict().items()})
                bad = 0
            else:
                bad += eval_every
            print(f"[{tag}] ep{ep:4d} train={hist[-1]:.4f} val={vm:.4f} "
                  f"best={best['val']:.4f}@{best['ep']} {time.time()-t0:.0f}s "
                  f"lrp={opt.param_groups[0]['lr']:.1e}", flush=True)
            if bad >= patience:
                print(f"[{tag}] 早停 @ep{ep}（best {best['ep']}）", flush=True)
                break
            if max_secs and (time.time() - t0) > max_secs:
                print(f"[{tag}] 触及墙钟上限 {max_secs:.0f}s，在 ep{ep} 停止取 best@{best['ep']}",
                      flush=True)
                break
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    model.eval()
    return best, hist, dict(status="ok", ep=ep, secs=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(VARIANTS))
    ap.add_argument("--scenario", default="random")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--patience", type=int, default=150)
    ap.add_argument("--eval-every", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=32768)
    ap.add_argument("--max-secs", type=float, default=0.0)
    ap.add_argument("--feat", type=int, default=128)
    ap.add_argument("--enc-hidden", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--gate-reg-coef", type=float, default=0.05)
    ap.add_argument("--out-dir", default=OUT)
    ap.add_argument("--skip-missing", action="store_true")
    ap.add_argument("--no-save-state", action="store_true")
    ap.add_argument("--respec", action="store_true",
                    help="recompute S0/S3 spectrum metrics from a saved state dict only")
    a = ap.parse_args()
    out_dir = a.out_dir
    os.makedirs(out_dir, exist_ok=True)

    # Optional device guard: set EXPECT_GPU_UUID to a substring of the expected GPU
    # UUID (e.g. for reproducing on a specific card). Empty by default.
    expect = os.environ.get("EXPECT_GPU_UUID", "")
    if DEV.type == "cuda":
        prop = torch.cuda.get_device_properties(0)
        print(f"[env] {prop.name} uuid={prop.uuid} "
              f"CVD={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
        if expect and expect not in str(prop.uuid):
            raise SystemExit("[DEVICE GUARD] unexpected GPU UUID "
                             f"{prop.uuid} (EXPECT_GPU_UUID={expect})")
    else:
        print("[env] running on CPU (training will be slow)", flush=True)

    tag = f"{a.variant.replace('/', '')}_{a.scenario}_s{a.seed}"
    t00 = time.time()
    P = prepare(a.scenario, a.seed)
    assert_semantics(len(P["dv"]))
    cfg = VARIANTS[a.variant]
    model = InductiveVNGATDODv2(P["cell_dims"], P["drug_dims"], feat=a.feat,
                                enc_hidden=a.enc_hidden, bridge=cfg["bridge"],
                                drop_mode=cfg["drop_mode"], use_graph=cfg["use_graph"],
                                z_dim=64, head_hidden=(1024, 512, 128), dropout=0.1,
                                gate_reg_coef=a.gate_reg_coef)
    if cfg["use_graph"]:
        from jbhi_upgrade_run.fixes.vn_norm_patch import install as b4
        b4(model)
    print(f"[{tag}] params={model.n_params():,} bridge={cfg['bridge']} "
          f"drop={cfg['drop_mode']} graph={cfg['use_graph']} feat={a.feat} "
          f"gcoef={a.gate_reg_coef}", flush=True)

    if a.respec:
        _sd = torch.load(os.path.join(out_dir, f"{tag}.pth"), map_location=DEV,
                         weights_only=True)
        model.load_state_dict(_sd)
        model.eval()
        _refs = make_refs(model, P)
        _te = P["te"]
        _df = data_ind.load_labels_sorted(os.path.join(DATA, "drug", "new_drugresponse.csv"))
        _ck = _df.iloc[_te]["CELL_ID"].astype(str).values
        _dk = _df.iloc[_te]["DRUG_ID"].astype(str).values
        _yt = P["y"][_te]
        _out = dict(variant=a.variant, scenario=a.scenario, seed=a.seed,
                    split_hash=P["sh"], params=model.n_params())
        for _sn in ("S0_Full", "S3_RNA_Only"):
            _si = MISSING.index(_sn)
            _dc, _dd = masks(_sn, len(_te), np.random.RandomState(1000 + _si), len(P["dv"]))
            _pm = (predict_rows(model, P, _te, _refs, miss=(_dc, _dd)).cpu().numpy()
                   * P["y_sd"] + P["y_mu"])
            _out[_sn] = dict(metrics=metrics(_yt, _pm), spec_cell=spectrum(_ck, _yt, _pm),
                             spec_drug=spectrum(_dk, _yt, _pm))
            print(f"[respec {tag}] {_sn:14s} MSE={_out[_sn]['metrics']['MSE']:.4f} "
                  f"rho_med={_out[_sn]['spec_cell']['rho_median']:.4f} "
                  f"NDCG@10={_out[_sn]['spec_cell']['ndcg10']:.4f} "
                  f"n_group={_out[_sn]['spec_cell']['n_group']}", flush=True)
        with open(os.path.join(out_dir, f"respec_{tag}.json"), "w", encoding="utf-8") as _f:
            json.dump(_out, _f, ensure_ascii=False, indent=2)
        print(f"[respec {tag}] done", flush=True)
        return

    best, hist, info = train(model, P, a.epochs, a.patience, a.eval_every, a.chunk,
                             a.lr, a.wd, tag, a.max_secs)

    refs = make_refs(model, P)
    te = P["te"]
    p = predict_rows(model, P, te, refs).cpu().numpy() * P["y_sd"] + P["y_mu"]
    yt = P["y"][te]
    m0 = metrics(yt, p)
    print(f"[{tag}] S0_Full MSE={m0['MSE']:.4f} R2={m0['R2']:.4f} PCC={m0['PCC']:.4f} "
          f"best_ep={best['ep']} 总 {time.time()-t00:.0f}s", flush=True)
    t_eval0 = time.time()

    # ---- 门控汇总（分侧） ----
    gates = None
    g = model.gate_summary()
    if g is not None:
        gates = dict(note=f"drop_mode={cfg['drop_mode']}")
        for side, names in (("cell", CELL_VIEW_NAMES), ("drug", DRUG_VIEW_NAMES)):
            if side in g:
                v = g[side].cpu().numpy()
                gates[side + "_drop"] = [float(x) for x in v]
                gates[side + "_keep"] = [float(1 - x) for x in v]
                gates[side + "_names"] = list(names)
                gates[side + "_mean_drop"] = float(v.mean())
        gates["mean_drop"] = float(np.nanmean(
            [gates.get("cell_mean_drop", np.nan), gates.get("drug_mean_drop", np.nan)]))

    # ---- 缺失场景 ----
    rows, spec_s3 = [], None
    n_dv = len(P["dv"])
    df = data_ind.load_labels_sorted(os.path.join(DATA, "drug", "new_drugresponse.csv"))
    ck = df.iloc[te]["CELL_ID"].astype(str).values
    dk = df.iloc[te]["DRUG_ID"].astype(str).values
    if not a.skip_missing:
        for si, sn in enumerate(MISSING):
            rng = np.random.RandomState(1000 + si)
            dc, dd = masks(sn, len(te), rng, n_dv)
            pm = predict_rows(model, P, te, refs, miss=(dc, dd)).cpu().numpy() * P["y_sd"] + P["y_mu"]
            mm = metrics(yt, pm)
            rec = dict(scenario=sn, **mm, ratio_vs_S0=mm["MSE"] / m0["MSE"])
            if a.scenario == "cold_cell":
                rec["spec_cell"] = spectrum(ck, yt, pm)
            rows.append(rec)
            print(f"[{tag}] {sn:24s} MSE={mm['MSE']:.4f} R2={mm['R2']:.4f} "
                  f"x{mm['MSE']/m0['MSE']:.2f}", flush=True)
            if sn == "S3_RNA_Only" and a.scenario == "cold_cell":
                spec_s3 = rec["spec_cell"]

    # ---- batch=1 等价性 + 延迟 ----
    sel = np.random.RandomState(0).choice(len(te), min(256, len(te)), replace=False)
    sub = np.sort(te[sel])
    pb = predict_rows(model, P, sub, refs).cpu().numpy()
    one = [float(predict_rows(model, P, np.array([r]), refs).cpu().numpy()[0]) for r in sub]
    bmax = float(np.max(np.abs(np.array(one) - pb)))
    lat = []
    for r in sub[:50]:
        t1 = time.perf_counter()
        predict_rows(model, P, np.array([r]), refs)
        if DEV.type == "cuda":
            torch.cuda.synchronize()
        lat.append((time.perf_counter() - t1) * 1000.0)
    lat_ms = float(np.median(lat))
    print(f"[{tag}] batch=1 max|Δ|={bmax:.3e}  延迟中位数={lat_ms:.2f} ms/call", flush=True)

    spec = None
    if a.scenario == "cold_cell":
        spec = dict(cell=spectrum(ck, yt, p), drug=spectrum(dk, yt, p),
                    cell_s3=spec_s3)
        print(f"[{tag}] 谱级 cell ρ_med={spec['cell']['rho_median']:.4f} "
              f"NDCG@10={spec['cell']['ndcg10']:.4f} N={spec['cell']['n_group']}；"
              f"S3 cell ρ_med={spec['cell_s3']['rho_median']:.4f}", flush=True)

    rec = dict(variant=a.variant, scenario=a.scenario, seed=a.seed, split_hash=P["sh"],
               params=model.n_params(), feat=a.feat, enc_hidden=a.enc_hidden,
               bridge=cfg["bridge"], drop_mode=cfg["drop_mode"], use_graph=cfg["use_graph"],
               gate_reg_coef=a.gate_reg_coef,
               cell_dims=P["cell_dims"], drug_dims=P["drug_dims"],
               cell_view_semantics=CELL_VIEW_NAMES, drug_view_semantics=DRUG_VIEW_NAMES,
               best_ep=best["ep"], best_val_mse_z=best["val"], train_info=info,
               total_secs=time.time() - t00, eval_secs=time.time() - t_eval0,
               metrics=m0, rows=rows, gates=gates, batch1_max_abs=bmax, batch1_lat_ms=lat_ms,
               spectrum=spec, epochs=a.epochs, patience=a.patience, chunk=a.chunk,
               lr=a.lr, wd=a.wd, loss_hist=hist[-200:])
    with open(os.path.join(out_dir, f"{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2)
    if not a.no_save_state:
        torch.save(model.state_dict(), os.path.join(out_dir, f"{tag}.pth"))
    np.savez_compressed(os.path.join(out_dir, f"{tag}_pred.npz"),
                        y_true=yt.astype(np.float32), y_pred=p.astype(np.float32),
                        cell_id=ck.astype("U24"), drug_id=dk.astype("U16"),
                        rows=te.astype(np.int64))
    print(f"[{tag}] done -> {out_dir}/{tag}.json  总 {time.time()-t00:.0f}s", flush=True)


if __name__ == "__main__":
    main()
