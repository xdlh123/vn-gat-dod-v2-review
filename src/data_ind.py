"""Data layer: training-only AE pre-training + entity view encoding + cache.

严格约束：
- 细胞 4 组学 AE、药物 2 指纹 AE 仅在该次划分的 **训练集实体** 上 fit；
- 编码阶段对全部实体编码（测试实体也需特征向量用于配对级预测），但测试实体不进入参考图；
- 图像 CAE / 分子图 GAE 复用项目既有权重：它们是**逐药物独立**的图像/图重建任务，
  不涉及任何响应标签，也不存在跨药物的信息传递（参数共享 ≠ 样本泄漏），
  这一点在报告中显式声明。
"""
import contextlib
import io
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

DEV = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

CELL_TYPES = ["driver_crisprcas9", "driver_methylation", "driver_proteomics", "driver_transcriptomics"]
DRUG_TYPES = ["2dMACCS", "2dmorgan"]
FEAT = 32

CAE_CFG = dict(conv1_out=6, conv1_kernel=7, pool1_kernel=3, pool1_stride=3,
               conv2_out=12, conv2_kernel=3, pool2_kernel=4, pool2_stride=4,
               conv3_out=24, conv3_kernel=5, pool3_kernel=4, pool3_stride=4, fc1_size=1024)


def load_labels_sorted(path=None):
    if path is None:
        path = os.path.join(os.environ.get("VNGAT_DATA", "data"), "drug",
                            "new_drugresponse.csv")
    df = pd.read_csv(path)
    return df.sort_values(["CELL_ID", "DRUG_ID"]).reset_index(drop=True)


@contextlib.contextmanager
def quiet(to_file=None):
    buf = io.StringIO()
    old = sys.stdout
    sys.stdout = buf
    try:
        yield buf
    finally:
        sys.stdout = old
        if to_file:
            with open(to_file, "a", encoding="utf-8") as f:
                f.write(buf.getvalue())


def _ae_encode(name, X, fit_mask, feat, epochs):
    from model import build_autoencoder
    from train import train_autoencoder
    ae = build_autoencoder(X.shape[1], hidden_dims=[128, 64, feat]).to(DEV)
    data_fit = X[torch.tensor(fit_mask)] if fit_mask is not None else X
    t = time.time()
    with quiet():
        ae = train_autoencoder(model=ae, data=data_fit, name=name, learning_rate=1e-3,
                               weight_decay=1e-3, num_epochs=epochs, batch_size=32)
    ae.eval()
    dev = next(ae.parameters()).device
    with torch.no_grad():
        code, _ = ae(X.to(dev))
    print(f"  [AE] {name:42s} fit={int(fit_mask.sum()) if fit_mask is not None else len(X):5d} "
          f"/all={len(X):5d} dim={X.shape[1]:5d} -> {feat}  {time.time()-t:5.1f}s")
    return code.detach().cpu()


def _aligned_df_codes(feat_df, drug_ids):
    """把 DataFrame(每个元素是 ndarray) 按 drug_ids 顺序对齐成 [n, d] 张量。"""
    sub = feat_df.sort_index().loc[drug_ids]
    rows = [np.asarray(v).ravel() for v in sub.values.ravel()]
    return torch.tensor(np.stack(rows), dtype=torch.float32)


def build_views(split_key, train_cell_ids, train_drug_ids, cache_dir, feat=FEAT,
                ae_epochs=1000, force=False):
    """返回 dict: cell_views [n_c,v,D], drug_views [n_d,v,D], cell_ids, drug_ids, view names"""
    os.makedirs(cache_dir, exist_ok=True)
    cpath = os.path.join(cache_dir, f"views_{split_key}.pt")
    if os.path.exists(cpath) and not force:
        obj = torch.load(cpath, weights_only=False)
        print(f"[views] 命中缓存 {cpath}")
        return obj

    from data_loader import load_cell_features, load_drug_features
    from utils.feature_utils import get_image_coded
    from utils.graph_utils import get_graph_coded
    import compat_patch
    compat_patch.install(verbose=False)

    t0 = time.time()
    cf, cl = load_cell_features(os.environ.get("VNGAT_DATA", "data"), CELL_TYPES)
    dfe, dl = load_drug_features(os.path.join(os.environ.get("VNGAT_DATA", "data"), "drug"), DRUG_TYPES)
    print(f"[views] 特征加载 {time.time()-t0:.1f}s  cell={cl}  drug={dl}")

    cell_ids = [str(x) for x in cf[0].index]
    drug_ids = [int(x) for x in dfe[0].index]
    tc = set(str(x) for x in train_cell_ids)
    td = set(int(x) for x in train_drug_ids)
    cmask = np.array([c in tc for c in cell_ids])
    dmask = np.array([d in td for d in drug_ids])
    print(f"[views] 训练实体: cells {cmask.sum()}/{len(cell_ids)}  drugs {dmask.sum()}/{len(drug_ids)}")

    cell_views = []
    for i, df in enumerate(cf):
        X = torch.tensor(np.asarray(df.values, dtype=np.float32))
        cell_views.append(_ae_encode(f"ind_{split_key}_c_{cl[i]}", X, cmask, feat, ae_epochs))
    drug_views = []
    for i, df in enumerate(dfe):
        X = torch.tensor(np.asarray(df.values, dtype=np.float32))
        drug_views.append(_ae_encode(f"ind_{split_key}_d_{dl[i]}", X, dmask, feat, ae_epochs))

    t = time.time()
    with quiet():
        _, img_feat = get_image_coded(feat, cae_config=CAE_CFG, drug_count=len(drug_ids))
        _, graph_feat = get_graph_coded(feat, graph_enc_input_dim=75, graph_enc_hidden=[256, 256, 256],
                                        graph_enc_out_dim=96, graph_enc_adj_dim=96,
                                        graph_enc_reshape_dim=256, drug_count=len(drug_ids))
    drug_views.append(_aligned_df_codes(img_feat, drug_ids))
    drug_views.append(_aligned_df_codes(graph_feat, drug_ids))
    print(f"[views] 图像/图 编码 {time.time()-t:.1f}s")

    obj = dict(
        cell_views=torch.stack(cell_views, dim=1),      # [n_c, 4, D]
        drug_views=torch.stack(drug_views, dim=1),      # [n_d, 4, D]
        cell_ids=cell_ids, drug_ids=drug_ids,
        cell_view_names=[f"c_{x}" for x in cl],
        drug_view_names=[f"d_{x}" for x in dl] + ["d_image", "d_graph"],
    )
    torch.save(obj, cpath)
    print(f"[views] 保存 {cpath}  cell={tuple(obj['cell_views'].shape)} drug={tuple(obj['drug_views'].shape)} "
          f"总耗时 {time.time()-t0:.1f}s")
    return obj


def knn_edge(features, k):
    """无向 kNN 图，返回 (src, dst)。features 只包含参考（训练）实体。"""
    from model import SimGraphConstruction
    sim = SimGraphConstruction(k, features.device)
    edge, _ = sim(features)
    src = edge[0].long()
    dst = edge[1].long()
    # 对称化
    src2 = torch.cat([src, dst])
    dst2 = torch.cat([dst, src])
    return src2, dst2
