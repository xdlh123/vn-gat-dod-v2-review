# -*- coding: utf-8 -*-
"""VN-GAT-DOD v2: end-to-end wide representation + view-level structured DOD.

Two core changes relative to the v1 backbone:

1) The frozen unsupervised auto-encoder (feat=32 per view) is removed. Each view
   is encoded by a *trainable* per-view encoder
   Linear(d_raw -> h) -> LayerNorm -> GELU -> Dropout -> Linear(h -> feat=128) -> LayerNorm,
   optimised jointly with the downstream objective. The z-score statistics used
   for normalisation are fitted on training entities only; test entities never
   contribute to the statistics.

2) The element-wise Bernoulli(0.5) fallback triggered by
   ``mask_std_threshold=0.1`` is deleted and replaced by *view-level structured
   masking*:
   - a lightweight gate takes the V view embeddings of a sample and predicts a
     per-view drop probability p in [p_min, p_max]; the last layer is
     zero-initialised so that the initial p equals p_min+(p_max-p_min)/2;
   - during training a Bernoulli(1-p) mask is sampled per view (hard mask in the
     forward pass with a straight-through estimator in the backward pass), at
     least one view per side is kept, and fusion weights are re-normalised over
     the kept views to avoid scale drift;
   - at inference, views whose raw input is identically zero receive an explicit
     zero weight and the remaining visible views share the re-normalised weight.

Retained components: inductive VN-GAT (B4 fix: LayerNorm outside the bridge),
the cross-network gated bridge, the pairwise interaction head
[z_c || z_d || z_c*z_d || s_c || s_d || per-view] (same as v1, feat 32 -> 128),
and batch=1 single-sample equivalence (the prediction head width does not depend
on the number of entities).

Ablation switches:
  drop_mode in {"structured", "random", "none"}  -> v2_Full / v2_RandomMask / v2_w/o_DOD
  use_graph=False                                -> v2_GraphFree_MLP (no VN-GAT, retrieval kept)
  bridge=False                                   -> v2_w/o_Bridge
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from framework.attention import MultiheadAttention
from framework.virtual_node_gat import VirtualNodeGAT, VirtualNodeRegularization

DEV = torch.device(os.environ.get("VNGAT_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu"))


def _mlp(sizes, dropout=0.0, out_act=False):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or out_act:
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class ViewEncoder(nn.Module):
    """单视图可训练编码器：LN + GELU + Dropout，输出 feat 维。"""

    def __init__(self, d_in, d_hid=256, d_out=128, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hid), nn.LayerNorm(d_hid), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_hid, d_out), nn.LayerNorm(d_out))

    def forward(self, x):
        return self.net(x)


class ViewGate(nn.Module):
    """视图级丢弃概率门控：输出 [N, V]，取值 [p_min, p_max]。"""

    def __init__(self, n_views, d_view, d_hid=128, p_min=0.05, p_max=0.5):
        super().__init__()
        self.p_min, self.p_max = p_min, p_max
        self.net = nn.Sequential(nn.Linear(n_views * d_view, d_hid), nn.GELU(),
                                 nn.Linear(d_hid, n_views))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)   # sigmoid(0)=0.5

    def forward(self, x):
        z = self.net(x.flatten(1))
        return self.p_min + (self.p_max - self.p_min) * torch.sigmoid(z)


class InductiveVNGATDODv2(nn.Module):
    def __init__(self, cell_dims, drug_dims, feat=128, enc_hidden=256, enc_dropout=0.1,
                 vn_hidden=64, vn_layers=4, vn_heads=4, bridge=True, use_msa=True,
                 cell_k=15, drug_k=5, z_dim=64, head_hidden=(1024, 512, 128),
                 dropout=0.1, drop_mode="structured", p_min=0.05, p_max=0.5,
                 target_drop=0.275, random_drop=0.3, gate_reg_coef=0.05,
                 lookup_temp=0.1, pair_mode="views", use_graph=True):
        super().__init__()
        self.n_cview, self.n_dview = len(cell_dims), len(drug_dims)
        self.cell_dims, self.drug_dims = list(cell_dims), list(drug_dims)
        self.feat = feat
        self.drop_mode = drop_mode
        self.target_drop = target_drop
        self.random_drop = random_drop
        self.gate_reg_coef = gate_reg_coef
        self.cell_k, self.drug_k = cell_k, drug_k
        self.lookup_temp = lookup_temp
        self.pair_mode = pair_mode
        self.use_msa = use_msa
        self.use_graph = use_graph
        self.p_min, self.p_max = p_min, p_max

        self.cell_enc = nn.ModuleList([ViewEncoder(d, enc_hidden, feat, enc_dropout)
                                       for d in cell_dims])
        self.drug_enc = nn.ModuleList([ViewEncoder(d, enc_hidden, feat, enc_dropout)
                                       for d in drug_dims])

        self.cell_gate = ViewGate(self.n_cview, feat, p_min=p_min, p_max=p_max)
        self.drug_gate = ViewGate(self.n_dview, feat, p_min=p_min, p_max=p_max)
        self.w_c = nn.Parameter(torch.zeros(self.n_cview))
        self.w_d = nn.Parameter(torch.zeros(self.n_dview))

        if use_msa:
            self.MSA = MultiheadAttention(feat, 4, dropout=0.1)

        if use_graph:
            self.vn_gat = VirtualNodeGAT(
                cell_in_dim=feat, drug_in_dim=feat, hidden_dim=vn_hidden,
                num_layers=vn_layers, num_heads=vn_heads, dropout=0.1,
                vn_scheme="B", share_vn_across_heads=True, residual=True,
                use_cross_bridge=bridge, bridge_lambda=0.3, vn_dropout=0.1,
            ).to(DEV)
            self.vn_reg = VirtualNodeRegularization(alpha=1e-4, beta=1e-4, gamma=1e-3)
            self.vn_out = 32   # framework.VirtualNodeGAT 的 cell_proj/drug_proj 输出维写死 32
            f_in = feat + self.vn_out
        else:
            # Graph-free：去掉 kNN-GAT / 虚拟节点 / 跨网桥，只保留多视图融合 + 配对交互头
            self.vn_gat = None
            self.vn_reg = None
            self.vn_out = feat
            f_in = 2 * feat

        self.z_dim = z_dim
        self.fuse_c = nn.Linear(f_in, z_dim)
        self.fuse_d = nn.Linear(f_in, z_dim)
        self.ln_c = nn.LayerNorm(z_dim)
        self.ln_d = nn.LayerNorm(z_dim)
        if pair_mode == "views":
            pair_dim = 3 * z_dim + 2 * feat + (self.n_cview + self.n_dview) * feat
        else:
            pair_dim = 3 * z_dim + 2 * feat
        self.head = _mlp([pair_dim] + list(head_hidden) + [1], dropout=dropout)
        self._p_cell, self._p_drug = [], []
        self.to(DEV)

    # ---------------- 视图编码 ----------------
    def encode_views(self, c_raw, d_raw):
        """c_raw/d_raw: list，每项 [N, d_k]（原始 z-score 特征，未编码）。"""
        cs, ds, pc, pd_ = [], [], [], []
        for enc, x in zip(self.cell_enc, c_raw):
            cs.append(enc(x))
            pc.append((x.detach().abs().sum(-1) > 1e-8).float())
        for enc, x in zip(self.drug_enc, d_raw):
            ds.append(enc(x))
            pd_.append((x.detach().abs().sum(-1) > 1e-8).float())
        return (torch.stack(cs, 1), torch.stack(ds, 1),
                torch.stack(pc, 1), torch.stack(pd_, 1))

    # ---------------- 视图融合（结构化 DOD / 随机视图丢弃 / 无掩蔽） ----------------
    def _fuse(self, x, gate, w_param, present, training, side="cell", record=False):
        N, V, D = x.shape
        vis = present
        allzero = vis.sum(1, keepdim=True) < 0.5
        vis = torch.where(allzero, torch.ones_like(vis), vis)   # 整侧全缺时不强加掩码
        w = F.softmax(w_param, dim=0).view(1, V)

        if training and self.drop_mode != "none":
            if self.drop_mode == "structured":
                p = gate(x)
                if record:
                    (self._p_cell if side == "cell" else self._p_drug).append(p.detach())
            else:
                p = torch.full((N, V), self.random_drop, device=x.device)
                if record:
                    (self._p_cell if side == "cell" else self._p_drug).append(p)
            keep_prob = ((1.0 - p) * vis).clamp(0.0, 1.0)
            keep = torch.bernoulli(keep_prob)
            dead = keep.sum(1) < 0.5
            if bool(dead.any()):
                idx = keep_prob.masked_fill(vis < 0.5, -1.0).argmax(1)
                keep = keep.clone()
                keep[dead] = 0.0
                keep[dead, idx[dead]] = 1.0
            m = keep + keep_prob - keep_prob.detach()   # STE
            eff = w * m
            hard = keep
        else:
            eff = w * vis
            hard = vis
        eff = eff / eff.sum(1, keepdim=True).clamp_min(1e-6)
        return (eff.unsqueeze(-1) * x).sum(1), hard

    def aux_loss(self):
        # 只用当前分块的门控概率，两端取平均，避免分块累积导致量纲漂移
        ps = []
        if self._p_cell:
            ps.append(self._p_cell[-1].mean())
        if self._p_drug:
            ps.append(self._p_drug[-1].mean())
        if not ps:
            return torch.zeros((), device=DEV)
        return self.gate_reg_coef * (torch.stack(ps).mean() - self.target_drop) ** 2

    def reset_gate_stats(self):
        self._p_cell, self._p_drug = [], []

    def gate_summary(self):
        """返回两侧各视图平均丢弃概率（仅记录预测分块，不含参考图）。"""
        out = {}
        if self._p_cell:
            out["cell"] = torch.cat(self._p_cell, 0).mean(0)
        if self._p_drug:
            out["drug"] = torch.cat(self._p_drug, 0).mean(0)
        return out or None

    # ---------------- 参考图编码（仅训练实体） ----------------
    def encode_ref(self, C, D, pc, pd_, c_edge, d_edge):
        s_c, _ = self._fuse(C, self.cell_gate, self.w_c, pc, self.training, "cell")
        s_d, _ = self._fuse(D, self.drug_gate, self.w_d, pd_, self.training, "drug")
        if self.vn_gat is None:
            # 无图：参考嵌入退化为融合向量本身，检索与配对头保持不变
            return s_c, s_d, None, None, s_c, s_d
        H_c, H_d, Vc, Vd = self.vn_gat(s_c, s_d, c_edge, d_edge)
        return H_c, H_d, Vc, Vd, s_c, s_d

    # ---------------- 归纳检索（只在训练参考库内找邻居） ----------------
    @torch.no_grad()
    def lookup(self, q, H_ref, S_ref, k, chunk=16384):
        qn = F.normalize(q, dim=-1)
        sn = F.normalize(S_ref, dim=-1)
        k = min(k, sn.shape[0])
        out = []
        for i in range(0, qn.shape[0], chunk):
            sim = qn[i:i + chunk] @ sn.T
            v, idx = sim.topk(k, dim=-1)
            w = F.softmax(v / self.lookup_temp, dim=-1)
            out.append(torch.bmm(w.unsqueeze(1), H_ref[idx]).squeeze(1))
        return torch.cat(out, 0)

    def _resolve(self, s, H, idx, S_ref, k):
        if idx is None:
            return self.lookup(s, H, S_ref, k)
        hit = idx >= 0
        if bool(hit.all()):
            return H[idx]
        h = H[torch.clamp(idx, min=0)].clone()
        miss = ~hit
        h[miss] = self.lookup(s[miss], H, S_ref, k)
        return h

    def predict(self, C, D, pc, pd_, H_c, H_d, cell_idx=None, drug_idx=None,
                S_c_ref=None, S_d_ref=None):
        s_c, hard_c = self._fuse(C, self.cell_gate, self.w_c, pc, self.training,
                                 "cell", record=True)
        s_d, hard_d = self._fuse(D, self.drug_gate, self.w_d, pd_, self.training,
                                 "drug", record=True)
        h_c = self._resolve(s_c, H_c, cell_idx, S_c_ref, self.cell_k)
        h_d = self._resolve(s_d, H_d, drug_idx, S_d_ref, self.drug_k)
        z_c = self.ln_c(self.fuse_c(torch.cat([s_c, h_c], dim=-1)))
        z_d = self.ln_d(self.fuse_d(torch.cat([s_d, h_d], dim=-1)))
        if self.pair_mode == "views":
            p = torch.cat([z_c, z_d, z_c * z_d, s_c, s_d,
                           (C * hard_c.unsqueeze(-1)).flatten(1),
                           (D * hard_d.unsqueeze(-1)).flatten(1)], dim=-1)
        else:
            p = torch.cat([z_c, z_d, z_c * z_d, s_c, s_d], dim=-1)
        return self.head(p).squeeze(-1)

    def n_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def knn_edge(feat, k):
    """参考实体上的无向 kNN 图（余弦相似度，排除自环）。"""
    f = F.normalize(feat.detach(), dim=-1)
    sim = f @ f.T
    sim.fill_diagonal_(-1e9)
    k = min(k, f.shape[0] - 1)
    idx = sim.topk(k, dim=-1).indices
    src = torch.arange(f.shape[0], device=f.device).unsqueeze(1).expand_as(idx).reshape(-1)
    dst = idx.reshape(-1)
    return torch.cat([src, dst]), torch.cat([dst, src])
