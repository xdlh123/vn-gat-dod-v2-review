# -*- coding: utf-8 -*-
"""Compatibility shim for ``torch_sparse`` / ``torch_scatter``.

This release does not need sparse-tensor operators on the main path: the four
cell views and the two fingerprint views are dense matrices, and the VN-GAT graph
is consumed as an ``edge_index`` tensor by ``framework/virtual_node_gat.py``.
The shim exists because the optional ``EncoderGCN`` path and the third-party
baseline code import ``torch_sparse`` / ``torch_scatter`` at module load time.

``install()``
  1. registers minimal pure-PyTorch stand-ins in ``sys.modules`` when the real
     packages are absent, so that ``import torch_sparse`` succeeds;
  2. patches ``EncoderGCN.forward`` to consume an ``edge_index`` instead of a
     ``SparseTensor`` (the two are equivalent: ``SparseTensor(row, col).t()``
     encodes the message direction ``col -> row``, and ``GCNConv`` expects
     ``edge_index = [src, dst]``, hence ``stack([E[1], E[0]])``);
  3. is a no-op, and therefore always safe to call, when nothing needs patching.

Nothing is written to disk; the patch lives in the current process only.
"""
import sys
import types

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- stubs
def _segment_csr(src, indptr, reduce="sum"):
    """Pure-PyTorch ``segment_csr`` over the last dimension of ``src``."""
    out = []
    for i in range(len(indptr) - 1):
        seg = src[indptr[i]:indptr[i + 1]]
        if seg.numel() == 0:
            out.append(torch.zeros_like(src[0]))
        elif reduce == "max":
            out.append(seg.max(dim=0).values)
        elif reduce == "mean":
            out.append(seg.mean(dim=0))
        else:
            out.append(seg.sum(dim=0))
    return torch.stack(out, dim=0)


class _SparseTensorStub(object):
    """Minimal placeholder: construction works, computation raises."""

    def __init__(self, *a, **kw):
        self.args = a

    def t(self):
        raise NotImplementedError(
            "SparseTensor.t() is not available in this release; the released code "
            "path uses edge_index tensors instead (see src/compat_patch.py).")


def _install_stubs():
    added = []
    try:
        import torch_scatter  # noqa: F401
    except ImportError:
        m = types.ModuleType("torch_scatter")
        m.segment_csr = _segment_csr
        m.segment_coo = lambda src, index, reduce="sum": src
        sys.modules["torch_scatter"] = m
        added.append("torch_scatter")
    try:
        import torch_sparse  # noqa: F401
    except ImportError:
        m = types.ModuleType("torch_sparse")
        m.SparseTensor = _SparseTensorStub
        sys.modules["torch_sparse"] = m
        added.append("torch_sparse")
    return added


# --------------------------------------------------------------------------- patch
def _enc_forward(self, drug_feature, drug_adj, drug_batch):
    from torch_scatter import segment_csr
    edge_index = torch.stack([drug_adj[1], drug_adj[0]], dim=0).to(drug_feature.device)
    x_drug = self.drug_conv(drug_feature.reshape(-1, self.dim_drug), edge_index)
    x_drug = F.relu(x_drug).reshape(-1, self.drug_layer[0])
    x_drug = self.drug_graph_bn1(x_drug)
    for i in range(len(self.drug_layer) - 1):
        x_drug = self.graph_conv[i](x_drug, edge_index)
        x_drug = F.relu(x_drug)
        x_drug = self.graph_bn[i](x_drug)
    x_drug = self.conv_end(x_drug, edge_index)
    x_drug = F.relu(x_drug)
    x_drug = self.batch_end(x_drug)
    x_drug_all = segment_csr(x_drug, drug_batch, reduce="max")
    encoded = self.l1(x_drug_all)
    A = torch.sigmoid(torch.mm(torch.t(x_drug_all), x_drug_all))
    return x_drug_all, A, encoded


def install(verbose=True):
    added = _install_stubs()
    patched = []
    try:
        from framework import encoder_gcn as EG
        EG.EncoderGCN.forward = _enc_forward
        patched.append("framework.encoder_gcn.EncoderGCN")
    except Exception as e:  # pragma: no cover - optional module
        if verbose:
            print("[compat] framework.encoder_gcn skipped:", e)
    if verbose:
        print(f"[compat] stubs added: {added or 'none (real packages present)'}; "
              f"patched: {patched or 'none'}")
    return patched
