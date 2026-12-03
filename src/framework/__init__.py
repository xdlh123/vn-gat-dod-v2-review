# -*- coding: utf-8 -*-
"""Small building blocks used by VN-GAT-DOD v2.

Only ``framework.attention`` (multi-head attention) and
``framework.virtual_node_gat`` (virtual-node graph attention with the B4
LayerNorm placement) are part of the released code path, together with their
``utils`` / ``norm`` dependencies. The wider model zoo of the original code base
is intentionally not imported here, so that the package stays importable with the
dependencies listed in ``requirements.txt``.
"""

__all__ = ["attention", "norm", "utils", "virtual_node_gat"]
