"""
虚拟节点 (Virtual Node) 增强的 GAT 模型 (改进版 - 修复版)
========================================
基于论文思路实现，在细胞系-药物异构图中加入全局虚拟节点，
解决 GAT 消息传递中的长程依赖和信息捕获不完整问题。

核心改进：
  1. 引入可学习全局虚拟节点 + EMA 更新机制
  2. 添加虚拟节点质量门控，自适应调节信息流
  3. 层级虚拟节点传播，逐层提炼全局信息
  4. 多头虚拟节点独立性增强
  5. 残差连接 + Dropout 防止过平滑/过拟合
  6. 修复多头输出维度匹配问题
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
#  工具函数
# ==============================================================================

def init_weights(module, gain=1.0):
    """Xavier 均匀初始化"""
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


# ==============================================================================
#  虚拟节点初始化方案
# ==============================================================================

class VirtualNodeInit(nn.Module):
    """
    虚拟节点 Vc 的初始化方案集合。

    方案 A: 全局平均池化 + 可学习全局偏置（推荐）
        Vc = mean(all_cell_line_features) + learnable_bias
        结合统计信息和可学习参数

    方案 B: 可学习参数 + EMA 平滑
        Vc = EMA(nn.Parameter, batch_mean)
        全局参数与批次统计的平滑融合

    方案 C: 领域知识引导的多头注意力池化
        Vc = MultiHeadAttention(driver_mutation, cell_features)
        用驱动突变信息加权聚合
    """

    def __init__(self, hidden_dim: int, scheme: str = "A"):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.scheme = scheme

        if scheme == "A":
            # 方案 A: 全局平均池化 + 可学习偏置
            self.bias = nn.Parameter(torch.zeros(1, hidden_dim))
            self.scale = nn.Parameter(torch.ones(1, hidden_dim))
            
        elif scheme == "B":
            # 方案 B: 可学习参数
            self.virtual_node = nn.Parameter(torch.randn(1, hidden_dim) * 0.1)
            # EMA 缓冲
            self.register_buffer('ema_vn', torch.zeros(1, hidden_dim))
            self.register_buffer('ema_momentum', torch.tensor(0.9))
            
        elif scheme == "C":
            # 方案 C: 多头注意力池化
            self.num_heads = 4
            self.head_dim = hidden_dim // self.num_heads
            self.query = nn.Parameter(torch.randn(1, self.num_heads, self.head_dim) * 0.1)
            self.key = nn.Linear(hidden_dim, hidden_dim)
            self.value = nn.Linear(hidden_dim, hidden_dim)
            init_weights(self.key)
            init_weights(self.value)

    def forward(self, cell_features: torch.Tensor, mutation_weights: torch.Tensor = None):
        """
        Args:
            cell_features: (N, hidden_dim) 所有细胞系节点特征
            mutation_weights: (N,) 或 (N, 1) 驱动突变权重（仅方案 C）
        Returns:
            Vc: (1, hidden_dim) 虚拟节点特征
        """
        if self.scheme == "A":
            # 方案 A: 全局平均池化 + 可学习变换
            Vc = cell_features.mean(dim=0, keepdim=True)
            Vc = Vc * self.scale + self.bias
            # LayerNorm 稳定初始化
            Vc = F.layer_norm(Vc, [self.hidden_dim])

        elif self.scheme == "B":
            # 方案 B: 可学习参数 + EMA 平滑
            if self.training:
                batch_mean = cell_features.mean(dim=0, keepdim=True)
                # 更新 EMA
                with torch.no_grad():
                    self.ema_vn = self.ema_momentum * self.ema_vn + \
                                 (1 - self.ema_momentum) * batch_mean.detach()
                # 融合全局参数和批次统计
                Vc = 0.7 * self.virtual_node + 0.3 * batch_mean
            else:
                Vc = 0.5 * self.virtual_node + 0.5 * self.ema_vn
            Vc = F.layer_norm(Vc, [self.hidden_dim])

        elif self.scheme == "C":
            # 方案 C: 多头注意力池化
            N = cell_features.size(0)
            
            # 生成 key, value
            keys = self.key(cell_features).view(N, self.num_heads, self.head_dim)
            values = self.value(cell_features).view(N, self.num_heads, self.head_dim)
            
            if mutation_weights is not None:
                # 融合驱动突变权重
                if mutation_weights.dim() == 1:
                    mutation_weights = mutation_weights.unsqueeze(-1)
                mutation_bias = mutation_weights.unsqueeze(-1).expand(-1, self.num_heads, self.head_dim)
                keys = keys + mutation_bias * 0.1
            
            # 计算注意力
            attn_scores = (self.query * keys).sum(dim=-1) / math.sqrt(self.head_dim)
            attn_weights = F.softmax(attn_scores, dim=0).unsqueeze(-1)
            
            # 加权聚合
            Vc_multihead = (attn_weights * values).sum(dim=0)  # (num_heads, head_dim)
            Vc = Vc_multihead.reshape(1, self.hidden_dim)
            Vc = F.layer_norm(Vc, [self.hidden_dim])

        else:
            raise ValueError(f"Unknown scheme: {self.scheme}")

        return Vc

    def extra_repr(self):
        return f"scheme={self.scheme}, hidden_dim={self.hidden_dim}"


# ==============================================================================
#  单层虚拟节点 GAT
# ==============================================================================

class VirtualNodeGATLayer(nn.Module):
    """
    带虚拟节点的 GAT 层 (增强版)。

    改进：
      1. 虚拟节点质量门控，自适应调节信息注入强度
      2. 虚拟节点与实体节点的双向信息流
      3. 增强的残差连接机制

    消息传递过程：
      对于实体节点 i:
        h_i' = α_ii·W·h_i + Σ α_ij·W·h_j + gate_i·α_iV·W·Vc

      虚拟节点 Vc 更新：
        Vc' = σ(W_v · [Σ α_Vj·W·h_j] + b_v) + residual
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float = 0.2,
        alpha: float = 0.2,
        residual: bool = True,
        vn_dropout: float = 0.1,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.residual = residual

        # 线性变换 W
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        init_weights(self.W)

        # 注意力参数 a (2*out_dim -> 1)
        self.a = nn.Parameter(torch.zeros(1, 2 * out_dim))
        nn.init.xavier_uniform_(self.a, gain=1.0)

        # 虚拟节点变换（更新 Vc 时用）
        self.W_v = nn.Linear(out_dim, out_dim, bias=True)
        init_weights(self.W_v)

        # 虚拟节点质量门控
        self.vn_gate = nn.Sequential(
            nn.Linear(out_dim, out_dim // 4),
            nn.ReLU(),
            nn.Linear(out_dim // 4, 1),
            nn.Sigmoid()
        )
        init_weights(self.vn_gate[0])
        init_weights(self.vn_gate[2])

        # 虚拟节点 Dropout
        self.vn_dropout = nn.Dropout(vn_dropout)
        self.dropout = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(alpha)

    def _prepare_attention(
        self,
        h: torch.Tensor,
        Vc: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
    ):
        """
        构建稀疏扩展图 — 含虚拟节点 Vc 的边索引

        Args:
            h:         (N, in_dim)   实体节点特征
            Vc:        (1, in_dim)   虚拟节点特征
            edge_src:  (E,)          原始边源节点索引
            edge_dst:  (E,)          原始边目标节点索引

        Returns:
            Wh:    (N+1, out_dim)   变换后的节点特征
            src:   (E + 2N + 1,)   扩展边源节点
            dst:   (E + 2N + 1,)   扩展边目标节点
            total: int             总节点数 N+1
        """
        N = h.size(0)
        total = N + 1  # N 个实体 + 1 个虚拟节点

        # 变换所有节点
        h_all = torch.cat([h, Vc], dim=0)      # (N+1, in_dim)
        Wh = self.W(h_all)                      # (N+1, out_dim)

        # Vc 全连接边: 每个实体 ↔ Vc
        vn_to_entities = torch.arange(N, device=h.device)   # 实体索引 0..N-1
        vn_idx = torch.full((N,), N, device=h.device)       # Vc 索引 = N

        # 拼接所有边: 原始边 + 实体→Vc + Vc→实体 + Vc自环
        src = torch.cat([
            edge_src,              # 原始边源
            vn_to_entities,        # 实体 → Vc
            vn_idx,                # Vc → 实体
            torch.tensor([N], device=h.device),   # Vc自环
        ])
        dst = torch.cat([
            edge_dst,              # 原始边目标
            vn_idx,                # 实体 → Vc
            vn_to_entities,        # Vc → 实体
            torch.tensor([N], device=h.device),   # Vc自环
        ])

        return Wh, src, dst, total

    def _compute_attention_sparse(self, Wh, src, dst, total_nodes):
        """
        稀疏注意力计算 — 纯 PyTorch 1.x 兼容
        逐目标节点做 softmax 归一化，不依赖 torch_scatter
        """
        Wh_src = Wh[src]
        Wh_dst = Wh[dst]
        concat = torch.cat([Wh_src, Wh_dst], dim=-1)

        # 逐边注意力分数 e_ij (num_edges,)
        e = self.leaky_relu((concat @ self.a.T).squeeze(-1))
        e = torch.clamp(e, min=-1e4, max=1e4)  # 防止 exp 溢出

        # 逐目标节点 softmax: α_ij = exp(e_ij) / Σ_k exp(e_kj)
        e_exp = torch.exp(e)

        sum_exp = torch.zeros(total_nodes, device=Wh.device)
        sum_exp.index_add_(0, dst, e_exp)

        alpha = e_exp / (sum_exp[dst] + 1e-10)
        alpha = self.dropout(alpha)

        return alpha, src, dst

    def _compute_vn_quality(self, Vc: torch.Tensor):
        """计算虚拟节点质量门控系数"""
        quality = self.vn_gate(Vc)  # (1, 1)
        return quality

    def forward(
        self,
        h: torch.Tensor,
        Vc: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        num_real_nodes: int,
    ):
        """
        Args:
            h:          (N, in_dim)    实体节点特征
            Vc:         (1, in_dim)    虚拟节点特征
            edge_src:   (E,)           边源节点索引
            edge_dst:   (E,)           边目标节点索引
            num_real_nodes: N          实体节点数
        Returns:
            h_out:  (N, out_dim)     更新后的实体节点
            Vc_out: (1, out_dim)     更新后的虚拟节点
        """
        N = num_real_nodes

        # 1. 构建稀疏扩展图（含 Vc 边）
        Wh, src, dst, total_nodes = self._prepare_attention(h, Vc, edge_src, edge_dst)
        out_dim = Wh.size(-1)

        # 2. 稀疏注意力计算
        alpha, src, dst = self._compute_attention_sparse(Wh, src, dst, total_nodes)

        # 3. 稀疏消息聚合: h'_i = Σ_j α_ij · Wh_j
        weighted_messages = alpha.unsqueeze(-1) * Wh[dst]  # (num_edges, out_dim)
        h_new_all = torch.zeros(total_nodes, out_dim, device=Wh.device)
        h_new_all.index_add_(0, src, weighted_messages)    # (total_nodes, out_dim)

        # 4. 拆分实体节点和虚拟节点
        h_new = h_new_all[:N]                                  # (N, out_dim)
        Vc_new_raw = h_new_all[N:N+1]                          # (1, out_dim)

        # 5. 计算虚拟节点质量门控
        vn_quality = self._compute_vn_quality(Vc_new_raw)     # (1, 1)

        # 6. 更新虚拟节点
        Vc_new = self.W_v(Vc_new_raw)                          # (1, out_dim)
        Vc_new = Vc_new * vn_quality                           # 质量门控
        Vc_new = self.vn_dropout(Vc_new)                       # Vc Dropout

        # 7. 实体节点注入质量门控后的虚拟节点信息
        # 只取 实体→Vc 的边（排除 Vc 自环 src=N）
        vn_mask = (dst == N) & (src != N)
        if vn_mask.any():
            vn_messages = weighted_messages[vn_mask]          # (num_vn_edges, out_dim)
            vn_src = src[vn_mask]
            vn_agg = torch.zeros(N, out_dim, device=Wh.device)
            vn_agg.index_add_(0, vn_src, vn_messages)
            h_new = h_new + 0.1 * vn_agg * vn_quality.squeeze()

        # 8. 残差连接
        if self.residual and h.size(-1) == self.out_dim:
            h_new = h_new + h
            Vc_new = Vc_new + Vc

        return h_new, Vc_new

    def extra_repr(self):
        return (f"in_dim={self.in_dim}, out_dim={self.out_dim}, "
                f"residual={self.residual}")


# ==============================================================================
#  多头虚拟节点 GAT 层
# ==============================================================================

class MultiHeadVirtualGATLayer(nn.Module):
    """
    多头版本的虚拟节点 GAT 层 (增强版)。

    改进：
      1. 每个头都有独立的虚拟节点变换
      2. 头间信息交互机制
      3. 更丰富的输出组合策略
      4. 输出维度投影，确保与下一层兼容
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_heads: int = 4,
        dropout: float = 0.2,
        alpha: float = 0.2,
        residual: bool = True,
        share_vn_across_heads: bool = True,
        concat: bool = True,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.concat = concat
        self.share_vn_across_heads = share_vn_across_heads
        self.out_dim = out_dim * num_heads if concat else out_dim

        # 每个头独立的 GAT 层
        self.vn_layers = nn.ModuleList([
            VirtualNodeGATLayer(
                in_dim=in_dim,
                out_dim=out_dim,
                dropout=dropout,
                alpha=alpha,
                residual=residual,
            ) for _ in range(num_heads)
        ])

        if share_vn_across_heads:
            # 头间虚拟节点融合模块
            self.vn_fusion = nn.Sequential(
                nn.Linear(out_dim * num_heads, out_dim),
                nn.LayerNorm(out_dim),
                nn.ReLU(),
                nn.Linear(out_dim, out_dim)
            )
            init_weights(self.vn_fusion[0])
            init_weights(self.vn_fusion[3])
            
            # 头间注意力权重
            self.head_attention = nn.Parameter(
                torch.ones(num_heads) / num_heads
            )

        # 输出投影：如果使用 concat，需要投影回原始维度以确保下一层兼容
        if concat and num_heads > 1:
            self.output_proj = nn.Linear(out_dim * num_heads, out_dim)
            init_weights(self.output_proj)

    def forward(
        self,
        h: torch.Tensor,
        Vc: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        num_real_nodes: int,
    ):
        """
        Args:
            h:      (N, in_dim)    实体节点特征
            Vc:     (1, in_dim)    虚拟节点特征
            edge_src: (E,)         边源节点索引
            edge_dst: (E,)         边目标节点索引
            num_real_nodes: N      实体节点数
        Returns:
            h_out:  (N, out_dim) 总是输出 out_dim 维度
            Vc_out: (1, out_dim) 虚拟节点
        """
        # 每个头独立计算
        h_heads, Vc_heads = [], []
        for layer in self.vn_layers:
            h_h, Vc_h = layer(h, Vc, edge_src, edge_dst, num_real_nodes)
            h_heads.append(h_h)
            Vc_heads.append(Vc_h)

        # 实体节点输出
        if self.concat:
            h_cat = torch.cat(h_heads, dim=-1)  # (N, out_dim * num_heads)
            # 投影回 out_dim 以保持维度兼容
            h_out = self.output_proj(h_cat)     # (N, out_dim)
        else:
            h_out = torch.mean(torch.stack(h_heads), dim=0)  # (N, out_dim)

        # 虚拟节点输出
        if self.share_vn_across_heads:
            # 头间虚拟节点融合
            Vc_stacked = torch.cat(Vc_heads, dim=-1)  # (1, out_dim * num_heads)
            Vc_out = self.vn_fusion(Vc_stacked)       # (1, out_dim)

            # 加权平均（基于学习到的头注意力）
            head_weights = F.softmax(self.head_attention, dim=0)
            Vc_weighted = sum(
                w * vc for w, vc in zip(head_weights, Vc_heads)
            )
            Vc_out = 0.5 * Vc_out + 0.5 * Vc_weighted  # 融合两种方式
        else:
            Vc_out = torch.mean(torch.stack(Vc_heads), dim=0)  # (1, out_dim)

        return h_out, Vc_out


# ==============================================================================
#  跨网络虚拟节点桥
# ==============================================================================

class CrossNetworkBridge(nn.Module):
    """
    细胞系虚拟节点 Vc <-> 药物虚拟节点 Vd 之间的跨模态桥梁 (增强版)。

    改进：
      1. 双向门控机制，自适应控制信息流
      2. 多层非线性变换增强表达能力
      3. 残差连接 + LayerNorm 稳定训练

    传播方式：
      Vc_new = Vc_local + λ_c · f(Ws · Vd)
      Vd_new = Vd_local + λ_d · f(Wsᵀ · Vc)
    """

    def __init__(self, hidden_dim: int, init_lambda: float = 0.3):
        super().__init__()

        # 双向门控网络
        self.gate_c = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )
        self.gate_d = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )
        init_weights(self.gate_c[0])
        init_weights(self.gate_c[2])
        init_weights(self.gate_d[0])
        init_weights(self.gate_d[2])

        # 共享参数桥
        self.Ws = nn.Linear(hidden_dim, hidden_dim, bias=False)
        init_weights(self.Ws, gain=0.3)

        # 可学习门控系数
        self.lambda_c = nn.Parameter(torch.tensor(init_lambda))
        self.lambda_d = nn.Parameter(torch.tensor(init_lambda))

        # LayerNorm
        self.norm_c = nn.LayerNorm(hidden_dim)
        self.norm_d = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        Vc: torch.Tensor,    # (1, hidden_dim)
        Vd: torch.Tensor,    # (1, hidden_dim)
    ):
        """双向跨域传播：Vc <-> Vd"""
        
        # 计算双向门控
        concat_c = torch.cat([Vc, Vd], dim=-1)
        concat_d = torch.cat([Vd, Vc], dim=-1)
        gate_c = self.gate_c(concat_c)
        gate_d = self.gate_d(concat_d)

        # 可学习门控系数
        lambda_c = torch.sigmoid(self.lambda_c)
        lambda_d = torch.sigmoid(self.lambda_d)

        # 细胞系 ← 药物
        msg_from_d = torch.tanh(self.Ws(Vd))
        Vc_aligned = Vc + lambda_c * gate_c * msg_from_d
        Vc_out = self.norm_c(Vc_aligned)

        # 药物 ← 细胞系
        msg_from_c = torch.tanh(self.Ws(Vc))
        Vd_aligned = Vd + lambda_d * gate_d * msg_from_c
        Vd_out = self.norm_d(Vd_aligned)

        return Vc_out, Vd_out

    def extra_repr(self):
        return (f"lambda_c={self.lambda_c.item():.3f}, "
                f"lambda_d={self.lambda_d.item():.3f}")


# ==============================================================================
#  完整模型
# ==============================================================================

class VirtualNodeGAT(nn.Module):
    """
    完整的虚拟节点 GAT 模型 (增强版)。

    架构改进：
      1. 全局虚拟节点注册表 + EMA 更新
      2. 层级虚拟节点传播 + 跳跃连接
      3. 虚拟节点质量监控
      4. 增强的跨网络桥接
      5. 修复多头输出维度问题
    """

    def __init__(
        self,
        cell_in_dim: int,
        drug_in_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.2,
        vn_scheme: str = "A",
        share_vn_across_heads: bool = True,
        residual: bool = True,
        use_cross_bridge: bool = True,
        bridge_lambda: float = 0.3,
        vn_dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.use_cross_bridge = use_cross_bridge
        # 输入投影
        self.cell_encoder = nn.Linear(cell_in_dim, hidden_dim)
        self.drug_encoder = nn.Linear(drug_in_dim, hidden_dim)
        init_weights(self.cell_encoder)
        init_weights(self.drug_encoder)
        # 输入处理
        self.cell_norm = nn.LayerNorm(hidden_dim)
        self.drug_norm = nn.LayerNorm(hidden_dim)
        self.drug_proj = nn.Linear(self.hidden_dim,32)
        self.cell_proj = nn.Linear(self.hidden_dim,32)
        # 虚拟节点初始化
        self.vn_init = VirtualNodeInit(hidden_dim, scheme=vn_scheme)
        
        # 全局虚拟节点注册表 (跨批次记忆)
        self.register_buffer('global_Vc', torch.zeros(1, hidden_dim))
        self.register_buffer('global_Vd', torch.zeros(1, hidden_dim))
        self.register_buffer('global_momentum', torch.tensor(0.95))

        # 堆叠多层 GAT
        self.cell_layers = nn.ModuleList()
        self.drug_layers = nn.ModuleList()

        for layer_idx in range(num_layers):
            in_dim = hidden_dim  # 总是 hidden_dim（因为 MultiHead 内部做投影）
            out_dim = hidden_dim
            is_last = (layer_idx == num_layers - 1)

            cell_layer = MultiHeadVirtualGATLayer(
                in_dim=in_dim,
                out_dim=out_dim,
                num_heads=num_heads,
                dropout=dropout,
                residual=residual,
                share_vn_across_heads=share_vn_across_heads,
                concat=not is_last,  # 最后一层也使用 concat+投影 或 avg
            )
            drug_layer = MultiHeadVirtualGATLayer(
                in_dim=in_dim,
                out_dim=out_dim,
                num_heads=num_heads,
                dropout=dropout,
                residual=residual,
                share_vn_across_heads=share_vn_across_heads,
                concat=not is_last,
            )
            self.cell_layers.append(cell_layer)
            self.drug_layers.append(drug_layer)

            # 每层后的 LayerNorm（输入维度始终是 hidden_dim）
            self.add_module(f"cell_norm_{layer_idx}", nn.LayerNorm(hidden_dim))
            self.add_module(f"drug_norm_{layer_idx}", nn.LayerNorm(hidden_dim))
            
            # 层级虚拟节点跳跃连接权重
            self.register_parameter(
                f"vn_skip_weight_{layer_idx}",
                nn.Parameter(torch.tensor(0.1))
            )

        # 跨网络桥
        if use_cross_bridge:
            self.cross_bridge = CrossNetworkBridge(hidden_dim, bridge_lambda)

        # 虚拟节点 Dropout
        self.vn_dropout = nn.Dropout(vn_dropout)

    def init_virtual_node(
        self,
        cell_features: torch.Tensor,
        drug_features: torch.Tensor = None,
        mutation_weights: torch.Tensor = None,
    ):
        """初始化虚拟节点，融合全局记忆"""
        Vc_local = self.vn_init(cell_features, mutation_weights)
        
        if drug_features is not None:
            Vd_local = self.vn_init(drug_features)
        else:
            Vd_local = self.vn_init(cell_features)  # 回退方案

        # 融合全局记忆
        if self.training and self.global_Vc.norm() > 0:
            Vc = 0.8 * Vc_local + 0.2 * self.global_Vc
            Vd = 0.8 * Vd_local + 0.2 * self.global_Vd
        else:
            Vc = Vc_local
            Vd = Vd_local

        return Vc, Vd

    def forward(
        self,
        cell_features: torch.Tensor,
        drug_features: torch.Tensor,
        cell_edges: tuple,
        drug_edges: tuple,
        cell_mutation_weights: torch.Tensor = None,
        return_all: bool = False,
    ):
        """
        全稀疏前向传播 — 不再创建任何稠密 N×N 矩阵

        Args:
            cell_features: (N_cell, cell_in_dim)
            drug_features: (N_drug, drug_in_dim)
            cell_edges:     (edge_src, edge_dst)  细胞图边索引
            drug_edges:     (edge_src, edge_dst)  药物图边索引
            cell_mutation_weights: 驱动突变权重（可选）
            return_all: 是否返回所有中间层输出
        Returns:
            h_cell, h_drug, Vc, Vd
        """
        # === 输入编码 ===
        h_cell = self.cell_norm(self.cell_encoder(cell_features))
        h_drug = self.drug_norm(self.drug_encoder(drug_features))

        N_cell, N_drug = h_cell.size(0), h_drug.size(0)

        # === 初始化虚拟节点 ===
        Vc, Vd = self.init_virtual_node(h_cell, h_drug, cell_mutation_weights)
        Vc = self.vn_dropout(Vc)
        Vd = self.vn_dropout(Vd)

        # 提取边索引，加上自环
        cell_src, cell_dst = cell_edges
        drug_src, drug_dst = drug_edges

        # 添加自环到边索引
        cell_self = torch.arange(N_cell, device=cell_features.device)
        drug_self = torch.arange(N_drug, device=drug_features.device)
        cell_src = torch.cat([cell_src, cell_self])
        cell_dst = torch.cat([cell_dst, cell_self])
        drug_src = torch.cat([drug_src, drug_self])
        drug_dst = torch.cat([drug_dst, drug_self])

        # 收集所有层输出
        all_cell_out = [h_cell]
        all_drug_out = [h_drug]
        all_Vc = [Vc]
        all_Vd = [Vd]

        # 初始虚拟节点用于跳跃连接
        Vc_initial = Vc.clone()
        Vd_initial = Vd.clone()

        # === 多层 GAT 传播 ===
        for layer_idx in range(self.num_layers):
            # 细胞系分支
            h_cell, Vc_new = self.cell_layers[layer_idx](
                h_cell, Vc, cell_src, cell_dst, N_cell)

            # 层级跳跃连接
            skip_weight = torch.sigmoid(
                getattr(self, f"vn_skip_weight_{layer_idx}")
            )
            Vc = Vc_new + skip_weight * Vc_initial

            # LayerNorm
            h_cell = getattr(self, f"cell_norm_{layer_idx}")(h_cell)

            # 药物分支
            h_drug, Vd_new = self.drug_layers[layer_idx](
                h_drug, Vd, drug_src, drug_dst, N_drug)

            # 层级跳跃连接
            Vd = Vd_new + skip_weight * Vd_initial

            # LayerNorm
            h_drug = getattr(self, f"drug_norm_{layer_idx}")(h_drug)

            # 跨网络桥
            if self.use_cross_bridge:
                Vc, Vd = self.cross_bridge(Vc, Vd)

            # 虚拟节点 Dropout
            Vc = self.vn_dropout(Vc)
            Vd = self.vn_dropout(Vd)

            all_cell_out.append(h_cell)
            all_drug_out.append(h_drug)
            all_Vc.append(Vc)
            all_Vd.append(Vd)

        # 更新全局虚拟节点记忆
        if self.training:
            with torch.no_grad():
                self.global_Vc = self.global_momentum * self.global_Vc + \
                                (1 - self.global_momentum) * Vc.detach().mean(0, keepdim=True)
                self.global_Vd = self.global_momentum * self.global_Vd + \
                                (1 - self.global_momentum) * Vd.detach().mean(0, keepdim=True)
        h_cell = self.cell_proj(h_cell)
        h_drug = self.drug_proj(h_drug)
        if return_all:
            return all_cell_out, all_drug_out, all_Vc, all_Vd

        return h_cell, h_drug, Vc, Vd

    def extra_repr(self):
        return (
            f"layers={self.num_layers}, hidden={self.hidden_dim}, "
            f"bridge={self.use_cross_bridge}"
        )


# ==============================================================================
#  损失函数：辅助约束 (增强版)
# ==============================================================================

class VirtualNodeRegularization(nn.Module):
    """
    虚拟节点的正则化损失 (增强版)。

    改进：
      1. 自适应权重调整
      2. 多样性损失，防止虚拟节点坍缩
      3. 信息量约束
    """

    def __init__(self, alpha: float = 1e-3, beta: float = 1e-3, gamma: float = 5e-3):
        super().__init__()
        self.alpha = alpha  # L2 正则化强度 (增大)
        self.beta = beta    # 多样性约束强度
        self.gamma = gamma  # 信息量约束强度 (增大)

    def forward(self, Vc: torch.Tensor, Vd: torch.Tensor):
        """
        计算虚拟节点正则化损失
        """
        # L2 正则化 (控制范数)
        l2_vc = torch.norm(Vc, p=2)
        l2_vd = torch.norm(Vd, p=2)
        l2_loss = l2_vc + l2_vd

        # 多样性损失 (防止虚拟节点特征坍缩)
        vc_var = Vc.var(dim=0).mean()
        vd_var = Vd.var(dim=0).mean()
        diversity_loss = -torch.log(vc_var + 1e-8) - torch.log(vd_var + 1e-8)

        # 信息量约束 (鼓励 Vc 和 Vd 保持一定差异性)
        cos_sim = F.cosine_similarity(Vc, Vd, dim=-1).abs().mean()
        target_sim = 0.5
        info_loss = (cos_sim - target_sim).pow(2)

        # 组合损失
        loss = (self.alpha * l2_loss + 
                self.beta * diversity_loss + 
                self.gamma * info_loss)

        return loss


# ==============================================================================
#  使用示例
# ==============================================================================

def example_usage():
    """演示如何使用改进的 VirtualNodeGAT。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 模拟数据
    N_cell, N_drug = 100, 50
    cell_feat_dim, drug_feat_dim = 1024, 512
    hidden_dim = 128

    cell_features = torch.randn(N_cell, cell_feat_dim).to(device)
    drug_features = torch.randn(N_drug, drug_feat_dim).to(device)

    # 随机邻接矩阵
    cell_adj = torch.randint(0, 2, (N_cell, N_cell)).float().to(device)
    drug_adj = torch.randint(0, 2, (N_drug, N_drug)).float().to(device)

    # 模型初始化
    model = VirtualNodeGAT(
        cell_in_dim=cell_feat_dim,
        drug_in_dim=drug_feat_dim,
        hidden_dim=hidden_dim,
        num_layers=3,
        num_heads=4,
        dropout=0.2,
        vn_scheme="A",
        share_vn_across_heads=True,
        residual=True,
        use_cross_bridge=True,
        bridge_lambda=0.3,
        vn_dropout=0.1,
    ).to(device)

    # 前向传播
    h_cell, h_drug, Vc, Vd = model(cell_features, drug_features, cell_adj, drug_adj)

    print("=" * 60)
    print("  VirtualNodeGAT (增强版) 示例")
    print("=" * 60)
    print(f"  细胞系节点表征: {h_cell.shape}")  # (100, 128)
    print(f"  药物节点表征:   {h_drug.shape}")  # (50, 128)
    print(f"  细胞系虚拟节点 Vc: {Vc.shape}")   # (1, 128)
    print(f"  药物虚拟节点 Vd: {Vd.shape}")     # (1, 128)
    print(f"  参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 虚拟节点统计
    print(f"  ||Vc||: {Vc.norm().item():.4f}")
    print(f"  ||Vd||: {Vd.norm().item():.4f}")
    print(f"  Var(Vc): {Vc.var().item():.6f}")
    print(f"  Var(Vd): {Vd.var().item():.6f}")
    print("=" * 60)

    # 正则化损失 (增强版)
    reg = VirtualNodeRegularization(alpha=1e-3, beta=1e-3, gamma=5e-3)
    loss_reg = reg(Vc, Vd)
    print(f"  增强版正则化损失: {loss_reg.item():.4f}")
    print("=" * 60)


# ==============================================================================
#  方案对比测试
# ==============================================================================

def compare_init_schemes():
    """对比三种虚拟节点初始化方案的效果。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    N_cell, N_drug = 50, 30
    hidden_dim = 64

    cell_features = torch.randn(N_cell, hidden_dim).to(device)
    drug_features = torch.randn(N_drug, hidden_dim).to(device)
    cell_adj = torch.eye(N_cell).to(device)
    drug_adj = torch.eye(N_drug).to(device)

    mutation_weights = torch.rand(N_cell).to(device)

    results = {}
    for scheme in ["A", "B", "C"]:
        model = VirtualNodeGAT(
            cell_in_dim=hidden_dim,
            drug_in_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_layers=2,
            num_heads=2,
            dropout=0.1,
            vn_scheme=scheme,
            use_cross_bridge=True,
        ).to(device)

        h_cell, h_drug, Vc, Vd = model(
            cell_features, drug_features, cell_adj, drug_adj,
            cell_mutation_weights=mutation_weights if scheme == "C" else None,
        )

        vc_norm = Vc.norm().item()
        vc_var = Vc.var().item()
        vc_entropy = -(F.softmax(Vc, dim=-1) * F.log_softmax(Vc, dim=-1)).sum().item()
        
        results[scheme] = {
            "Vc_norm": vc_norm,
            "Vc_var": vc_var,
            "Vc_entropy": vc_entropy
        }
        print(f"  方案 {scheme}: ||Vc||={vc_norm:.4f}, "
              f"Var(Vc)={vc_var:.4f}, Entropy(Vc)={vc_entropy:.4f}")

    return results


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  虚拟节点 GAT 模型 (增强版)")
    print("=" * 60)

    example_usage()

    print("\n" + "=" * 60)
    print("  三种初始化方案对比")
    print("=" * 60)
    compare_init_schemes()