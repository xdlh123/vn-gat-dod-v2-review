import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .utils import device

class SelfAttention(nn.Module):
    def __init__(self, dim_q, dim_k, dim_v):
        super(SelfAttention, self).__init__()
        self.dim_q = dim_q
        self.dim_k = dim_k
        self.dim_v = dim_v
        self.linear_q = nn.Linear(dim_q, dim_k, bias=False)
        self.linear_k = nn.Linear(dim_q, dim_k, bias=False)
        self.linear_v = nn.Linear(dim_q, dim_v, bias=False)
        self._norm_fact = 1 / math.sqrt(dim_k)

    def forward(self, x):
        batch, dim_q = x.shape
        assert dim_q == self.dim_q

        q = self.linear_q(x)
        k = self.linear_k(x)
        v = self.linear_v(x)

        dist = torch.mm(q, k.transpose(0, 1)) * self._norm_fact
        dist = F.softmax(dist, dim=-1)
        att = torch.mm(dist, v)
        return att


class MultiheadAttention(nn.Module):
    def __init__(self, hid_dim, n_heads, dropout=0.1):
        super().__init__()
        assert hid_dim % n_heads == 0
        self.hid_dim = hid_dim
        self.n_heads = n_heads
        self.head_dim = hid_dim // n_heads
        self.fc_q = nn.Linear(hid_dim, hid_dim).to(device)
        self.fc_k = nn.Linear(hid_dim, hid_dim).to(device)
        self.fc_v = nn.Linear(hid_dim, hid_dim).to(device)
        self.fc_o = nn.Linear(hid_dim, hid_dim).to(device)
        self.dropout = nn.Dropout(dropout).to(device)
        self.scale = torch.sqrt(torch.FloatTensor([self.head_dim])).to(device)

    def forward(self, x, mask=None):
        bsz = x.shape[0]
        Q = self.fc_q(x)
        K = self.fc_k(x)
        V = self.fc_v(x)
        Q = Q.view(bsz, -1, self.n_heads, self.head_dim).permute(0, 2, 1, 3).to(device)
        K = K.view(bsz, -1, self.n_heads, self.head_dim).permute(0, 2, 1, 3).to(device)
        V = V.view(bsz, -1, self.n_heads, self.head_dim).permute(0, 2, 1, 3).to(device)
        energy = torch.matmul(Q, K.permute(0, 1, 3, 2)).to(device) / self.scale
        if mask is not None:
            energy = energy.masked_fill(mask == 0, -1e10)
        attention = self.dropout(F.softmax(energy, dim=-1))
        x = torch.matmul(attention, V)
        x = x.permute(0, 2, 1, 3).contiguous()
        x = x.view(bsz, self.hid_dim)
        x = self.fc_o(x)
        return x


class CrossAttention(nn.Module):
    def __init__(self, d_in, d_out_kq, d_out_v):
        super().__init__()
        self.d_out_kq = d_out_kq
        self.W_query = nn.Parameter(torch.rand(d_in, d_out_kq))
        self.W_key = nn.Parameter(torch.rand(d_in, d_out_kq))
        self.W_value = nn.Parameter(torch.rand(d_in, d_out_v))

    def forward(self, x_1, x_2):
        queries_1 = x_1 @ self.W_query
        keys_2 = x_2 @ self.W_key
        values_2 = x_2 @ self.W_value
        attn_scores = queries_1 @ keys_2.T
        attn_weights = torch.softmax(
            attn_scores / math.sqrt(self.d_out_kq), dim=-1)
        context_vec = attn_weights @ values_2
        return context_vec