import torch
import torch.nn as nn
from .utils import device

class DNorm(nn.Module):
    def __init__(self, dim1=0, dim2=1):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.softmax = nn.Softmax(dim=self.dim1).to(device)

    def forward(self, attn):
        attn = self.softmax(attn)
        attn = attn / torch.sum(attn, dim=self.dim2, keepdim=True)
        return attn