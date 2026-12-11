"""Causal TCN: conv 1D giãn nở, chỉ pad bên trái nên đầu ra tại t không phụ thuộc t' > t.

Input : joints (B, W, 17, 3), glob (B, W, 6)
        -> ghép thành (B, W, 57) -> (B, 57, W)
Blocks: [CausalConv(k, d) -> BN -> ReLU -> Dropout] x2 + residual, d = 1, 2, 4, 8
Head  : lấy bước thời gian cuối (B, C) -> Linear -> logit (B,)
Receptive field với k=3, d=1,2,4,8, 2 conv/block: 1 + 2*(k-1)*(1+2+4+8) = 61 frame (>= W=30).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class CausalConv1d(nn.Conv1d):
    def __init__(self, cin: int, cout: int, kernel: int, dilation: int = 1):
        super().__init__(cin, cout, kernel, dilation=dilation)
        self.left_pad = (kernel - 1) * dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(F.pad(x, (self.left_pad, 0)))


class TCNBlock(nn.Module):
    def __init__(self, cin: int, cout: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            CausalConv1d(cin, cout, kernel, dilation),
            nn.BatchNorm1d(cout),
            nn.ReLU(),
            nn.Dropout(dropout),
            CausalConv1d(cout, cout, kernel, dilation),
            nn.BatchNorm1d(cout),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        return torch.relu(self.net(x) + self.skip(x))


class CausalTCN(nn.Module):
    is_torch = True

    def __init__(self, in_dim: int, channels: int = 64, kernel: int = 3, dilations=(1, 2, 4, 8), dropout: float = 0.2):
        super().__init__()
        layers, cin = [], in_dim
        for d in dilations:
            layers.append(TCNBlock(cin, channels, kernel, d, dropout))
            cin = channels
        self.blocks = nn.Sequential(*layers)
        self.head = nn.Linear(channels, 1)

    def forward(self, joints: torch.Tensor, glob: torch.Tensor) -> torch.Tensor:
        x = torch.cat([joints.flatten(2), glob], dim=-1)  # (B, W, 57)
        h = self.blocks(x.transpose(1, 2))  # (B, C, W)
        return self.head(h[:, :, -1]).squeeze(-1)
