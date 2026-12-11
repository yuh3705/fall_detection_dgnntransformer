"""ST-GCN nhân quả trên đồ thị COCO-17, có ma trận kề học được (ý tưởng tinh chỉnh topology như AGCN/CTR-GCN).

Đây là mô hình GCN đối chứng gọn, tự chứa. Nếu muốn dùng đúng CTR-GCN gốc, xem docs/logic.md mục 5.3.

Input : joints (B, W, 17, 3) -> (B, 3, W, 17); glob (B, W, 6)
Block : GraphConv (A_chuẩn_hóa + B_học) -> BN -> ReLU -> CausalTemporalConv(kt x 1) -> BN -> +residual -> ReLU
Head  : đặc trưng tại bước cuối, trung bình theo khớp (B, C)  ||  MLP(glob phẳng)  -> Linear -> logit
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from falldet.features import COCO_EDGES, NUM_GLOBAL, NUM_JOINTS


def coco_adjacency() -> torch.Tensor:
    a = np.eye(NUM_JOINTS, dtype=np.float32)
    for i, j in COCO_EDGES:
        a[i, j] = a[j, i] = 1.0
    d = np.diag(1.0 / np.sqrt(a.sum(1)))
    return torch.from_numpy(d @ a @ d)


class GraphConv(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.register_buffer("A", coco_adjacency())
        self.B = nn.Parameter(torch.zeros(NUM_JOINTS, NUM_JOINTS))
        self.lin = nn.Conv2d(cin, cout, 1)

    def forward(self, x):  # x: (B, C, T, V)
        x = torch.einsum("bctv,vw->bctw", x, self.A + self.B)
        return self.lin(x)


class STBlock(nn.Module):
    def __init__(self, cin: int, cout: int, kt: int, dropout: float):
        super().__init__()
        self.gcn = GraphConv(cin, cout)
        self.bn1 = nn.BatchNorm2d(cout)
        self.kt = kt
        self.tconv = nn.Conv2d(cout, cout, (kt, 1))
        self.bn2 = nn.BatchNorm2d(cout)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = torch.relu(self.bn1(self.gcn(x)))
        h = F.pad(h, (0, 0, self.kt - 1, 0))  # pad bên trái trục thời gian => nhân quả
        h = self.bn2(self.tconv(h))
        return self.drop(torch.relu(h + self.skip(x)))


class CausalSTGCN(nn.Module):
    is_torch = True

    def __init__(self, channels=(64, 64, 128), temporal_kernel: int = 5, dropout: float = 0.2, window: int = 30):
        super().__init__()
        self.data_bn = nn.BatchNorm1d(3 * NUM_JOINTS)
        blocks, cin = [], 3
        for c in channels:
            blocks.append(STBlock(cin, c, temporal_kernel, dropout))
            cin = c
        self.blocks = nn.Sequential(*blocks)
        self.glob_mlp = nn.Sequential(nn.Linear(window * NUM_GLOBAL, 64), nn.ReLU(), nn.Dropout(dropout))
        self.head = nn.Linear(cin + 64, 1)

    def forward(self, joints: torch.Tensor, glob: torch.Tensor) -> torch.Tensor:
        b, w, v, c = joints.shape
        x = joints.permute(0, 2, 3, 1).reshape(b, v * c, w)  # chuẩn hóa dữ liệu theo (khớp, kênh)
        x = self.data_bn(x).reshape(b, v, c, w).permute(0, 2, 3, 1)  # (B, C, T, V)
        h = self.blocks(x)[:, :, -1, :].mean(-1)  # bước cuối, trung bình theo khớp
        gfeat = self.glob_mlp(glob.flatten(1))
        return self.head(torch.cat([h, gfeat], dim=1)).squeeze(-1)
