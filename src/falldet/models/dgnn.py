"""DGNN (đồ thị có hướng, đỉnh = khớp, cạnh = xương) cho từng khung + mô-đun thời gian LSTM hoặc Transformer.

Lấy ý tưởng từ Shi et al. 2019 (DGNN) và Anticipatory Fall Detection (DGNN + LSTM, arXiv 2509.05337).
Đây là bản TỰ VIẾT cho bài toán phát hiện ngã của dự án, không phải bản tái hiện nguyên văn (bài gốc không công bố
danh sách cạnh, phương trình DGNN và mã nguồn). Chỗ khác bài gốc ghi ở docs/improvement_dgnn_transformer.md.

Input : joints (B, W, 17, 3) = (x, y tương đối, confidence); glob (B, W, 6)
Cây xương có hướng (cha -> con), 16 cạnh, gốc = hông trái:
    hông trái -> hông phải, vai trái, gối trái;  hông phải -> vai phải, gối phải;  vai trái -> khuỷu trái, mũi;
    vai phải -> khuỷu phải;  khuỷu -> cổ tay;  gối -> mắt cá;  mũi -> mắt trái, mắt phải;  mắt -> tai.
Mỗi khối DGNN (làm RIÊNG cho từng khung, không trộn thời gian):
    cạnh  e' = f([e, v_cha, v_con])            (cập nhật cạnh theo hai đỉnh đầu mút)
    đỉnh  v' = f([v, e'_vào, mean(e'_ra)])     (cập nhật đỉnh theo cạnh vào và các cạnh ra)
    cộng thêm ma trận kề học được B (khởi tạo 0) cho hai chiều thông điệp.
Mỗi khung -> vector = [trung bình đỉnh, trung bình cạnh, 6 đặc trưng toàn thân] -> Linear -> d.
Mô-đun thời gian (mô-đun duy nhất khác nhau giữa hai biến thể):
    lstm        : LSTM nhiều lớp, một chiều, lấy bước cuối
    transformer : encoder có mặt nạ nhân quả + mã hóa vị trí học được, lấy token cuối
Nhân quả: không khối nào nhìn khung t' > t; tại bước cuối chỉ có cửa sổ quá khứ.
"""

from __future__ import annotations

import torch
from torch import nn

from falldet.features import NUM_GLOBAL, NUM_JOINTS

# (cha, con) theo chỉ số COCO-17
PARENT_CHILD = [
    (11, 12), (11, 5), (12, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 0),
    (0, 1), (0, 2), (1, 3), (2, 4), (11, 13), (13, 15), (12, 14), (14, 16),
]
NUM_BONES = len(PARENT_CHILD)


def _incidence() -> tuple[torch.Tensor, torch.Tensor]:
    """in_[v, e] = 1 nếu v là con của cạnh e; out[v, e] = 1/số cạnh ra nếu v là cha của e."""
    a_in = torch.zeros(NUM_JOINTS, NUM_BONES)
    a_out = torch.zeros(NUM_JOINTS, NUM_BONES)
    for e, (p, c) in enumerate(PARENT_CHILD):
        a_in[c, e] = 1.0
        a_out[p, e] = 1.0
    a_out = a_out / a_out.sum(1, keepdim=True).clamp(min=1.0)
    return a_in, a_out


class DGNNBlock(nn.Module):
    def __init__(self, cv_in: int, ce_in: int, cv_out: int, ce_out: int):
        super().__init__()
        parent = torch.tensor([p for p, _ in PARENT_CHILD])
        child = torch.tensor([c for _, c in PARENT_CHILD])
        a_in, a_out = _incidence()
        self.register_buffer("parent", parent)
        self.register_buffer("child", child)
        self.register_buffer("a_in", a_in)
        self.register_buffer("a_out", a_out)
        self.b_in = nn.Parameter(torch.zeros(NUM_JOINTS, NUM_BONES))
        self.b_out = nn.Parameter(torch.zeros(NUM_JOINTS, NUM_BONES))
        self.edge = nn.Sequential(nn.Linear(ce_in + 2 * cv_in, ce_out), nn.LayerNorm(ce_out), nn.ReLU())
        self.vert = nn.Sequential(nn.Linear(cv_in + 2 * ce_out, cv_out), nn.LayerNorm(cv_out), nn.ReLU())
        self.skip_v = nn.Linear(cv_in, cv_out) if cv_in != cv_out else nn.Identity()
        self.skip_e = nn.Linear(ce_in, ce_out) if ce_in != ce_out else nn.Identity()

    def forward(self, v: torch.Tensor, e: torch.Tensor):  # v: (N, 17, Cv), e: (N, 16, Ce)
        e2 = self.edge(torch.cat([e, v[:, self.parent], v[:, self.child]], dim=-1))
        m_in = torch.einsum("ve,nec->nvc", self.a_in + self.b_in, e2)  # cạnh đi vào đỉnh
        m_out = torch.einsum("ve,nec->nvc", self.a_out + self.b_out, e2)  # trung bình cạnh đi ra
        v2 = self.vert(torch.cat([v, m_in, m_out], dim=-1))
        return v2 + self.skip_v(v), e2 + self.skip_e(e)


class FrameDGNN(nn.Module):
    """(N, 17, 3) -> vector (N, 2 * channels[-1]); xử lý từng khung độc lập."""

    def __init__(self, channels=(16, 32, 64)):
        super().__init__()
        blocks, cv, ce = [], 3, 3
        for c in channels:
            blocks.append(DGNNBlock(cv, ce, c, c))
            cv = ce = c
        self.blocks = nn.ModuleList(blocks)
        self.out_dim = 2 * channels[-1]
        parent = torch.tensor([p for p, _ in PARENT_CHILD])
        child = torch.tensor([c for _, c in PARENT_CHILD])
        self.register_buffer("parent", parent)
        self.register_buffer("child", child)

    def forward(self, joints: torch.Tensor) -> torch.Tensor:
        v = joints
        bone_xy = joints[:, self.child, :2] - joints[:, self.parent, :2]
        bone_conf = torch.minimum(joints[:, self.child, 2:], joints[:, self.parent, 2:])
        e = torch.cat([bone_xy, bone_conf], dim=-1)
        for blk in self.blocks:
            v, e = blk(v, e)
        return torch.cat([v.mean(1), e.mean(1)], dim=-1)


class DGNNTemporal(nn.Module):
    is_torch = True

    def __init__(self, temporal: str = "transformer", channels=(16, 32, 64), embed: int = 64, window: int = 30,
                 dropout: float = 0.2, lstm_hidden: int = 64, lstm_layers: int = 2,
                 tf_layers: int = 2, tf_heads: int = 4, tf_ff: int = 128):
        super().__init__()
        if temporal not in ("lstm", "transformer"):
            raise ValueError(f"temporal không hỗ trợ: {temporal}")
        self.temporal = temporal
        self.window = window
        self.frame = FrameDGNN(channels)
        self.proj = nn.Sequential(nn.Linear(self.frame.out_dim + NUM_GLOBAL, embed), nn.LayerNorm(embed), nn.ReLU())
        if temporal == "lstm":
            self.rnn = nn.LSTM(embed, lstm_hidden, lstm_layers, batch_first=True,
                               dropout=dropout if lstm_layers > 1 else 0.0)
            out = lstm_hidden
        else:
            self.pos = nn.Parameter(torch.zeros(1, window, embed))
            nn.init.trunc_normal_(self.pos, std=0.02)
            layer = nn.TransformerEncoderLayer(embed, tf_heads, tf_ff, dropout, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, tf_layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(embed)
            self.register_buffer("mask", torch.triu(torch.full((window, window), float("-inf")), diagonal=1))
            out = embed
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(out, 1)

    def tokens(self, joints: torch.Tensor, glob: torch.Tensor) -> torch.Tensor:
        """(B, W, d): mỗi vị trí chỉ phụ thuộc khung hiện tại (và quá khứ nếu qua mô-đun thời gian)."""
        b, w, v, c = joints.shape
        f = self.frame(joints.reshape(b * w, v, c)).reshape(b, w, -1)
        return self.proj(torch.cat([f, glob], dim=-1))

    def sequence(self, joints: torch.Tensor, glob: torch.Tensor) -> torch.Tensor:
        x = self.tokens(joints, glob)
        if self.temporal == "lstm":
            return self.rnn(x)[0]
        w = x.shape[1]
        return self.norm(self.enc(x + self.pos[:, :w], mask=self.mask[:w, :w]))

    def forward(self, joints: torch.Tensor, glob: torch.Tensor) -> torch.Tensor:
        h = self.sequence(joints, glob)[:, -1]
        return self.head(self.drop(h)).squeeze(-1)
