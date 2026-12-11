"""Kiểm tra tính NHÂN QUẢ: thay đổi dữ liệu sau thời điểm t không được làm đổi dự đoán tại t.

Đây là bằng chứng quan trọng cho báo cáo rằng hệ thống chạy được trực tuyến và không "nhìn trộm" tương lai.
"""

import _path  # noqa: F401
import numpy as np
import torch

from falldet.features import compute_features, forward_fill
from falldet.inference import Predictor, predict_sequence
from falldet.models.gcn import CausalSTGCN
from falldet.models.rule import RuleModel
from falldet.models.tcn import CausalTCN

T, W, FPS = 200, 30, 15


def _random_pose(rng):
    k = rng.uniform(0.2, 0.8, (T, 17, 3)).astype(np.float32)
    b = np.concatenate([k[..., :2].min(1), k[..., :2].max(1)], 1)
    v = rng.random(T) > 0.1
    return k, b, v


def _features(k, b, v):
    kf, bf = forward_fill(k, b, v)
    return compute_features(kf, bf, FPS)


def _check(predictor):
    rng = np.random.default_rng(0)
    k, b, v = _random_pose(rng)
    j1, g1 = _features(k, b, v)
    cut = 120
    k2, b2, v2 = k.copy(), b.copy(), v.copy()
    k2[cut + 1 :] = rng.uniform(0.2, 0.8, k2[cut + 1 :].shape)  # thay đổi toàn bộ tương lai
    v2[cut + 1 :] = ~v2[cut + 1 :]
    j2, g2 = _features(k2, b2, v2)
    assert np.allclose(j1[: cut + 1], j2[: cut + 1]) and np.allclose(g1[: cut + 1], g2[: cut + 1])
    e1, p1 = predict_sequence(predictor, j1, g1, W, 3)
    e2, p2 = predict_sequence(predictor, j2, g2, W, 3)
    past = e1 <= cut
    assert np.allclose(p1[past], p2[past], atol=1e-6)


def test_features_and_rule_causal():
    _check(Predictor(RuleModel()))


def test_tcn_causal():
    torch.manual_seed(0)
    _check(Predictor(CausalTCN(in_dim=57)))


def test_gcn_causal():
    torch.manual_seed(0)
    _check(Predictor(CausalSTGCN(window=W)))


def test_tcn_layer_is_causal_inside_window():
    """Đầu ra của các khối conv tại bước t không phụ thuộc các bước > t."""
    torch.manual_seed(0)
    m = CausalTCN(in_dim=57).eval()
    x = torch.randn(1, 57, W)
    h1 = m.blocks(x)
    x2 = x.clone()
    x2[:, :, 20:] = torch.randn(1, 57, W - 20)
    h2 = m.blocks(x2)
    assert torch.allclose(h1[:, :, :20], h2[:, :, :20], atol=1e-6)


def _dgnn(temporal):
    from falldet.models.dgnn import DGNNTemporal

    torch.manual_seed(0)
    return DGNNTemporal(temporal=temporal, window=W)


def test_dgnn_lstm_causal():
    _check(Predictor(_dgnn("lstm")))


def test_dgnn_transformer_causal():
    _check(Predictor(_dgnn("transformer")))


def test_dgnn_transformer_causal_inside_window():
    """Token tại vị trí t của Transformer (mặt nạ nhân quả) không phụ thuộc khung > t."""
    m = _dgnn("transformer").eval()
    j, g = torch.randn(2, W, 17, 3), torch.randn(2, W, 6)
    j2, g2 = j.clone(), g.clone()
    j2[:, 20:], g2[:, 20:] = torch.randn(2, W - 20, 17, 3), torch.randn(2, W - 20, 6)
    with torch.no_grad():
        h1, h2 = m.sequence(j, g), m.sequence(j2, g2)
    assert torch.allclose(h1[:, :20], h2[:, :20], atol=1e-5)
    assert not torch.allclose(h1[:, 25:], h2[:, 25:], atol=1e-5)  # kiểm tra test có "răng"


def test_dgnn_param_budget_matched():
    """Hai biến thể có số tham số xấp xỉ nhau (khác biệt do mô-đun thời gian, không do kích thước)."""
    n = {t: sum(p.numel() for p in _dgnn(t).parameters()) for t in ("lstm", "transformer")}
    assert abs(n["lstm"] - n["transformer"]) / n["transformer"] < 0.1, n
