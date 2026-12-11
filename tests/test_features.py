import _path  # noqa: F401
import numpy as np

from falldet.data.synthetic import _pose
from falldet.features import FLIP_PERM, compute_features, forward_fill


def _single(theta):
    xy = _pose(theta, 0.0, 0.5, 0.9, 0.4)
    k = np.concatenate([xy, np.ones((17, 1))], 1)[None].repeat(2, 0).astype(np.float32)
    b = np.concatenate([xy.min(0), xy.max(0)])[None].repeat(2, 0).astype(np.float32)
    return compute_features(k, b, 15)


def test_trunk_angle_upright_vs_lying():
    _, g_up = _single(0.0)
    _, g_lie = _single(np.pi / 2)
    assert g_up[0, 4] < 0.05
    assert abs(g_lie[0, 4] - 0.5) < 0.05
    assert g_lie[0, 5] > g_up[0, 5]  # bbox nằm ngang rộng hơn


def test_forward_fill_uses_past_only():
    k = np.zeros((3, 17, 3), np.float32)
    k[0, :, :2], k[0, :, 2] = 0.3, 0.9
    k[2, :, :2], k[2, :, 2] = 0.7, 0.9
    b = np.zeros((3, 4), np.float32)
    kf, _ = forward_fill(k, b, np.array([True, False, True]))
    assert np.allclose(kf[1, :, :2], 0.3) and np.all(kf[1, :, 2] == 0)


def test_flip_perm_is_involution():
    assert np.array_equal(FLIP_PERM[FLIP_PERM], np.arange(17))
