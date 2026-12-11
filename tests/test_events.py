import _path  # noqa: F401
import numpy as np

from falldet.events import aggregate, evaluate_video, select_threshold
from falldet.postprocess import alerts_from_probs


def test_matching_tp_dup_fa_ignore():
    events = [(10.0, 11.0), (50.0, 51.0)]
    ignore = [(11.0, 15.0)]
    alerts = [10.5, 12.0, 14.0, 30.0, 70.0]  # TP, dup (trong cửa sổ 10-13), ignore, FA, FA
    r = evaluate_video(alerts, events, ignore, duration=100.0, tol=2.0)
    assert (r.tp, r.duplicates, r.ignored, r.fa) == (1, 1, 1, 2)
    assert r.latencies == [0.5]
    # ADL = 100 - hợp([10,13],[50,53],[11,15]) = 100 - (5 + 3) = 92
    assert abs(r.adl_seconds - 92.0) < 1e-9


def test_aggregate_rates():
    r = evaluate_video([10.2], [(10.0, 11.0)], [], duration=3600 + 3.0, tol=2.0)
    m = aggregate([r])
    assert m["event_recall"] == 1.0 and m["fa"] == 0
    assert abs(m["adl_hours"] - 1.0) < 1e-6


def test_k_of_n_and_cooldown():
    t = np.round(np.arange(0, 30, 0.2), 3)
    p = np.zeros_like(t)
    p[(t >= 5) & (t < 7)] = 0.9  # 10 cập nhật liên tiếp vượt ngưỡng
    p[(t >= 10) & (t < 10.3)] = 0.9  # 2 cập nhật lẻ: không đủ 3/5
    alerts = alerts_from_probs(t, p, 0.5, k=3, n=5, cooldown_s=10)
    assert len(alerts) == 1 and abs(alerts[0] - 5.4) < 1e-6
    raw = alerts_from_probs(t, p, 0.5, k=1, n=1, cooldown_s=0)
    assert len(raw) == 12


def test_select_threshold_prefers_recall_under_fa_limit():
    curve = [
        {"threshold": 0.3, "event_recall": 1.0, "fa_per_hour": 3.0, "event_f1": 0.5},
        {"threshold": 0.5, "event_recall": 0.9, "fa_per_hour": 0.8, "event_f1": 0.8},
        {"threshold": 0.7, "event_recall": 0.9, "fa_per_hour": 0.2, "event_f1": 0.85},
    ]
    th, _ = select_threshold(curve, max_fa_per_hour=1.0)
    assert th == 0.7
