"""Phân tích lỗi theo sự kiện: cảnh báo giả rơi vào nhãn gốc nào, lần ngã nào bị bỏ sót và vì sao.

Dùng ngưỡng ĐÃ KHÓA trong threshold.json (không chọn lại).

python scripts/analyze_errors.py --run runs/e1_tcn_s0 --dataset safer --split val
python scripts/analyze_errors.py --run runs/e1_tcn_s0 --dataset safer_home --split test

Ghi ra runs/<run>/errors_<dataset>_<split>[_cam]/: false_alarms.csv, missed.csv, summary.txt
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from falldet.config import load_config
from falldet.data import io
from falldet.evaluation import load_preds, video_ground_truth
from falldet.postprocess import alerts_from_probs
from falldet.utils import read_json


def label_at(seg: pd.DataFrame, t: float) -> str:
    hit = seg[(seg["start_s"] <= t) & (t < seg["end_s"])]
    return hit["label"].iloc[0] if len(hit) else "(không nhãn)"


def label_before(seg: pd.DataFrame, t: float) -> str:
    prev = seg[seg["end_s"] <= t]
    return prev["label"].iloc[-1] if len(prev) else "(đầu video)"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--camera", nargs="*", default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    run = Path(a.run)
    cfg = load_config(run / "config.yaml")
    sfx = f"_{a.tag}" if a.tag else ""
    th_info = read_json(run / f"threshold{sfx}.json")
    th, pp, tol = th_info["threshold"], th_info["postprocess"], cfg["eval"]["tolerance_s"]

    preds = load_preds(run, a.dataset, a.split)
    keep = io.filter_cameras(list(preds), cfg["paths"]["processed_dir"], a.dataset, a.camera)
    preds = {v: preds[v] for v in keep}
    gt = video_ground_truth(cfg, a.dataset, {v: float(p["duration"]) for v, p in preds.items()})
    segs = io.load_segments(cfg["paths"]["processed_dir"], a.dataset)

    fa_rows, miss_rows = [], []
    for vid, p in preds.items():
        seg = segs[segs["video_id"] == vid].sort_values("start_s")
        events, ignore = gt[vid]["events"], gt[vid]["ignore"]
        windows = [(s, e + tol) for s, e in events]
        alerts = alerts_from_probs(p["t"], p["prob"], th, pp["k"], pp["n"], pp["cooldown_s"])
        matched = [False] * len(windows)
        for al in sorted(alerts):
            inside = [i for i, (ws, we) in enumerate(windows) if ws <= al <= we]
            free = [i for i in inside if not matched[i]]
            if free:
                matched[free[0]] = True
            elif inside or any(s <= al <= e for s, e in ignore):
                continue
            else:
                fa_rows.append({"video_id": vid, "t": round(al, 2), "label": label_at(seg, al),
                                "label_before": label_before(seg, al)})
        if not any(not m for m in matched):
            continue
        pose = io.load_pose(cfg["paths"]["pose_dir"], a.dataset, vid)
        for (s, e), (ws, we), m in zip(events, windows, matched):
            if m:
                continue
            in_win = (p["t"] >= ws) & (p["t"] <= we)
            in_pose = (pose["t"] >= s - 2) & (pose["t"] <= e)
            miss_rows.append({
                "video_id": vid, "start_s": round(s, 2), "dur_s": round(e - s, 2),
                "max_prob": round(float(p["prob"][in_win].max()), 3) if in_win.any() else np.nan,
                "pose_valid": round(float(pose["valid"][in_pose].mean()), 2) if in_pose.any() else np.nan,
                "label_before": label_before(seg, s),
            })

    out = run / f"errors_{a.dataset}_{a.split}{io.camera_tag(a.camera)}{sfx}"
    out.mkdir(exist_ok=True)
    fa, miss = pd.DataFrame(fa_rows), pd.DataFrame(miss_rows)
    fa.to_csv(out / "false_alarms.csv", index=False)
    miss.to_csv(out / "missed.csv", index=False)

    lines = [f"{run.name} · {a.dataset}_{a.split} · camera={a.camera or 'tất cả'} · ngưỡng {th}",
             f"{len(preds)} video, {sum(len(g['events']) for g in gt.values())} lần ngã, "
             f"{len(fa)} cảnh báo giả, {len(miss)} lần bỏ sót", ""]
    if len(fa):
        lines += ["Cảnh báo giả theo nhãn tại thời điểm báo:", fa["label"].value_counts().to_string(), "",
                  "… và nhãn ngay trước đó:", fa["label_before"].value_counts().to_string(), ""]
    if len(miss):
        lines += ["Bỏ sót:",
                  f"  max_prob trong cửa sổ: trung vị {miss['max_prob'].median():.3f}; "
                  f"{(miss['max_prob'] < 0.5).sum()} lần < 0,5 (mô hình gần như không thấy), "
                  f"{(miss['max_prob'] >= th).sum()} lần >= ngưỡng (bị k-of-n/cooldown chặn)",
                  f"  pose hợp lệ quanh lúc ngã: trung vị {miss['pose_valid'].median():.2f}; "
                  f"{(miss['pose_valid'] < 0.5).sum()} lần < 50%",
                  "  nhãn ngay trước lần ngã bị sót:", miss["label_before"].value_counts().head(10).to_string()]
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
