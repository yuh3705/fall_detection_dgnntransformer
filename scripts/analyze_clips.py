"""Phân tích cho dataset gồm CLIP NGẮN (URFD, Le2i): ngưỡng và hậu xử lý đã khóa, không chọn lại.

Clip ngắn làm FA/h vô nghĩa (URFD chỉ ~5 phút ADL) và nhiều clip bắt đầu ngã khi mô hình chưa có đủ
`data.window` giây lịch sử (phần thiếu được lặp frame đầu). Script báo:
  - recall trên mọi clip ngã và trên các clip có >= --min-history giây trước khi ngã
  - số clip ADL có ít nhất một cảnh báo giả, và cảnh báo giả rơi vào nhãn gốc nào
  - max xác suất trong cửa sổ ngã (mô hình có "thấy" cú ngã không, bất kể ngưỡng)

python scripts/analyze_clips.py --dataset urfd --runs e1_rule e1_tcn_s0 e1_tcn_s1 e1_tcn_s2
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from falldet.config import load_config
from falldet.data import io
from falldet.evaluation import load_preds, video_ground_truth
from falldet.events import evaluate_video
from falldet.postprocess import alerts_from_probs
from falldet.utils import read_json


def label_at(seg: pd.DataFrame, t: float) -> str:
    hit = seg[(seg["start_s"] <= t) & (seg["end_s"] > t)]
    return hit["label"].iloc[0] if len(hit) else "(không nhãn)"


def analyze(run: str, dataset: str, min_hist: float) -> dict:
    run_dir = Path("runs") / run
    cfg = load_config(run_dir / "config.yaml")
    th = read_json(run_dir / "threshold.json")["threshold"]
    pp, tol = cfg["postprocess"], cfg["eval"]["tolerance_s"]
    preds = load_preds(run_dir, dataset, "test")
    gt = video_ground_truth(cfg, dataset, {v: float(p["duration"]) for v, p in preds.items()})
    seg = io.load_segments(cfg["paths"]["processed_dir"], dataset)

    tp_all = n_all = tp_hist = n_hist = 0
    adl_clips = adl_clips_fa = fa_total = 0
    fa_labels, max_p = {}, []
    for v, p in preds.items():
        ev = gt[v]["events"]
        alerts = alerts_from_probs(p["t"], p["prob"], th, pp["k"], pp["n"], pp["cooldown_s"])
        r = evaluate_video(alerts, ev, gt[v]["ignore"], float(p["duration"]), tol)
        fa_total += r.fa
        if ev:
            n_all += len(ev)
            tp_all += r.tp
            if ev[0][0] >= min_hist:
                n_hist += len(ev)
                tp_hist += r.tp
            w = (p["t"] >= ev[0][0]) & (p["t"] <= ev[0][1] + tol)
            max_p.append(float(p["prob"][w].max()) if w.any() else 0.0)
        else:
            adl_clips += 1
            adl_clips_fa += int(r.fa > 0)
        if r.fa:
            windows = [(s, e + tol) for s, e in ev]
            s_v = seg[seg["video_id"] == v]
            for a in alerts:
                if not any(s <= a <= e for s, e in windows) and not any(s <= a <= e for s, e in gt[v]["ignore"]):
                    lab = label_at(s_v, a)
                    fa_labels[lab] = fa_labels.get(lab, 0) + 1
    max_p = np.array(max_p)
    return {
        "run": run, "threshold": th,
        "recall": tp_all / n_all if n_all else float("nan"), "tp": tp_all, "n_falls": n_all,
        f"recall_hist>={min_hist}s": tp_hist / n_hist if n_hist else float("nan"), "tp_hist": tp_hist, "n_hist": n_hist,
        "falls_maxp>=th": int((max_p >= th).sum()), "falls_maxp>=0.5": int((max_p >= 0.5).sum()),
        "fa": fa_total, "adl_clips_with_fa": adl_clips_fa, "adl_clips": adl_clips,
        "fa_by_label": dict(sorted(fa_labels.items(), key=lambda x: -x[1])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--min-history", type=float, default=2.0, help="giây trước khi ngã để tính recall nhóm 'đủ lịch sử'")
    ap.add_argument("--out", default=None, help="JSON kết quả (mặc định results/clips_<dataset>.json)")
    a = ap.parse_args()
    rows = [analyze(r, a.dataset, a.min_history) for r in a.runs]
    out = Path(a.out or f"results/clips_{a.dataset}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    df = pd.DataFrame(rows).drop(columns=["fa_by_label"])
    pd.set_option("display.width", 250)
    print(df.round(3).to_string(index=False))
    print()
    for r in rows:
        print(r["run"], "FA theo nhãn:", r["fa_by_label"])
    print(f"-> {out}")


if __name__ == "__main__":
    main()
