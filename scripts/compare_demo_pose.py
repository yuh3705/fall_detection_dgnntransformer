"""So sánh pipeline demo (YOLO-Pose trực tuyến) với pipeline đánh giá (pose có sẵn của SAFER) trên CÙNG video.

Mục đích: đo khoảng cách do nguồn pose (train/đánh giá dùng pose SAFER YOLOv8x + ViTPose-H, demo dùng YOLO26n-Pose).
Cùng mô hình, cùng ngưỡng, cùng hậu xử lý; chỉ khác nguồn pose.

python scripts/demo_webcam.py --run runs/e1_tcn_s0 --source <video.mp4> --no-show --trace runs/demo/<vid>.csv
python scripts/compare_demo_pose.py --run runs/e1_tcn_s0 --dataset safer --video <vid> --trace runs/demo/<vid>.csv
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import _bootstrap  # noqa: F401,E402
from falldet.config import load_config  # noqa: E402
from falldet.data import io  # noqa: E402
from falldet.data.labels import fall_events, ignore_intervals, load_label_map  # noqa: E402
from falldet.events import aggregate, evaluate_video  # noqa: E402
from falldet.features import video_features  # noqa: E402
from falldet.inference import load_predictor, predict_sequence  # noqa: E402
from falldet.postprocess import alerts_from_probs  # noqa: E402
from falldet.utils import read_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--video", required=True, help="video_id trong data/processed/<dataset>/videos.csv")
    ap.add_argument("--trace", required=True, help="CSV từ demo_webcam.py --trace")
    ap.add_argument("--out", default=None, help="Thư mục kết quả (mặc định: cạnh file trace)")
    a = ap.parse_args()

    cfg = load_config(Path(a.run) / "config.yaml")
    th = read_json(Path(a.run) / "threshold.json")["threshold"]
    pp, tol = cfg["postprocess"], cfg["eval"]["tolerance_s"]
    W, stride, fps = cfg["data"]["window"], cfg["inference"]["stride"], cfg["data"]["fps"]

    pose = io.load_pose(cfg["paths"]["pose_dir"], a.dataset, a.video)
    joints, glob = video_features(pose)
    ends, p_off = predict_sequence(load_predictor(a.run, cfg, "cpu"), joints, glob, W, stride)
    off = pd.DataFrame({"t": pose["t"][ends], "p_off": p_off, "conf_off": pose["kpts"][ends, :, 2].mean(1),
                        "ok_off": pose["valid"][ends]})
    on = pd.read_csv(a.trace).rename(columns={"prob": "p_on", "conf": "conf_on", "ok": "ok_on"})
    m = pd.merge_asof(on.sort_values("t"), off.sort_values("t"), on="t", direction="nearest", tolerance=0.5 / fps).dropna()

    lm = load_label_map(cfg["data"]["label_map"])
    seg = io.load_segments(cfg["paths"]["processed_dir"], a.dataset)
    seg = seg[seg["video_id"] == a.video]
    dur = float(min(on["t"].max(), off["t"].max()) + 1.0 / fps)
    events = [(s, e) for s, e in fall_events(seg, lm) if s < dur]
    ign = ignore_intervals(seg, lm, dur)

    res = {}
    for name, t, p in [("safer_pose", off["t"], off["p_off"]), ("yolo_demo", on["t"], on["p_on"])]:
        keep = t <= dur
        alerts = alerts_from_probs(t[keep], p[keep], th, pp["k"], pp["n"], pp["cooldown_s"])
        r = aggregate([evaluate_video(alerts, events, ign, dur, tol)])
        res[name] = {k: r[k] for k in ["n_events", "tp", "fa", "duplicates", "event_recall", "latency_median_s"]}
        res[name]["alerts_s"] = [round(x, 2) for x in alerts]

    pos = m["p_off"] >= th
    out = {
        "run": str(a.run), "video": a.video, "threshold": th, "seconds_compared": round(dur, 1), "n_updates": len(m),
        "pose_valid_rate": {"safer": float(m["ok_off"].mean()), "yolo": float(m["ok_on"].mean())},
        "pose_conf_mean": {"safer": float(m["conf_off"].mean()), "yolo": float(m["conf_on"].mean())},
        "prob_pearson": float(np.corrcoef(m["p_off"], m["p_on"])[0, 1]) if m["p_on"].std() > 0 else float("nan"),
        "prob_mean_abs_diff": float((m["p_off"] - m["p_on"]).abs().mean()),
        "above_threshold_agreement": float(((m["p_on"] >= th) == pos).mean()),
        "events": res,
    }
    out_dir = Path(a.out) if a.out else Path(a.trace).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(a.trace).stem
    (out_dir / f"{stem}.compare.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(11, 3.2))
    for s, e in events:
        ax.axvspan(s, e + tol, color="tab:red", alpha=0.12, lw=0)
    for s, e in ign:
        ax.axvspan(s, e, color="0.6", alpha=0.15, lw=0)
    ax.plot(off["t"], off["p_off"], lw=1, label="pose SAFER (offline)")
    ax.plot(on["t"], on["p_on"], lw=1, label="YOLO26n (demo)")
    ax.axhline(th, color="k", ls="--", lw=0.8, label=f"ngưỡng {th}")
    for x in res["yolo_demo"]["alerts_s"]:
        ax.axvline(x, color="tab:orange", lw=1.2)
    ax.set_xlim(0, dur)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("giây (đỏ nhạt: cửa sổ ngã hợp lệ, xám: vùng bỏ qua, cam: cảnh báo demo)")
    ax.set_ylabel("p(ngã)")
    ax.set_title(a.video)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}.compare.png", dpi=120)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
