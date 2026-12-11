"""Đánh giá theo sự kiện. Chọn ngưỡng trên validation, KHÓA ngưỡng rồi mới chạy test.

# 1) chọn ngưỡng trên val (lưu threshold.json)
python scripts/evaluate.py --run runs/e1_tcn_s0 --dataset safer --split val --select
# 2) test cùng miền và ngoài miền với ngưỡng đã khóa
python scripts/evaluate.py --run runs/e1_tcn_s0 --dataset safer --split test
python scripts/evaluate.py --run runs/e1_tcn_s0 --dataset imvia --split test
# Ablation hậu xử lý (E3): tắt k-of-n và cooldown, dùng tag riêng
python scripts/evaluate.py --run runs/e1_tcn_s0 --dataset safer --split val --select --tag nopp \
    --set postprocess.k=1 postprocess.n=1 postprocess.cooldown_s=0
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import _bootstrap  # noqa: F401,E402
from falldet.config import apply_overrides, load_config  # noqa: E402
from falldet.data import io  # noqa: E402
from falldet.evaluation import curve, event_metrics, load_preds, video_ground_truth, window_metrics  # noqa: E402
from falldet.events import select_threshold  # noqa: E402
from falldet.utils import read_json, write_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--select", action="store_true", help="Chọn ngưỡng trên split này (chỉ dùng với val)")
    ap.add_argument("--tag", default="", help="Hậu tố tên file khi đổi cấu hình hậu xử lý")
    ap.add_argument("--camera", nargs="*", default=None,
                    help="Chỉ tính trên các góc này (vd: d04). Train nhiều góc nhưng báo cáo một góc để mỗi lần ngã đếm một lần")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    run = Path(a.run)
    cfg = apply_overrides(load_config(run / "config.yaml"), a.set)
    sfx = f"_{a.tag}" if a.tag else ""

    preds = load_preds(run, a.dataset, a.split)
    keep = io.filter_cameras(list(preds), cfg["paths"]["processed_dir"], a.dataset, a.camera)
    preds = {v: preds[v] for v in keep}
    gt = video_ground_truth(cfg, a.dataset, {v: float(p["duration"]) for v, p in preds.items()})
    cur = curve(preds, gt, cfg)
    stem = f"{a.dataset}_{a.split}{io.camera_tag(a.camera)}{sfx}"
    print(f"{len(preds)} video (camera={a.camera or 'tất cả'})")
    pd.DataFrame(cur).to_csv(run / f"curve_{stem}.csv", index=False)

    th_file = run / f"threshold{sfx}.json"
    if a.select:
        if a.split != "val":
            print("CẢNH BÁO: đang chọn ngưỡng trên split khác val.")
        th, why = select_threshold(cur, cfg["eval"]["max_fa_per_hour"])
        write_json({"threshold": th, "criterion": why, "selected_on": stem, "cameras": a.camera,
                    "postprocess": cfg["postprocess"]}, th_file)
        print(f"Ngưỡng chọn: {th} ({why}) -> {th_file}")
    if not th_file.exists():
        raise SystemExit(f"Chưa có {th_file}. Chạy với --select trên val trước.")
    th_info = read_json(th_file)
    th = th_info["threshold"]
    if th_info.get("cameras") and th_info.get("cameras") != a.camera:
        print(f"CẢNH BÁO: ngưỡng chọn với camera={th_info.get('cameras')}, đang đánh giá với camera={a.camera}.")

    m = event_metrics(preds, gt, th, cfg["postprocess"], cfg["eval"]["tolerance_s"])
    m.update(window_metrics(preds, th))
    m.update({"run": run.name, "dataset": a.dataset, "split": a.split, "tag": a.tag,
              "camera": "+".join(a.camera) if a.camera else "all", "n_videos": len(preds), "postprocess": cfg["postprocess"]})
    write_json(m, run / f"metrics_{stem}.json")

    df = pd.DataFrame(cur)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(df["fa_per_hour"], df["event_recall"], marker="o", ms=3)
    ax.scatter([m["fa_per_hour"]], [m["event_recall"]], color="red", zorder=3, label=f"ngưỡng {th}")
    ax.set_xlabel("Cảnh báo giả / giờ ADL")
    ax.set_ylabel("Event recall")
    ax.set_title(f"{run.name} · {stem}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(run / f"curve_{stem}.png", dpi=120)

    print(f"[{stem}] ngưỡng {th}: recall {m['event_recall']:.3f} ({m['tp']}/{m['n_events']}), "
          f"FA/h {m['fa_per_hour']:.2f} ({m['fa']} FA / {m['adl_hours']:.2f} h), "
          f"trễ trung vị {m['latency_median_s']:.2f}s, PR-AUC cửa sổ {m['window_pr_auc']:.3f}")


if __name__ == "__main__":
    main()
