"""Chọn ngưỡng cho baseline luật bằng grid search trên VALIDATION, rồi lưu thành một run như các mô hình khác.

Với mỗi cặp (th_vy, th_angle) quét TOÀN BỘ ngưỡng xác suất (giống evaluate.py --select) và lấy điểm
recall cao nhất với FA/h <= giới hạn. Không chấm ở một ngưỡng cố định 0,5: evaluate.py sẽ quét lại ngưỡng,
nên chấm cố định làm hai bước chọn lệch nhau (lỗi đã gặp ở lần chạy E1 đầu tiên).

python scripts/tune_rule.py --config configs/rule.yaml --name e1_rule
# sau đó dùng predict.py / evaluate.py như TCN, GCN
"""

import argparse
import itertools
from pathlib import Path

import pandas as pd

import _bootstrap  # noqa: F401
from falldet.config import load_config, save_config
from falldet.data import io
from falldet.data.dataset import load_items
from falldet.evaluation import curve, video_ground_truth
from falldet.events import select_threshold
from falldet.inference import Predictor, predict_sequence
from falldet.models.rule import RuleModel

DEFAULT_GRID = {"th_vy": [0.3, 0.5, 0.7, 0.9], "th_angle": [0.25, 0.3, 0.35]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/rule.yaml")
    ap.add_argument("--name", required=True)
    ap.add_argument("--camera", nargs="*", default=None, help="Chọn tham số trên các góc val này (giống evaluate.py)")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    cfg["model"]["name"] = "rule"
    grid = cfg.get("rule_search", DEFAULT_GRID)
    dc, ds = cfg["data"], cfg["data"]["train_dataset"]

    items = load_items(cfg, ds, "val")
    keep = set(io.filter_cameras([it["video_id"] for it in items], cfg["paths"]["processed_dir"], ds, a.camera))
    items = [it for it in items if it["video_id"] in keep]
    gt = video_ground_truth(cfg, ds, {it["video_id"]: it["t"][-1] + 1 / dc["fps"] for it in items})
    rows = []
    for th_vy, th_angle in itertools.product(grid["th_vy"], grid["th_angle"]):
        pred = Predictor(RuleModel(th_vy, th_angle, cfg["model"]["rule"]["vy_horizon_s"], dc["fps"]))
        preds = {}
        for it in items:
            ends, prob = predict_sequence(pred, it["joints"], it["glob"], dc["window"], cfg["inference"]["stride"])
            preds[it["video_id"]] = {"t": it["t"][ends], "prob": prob, "duration": it["t"][-1] + 1 / dc["fps"]}
        cur = curve(preds, gt, cfg)
        th, _ = select_threshold(cur, cfg["eval"]["max_fa_per_hour"])
        m = next(c for c in cur if c["threshold"] == th)
        rows.append({"th_vy": th_vy, "th_angle": th_angle, "prob_threshold": th, **m})
        print(f"th_vy={th_vy:<4} th_angle={th_angle:<5} p>={th:<5} recall={m['event_recall']:.3f} "
              f"FA/h={m['fa_per_hour']:.2f}", flush=True)

    df = pd.DataFrame(rows)
    ok = df[df["fa_per_hour"] <= cfg["eval"]["max_fa_per_hour"]]
    best = (ok.sort_values(["event_recall", "fa_per_hour"], ascending=[False, True]) if len(ok)
            else df.sort_values("event_f1", ascending=False)).iloc[0]
    cfg["model"]["rule"].update({"th_vy": float(best["th_vy"]), "th_angle": float(best["th_angle"])})

    run_dir = Path(cfg["paths"]["runs_dir"]) / a.name
    run_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(run_dir / "rule_search.csv", index=False)
    save_config(cfg, run_dir / "config.yaml")
    print(f"Chọn th_vy={best['th_vy']}, th_angle={best['th_angle']} -> {run_dir / 'config.yaml'}")


if __name__ == "__main__":
    main()
