"""Chuyển pose 2D có sẵn của SAFER sang data/pose/<dataset>/<video_id>.npz (không cần tải video, không chạy YOLO).

Chạy build_manifest.py trước: chỉ video có trong data/processed/<dataset>/videos.csv được chuyển.

python scripts/convert_safer_pose.py --dataset safer                                   # pickle lab 3,4 GB, cần ~6-8 GB RAM
python scripts/convert_safer_pose.py --dataset safer_home --pickle aic_normal_test_set_with_split_3d.pkl
"""

import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

import _bootstrap  # noqa: F401
from falldet.config import load_config
from falldet.data import io
from falldet.data.safer_pose import SRC_FPS, convert_annotation, label_alignment_error, load_pickle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--dataset", default="safer")
    ap.add_argument("--root", default="data/raw_safer")
    ap.add_argument("--pickle", default="aic_normal_dataset_with_3d.pkl")
    ap.add_argument("--src-fps", type=float, default=SRC_FPS)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    p, target_fps = cfg["paths"], float(cfg["data"]["fps"])

    videos = io.load_videos(p["processed_dir"], a.dataset)
    segments = io.load_segments(p["processed_dir"], a.dataset)
    want = {v.lower(): v for v in videos["video_id"]}

    print(f"Nạp {a.pickle} (có thể mất vài phút) ...")
    data = load_pickle(Path(a.root), a.pickle)
    ann = data["annotations"] if isinstance(data, dict) else data
    del data
    print(f"{len(ann)} video trong pickle; cần {len(want)} video của {a.dataset}")

    rows, found = [], set()
    for i in tqdm(range(len(ann))):
        x = ann[i]
        ann[i] = None  # giải phóng sớm
        vid = want.get(Path(x["frame_dir"]).stem.lower())
        if vid is None:
            continue
        found.add(vid)
        out = io.pose_path(p["pose_dir"], a.dataset, vid)
        seg = segments[segments["video_id"] == vid]
        bounds = np.unique(np.r_[seg["start_s"].to_numpy(), seg["end_s"].to_numpy()])
        err = label_alignment_error(x["full_labels"], bounds, a.src_fps) if "full_labels" in x else float("nan")
        if out.exists() and not a.overwrite:
            rows.append({"video_id": vid, "status": "đã có", "align_err_frames": err})
            continue
        r = convert_annotation(x, a.src_fps, target_fps)
        io.save_pose(out, r["t"], r["kpts"], r["bbox"], r["valid"], r["fps"])
        rows.append({"video_id": vid, "status": "ok", "src_frames": len(x["keypoint_score"][0]),
                     "duration_s": r["t"][-1], "label_end_s": seg["end_s"].max(),
                     "valid_rate": r["valid"].mean(), "align_err_frames": err})
        del x, r
        if i % 50 == 0:
            gc.collect()

    df = pd.DataFrame(rows)
    rep = Path(p["pose_dir"]) / a.dataset / "_convert_report.csv"
    df.to_csv(rep, index=False)
    missing = sorted(set(want.values()) - found)
    print(f"\nĐã xử lý {len(df)}/{len(want)} video -> {Path(p['pose_dir']) / a.dataset}  (báo cáo: {rep})")
    if missing:
        print(f"CẢNH BÁO: {len(missing)} video không có trong pickle, ví dụ {missing[:5]}")
    if "valid_rate" in df:
        print(f"Tỷ lệ frame có pose: trung vị {df['valid_rate'].median():.3f}, thấp nhất {df['valid_rate'].min():.3f}")
        late = df[df["label_end_s"] > df["duration_s"] + 1.0]
        if len(late):
            print(f"CẢNH BÁO: {len(late)} video có nhãn kéo dài quá thời lượng pose, ví dụ {late['video_id'].head(3).tolist()}")
    e = df["align_err_frames"].dropna()
    if len(e):
        print(f"Căn chỉnh nhãn theo frame vs CSV @ {a.src_fps:g} fps: trung vị {e.median():.2f} frame, "
              f"xấu nhất {e.max():.2f} ({len(e)} video có full_labels)")
        bad = df[df["align_err_frames"] > 3]
        if len(bad):
            print(f"CẢNH BÁO: {len(bad)} video lệch > 3 frame, ví dụ {bad['video_id'].head(5).tolist()}")


if __name__ == "__main__":
    main()
