"""Xem lại ĐÚNG pose đã dùng để train/test (cache data/pose/<dataset>/<video_id>.npz) vẽ lên video gốc.

python scripts/visualize_pose.py --dataset safer --video apr_25_2023_fall_p005_d04
python scripts/visualize_pose.py --dataset le2i  --video le2i_Home_01_5 --run runs/e1_tcn_s0
python scripts/visualize_pose.py --dataset urfd  --video urfd_fall-01 --run runs/e1_tcn_s0 --save runs/viz/urfd_fall-01.mp4
python scripts/visualize_pose.py --dataset safer --list --split test        # liệt kê video, đánh dấu video có file gốc

- Có file video trên máy: vẽ skeleton lên frame gốc tại đúng mốc thời gian của từng mẫu pose (15 fps).
  Không có (phần lớn video SAFER chỉ có pose): vẽ trên nền đen.
- Thanh trên: nhãn tại mốc đó (ADL / NGA / BO QUA + nhãn gốc), xác suất của mô hình nếu có --run
  (lấy từ runs/<run>/preds/<dataset>_<split>/, cần chạy predict.py trước) và cảnh báo sau hậu xử lý.
- Dải dưới: xác suất 10 s gần nhất, nền đỏ = đoạn ngã, xám = vùng bỏ qua; vạch = ngưỡng.
- Màu khớp: xanh dương = bên trái, cam = bên phải (để nhận ra pose bị đảo trái-phải).
Phím: space dừng/chạy, a/d lùi/tiến 1 mẫu khi dừng, q thoát.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

import _bootstrap  # noqa: F401
from falldet.config import load_config
from falldet.data import io
from falldet.data.labels import FALL, IGNORE, frame_labels, load_label_map
from falldet.postprocess import alerts_from_probs
from falldet.utils import read_json
from falldet.viz import draw_skeleton

LAB_TXT = {FALL: ("NGA", (60, 60, 230)), IGNORE: ("BO QUA", (150, 150, 150)), 0: ("ADL", (80, 180, 80))}


def raw_label(seg, t):
    hit = seg[(seg["start_s"] <= t) & (seg["end_s"] > t)]
    return hit["label"].iloc[0] if len(hit) else "-"


class FrameReader:
    """Đọc tuần tự, trả frame gốc cuối cùng có timestamp <= t (giống cách resample nhân quả khi trích pose)."""

    def __init__(self, path):
        self.cap = cv2.VideoCapture(str(path))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.idx, self.frame = -1, None

    def at(self, t):
        want = int(np.floor(t * self.fps + 1e-6))
        if want < self.idx:  # tua lùi
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, max(want, 0))
            self.idx = want - 1
        while self.idx < want:
            ok, f = self.cap.read()
            if not ok:
                break
            self.idx += 1
            self.frame = f
        return None if self.frame is None else self.frame.copy()


def strip(width, t_now, t, prob, labels, th, alerts, span=10.0, height=70):
    img = np.full((height, width, 3), 25, np.uint8)
    lo = t_now - span
    x = lambda tt: int((tt - lo) / span * (width - 1))  # noqa: E731
    sel = (t >= lo) & (t <= t_now)
    for tt, y in zip(t[sel], labels[sel]):
        if y != 0:
            cv2.line(img, (x(tt), 0), (x(tt), height), (40, 40, 120) if y == FALL else (70, 70, 70), 3)
    if prob is not None:
        ty = int((1 - th) * (height - 1))
        cv2.line(img, (0, ty), (width, ty), (0, 200, 255), 1)
        pts = [(x(tt), int((1 - p) * (height - 1))) for tt, p in zip(prob[0], prob[1]) if lo <= tt <= t_now]
        if len(pts) > 1:
            cv2.polylines(img, [np.array(pts, np.int32)], False, (255, 255, 255), 1, cv2.LINE_AA)
    for a in alerts:
        if lo <= a <= t_now:
            cv2.line(img, (x(a), 0), (x(a), height), (0, 140, 255), 2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--video", help="video_id trong data/processed/<dataset>/videos.csv")
    ap.add_argument("--run", default=None, help="Thêm xác suất + cảnh báo của run này (ngưỡng threshold.json)")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--width", type=int, default=960, help="Chiều rộng ảnh xuất")
    ap.add_argument("--save", default=None, help="Ghi ra mp4 thay vì mở cửa sổ")
    ap.add_argument("--list", action="store_true", help="Liệt kê video của dataset rồi thoát")
    ap.add_argument("--split", default=None, help="Lọc khi --list")
    a = ap.parse_args()

    cfg = load_config(Path(a.run) / "config.yaml") if a.run else load_config("configs/base.yaml")
    p = cfg["paths"]
    videos = io.load_videos(p["processed_dir"], a.dataset).merge(io.load_splits(p["processed_dir"], a.dataset), on="video_id")

    if a.list or not a.video:
        v = videos if not a.split else videos[videos["split"] == a.split]
        for r in v.itertuples():
            has = "video" if Path(str(r.video_path)).exists() else "chỉ pose"
            print(f"{r.video_id:40s} {r.split:5s} {str(r.camera_id):15s} {has}")
        print(f"{len(v)} video; {sum(Path(str(x)).exists() for x in v['video_path'])} có file video trên máy")
        return

    row = videos[videos["video_id"] == a.video]
    if row.empty:
        raise SystemExit(f"Không có {a.video} trong {a.dataset}. Dùng --list để xem tên.")
    row = row.iloc[0]
    pose = io.load_pose(p["pose_dir"], a.dataset, a.video)
    t, kpts, bbox, valid = pose["t"], pose["kpts"], pose["bbox"], pose["valid"]
    seg = io.load_segments(p["processed_dir"], a.dataset)
    seg = seg[seg["video_id"] == a.video]
    labels = frame_labels(seg, t, load_label_map(cfg["data"]["label_map"]))

    prob, th, alerts = None, None, []
    if a.run:
        f = Path(a.run) / "preds" / f"{a.dataset}_{row['split']}" / f"{a.video}.npz"
        if f.exists():
            with np.load(f) as z:
                prob = (z["t"], z["prob"])
            th = read_json(Path(a.run) / "threshold.json")["threshold"]
            pp = cfg["postprocess"]
            alerts = alerts_from_probs(prob[0], prob[1], th, pp["k"], pp["n"], pp["cooldown_s"])
        else:
            print(f"Chưa có {f}: chạy predict.py --run {a.run} --dataset {a.dataset} --split {row['split']} trước")

    has_video = Path(str(row["video_path"])).exists()
    reader = FrameReader(row["video_path"]) if has_video else None
    if not has_video:
        print("Không có file video trên máy: vẽ skeleton trên nền đen")
    fps = float(pose["fps"])
    i0 = int(np.searchsorted(t, a.start))
    i1 = len(t) if a.end is None else int(np.searchsorted(t, a.end))

    writer = None
    i, paused = i0, False
    while i0 <= i < i1:
        frame = reader.at(t[i]) if reader else None
        if frame is None:
            frame = np.zeros((540, 960, 3), np.uint8)
        h0, w0 = frame.shape[:2]
        frame = cv2.resize(frame, (a.width, int(h0 * a.width / w0)))
        draw_skeleton(frame, kpts[i], thickness=max(2, a.width // 400), box=bbox[i] if valid[i] else None)

        txt, col = LAB_TXT[int(labels[i])]
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 54), (0, 0, 0), -1)
        cv2.putText(frame, f"{a.video}  t={t[i]:6.2f}s  [{txt}] {raw_label(seg, t[i])}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
        info = f"pose {'OK' if valid[i] else 'MAT'}  conf {kpts[i, :, 2].mean():.2f}"
        if prob is not None:
            j = int(np.searchsorted(prob[0], t[i] + 1e-6)) - 1
            pv = float(prob[1][j]) if j >= 0 else 0.0
            recent = [x for x in alerts if 0 <= t[i] - x < 2.0]
            info += f"   p(nga)={pv:.3f}  nguong={th}" + ("   CANH BAO" if recent else "")
        cv2.putText(frame, info, (8, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
        out = np.vstack([frame, strip(frame.shape[1], t[i], t, prob, labels, th or 0.5, alerts)])

        if a.save:
            if writer is None:
                Path(a.save).parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out.shape[1], out.shape[0]))
            writer.write(out)
            i += 1
            continue
        cv2.imshow("pose (space: dung, a/d: lui/tien, q: thoat)", out)
        key = cv2.waitKey(0 if paused else int(1000 / fps)) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            paused = not paused
        elif paused and key == ord("a"):
            i = max(i0, i - 1)
        elif not paused or key == ord("d"):
            i += 1
    if writer:
        writer.release()
        print(f"-> {a.save}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
