"""Đo thời gian YOLO26n-Pose mỗi khung (trung vị) trên CPU hoặc GPU, ảnh lấy từ một video bất kỳ.

Dùng: python scripts/benchmark_pose.py <video> yolo26n-pose.pt results/pose_speed.json cpu|0
(ghi thêm vào file JSON theo khóa thiết bị; 10 khung đầu để khởi động, đo 70 khung tiếp theo)."""
import json, sys, time
import cv2, numpy as np, torch
from ultralytics import YOLO
video, weights, out, device = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
cap = cv2.VideoCapture(video); frames = []
while len(frames) < 80:
    ok, f = cap.read()
    if not ok: break
    frames.append(f)
m = YOLO(weights)
for f in frames[:10]: m.predict(f, device=device, verbose=False)
ts = []
for f in frames[10:]:
    if device != "cpu": torch.cuda.synchronize()
    t = time.perf_counter(); m.predict(f, device=device, verbose=False)
    if device != "cpu": torch.cuda.synchronize()
    ts.append((time.perf_counter() - t) * 1000)
res = {"device": device, "frame_shape": list(frames[0].shape), "n": len(ts), "median_ms": float(np.median(ts)),
       "p95_ms": float(np.percentile(ts, 95)), "threads": torch.get_num_threads()}
print(res)
try: d = json.load(open(out))
except Exception: d = {}
d[device] = res; json.dump(d, open(out, "w"), indent=1)
