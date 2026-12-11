"""Demo trực tuyến từ webcam (hoặc file video): skeleton + xác suất ngã + trạng thái + FPS toàn pipeline.

python scripts/demo_webcam.py --run runs/e1_tcn_s0
python scripts/demo_webcam.py --run runs/e1_tcn_s0 --source path/to/video.mp4 --save demo.mp4
# Đo tốc độ / so với pose offline, không mở cửa sổ:
python scripts/demo_webcam.py --run runs/e1_tcn_s0 --source video.mp4 --no-show --trace runs/demo/trace.csv

Trạng thái:
  BINH THUONG     xác suất dưới ngưỡng
  CANH BAO NGA    vừa phát cảnh báo (giữ hiển thị trong thời gian cooldown)
  QUAN SAT KEM    mất người hoặc confidence thấp liên tục quá demo.low_quality_s giây
Không lưu video RGB trừ khi dùng --save. Cảnh báo được ghi vào file CSV (demo.log).

Tốc độ: pose chỉ chạy trên các frame được lấy mẫu về data.fps (15 Hz); mô hình chạy mỗi
inference.stride mẫu. Pipeline theo kịp thời gian thực khi thời gian xử lý một mẫu < 1/fps giây.
"""

import argparse
import csv
import json
import platform
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

import _bootstrap  # noqa: F401
from falldet.config import load_config
from falldet.features import OnlineForwardFill, compute_features, gather_window
from falldet.inference import load_predictor
from falldet.pose import PoseExtractor
from falldet.postprocess import OnlineAlerter
from falldet.utils import read_json, resolve_device
from falldet.viz import draw_skeleton

COLORS = {"BINH THUONG": (80, 180, 80), "CANH BAO NGA": (40, 40, 230), "QUAN SAT KEM": (0, 160, 230)}
# Phím số khi chạy webcam: ghi mốc "MARK <tình huống>" vào log để đếm cảnh báo giả theo hoạt động
SCENARIOS = {"0": "di lai / dung", "1": "ngoi phich xuong ghe", "2": "cui nhat do", "3": "nam xuong sofa",
             "4": "ra khoi khung hinh", "5": "nga mo phong (co dem)", "6": "khac"}


def draw(frame, kpt, ok):
    if ok:
        draw_skeleton(frame, kpt)


def stats_ms(xs):
    a = np.asarray(xs) * 1000
    return {"mean": round(float(a.mean()), 2), "p50": round(float(np.median(a)), 2),
            "p95": round(float(np.percentile(a, 95)), 2)} if len(a) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--source", default=None,
                    help="Mặc định: demo.camera trong config. Số = camera USB/tích hợp (0, 1, 2...); "
                         "rtsp://... hoặc http://... = camera IP / app điện thoại; đường dẫn = file video")
    ap.add_argument("--list-cameras", action="store_true", help="Liệt kê các chỉ số camera mở được rồi thoát")
    ap.add_argument("--save", default=None, help="Lưu video kết quả (tùy chọn)")
    ap.add_argument("--device", default="auto", help="Thiết bị cho mô hình ngã")
    ap.add_argument("--pose-device", default=None, help="Thiết bị cho YOLO (mặc định: pose.device trong config)")
    ap.add_argument("--no-show", action="store_true", help="Không mở cửa sổ (đo tốc độ, chạy nền)")
    ap.add_argument("--max-seconds", type=float, default=None, help="Dừng sau từng này giây video/webcam")
    ap.add_argument("--trace", default=None, help="CSV ghi mỗi lần cập nhật: t, prob, conf, ok, alert")
    ap.add_argument("--stats", default=None, help="JSON thống kê tốc độ (mặc định: cạnh file trace nếu có)")
    a = ap.parse_args()
    if a.list_cameras:
        for i in range(6):
            c = cv2.VideoCapture(i)
            ok = c.isOpened() and c.read()[0]
            if ok:
                print(f"camera {i}: {int(c.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(c.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
            c.release()
        return

    cfg = load_config(Path(a.run) / "config.yaml")
    th = read_json(Path(a.run) / "threshold.json")["threshold"]
    device = resolve_device(a.device)
    predictor = load_predictor(a.run, cfg, device)
    pc, dc, demo = cfg["pose"], cfg["data"], cfg["demo"]
    extractor = PoseExtractor(pc["model"], pc["conf"], pc["imgsz"], a.pose_device or pc["device"])
    W, stride, fps = dc["window"], cfg["inference"]["stride"], dc["fps"]
    pp = cfg["postprocess"]
    alerter = OnlineAlerter(th, pp["k"], pp["n"], pp["cooldown_s"])
    ff = OnlineForwardFill()

    src = a.source if a.source is not None else demo["camera"]
    src = str(src)
    is_stream = src.lower().startswith(("rtsp://", "rtmp://", "http://", "https://", "udp://", "tcp://"))
    is_file = not src.isdigit() and not is_stream  # file: thời gian theo số frame; webcam/luồng IP: theo đồng hồ
    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    if not is_file:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # luồng trực tiếp: luôn lấy frame mới nhất, tránh trễ tích lũy
    if not cap.isOpened():
        raise SystemExit(f"Không mở được nguồn video: {src}")
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    writer = None
    log_path = Path(demo["log"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "a", newline="")
    logw = csv.writer(log)
    trace = None
    if a.trace:
        Path(a.trace).parent.mkdir(parents=True, exist_ok=True)
        trace = open(a.trace, "w", newline="")
        tw = csv.writer(trace)
        tw.writerow(["t", "prob", "conf", "ok", "alert"])

    # Warm-up để lần gọi đầu (khởi tạo CUDA / tải trọng số) không làm lệch thống kê
    ret, frame0 = cap.read()
    if not ret:
        raise SystemExit("Nguồn video không có frame nào")
    extractor(frame0)
    extractor.reset()
    predictor.predict_proba(np.zeros((1, W, 17, 3), np.float32), np.zeros((1, W, 6), np.float32))
    pending = frame0 if is_file else None  # file: xử lý lại frame đầu; webcam: bỏ frame warm-up

    buf_k, buf_b = deque(maxlen=W + 1), deque(maxlen=W + 1)
    t0 = time.monotonic()
    next_t, n_samples, prob, state = 0.0, 0, 0.0, "BINH THUONG"
    last_good, last_alert = 0.0, -1e9
    kpt, ok = np.zeros((17, 3), np.float32), False
    loop_times = deque(maxlen=30)
    t_read, t_pose, t_model, t_sample = [], [], [], []
    n_alerts, frame_i, mark = 0, 0, ""
    fps_now = 0.0
    wall0 = time.monotonic()

    while True:
        r0 = time.monotonic()
        if pending is not None:
            ret, frame, pending = True, pending, None
        else:
            ret, frame = cap.read()
        if not ret:
            break
        tic = time.monotonic()
        t_read.append(tic - r0)
        t = frame_i / native_fps if is_file else tic - t0
        frame_i += 1
        if a.max_seconds is not None and t > a.max_seconds:
            break

        if t + 1e-6 >= next_t:  # lấy mẫu về đúng fps lúc train
            p0 = time.monotonic()
            kpt, box, ok = extractor(frame)
            p1 = time.monotonic()
            t_pose.append(p1 - p0)
            k_f, b_f = ff.step(kpt, box, ok)
            good = ok and kpt[:, 2].mean() >= demo["low_conf"]
            if good:
                last_good = t
            # Nguồn chậm hơn fps (camera thiếu sáng, máy chậm): lặp pose cho các mốc 1/fps bị thiếu như resample
            # offline; nếu không, mỗi khung bị coi là 1/fps giây và cửa sổ 2 s bị kéo dài, vận tốc bị phóng đại.
            n_new = 0
            while next_t <= t + 1e-6:
                next_t += 1.0 / fps
                buf_k.append(k_f)
                buf_b.append(b_f)
                n_samples += 1
                n_new += 1 if (n_samples - 1) % stride == 0 else 0
            if n_new:  # cùng mốc với predict.py: mẫu 0, stride, 2*stride, ...
                m0 = time.monotonic()
                joints, glob = compute_features(np.array(buf_k), np.array(buf_b), fps)
                J = gather_window(joints, len(joints) - 1, W)[None]
                G = gather_window(glob, len(glob) - 1, W)[None]
                prob = float(predictor.predict_proba(J, G)[0])
                t_model.append(time.monotonic() - m0)
                alert = False
                for _ in range(n_new):  # mỗi mốc dự đoán bị bỏ qua vẫn tính một lần cập nhật k-of-n (giữ nhịp 0,2 s)
                    alert = alerter.update(t, prob) or alert
                if trace:
                    tw.writerow([f"{(n_samples - 1) / fps:.4f}", f"{prob:.5f}", f"{kpt[:, 2].mean():.3f}", int(ok), int(alert)])
                if alert:
                    n_alerts += 1
                    last_alert = t
                    logw.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), f"{t:.2f}", f"{prob:.3f}",
                                   f"{kpt[:, 2].mean():.2f}", f"FALL_ALERT {mark}".strip()])
                    log.flush()
                    print(f"[{t:7.2f}s] CẢNH BÁO NGÃ (p={prob:.2f})")
            t_sample.append(time.monotonic() - p0)
            if t - last_alert < pp["cooldown_s"]:
                state = "CANH BAO NGA"
            elif t - last_good > demo["low_quality_s"]:
                state = "QUAN SAT KEM"
            else:
                state = "BINH THUONG"

        loop_times.append(time.monotonic() - tic)
        fps_now = len(loop_times) / max(sum(loop_times), 1e-6)
        if a.no_show and not a.save:
            continue
        draw(frame, kpt, ok)
        color = COLORS[state]
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 70), (0, 0, 0), -1)
        cv2.putText(frame, f"{state}  p(nga)={prob:.2f}  nguong={th:.3f}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(frame, f"pipeline {fps_now:.1f} FPS", (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)
        if a.save:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), native_fps if is_file else 15, (w, h))
            writer.write(frame)
        if not a.no_show:
            if mark:
                cv2.putText(frame, f"[{mark}]", (frame.shape[1] - 260, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("Fall detection demo (q de thoat)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if chr(key) in SCENARIOS:  # đánh dấu tình huống đang thử để quy cảnh báo giả về đúng hoạt động
                mark = SCENARIOS[chr(key)]
                logw.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), f"{t:.2f}", "", "", f"MARK {mark}"])
                log.flush()
                print(f"[{t:7.2f}s] bắt đầu: {mark}")

    wall = time.monotonic() - wall0
    h_px, w_px = (frame0.shape[:2])
    cap.release()
    if writer:
        writer.release()
    log.close()
    if trace:
        trace.close()
    cv2.destroyAllWindows()

    video_s = frame_i / native_fps if is_file else wall
    sample_mean = float(np.mean(t_sample)) if t_sample else float("nan")
    st = {
        "source": str(src), "run": str(a.run), "resolution": f"{w_px}x{h_px}", "native_fps": native_fps,
        "frames_read": frame_i, "pose_samples": n_samples, "model_updates": len(t_model), "alerts": n_alerts,
        "video_seconds": round(video_s, 2), "wall_seconds": round(wall, 2),
        "realtime_factor": round(video_s / wall, 2) if wall > 0 else None,  # > 1: nhanh hơn thời gian thực
        "ms_read_frame": stats_ms(t_read), "ms_pose": stats_ms(t_pose), "ms_model": stats_ms(t_model),
        "ms_per_sample": stats_ms(t_sample),
        "max_sample_rate_hz": round(1.0 / sample_mean, 1) if t_sample else None,  # cần >= data.fps
        "target_sample_rate_hz": fps,
        "pose_model": pc["model"], "imgsz": pc["imgsz"], "pose_device": str(a.pose_device or pc["device"] or "auto"),
        "model_device": str(device), "cpu": platform.processor(),
    }
    try:
        import torch
        st["torch"] = torch.__version__
        st["cuda"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        pass
    stats_path = a.stats or (str(Path(a.trace).with_suffix(".stats.json")) if a.trace else None)
    if stats_path:
        Path(stats_path).write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"FPS pipeline (30 frame cuối): {fps_now:.1f}")
    print(f"Mỗi mẫu: pose {st['ms_pose']} ms, mô hình {st['ms_model']} ms -> tối đa {st['max_sample_rate_hz']} mẫu/s "
          f"(cần {fps}); hệ số thời gian thực {st['realtime_factor']}; {n_alerts} cảnh báo")


if __name__ == "__main__":
    main()
