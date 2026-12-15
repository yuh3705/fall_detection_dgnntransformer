"""Pipeline trực tuyến dùng cho web app: nguồn video (file / webcam / luồng IP) -> YOLO pose -> mô hình -> cảnh báo.

Cùng logic với scripts/demo_webcam.py: lấy mẫu về data.fps, forward-fill nhân quả, dự đoán mỗi inference.stride mẫu
(mẫu 0, stride, 2*stride... như predict.py), hậu xử lý k-of-n + cooldown. Chạy trong một thread riêng; frame đã vẽ
skeleton và trạng thái được đọc qua `FrameHub` và `LiveSession.status()`.
"""

from __future__ import annotations

import csv
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from falldet.features import OnlineForwardFill, compute_features, gather_window
from falldet.postprocess import OnlineAlerter
from falldet.viz import draw_skeleton

STREAM_PREFIXES = ("rtsp://", "rtmp://", "http://", "https://", "udp://", "tcp://")


def placeholder(text: str, w: int = 960, h: int = 540) -> bytes:
    img = np.full((h, w, 3), 24, np.uint8)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    cv2.putText(img, text, ((w - tw) // 2, (h + th) // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (150, 150, 150), 2, cv2.LINE_AA)
    return cv2.imencode(".jpg", img)[1].tobytes()


class FrameHub:
    """Giữ JPEG mới nhất; các kết nối MJPEG chờ frame mới qua Condition."""

    def __init__(self):
        self.cond = threading.Condition()
        self.jpeg = placeholder("Chon video hoac camera de bat dau")
        self.seq = 0

    def publish(self, jpeg: bytes) -> None:
        with self.cond:
            self.jpeg, self.seq = jpeg, self.seq + 1
            self.cond.notify_all()

    def wait(self, last_seq: int, timeout: float = 1.0) -> tuple[int, bytes]:
        with self.cond:
            if self.seq == last_seq:
                self.cond.wait(timeout)
            return self.seq, self.jpeg


class CameraReader(threading.Thread):
    """Camera: đọc liên tục ở tốc độ camera và hiển thị ngay (kèm skeleton mới nhất), tách khỏi YOLO.

    Nếu đọc và YOLO chung một vòng lặp, mỗi lần YOLO chạy (~50 ms) video khựng lại -> hình giật khi có chuyển động.
    Luồng xử lý chỉ lấy khung MỚI NHẤT khi đến mốc lấy mẫu 15 Hz; khung không cần xử lý vẫn được hiển thị.
    """

    def __init__(self, cap, on_frame):
        super().__init__(daemon=True)
        self.cap, self.on_frame = cap, on_frame
        self.cond = threading.Condition()
        self.frame, self.t, self.seq, self.ok = None, 0.0, 0, True
        self.times = deque(maxlen=60)
        self._stop_evt = threading.Event()

    def stop(self) -> None:
        self._stop_evt.set()

    def run(self) -> None:
        while not self._stop_evt.is_set():
            ret, f = self.cap.read()
            tt = time.monotonic()
            if not ret:
                with self.cond:
                    self.ok = False
                    self.cond.notify_all()
                return
            self.times.append(tt)
            with self.cond:
                self.frame, self.t, self.seq = f, tt, self.seq + 1
                self.cond.notify_all()
            self.on_frame(f.copy())  # bản sao: vẽ skeleton không được lẫn vào ảnh đưa cho YOLO

    def latest(self, last_seq: int, timeout: float = 3.0):
        """Chờ khung mới hơn last_seq; trả (seq, frame, t) hoặc None nếu mất tín hiệu."""
        with self.cond:
            end = time.monotonic() + timeout
            while self.seq == last_seq and self.ok and not self._stop_evt.is_set():
                left = end - time.monotonic()
                if left <= 0:
                    return None
                self.cond.wait(left)
            if not self.ok or self.seq == last_seq:
                return None
            return self.seq, self.frame, self.t

    def fps(self):
        ts = list(self.times)
        return (len(ts) - 1) / max(ts[-1] - ts[0], 1e-6) if len(ts) > 5 else None


class LiveSession(threading.Thread):
    """Một phiên xử lý. `gt_times/gt_labels`: nhãn thật theo lưới 1/fps (chỉ có với video thuộc dataset)."""

    def __init__(self, hub: FrameHub, models: dict, source: str, *, title: str = "", gt=None,
                 speed: float = 1.0, log_path: str | None = None, max_width: int = 960):
        super().__init__(daemon=True)
        self.hub, self.source, self.title = hub, str(source), title or str(source)
        self.cfg, self.th = models["cfg"], models["threshold"]
        self.predictor, self.extractor, self.run_name = models["predictor"], models["extractor"], models["run"]
        self.gt = gt  # dict(times, labels, raw) hoặc None
        self.speed = max(0.1, float(speed))
        self.max_width = max_width
        self.is_stream = self.source.lower().startswith(STREAM_PREFIXES)
        self.is_file = not self.source.isdigit() and not self.is_stream
        self.kind = "file" if self.is_file else "camera"
        self.log_path = Path(log_path) if log_path else None

        self._stop_evt = threading.Event()
        self._pause = threading.Event()
        self._lock = threading.Lock()
        self.state, self.error = "starting", ""
        self.t, self.duration, self.prob = 0.0, None, 0.0
        self.status_label = "BINH THUONG"
        self.pose_ok, self.conf = False, 0.0
        self.fps_pipeline, self.realtime = 0.0, None
        self.ms_pose = deque(maxlen=60)
        self.ms_read = deque(maxlen=60)
        self.points: list[dict] = []  # mỗi lần cập nhật mô hình
        self.alerts: list[dict] = []
        self.mark = ""
        self.marks: list[dict] = []
        self._seek: float | None = None
        self.hits = 0  # số lần vượt ngưỡng trong n cập nhật gần nhất (cảnh báo khi >= k)
        self.input_fps = None  # tốc độ khung thật của nguồn
        self.fresh_ratio = 1.0  # tỷ lệ mẫu 15 Hz có pose mới; < 1: nguồn/máy không theo kịp, pose bị lặp
        self._n_pose = self._n_grid = 0
        self.epoch = 0  # tăng mỗi lần tua: client xóa biểu đồ và nạp lại điểm

    # ---- điều khiển từ server ----
    def stop(self) -> None:
        self._stop_evt.set()
        self._pause.clear()

    def set_paused(self, paused: bool) -> None:
        if self.is_file:
            (self._pause.set if paused else self._pause.clear)()

    def seek(self, t: float) -> None:
        """Tua đến giây t (chỉ với file). Xử lý được cả khi đang tạm dừng hoặc đã hết video."""
        if self.is_file:
            with self._lock:
                self._seek = max(0.0, float(t))

    def _take_seek(self):
        with self._lock:
            s, self._seek = self._seek, None
            return s

    def _has_seek(self) -> bool:
        with self._lock:
            return self._seek is not None

    def set_mark(self, mark: str) -> None:
        with self._lock:
            self.mark = mark
            self.marks.append({"t": round(self.t, 2), "mark": mark})
        self._log(f"{self.t:.2f}", "", "", f"MARK {mark}")

    def status(self, since: int = 0) -> dict:
        with self._lock:
            pts = self.points[since:]
            return {
                "state": self.state, "error": self.error, "kind": self.kind, "title": self.title,
                "source": self.source, "run": self.run_name, "threshold": self.th,
                "t": round(self.t, 2), "duration": self.duration, "prob": round(self.prob, 4),
                "status": self.status_label, "pose_ok": self.pose_ok, "conf": round(self.conf, 2),
                "fps_pipeline": round(self.fps_pipeline, 1), "realtime": self.realtime,
                "ms_pose": round(float(np.mean(self.ms_pose)), 1) if self.ms_pose else None,
                "ms_read": round(float(np.mean(self.ms_read)), 1) if self.ms_read else None,
                "gt": self._gt_at(self.t), "has_gt": self.gt is not None,
                "points": pts, "next": since + len(pts), "epoch": self.epoch, "alerts": list(self.alerts),
                "mark": self.mark, "marks": list(self.marks), "speed": self.speed,
                "cooldown_s": self.cfg["postprocess"]["cooldown_s"],
                "hits": self.hits, "k": self.cfg["postprocess"]["k"], "n": self.cfg["postprocess"]["n"],
                "input_fps": None if self.input_fps is None else round(self.input_fps, 1),
                "fresh_ratio": round(self.fresh_ratio, 2), "target_fps": self.cfg["data"]["fps"],
            }

    # ---- nội bộ ----
    def _gt_at(self, t: float):
        if self.gt is None:
            return None
        i = int(np.searchsorted(self.gt["times"], t + 1e-6)) - 1
        if i < 0:
            return None
        return {"label": int(self.gt["labels"][i]), "raw": self.gt["raw"][i]}

    def _log(self, *row) -> None:
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([time.strftime("%Y-%m-%d %H:%M:%S"), *row, f"web {self.title}"])

    def _encode(self, frame, kpt, ok, alerting: bool) -> bytes:
        h, w = frame.shape[:2]
        if w > self.max_width:
            frame = cv2.resize(frame, (self.max_width, int(h * self.max_width / w)))
        elif w < 640:  # video nhỏ (Le2i 320x240): phóng to để nhìn rõ
            frame = cv2.resize(frame, (640, int(h * 640 / w)), interpolation=cv2.INTER_LINEAR)
        if ok:
            draw_skeleton(frame, kpt, thickness=max(2, frame.shape[1] // 320))
        if alerting:
            cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), (40, 40, 230), 8)
        return cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()

    def run(self) -> None:  # noqa: C901
        self._cap = self._reader = None
        try:
            self._run()
        except Exception as e:  # noqa: BLE001
            with self._lock:
                self.state, self.error = "error", f"{type(e).__name__}: {e}"
            self.hub.publish(placeholder("Loi: " + str(e)[:60]))
        finally:  # luôn trả camera lại, kể cả khi lỗi
            if self._reader is not None:
                self._reader.stop()
                self._reader.join(timeout=2)
            if self._cap is not None:
                self._cap.release()

    def _run(self) -> None:  # noqa: C901
        cfg = self.cfg
        dc, demo, pp = cfg["data"], cfg["demo"], cfg["postprocess"]
        W, stride, fps = dc["window"], cfg["inference"]["stride"], dc["fps"]

        cap = self._cap = cv2.VideoCapture(int(self.source) if self.source.isdigit() else self.source)
        if not self.is_file:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            raise IOError(f"Không mở được nguồn: {self.source}")
        native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if self.is_file:
            n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            self.duration = round(n / native_fps, 2) if n > 0 else None

        def reset(start_s: float):
            """Trạng thái nhân quả bắt đầu lại từ start_s (đầu video hoặc sau khi tua)."""
            nonlocal alerter, ff, buf_k, buf_b, next_t, n_samples, last_good, last_alert
            alerter = OnlineAlerter(self.th, pp["k"], pp["n"], pp["cooldown_s"])
            ff = OnlineForwardFill()
            self.extractor.reset()
            buf_k, buf_b = deque(maxlen=W + 1), deque(maxlen=W + 1)
            n_samples = int(np.ceil(start_s * fps - 1e-6))  # giữ lưới mẫu và mốc dự đoán như khi xem từ đầu
            next_t = n_samples / fps
            last_good, last_alert = start_s, -1e9
            self.hits = 0

        alerter = ff = buf_k = buf_b = None
        next_t, n_samples, last_good, last_alert = 0.0, 0, 0.0, -1e9
        reset(0.0)
        kpt, ok = np.zeros((17, 3), np.float32), False
        loop_times = deque(maxlen=30)
        frame_times = deque(maxlen=60)  # thời điểm đọc khung: đo tốc độ khung thật của nguồn
        frame_i = 0
        wall0 = time.monotonic()
        play_t0, paused_total = 0.0, 0.0  # đồng hồ phát: t - play_t0 = (wall - paused) * speed
        warm_until = -1.0  # sau khi tua: xử lý nhanh 2 s lịch sử (không phát, không chờ) đến mốc này
        reader, last_seq = None, 0
        self._draw = (kpt, ok, False)  # skeleton + viền cảnh báo mới nhất cho luồng hiển thị camera
        if not self.is_file:
            reader = self._reader = CameraReader(cap, lambda f: self.hub.publish(self._encode(f, *self._draw)))
            reader.start()
        with self._lock:
            self.state = "running"

        while not self._stop_evt.is_set():
            seek = self._take_seek()
            if seek is not None:
                target = seek if self.duration is None else min(seek, max(0.0, self.duration - 0.1))
                start = max(0.0, target - W / fps)
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(start * native_fps)))
                frame_i = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                start = frame_i / native_fps
                reset(start)
                warm_until = target
                with self._lock:
                    self.points = [x for x in self.points if x["t"] < start - 1e-6]
                    self.alerts = [x for x in self.alerts if x["t"] < start - 1e-6]
                    self.epoch += 1
                    self.state = "seeking"
                play_t0, paused_total = target, 0.0
                loop_times.clear()
                frame_times.clear()
            warming = warm_until >= 0
            if self._pause.is_set() and not warming:
                with self._lock:
                    self.state = "paused"
                p0 = time.monotonic()
                while self._pause.is_set() and not self._stop_evt.is_set() and not self._has_seek():
                    time.sleep(0.03)
                paused_total += time.monotonic() - p0
                with self._lock:
                    self.state = "running"
                continue
            r0 = time.monotonic()
            if reader is not None:
                got = reader.latest(last_seq)
                self.ms_read.append((time.monotonic() - r0) * 1000)  # thời gian chờ camera đưa khung mới
                if got is None:
                    if self._stop_evt.is_set():
                        break
                    raise IOError("Mất tín hiệu camera")
                last_seq, frame, t_frame = got
                t = t_frame - wall0
                tic = time.monotonic()
            else:
                ret, frame = cap.read()
                self.ms_read.append((time.monotonic() - r0) * 1000)
                if not ret:
                    with self._lock:  # hết video: giữ phiên để tua lại
                        self.state = "ended"
                    while not self._stop_evt.is_set() and not self._has_seek():
                        time.sleep(0.05)
                    continue
                tic = time.monotonic()
                t = frame_i / native_fps
                frame_i += 1
                frame_times.append(tic)
            if reader is not None and t + 1e-6 < next_t:
                continue  # chưa đến mốc lấy mẫu; khung đã được luồng đọc hiển thị
            if t + 1e-6 >= next_t:  # lấy mẫu về đúng fps lúc train
                p0 = time.monotonic()
                kpt, box, ok = self.extractor(frame)
                self.ms_pose.append((time.monotonic() - p0) * 1000)
                k_f, b_f = ff.step(kpt, box, ok)
                conf = float(kpt[:, 2].mean())
                if ok and conf >= demo["low_conf"]:
                    last_good = t
                # Mỗi mốc 1/fps đã qua nhận một mẫu. Nguồn chậm hơn fps (camera thiếu sáng, máy chậm): lặp lại pose
                # này cho các mốc bị thiếu, giống resample offline (pose.extract_video). Nếu không, mỗi khung bị coi
                # là 1/fps giây -> cửa sổ "2 s" thực ra dài hơn và vận tốc bị phóng đại.
                while next_t <= t + 1e-6:
                    ts = next_t
                    next_t += 1.0 / fps
                    buf_k.append(k_f)
                    buf_b.append(b_f)
                    n_samples += 1
                    self._n_grid += 1
                    if (n_samples - 1) % stride != 0:
                        continue
                    joints, glob = compute_features(np.array(buf_k), np.array(buf_b), fps)
                    J = gather_window(joints, len(joints) - 1, W)[None]
                    G = gather_window(glob, len(glob) - 1, W)[None]
                    prob = float(self.predictor.predict_proba(J, G)[0])
                    alert = alerter.update(ts, prob)
                    gt = self._gt_at(ts)
                    with self._lock:
                        self.prob = prob
                        self.hits = int(sum(alerter.hist))
                        self.points.append({"t": round(ts, 3), "p": round(prob, 4), "ok": bool(ok),
                                            "gt": None if gt is None else gt["label"], "a": bool(alert)})
                        if alert:
                            self.alerts.append({"t": round(ts, 2), "p": round(prob, 3), "mark": self.mark,
                                                "wall": time.strftime("%H:%M:%S"),
                                                "gt": None if gt is None else gt["label"]})
                    if alert:
                        last_alert = ts
                        self._log(f"{ts:.2f}", f"{prob:.3f}", f"{conf:.2f}", f"FALL_ALERT {self.mark}".strip())
                self._n_pose += 1
                with self._lock:
                    self.pose_ok, self.conf = bool(ok), conf
                    if t - last_alert < pp["cooldown_s"]:
                        self.status_label = "CANH BAO NGA"
                    elif t - last_good > demo["low_quality_s"]:
                        self.status_label = "QUAN SAT KEM"
                    else:
                        self.status_label = "BINH THUONG"

            if warming:
                with self._lock:
                    self.t = t
                if t + 1e-6 < warm_until:
                    continue  # đang nạp lịch sử sau khi tua
                warm_until = -1.0
                wall0 = time.monotonic()
                with self._lock:
                    self.state = "running"
            alerting = t - last_alert < 2.0
            if reader is not None:
                self._draw = (kpt, ok, alerting)  # luồng đọc vẽ lên các khung tiếp theo
            else:
                self.hub.publish(self._encode(frame, kpt, ok, alerting))
            loop_times.append(time.monotonic() - tic)
            wall = time.monotonic() - wall0 - paused_total
            with self._lock:
                self.t = t
                self.fps_pipeline = len(loop_times) / max(sum(loop_times), 1e-6)
                if reader is not None:
                    self.input_fps = reader.fps()
                elif len(frame_times) > 5:
                    self.input_fps = (len(frame_times) - 1) / max(frame_times[-1] - frame_times[0], 1e-6)
                if self._n_grid >= 30:  # tỷ lệ mẫu có pose mới (không phải lặp lại), cửa sổ trượt thô
                    self.fresh_ratio = self._n_pose / self._n_grid
                    self._n_pose = self._n_grid = 0
                self.realtime = round((t - play_t0) / wall, 2) if self.is_file and wall > 0.5 else None
            if self.is_file:  # phát theo tốc độ thật (x speed); máy chậm hơn thì chỉ bị trễ, không bỏ frame
                ahead = (t - play_t0) / self.speed - wall
                if ahead > 0:
                    time.sleep(min(ahead, 0.5))
        with self._lock:
            self.state = "stopped"
