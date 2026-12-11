r"""Web app demo: chọn video (Le2i, URFD, SAFER, video tự tải lên) hoặc camera đang chạy, xem skeleton + xác suất ngã
+ cảnh báo trực tiếp trên trình duyệt. Dùng đúng pipeline của demo_webcam.py (YOLO pose -> mô hình -> k-of-n).

.\.venv\Scripts\python.exe scripts\webapp.py                       # mở http://127.0.0.1:8000
.\.venv\Scripts\python.exe scripts\webapp.py --run runs\e1_tcn_s0 --port 8000
.\.venv\Scripts\python.exe scripts\webapp.py --host 0.0.0.0        # xem từ điện thoại cùng mạng Wi-Fi

Chỉ dùng thư viện chuẩn (http.server) + các gói đã có trong .venv. Mỗi lúc chỉ chạy một nguồn (YOLO trên CPU chỉ đủ
cho một luồng thời gian thực); chọn nguồn mới sẽ dừng nguồn cũ. Cảnh báo và mốc tình huống ghi vào demo.log
(mặc định runs/demo_alerts.csv) giống demo_webcam.py.
"""

import argparse
import json
import os
import sys
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

# Video Le2i có track âm thanh MP3 hỏng header -> FFmpeg in "[mp3float] Header missing" liên tục.
# Chỉ là cảnh báo của bộ giải mã âm thanh (OpenCV không dùng audio); tắt log FFmpeg trước khi import cv2.
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")
if os.name == "nt":  # DLL FFmpeg của OpenCV đọc biến môi trường qua msvcrt, không thấy os.environ
    try:
        import ctypes
        ctypes.cdll.msvcrt._putenv(f"OPENCV_FFMPEG_LOGLEVEL={os.environ['OPENCV_FFMPEG_LOGLEVEL']}".encode())
    except (OSError, AttributeError):
        pass

import cv2
import numpy as np

import _bootstrap  # noqa: F401
from falldet.config import load_config
from falldet.data import io
from falldet.data.labels import fall_events, frame_labels, load_label_map
from falldet.inference import load_predictor
from falldet.live import FrameHub, LiveSession, placeholder
from falldet.pose import PoseExtractor
from falldet.utils import read_json, resolve_device

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "webapp"
UPLOAD_DIR = ROOT / "data" / "demo_videos"
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
DATASETS = {"le2i": "Le2i", "urfd": "URFD", "safer_home": "SAFER tại nhà", "safer": "SAFER lab"}
SCENARIOS = ["đi lại / đứng", "ngồi phịch xuống ghế", "cúi nhặt đồ", "nằm xuống sofa", "ra khỏi khung hình",
             "ngã mô phỏng (có đệm)", "khác"]


class App:
    def __init__(self, default_run: str, device: str, pose_device: str | None):
        self.default_run = Path(default_run).name
        self.device = resolve_device(device)
        self.pose_device = pose_device
        self.hub = FrameHub()
        self.lock = threading.Lock()
        self.models: dict = {}
        self.extractor = None
        self.session: LiveSession | None = None
        self.sid = 0
        base = load_config(ROOT / "runs" / self.default_run / "config.yaml")
        self.base_cfg = base
        self.lm = load_label_map(ROOT / base["data"]["label_map"])
        self.videos = self._scan_videos()

    # ---- dữ liệu ----
    def _scan_videos(self) -> list[dict]:
        p = self.base_cfg["paths"]
        out = []
        for ds, name in DATASETS.items():
            try:
                vids = io.load_videos(ROOT / p["processed_dir"], ds).merge(io.load_splits(ROOT / p["processed_dir"], ds),
                                                                           on="video_id")
                seg = io.load_segments(ROOT / p["processed_dir"], ds)
            except FileNotFoundError:
                continue
            for r in vids.itertuples():
                path = ROOT / str(r.video_path)
                if not path.is_file():
                    continue
                s = seg[seg["video_id"] == r.video_id]
                out.append({"id": f"{ds}/{r.video_id}", "dataset": ds, "dataset_name": name, "video_id": r.video_id,
                            "camera": str(r.camera_id), "split": r.split, "n_falls": len(fall_events(s, self.lm)),
                            "labeled": True})
        out += self._scan_uploads()
        return out

    def _scan_uploads(self) -> list[dict]:
        if not UPLOAD_DIR.is_dir():
            return []
        return [{"id": f"mine/{f.name}", "dataset": "mine", "dataset_name": "Video của tôi", "video_id": f.name,
                 "camera": "", "split": "", "n_falls": None, "labeled": False}
                for f in sorted(UPLOAD_DIR.iterdir()) if f.suffix.lower() in VIDEO_EXT]

    def runs(self) -> list[dict]:
        out = []
        for d in sorted((ROOT / "runs").iterdir()):
            if (d / "threshold.json").is_file() and (d / "config.yaml").is_file():
                cfg = load_config(d / "config.yaml")
                if cfg["model"]["name"] != "rule" and not (d / "best.pt").is_file():
                    continue
                out.append({"name": d.name, "model": cfg["model"]["name"],
                            "threshold": read_json(d / "threshold.json")["threshold"]})
        return out

    def get_models(self, run: str) -> dict:
        run = Path(run).name
        if run not in self.models:
            d = ROOT / "runs" / run
            cfg = load_config(d / "config.yaml")
            pred = load_predictor(d, cfg, self.device)
            W = cfg["data"]["window"]
            pred.predict_proba(np.zeros((1, W, 17, 3), np.float32), np.zeros((1, W, 6), np.float32))
            self.models[run] = {"cfg": cfg, "threshold": read_json(d / "threshold.json")["threshold"],
                                "predictor": pred, "run": run}
        if self.extractor is None:
            pc = self.base_cfg["pose"]
            self.extractor = PoseExtractor(pc["model"], pc["conf"], pc["imgsz"], self.pose_device or pc["device"])
            self.extractor(np.zeros((480, 640, 3), np.uint8))  # warm-up
        return {**self.models[run], "extractor": self.extractor}

    def ground_truth(self, ds: str, vid: str, path: Path, fps: float) -> dict:
        p = self.base_cfg["paths"]
        seg = io.load_segments(ROOT / p["processed_dir"], ds)
        seg = seg[seg["video_id"] == vid]
        cap = cv2.VideoCapture(str(path))
        n, nf = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS) or 25
        cap.release()
        dur = max(n / nf if n > 0 else 0, float(seg["end_s"].max()) if len(seg) else 0) + 1
        times = np.arange(0, dur, 1.0 / fps)
        raw = []
        for t in times:
            hit = seg[(seg["start_s"] <= t) & (seg["end_s"] > t)]
            raw.append(str(hit["label"].iloc[0]) if len(hit) else "")
        events = [[round(s, 2), round(e, 2)] for s, e in fall_events(seg, self.lm)]
        return {"times": times, "labels": frame_labels(seg, times, self.lm), "raw": raw, "events": events}

    # ---- phiên ----
    def start(self, req: dict) -> dict:
        run = req.get("run") or self.default_run
        models = self.get_models(run)
        gt, title, events = None, "", []
        if req.get("mode") == "camera":
            source = str(req.get("source", "0")).strip()
            title = f"Camera {source}" if source.isdigit() else source
            speed = 1.0
        else:
            item = next((v for v in self.videos if v["id"] == req.get("id")), None)
            if item is None:
                raise ValueError("Không tìm thấy video")
            if item["dataset"] == "mine":
                path = UPLOAD_DIR / item["video_id"]
            else:
                row = io.load_videos(ROOT / self.base_cfg["paths"]["processed_dir"], item["dataset"])
                path = ROOT / str(row[row["video_id"] == item["video_id"]]["video_path"].iloc[0])
                gt = self.ground_truth(item["dataset"], item["video_id"], path, models["cfg"]["data"]["fps"])
                events = gt["events"]
            source, title = str(path), item["video_id"]
            speed = float(req.get("speed", 1.0))
        self.stop()
        with self.lock:
            self.sid += 1
            self.session = LiveSession(self.hub, models, source, title=title, gt=gt, speed=speed,
                                       log_path=str(ROOT / models["cfg"]["demo"]["log"]))
            self.session.events = events
            self.session.start()
            return {"sid": self.sid}

    def stop(self) -> None:
        with self.lock:
            s = self.session
        if s is not None and s.is_alive():
            s.stop()
            s.join(timeout=5)

    def status(self, since: int) -> dict:
        with self.lock:
            s, sid = self.session, self.sid
        if s is None:
            return {"sid": 0, "state": "idle"}
        st = s.status(since)
        st["sid"], st["events"] = sid, getattr(s, "events", [])
        return st


def probe_cameras(n: int = 5) -> list[dict]:
    out = []
    for i in range(n):
        c = cv2.VideoCapture(i)
        if c.isOpened() and c.read()[0]:
            out.append({"index": i, "size": f"{int(c.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(c.get(cv2.CAP_PROP_FRAME_HEIGHT))}"})
        c.release()
    return out


def make_handler(app: App):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # yên lặng, trừ lỗi
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length", 0))
            return json.loads(self.rfile.read(n) or b"{}") if n else {}

        def do_GET(self):  # noqa: N802
            u = urlparse(self.path)
            q = parse_qs(u.query)
            try:
                if u.path in ("/", "/index.html"):
                    self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
                elif u.path == "/stream":
                    self._stream()
                elif u.path == "/api/status":
                    self._json(app.status(int(q.get("since", ["0"])[0])))
                elif u.path == "/api/videos":
                    self._json({"videos": app.videos, "datasets": {**DATASETS, "mine": "Video của tôi"}})
                elif u.path == "/api/runs":
                    self._json({"runs": app.runs(), "default": app.default_run})
                elif u.path == "/api/cameras":
                    with app.lock:
                        s = app.session
                    busy = s is not None and s.is_alive() and s.kind == "camera"
                    if busy:
                        app.stop()
                    self._json({"cameras": probe_cameras(), "scenarios": SCENARIOS})
                else:
                    self._send(404, b"not found", "text/plain")
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def do_POST(self):  # noqa: N802
            u = urlparse(self.path)
            try:
                if u.path == "/api/upload":
                    self._upload(parse_qs(u.query).get("name", ["video.mp4"])[0])
                    return
                body = self._body()
                if u.path == "/api/start":
                    self._json(app.start(body))
                elif u.path == "/api/stop":
                    app.stop()
                    app.hub.publish(placeholder("Da dung"))
                    self._json({"ok": True})
                elif u.path == "/api/pause":
                    if app.session:
                        app.session.set_paused(bool(body.get("paused")))
                    self._json({"ok": True})
                elif u.path == "/api/seek":
                    if app.session:
                        app.session.seek(float(body.get("t", 0)))
                    self._json({"ok": True})
                elif u.path == "/api/mark":
                    if app.session:
                        app.session.set_mark(str(body.get("mark", ""))[:60])
                    self._json({"ok": True})
                else:
                    self._json({"error": "not found"}, 404)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            except Exception as e:  # noqa: BLE001
                self._json({"error": f"{type(e).__name__}: {e}"}, 400)

        def _upload(self, name: str) -> None:
            stem = re.sub(r"[^\w.\-]+", "_", Path(name).name)[:80] or "video.mp4"
            if Path(stem).suffix.lower() not in VIDEO_EXT:
                self._json({"error": f"Chỉ nhận {', '.join(sorted(VIDEO_EXT))}"}, 400)
                return
            n = int(self.headers.get("Content-Length", 0))
            if n <= 0 or n > 2 * 1024**3:
                self._json({"error": "File rỗng hoặc lớn hơn 2 GB"}, 400)
                return
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            dst = UPLOAD_DIR / stem
            with open(dst, "wb") as f:
                left = n
                while left > 0:
                    chunk = self.rfile.read(min(1 << 20, left))
                    if not chunk:
                        break
                    f.write(chunk)
                    left -= len(chunk)
            app.videos = [v for v in app.videos if v["dataset"] != "mine"] + app._scan_uploads()
            self._json({"id": f"mine/{stem}"})

        def _stream(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            seq = -1
            while True:
                seq, jpeg = app.hub.wait(seq)
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                self.wfile.flush()

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/e1_tcn_s0", help="Mô hình mặc định (đổi được trên giao diện)")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 để máy khác trong mạng LAN truy cập")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default="auto", help="Thiết bị cho mô hình ngã")
    ap.add_argument("--pose-device", default=None, help="Thiết bị cho YOLO (mặc định: pose.device trong config)")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    for st in (sys.stdout, sys.stderr):  # console Windows (cp1252) không in được tiếng Việt
        st.reconfigure(errors="replace")
    os.chdir(ROOT)  # trọng số YOLO (yolo26n-pose.pt) và đường dẫn tương đối trong config tính từ gốc dự án

    app = App(a.run, a.device, a.pose_device)
    print(f"{len(app.videos)} video có file trên máy; đang nạp mô hình {app.default_run} + YOLO...")
    app.get_models(app.default_run)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(app))
    srv.daemon_threads = True
    url = f"http://{'127.0.0.1' if a.host in ('0.0.0.0', '') else a.host}:{a.port}"
    print(f"Mở {url}  (Ctrl+C để tắt)")
    if not a.no_browser:
        threading.Timer(0.8, webbrowser.open, [url]).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.stop()
        srv.server_close()


if __name__ == "__main__":
    main()
