"""Đo tốc độ suy luận một cửa sổ (30 khung) của từng mô hình: CPU (1 luồng và mặc định), GPU; kèm số tham số.
Chạy khi máy rảnh (không train song song) để số đo không bị nhiễu.

python scripts/benchmark_speed.py --out results/speed.json
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import _bootstrap  # noqa: F401
from falldet.config import load_config
from falldet.inference import Predictor
from falldet.models import build_model

MODELS = {"rule": "configs/rule.yaml", "tcn": "configs/tcn.yaml", "gcn": "configs/gcn.yaml",
          "dgnn_lstm": "configs/dgnn_lstm.yaml", "dgnn_tf": "configs/dgnn_tf.yaml"}


def timeit(fn, n, warm=20):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts) * 1e3), float(np.percentile(ts, 95) * 1e3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", default="results/speed.json")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    J1 = rng.normal(size=(1, 30, 17, 3)).astype(np.float32)
    G1 = rng.normal(size=(1, 30, 6)).astype(np.float32)
    res = {"torch": torch.__version__, "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    default_threads = torch.get_num_threads()
    for name, cfgp in MODELS.items():
        cfg = load_config(cfgp)
        m = build_model(cfg)
        r = {"params": int(sum(p.numel() for p in m.parameters())) if getattr(m, "is_torch", False) else 0}
        for threads in (1, default_threads):
            torch.set_num_threads(threads)
            pred = Predictor(build_model(cfg), "cpu")
            r[f"cpu{threads}_ms"], r[f"cpu{threads}_p95_ms"] = timeit(lambda: pred.predict_proba(J1, G1), a.n)
        torch.set_num_threads(default_threads)
        if torch.cuda.is_available() and getattr(m, "is_torch", False):
            m = m.cuda().eval()
            j, g = torch.from_numpy(J1).cuda(), torch.from_numpy(G1).cuda()
            jb, gb = j.repeat(1024, 1, 1, 1), g.repeat(1024, 1, 1)

            def one():
                with torch.no_grad():
                    m(j, g)
                torch.cuda.synchronize()

            def big():
                with torch.no_grad():
                    m(jb, gb)
                torch.cuda.synchronize()
            r["gpu_ms"], r["gpu_p95_ms"] = timeit(one, a.n)
            ms, _ = timeit(big, 50)
            r["gpu_windows_per_s_b1024"] = 1024 / (ms / 1e3)
        res[name] = r
        print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
    res["cpu_default_threads"] = default_threads
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("->", a.out)


if __name__ == "__main__":
    main()
