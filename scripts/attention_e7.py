"""Trọng số attention của DGNN + Transformer (E7): token cuối (dùng để dự đoán) chú ý vào khung nào trong cửa sổ 2 s.

Tính lại từng lớp encoder (pre-norm) với need_weights=True, kiểm tra khớp đầu ra mô hình, rồi lấy trung bình:
- theo nhóm cửa sổ: NGÃ (khung cuối thuộc đoạn ngã) và ADL (lấy mẫu ngẫu nhiên), trên test d04;
- theo vị trí khung cuối so với lúc bắt đầu ngã (−1 s ... +1,5 s), để xem attention dịch chuyển khi cú ngã diễn ra.

python scripts/attention_e7.py --runs runs/e7_dgnn_tf_s0 runs/e7_dgnn_tf_s1 runs/e7_dgnn_tf_s2 --out results/e7_attention.npz
"""

import argparse
from pathlib import Path

import numpy as np
import torch

import _bootstrap  # noqa: F401
from falldet.config import load_config
from falldet.data import io
from falldet.data.dataset import load_items
from falldet.data.labels import ADL, FALL, fall_events, load_label_map
from falldet.features import gather_window
from falldet.inference import load_predictor


@torch.no_grad()
def attention_maps(model, joints, glob):
    """Trả về (attn (L, B, H, W, W), seq (B, W, d)) và kiểm tra seq khớp model.sequence."""
    x = model.tokens(joints, glob)
    w = x.shape[1]
    x = x + model.pos[:, :w]
    mask = model.mask[:w, :w]
    maps = []
    for layer in model.enc.layers:
        h = layer.norm1(x)
        a, att = layer.self_attn(h, h, h, attn_mask=mask, need_weights=True, average_attn_weights=False)
        x = x + layer.dropout1(a)
        x = x + layer._ff_block(layer.norm2(x))
        maps.append(att)
    seq = model.norm(x)
    ref = model.sequence(joints, glob)
    assert torch.allclose(seq, ref, atol=1e-4), float((seq - ref).abs().max())
    return torch.stack(maps).cpu().numpy(), seq


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--n-adl", type=int, default=3000)
    ap.add_argument("--out", default="results/e7_attention.npz")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg0 = load_config(Path(a.runs[0]) / "config.yaml")
    W, stride, fps = cfg0["data"]["window"], cfg0["inference"]["stride"], cfg0["data"]["fps"]
    items = load_items(cfg0, "safer", "test", ["d04"])
    lm = load_label_map(cfg0["data"]["label_map"])
    seg = io.load_segments(cfg0["paths"]["processed_dir"], "safer")
    rng = np.random.default_rng(0)

    # chọn cửa sổ: (item, end)
    fall_rows, adl_rows, rel_rows = [], [], []
    rel_bins = np.arange(-15, 24, 3)  # khung cuối so với lúc bắt đầu ngã: −1 s .. +1,5 s, bước 0,2 s
    for i, it in enumerate(items):
        ends = np.arange(0, len(it["labels"]), stride)
        y = it["labels"][ends]
        fall_rows += [(i, e) for e in ends[y == FALL]]
        adl_rows += [(i, e) for e in ends[y == ADL]]
        for s, _ in fall_events(seg[seg["video_id"] == it["video_id"]], lm):
            f0 = int(np.searchsorted(it["t"], s))
            for r in rel_bins:
                if 0 <= f0 + r < len(it["labels"]):
                    rel_rows.append((i, f0 + r, r))
    adl_rows = [adl_rows[k] for k in rng.choice(len(adl_rows), min(a.n_adl, len(adl_rows)), replace=False)]

    def batch(rows):
        J = np.stack([gather_window(items[i]["joints"], e, W) for i, e, *_ in rows])
        G = np.stack([gather_window(items[i]["glob"], e, W) for i, e, *_ in rows])
        return torch.from_numpy(J).to(dev), torch.from_numpy(G).to(dev)

    out = {"rel_bins_s": rel_bins / fps, "window": W, "fps": fps}
    per_run = {"fall": [], "adl": [], "rel": [], "fall_full": [], "adl_full": [], "p_fall": [], "p_adl": []}
    for run in a.runs:
        cfg = load_config(Path(run) / "config.yaml")
        model = load_predictor(run, cfg, dev).model.eval()
        res = {}
        for name, rows in (("fall", fall_rows), ("adl", adl_rows)):
            maps, probs = [], []
            for s in range(0, len(rows), 512):
                j, g = batch(rows[s:s + 512])
                m, seq = attention_maps(model, j, g)
                maps.append(m)
                probs.append(torch.sigmoid(model.head(seq[:, -1]).squeeze(-1)).cpu().numpy())
            m = np.concatenate(maps, axis=1)  # (L, B, H, W, W)
            res[name] = m[:, :, :, -1, :].mean(axis=(1, 2))  # (L, W): token cuối, trung bình cửa sổ và head
            res[name + "_full"] = m.mean(axis=(1, 2))  # (L, W, W)
            res["p_" + name] = np.concatenate(probs)
        rel = np.zeros((len(rel_bins), len(model.enc.layers), W))
        for b, r in enumerate(rel_bins):
            rows = [(i, e) for i, e, rr in rel_rows if rr == r]
            j, g = batch(rows)
            m, _ = attention_maps(model, j, g)
            rel[b] = m[:, :, :, -1, :].mean(axis=(1, 2))
        res["rel"] = rel
        for k in per_run:
            per_run[k].append(res[k])
        print(f"{run}: {len(fall_rows)} cửa sổ ngã, {len(adl_rows)} ADL; p(ngã) trung vị {np.median(res['p_fall']):.3f} / "
              f"{np.median(res['p_adl']):.4f}", flush=True)
    for k, v in per_run.items():
        out[k] = np.concatenate(v) if k.startswith("p_") else np.stack(v)  # p_*: gộp mọi seed; còn lại (seed, ...)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)
    print("->", a.out)


if __name__ == "__main__":
    main()
