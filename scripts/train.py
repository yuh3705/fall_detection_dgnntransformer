"""Huấn luyện TCN hoặc GCN; lưu checkpoint tốt nhất theo PR-AUC cửa sổ trên validation.

python scripts/train.py --config configs/tcn.yaml --name e1_tcn_s0
python scripts/train.py --config configs/tcn.yaml --name e3_tcn_noglobal --set features.use_global=false
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

import _bootstrap  # noqa: F401
from falldet.config import load_config, save_config
from falldet.data.dataset import WindowDataset, collate, load_items
from falldet.distill import distill_loss, teacher_probs
from falldet.models import build_model
from falldet.utils import resolve_device, seed_everything


@torch.no_grad()
def evaluate_windows(model, loader, device):
    model.eval()
    ys, ps = [], []
    for j, g, y in loader:
        ps.append(torch.sigmoid(model(j.to(device), g.to(device))).cpu().numpy())
        ys.append(y.numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    return float(average_precision_score(y, p)) if y.max() > y.min() else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", required=True, help="Tên thư mục trong runs/")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    if cfg["model"]["name"] == "rule":
        raise SystemExit("Baseline luật không cần train: dùng scripts/tune_rule.py")

    run_dir = Path(cfg["paths"]["runs_dir"]) / a.name
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")
    tc, dc = cfg["train"], cfg["data"]
    seed_everything(tc["seed"])
    device = resolve_device(tc["device"])
    use_global = cfg["features"]["use_global"]

    ds_name = dc["train_dataset"]
    cams = dc.get("train_cameras") or None
    if isinstance(cams, str):
        cams = [cams]
    print(f"Nạp dữ liệu {ds_name} (camera={cams or 'tất cả'}) ...")
    tr = WindowDataset(load_items(cfg, ds_name, "train", cams), dc["window"], dc["train_stride"], {**cfg["augment"], "fps": dc["fps"]}, use_global)
    va = WindowDataset(load_items(cfg, ds_name, "val", cams), dc["window"], dc["train_stride"], None, use_global)
    print(f"train: {tr.n_pos} cửa sổ ngã / {tr.n_neg} ADL | val: {va.n_pos} / {va.n_neg}")
    if tr.n_pos == 0:
        raise SystemExit("Không có cửa sổ ngã trong train: kiểm tra configs/label_map.yaml")

    kd = cfg.get("distill") or {}
    teachers = kd.get("teachers") or []
    alpha, temp = float(kd.get("alpha", 0.5)), float(kd.get("temperature", 2.0))
    if teachers:
        print(f"Chưng cất từ {len(teachers)} thầy (alpha={alpha}, T={temp}); tính nhãn mềm ...", flush=True)
        tr.soft = teacher_probs(teachers, tr, temp, device)
        seed_everything(tc["seed"])  # khởi tạo trò không phụ thuộc việc nạp thầy

    eff_neg = tr.n_neg if dc["neg_ratio"] <= 0 else min(tr.n_neg, dc["neg_ratio"] * tr.n_pos)
    pos_weight = torch.tensor(eff_neg / tr.n_pos, device=device)
    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Mô hình {cfg['model']['name']}: {n_params / 1e3:.1f}K tham số, thiết bị {device}, pos_weight {pos_weight.item():.1f}")

    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc["epochs"])
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    va_loader = DataLoader(va, batch_size=1024, shuffle=False, num_workers=tc["num_workers"], collate_fn=collate)

    best, bad = -1.0, 0
    log_path = run_dir / "train_log.csv"
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_pr_auc", "lr", "seconds"])
    for epoch in range(1, tc["epochs"] + 1):
        t0 = time.time()
        tr.resample_negatives(dc["neg_ratio"], seed=tc["seed"] * 1000 + epoch)
        loader = DataLoader(tr, batch_size=tc["batch_size"], shuffle=True, num_workers=tc["num_workers"],
                            collate_fn=collate, drop_last=len(tr) > tc["batch_size"])
        model.train()
        losses = []
        for j, g, y, *soft in loader:
            j, g, y = j.to(device), g.to(device), y.to(device)
            z = model(j, g)
            loss = loss_fn(z, y)
            if soft:
                loss = (1 - alpha) * loss + alpha * distill_loss(z, soft[0].to(device), temp)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(loss.item())
        sched.step()
        ap_val = evaluate_windows(model, va_loader, device)
        dt = time.time() - t0
        print(f"epoch {epoch:3d}  loss {np.mean(losses):.4f}  val PR-AUC {ap_val:.4f}  ({dt:.0f}s)")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, np.mean(losses), ap_val, sched.get_last_lr()[0], round(dt, 1)])
        if ap_val > best:
            best, bad = ap_val, 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_pr_auc": ap_val}, run_dir / "best.pt")
        else:
            bad += 1
            if bad >= tc["patience"]:
                print(f"Early stopping tại epoch {epoch}")
                break
    print(f"PR-AUC val tốt nhất {best:.4f} -> {run_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
