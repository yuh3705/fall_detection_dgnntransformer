# Phát hiện té ngã từ chuỗi khung xương 2D

Đồ án môn Deep Learning. Hệ thống nhận video từ một camera RGB cố định, trích khung xương 2D bằng
YOLO26n-Pose, dự đoán xác suất ngã theo thời gian bằng mô hình nhân quả (chỉ nhìn quá khứ), rồi phát cảnh báo.
Kết quả được đánh giá **theo sự kiện** trên video chưa cắt: recall, cảnh báo giả mỗi giờ (FA/h) và độ trễ.

Ba mô hình được so sánh trên cùng dữ liệu, cùng pose, cùng hậu xử lý:

| Mô hình | Vai trò | File |
| --- | --- | --- |
| Luật thủ công | Baseline không học sâu | `src/falldet/models/rule.py` |
| Causal TCN | Mô hình chính | `src/falldet/models/tcn.py` |
| Causal ST-GCN | Đối chứng dạng graph | `src/falldet/models/gcn.py` |

```
video ─► YOLO26n-Pose ─► resample 15 FPS ─► forward-fill ─► đặc trưng (17×3 + 6)
      ─► cửa sổ 30 frame (2 s) ─► mô hình ─► p(ngã) mỗi 0,2 s ─► k-of-n + cooldown ─► cảnh báo
```

## Cấu trúc thư mục

```
fall-detection/
├── README.md
├── requirements.txt, pyproject.toml
├── configs/
│   ├── base.yaml              # mọi tham số, có chú thích
│   ├── tcn.yaml, gcn.yaml, rule.yaml, distill.yaml
│   ├── synth.yaml             # chạy thử trên dữ liệu tổng hợp
│   └── label_map.yaml         # ánh xạ nhãn SAFER -> ngã / bỏ qua / ADL (xem docs/label_mapping.md)
├── docs/
│   ├── logic.md               # giải thích chi tiết từng bước của pipeline
│   ├── data.md                # định dạng dữ liệu chuẩn + cách viết adapter cho từng dataset
│   ├── run_plan.md            # kế hoạch 14 tuần: lệnh chạy, checklist, cổng quyết định
│   ├── improvement_distill.md # E6: cải tiến chưng cất tri thức + kết quả
│   ├── improvement_dgnn_transformer.md # E7: DGNN + Transformer vs DGNN + LSTM + kết quả
│   └── paper_wang2024.md      # tái hiện một bài báo để so sánh
├── src/falldet/
│   ├── config.py              # YAML + kế thừa + ghi đè --set
│   ├── data/                  # io, labels, dataset (cửa sổ), adapters, synthetic
│   ├── pose.py                # YOLO-Pose + chọn người chính + resample nhân quả
│   ├── features.py            # forward-fill, chuẩn hóa, 6 đặc trưng toàn thân
│   ├── models/                # rule, tcn, gcn
│   ├── inference.py           # chạy cửa sổ trượt trên toàn video
│   ├── postprocess.py         # k-of-n + cooldown (dùng chung offline và demo)
│   ├── events.py              # ghép sự kiện, recall, FA/h, độ trễ, chọn ngưỡng
│   ├── distill.py             # nhãn mềm và hàm mất mát chưng cất
│   └── evaluation.py
├── scripts/
│   ├── make_synthetic.py      # sinh dữ liệu giả để thử pipeline
│   ├── build_manifest.py      # nhãn gốc -> videos.csv + segments.csv
│   ├── make_splits.py         # chia theo người
│   ├── extract_pose.py        # trích pose -> data/pose/*.npz
│   ├── inspect_data.py        # data audit
│   ├── tune_rule.py           # grid search baseline luật trên val
│   ├── train.py               # train TCN / GCN
│   ├── predict.py             # chạy mô hình trên toàn bộ video của một split
│   ├── evaluate.py            # chỉ số sự kiện, chọn/khóa ngưỡng, vẽ đường recall–FA/h
│   ├── summarize.py           # gom kết quả thành bảng
│   ├── demo_webcam.py         # demo trực tuyến (cửa sổ OpenCV)
│   ├── webapp.py              # web app demo: chọn video / camera trên trình duyệt
│   ├── visualize_pose.py      # xem lại pose đã dùng train/test vẽ lên video
│   ├── smoke_test.sh          # chạy thử toàn bộ trên dữ liệu tổng hợp
│   ├── ensemble_preds.py      # trung bình dự đoán của nhiều run
│   ├── paper_wang2024.py      # baseline từ bài báo (Wang & Deng 2024)
│   └── run_experiments.sh     # E1–E6 trên dữ liệu thật
└── tests/                     # test ghép sự kiện, hậu xử lý, đặc trưng và TÍNH NHÂN QUẢ
```

## Cài đặt

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt                        # cài PyTorch bản CUDA theo pytorch.org nếu có GPU
pip install -e .                                       # tùy chọn; scripts vẫn chạy được khi không cài
pytest -q                                              # 25 test phải qua
```

## Chạy thử trong 5 phút (không cần dữ liệu thật)

```bash
bash scripts/smoke_test.sh
```

Script sinh dữ liệu pose tổng hợp (hình người que đi, ngồi, cúi, nằm, ngã), rồi chạy đủ các bước:
chia split, tune luật, train TCN và GCN, predict, chọn ngưỡng trên val, test cùng miền và ngoài miền.
Kết quả nằm ở `results_smoke/summary.md` và `runs/smoke_*/curve_*.png`.
**Số liệu trên dữ liệu tổng hợp chỉ để kiểm tra code, không đưa vào báo cáo.**

## Quy trình trên dữ liệu thật (tóm tắt)

Chi tiết từng tuần ở [docs/run_plan.md](docs/run_plan.md).

```bash
# 1. Tải phần nhẹ của SAFER và chuẩn hóa nhãn (adapter SAFER tự tạo splits.csv theo split chính thức)
python scripts/download_safer.py
python scripts/build_manifest.py --dataset safer --adapter safer --root data/raw_safer   # mọi góc camera

# 2. Pose có sẵn của SAFER + tập tại nhà (ngoài miền chính)
python scripts/build_manifest.py --dataset safer_home --adapter safer_home --root data/raw_safer
python scripts/convert_safer_pose.py --dataset safer
python scripts/convert_safer_pose.py --dataset safer_home --pickle aic_normal_test_set_with_split_3d.pkl

# 3. Ngoài miền bổ sung: URFD và Le2i (cách tải ở docs/data.md), pose tự trích bằng YOLO
python scripts/build_manifest.py --dataset urfd --adapter urfd --root data/raw_urfd
python scripts/build_manifest.py --dataset le2i --adapter le2i --root data/raw_le2i
python scripts/extract_pose.py --dataset urfd
python scripts/extract_pose.py --dataset le2i

# 4. Thí nghiệm
export EVAL_CAM=d04 OOD=safer_home SEEDS="0 1 2"   # góc cho kết quả test chính (train + chọn ngưỡng dùng mọi góc)
bash scripts/run_experiments.sh e1     # luật vs TCN vs GCN
bash scripts/run_experiments.sh e2     # ngoài miền (tập tại nhà) với ngưỡng đã khóa
bash scripts/run_experiments.sh e3     # ablation đặc trưng toàn thân x hậu xử lý
bash scripts/run_experiments.sh e4     # train một góc vs mọi góc
bash scripts/run_experiments.sh e5     # augmentation mất pose cả đoạn (kết quả âm tính)
bash scripts/run_experiments.sh e6     # chưng cất ensemble -> TCN (cần e1 3 seed; chạy sau khi có pose URFD/Le2i)
bash scripts/run_experiments.sh e7     # DGNN + Transformer vs DGNN + LSTM (3 seed, GPU)
bash scripts/run_experiments.sh clips  # URFD + Le2i, ngưỡng đã khóa, phân tích theo clip
SEEDS="0 1 2" bash scripts/run_experiments.sh e1   # nếu còn thời gian

# 5. Demo
python scripts/webapp.py                         # web app: http://127.0.0.1:8000, chọn video hoặc camera
python scripts/demo_webcam.py --run runs/e1_tcn_s0  # bản cửa sổ OpenCV
```

## Kết quả mỗi run

`runs/<tên>/` chứa: `config.yaml` (cấu hình đầy đủ để tái lập), `best.pt`, `train_log.csv`,
`threshold.json` (ngưỡng chọn trên val), `preds/<dataset>_<split>/*.npz`,
`metrics_<dataset>_<split>.json`, `curve_<dataset>_<split>.{csv,png}`.
`python scripts/summarize.py --group-seeds` gom tất cả thành `results/summary.md`.

## Nguyên tắc đánh giá (tóm tắt)

- Chia dữ liệu **theo người** trước khi cắt cửa sổ (mọi góc của một người cùng một split). Train và chọn ngưỡng
  trên mọi góc camera; báo cáo test chính trên một góc (`--camera`) để mỗi lần ngã chỉ được đếm một lần.
- Ngưỡng, k, n được chọn **trên validation**; test cùng miền và ngoài miền dùng ngưỡng đã khóa.
- Mô hình chỉ thấy quá khứ; `tests/test_causality.py` kiểm chứng điều này.
- Báo cáo số tuyệt đối (bao nhiêu lần ngã, bao nhiêu giờ ADL) cạnh mọi tỷ lệ.

## Giới hạn

Dữ liệu là ngã mô phỏng ở người trưởng thành; kết quả không đủ để khẳng định hiệu quả với ngã thật ở người cao tuổi.
Hệ thống là proof of concept, không phải thiết bị y tế.

## Tài liệu tham khảo

- SAFER-Activities (2026): https://safer-activities.github.io/ · arXiv 2609.08038
- Ultralytics YOLO Pose: https://docs.ultralytics.com/tasks/pose/
- CTR-GCN (ICCV 2021): https://github.com/Uason-Chen/CTR-GCN
- USDRL (TPAMI 2025, phần mở rộng tùy chọn): https://github.com/wengwanjiang/FoundSkelModel
