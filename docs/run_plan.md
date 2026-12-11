# Kế hoạch chạy để hoàn thành đồ án

12 tuần làm việc + 2 tuần dự phòng, khớp với bản đề xuất rút gọn. Mỗi tuần có: việc cần làm, lệnh chạy,
kết quả phải có trước khi sang tuần sau. Các "cổng" là điểm quyết định: nếu không đạt, đi theo phương án dự phòng
ngay, không kéo dài.

Quy ước: lệnh chạy từ thư mục gốc của repo; `DS=safer`, `OOD=imvia` (thay nếu dùng dataset dự phòng).

---

## Tuần 0 (trước khi bắt đầu, 1 buổi): môi trường

```bash
pip install -r requirements.txt
pytest -q                       # 13 test qua
bash scripts/smoke_test.sh      # toàn bộ pipeline chạy trên dữ liệu tổng hợp
```

- [ ] Smoke test chạy xong, có `results_smoke/summary.md`.
- [ ] Đọc `docs/logic.md` một lượt, đối chiếu với code.
- [ ] Tạo repo Git (riêng tư), commit bản gốc.

## Tuần 1–2: dữ liệu và bộ đánh giá

Mục tiêu: có dữ liệu chuẩn hóa, split theo người, nhãn đã ánh xạ.

```bash
# sau khi viết adapter hoặc annotations.csv (docs/data.md)
python scripts/build_manifest.py --dataset safer --adapter csv --root /data/SAFER
python scripts/build_manifest.py --dataset imvia --adapter csv --root /data/ImViA
python scripts/make_splits.py --dataset safer             # hoặc --official <file>
python scripts/make_splits.py --dataset imvia --all-test
python scripts/inspect_data.py --dataset safer
```

- [ ] `docs/data_audit.md`: phiên bản dataset, ngày tải, số video / người / giờ / lần ngã cho mỗi split, góc camera dùng để chọn ngưỡng/báo cáo (`EVAL_CAM`) và lý do.
- [ ] `docs/label_mapping.md` + `configs/label_map.yaml` đã chốt (lớp nào ngã, lớp nào bỏ qua).
- [ ] Ghi lại giấy phép của từng dataset.

**Cổng 1 (cuối tuần 2):** chưa tải được SAFER hoặc nhãn không dùng được → chuyển sang UP-Fall làm dữ liệu chính,
sửa `data.train_dataset` trong `configs/base.yaml`, cập nhật đề xuất. Không tải được ImViA → dùng URFD.

## Tuần 3–4: pose và baseline luật

```bash
python scripts/extract_pose.py --dataset safer --camera <cam> --limit 3    # đo tốc độ, ước lượng tổng thời gian
python scripts/extract_pose.py --dataset safer --camera <cam>
python scripts/extract_pose.py --dataset imvia
python scripts/inspect_data.py --dataset safer                             # xem pose_missing_mean

python scripts/tune_rule.py --config configs/rule.yaml --name e1_rule
python scripts/predict.py  --run runs/e1_rule --dataset safer --split val
python scripts/evaluate.py --run runs/e1_rule --dataset safer --split val --select
```

- [ ] Cache pose cho toàn bộ SAFER (mọi góc camera) và tập ngoài miền.
- [ ] Mở 3–5 video, vẽ skeleton lên frame (có thể dùng `demo_webcam.py --source <video>` với một run bất kỳ) để kiểm tra pose hợp lý, chọn người đúng.
- [ ] Kết quả baseline luật trên val: recall, FA/h, đường recall–FA/h.

Nếu trích pose quá chậm: chạy trên Colab/Kaggle GPU, hoặc giảm số người trong train (ghi rõ trong báo cáo).

## Tuần 5–6: Causal TCN

```bash
python scripts/train.py --config configs/tcn.yaml --name e1_tcn_s0
python scripts/predict.py  --run runs/e1_tcn_s0 --dataset safer --split val
python scripts/evaluate.py --run runs/e1_tcn_s0 --dataset safer --split val --select
```

- [ ] Đường loss và PR-AUC val (`runs/e1_tcn_s0/train_log.csv`) hội tụ hợp lý; không overfit ngay từ epoch đầu.
- [ ] Phân tích lỗi trên val: liệt kê 10 cảnh báo giả và 5 lần bỏ sót, xem hành động gì (ngồi nhanh? nằm xuống? mất pose?).
- [ ] Nếu cần, chỉnh `window`, `neg_ratio`, `lr` **chỉ dựa trên val**. Ghi mọi thay đổi vào `docs/experiment_log.md`.

Chưa chạy test ở giai đoạn này.

## Tuần 7–8: GCN và E1, E2

```bash
EVAL_CAM=d04 bash scripts/run_experiments.sh e1     # luật + TCN + GCN, chọn ngưỡng trên val, test cùng miền
EVAL_CAM=d04 bash scripts/run_experiments.sh e2     # ngoài miền với ngưỡng đã khóa
```

Thí nghiệm phụ nên có: TCN train trên một góc (`build_manifest.py --camera d04` vào dataset riêng) so với
train trên mọi góc, cùng đánh giá trên d04 và tập tại nhà, để chứng minh lợi ích của nhiều góc.

- [ ] Bảng E1 (cùng miền) và E2 (ngoài miền) trong `results/summary.md`.
- [ ] So sánh độ giảm recall và độ tăng FA/h khi sang ImViA cho từng mô hình.

**Cổng 2:** GCN không train được ổn định sau 1 tuần → báo cáo E1 với luật + TCN, ghi lý do. Không để GCN chặn tiến độ.

## Tuần 9–10: E3 (ablation) và phân tích

```bash
bash scripts/run_experiments.sh e3
python scripts/summarize.py --group-seeds
```

- [ ] Bảng 2×2: có/không đặc trưng toàn thân × có/không hậu xử lý; mỗi ô có recall, FA/h, độ trễ trung vị.
- [ ] Hình đường recall–FA/h của các mô hình chính (ghép từ `curve_*.csv`).
- [ ] Phân tích lỗi theo loại hoạt động: cảnh báo giả rơi vào nhãn gốc nào (dùng `preds/*.npz` + `segments.csv`).

**Cổng 3 (cuối tuần 10):** nếu E1–E3 xong, có thể làm E5 (USDRL) ở tuần 13–14; nếu chưa xong, bỏ E5.

## Tuần 11–12: demo và báo cáo

```bash
python scripts/demo_webcam.py --run runs/e1_tcn_s0                    # webcam
python scripts/demo_webcam.py --run runs/e1_tcn_s0 --source test.mp4 --save demo_out.mp4
```

- [ ] Ghi cấu hình máy (CPU/GPU, RAM), FPS toàn pipeline đo trong demo.
- [ ] Thử các tình huống ADL: ngồi nhanh xuống ghế, cúi nhặt đồ, nằm xuống sofa, ra khỏi khung hình. Ghi số cảnh báo giả.
  Nếu mô phỏng ngã: chỉ người trẻ khỏe, có đệm, có người giám sát.
- [ ] Quay video demo 1–2 phút.
- [ ] Viết báo cáo và slide (dàn ý bên dưới).

## Tuần 13–14: dự phòng

- Chạy thêm seed: `SEEDS="0 1 2" bash scripts/run_experiments.sh e1` rồi `summarize.py --group-seeds`.
- Hoặc E5 (USDRL) theo `docs/logic.md` mục 5.4.
- Hoặc sửa lỗi, bổ sung phân tích theo góp ý của giảng viên.

---

## Ghi chép trong suốt dự án

- `docs/experiment_log.md`: mỗi lần chạy một dòng — ngày, tên run, thay đổi gì, vì sao, kết quả val.
- Không xóa run cũ; đặt tên run có tiền tố thí nghiệm (`e1_`, `e3_`, `dev_`).
- Mỗi run tự lưu `config.yaml` đầy đủ, nên luôn tái lập được.

## Dàn ý báo cáo gợi ý

1. Giới thiệu: bài toán, vì sao đánh giá theo sự kiện trên video liên tục.
2. Liên quan: dataset ngã (SAFER-Activities, ImViA, URFD), mô hình skeleton (TCN, ST-GCN/CTR-GCN).
3. Phương pháp: pipeline (hình trong README), đặc trưng, ba mô hình (sơ đồ kiến trúc + shape tensor), hậu xử lý.
4. Thiết lập thí nghiệm: split theo người, chọn ngưỡng trên val, giao thức ghép sự kiện, chỉ số.
5. Kết quả: bảng E1, E2, E3; đường recall–FA/h; độ trễ; FPS demo.
6. Phân tích lỗi: loại hoạt động gây cảnh báo giả, trường hợp bỏ sót, ảnh hưởng mất pose.
7. Giới hạn và đạo đức: ngã mô phỏng, người trẻ, quyền riêng tư, không phải thiết bị y tế.
8. Kết luận và hướng phát triển (USDRL, nhiều camera, IMU).

Phụ lục: test tính nhân quả, cấu hình đầy đủ, hướng dẫn tái lập (README).

## Checklist nộp bài

- [ ] `pytest -q` qua; `bash scripts/smoke_test.sh` chạy được trên máy sạch.
- [ ] README cập nhật đúng cách tải dữ liệu và lệnh tái lập.
- [ ] `results/summary.md` khớp số liệu trong báo cáo.
- [ ] Không commit dữ liệu gốc hay video có mặt người.
- [ ] Video demo + slide.
