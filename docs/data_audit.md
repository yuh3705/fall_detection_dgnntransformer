# Data audit

Ghi lại chính xác dữ liệu đã dùng để mọi số liệu trong báo cáo truy ngược được.

## 1. Nguồn và phiên bản

| Mục | Giá trị |
| --- | --- |
| Dataset chính | SAFER-Activities, phần không xe lăn (`normal`), Hugging Face `SAFER-Activities/SAFER-Activities` |
| Commit Hugging Face | `5361b20152e822509aadc74d6151240c690197ba` |
| Ngày tải | 08/11/2026 (`scripts/download_safer.py`, chỉ phần nhẹ: CSV nhãn, split, pose có sẵn) |
| Pose | `pose_bboxes/3d_keypoints_pickle_ntu_format.zip`: `aic_normal_dataset_with_3d.pkl` (lab), `aic_normal_test_set_with_split_3d.pkl` (tại nhà); dùng phần 2D COCO-17 |
| Giấy phép | CC BY-NC-SA 4.0: chỉ dùng phi thương mại, không phân phối lại dữ liệu/video |
| Tập ngoài miền | Tập quay tại nhà của chính SAFER (`SAFER-Activites-Test-Dataset`), thay cho ImViA |

Video gốc không cần cho thí nghiệm (pose lấy từ pickle). Chỉ tải vài video để kiểm tra bằng mắt:
`apr_25_2023_fall_p005/p007` các góc d04, d05, d07 và `day_normal_p05_cam3`.

## 2. Kiểm tra pose (08/11/2026)

- FPS gốc 25 (metadata video; nhãn theo frame trong pickle khớp CSV, lệch trung vị 0,5 frame trên 407 video).
  Resample nhân quả 25 → 15 FPS: frame cuối có timestamp ≤ mốc, không nội suy.
- Tọa độ trên ảnh 1920×1080 kể cả khi video lab là 3072×2048; vẽ skeleton chồng lên video khớp đúng, thứ tự COCO-17.
- `bbox_format` của pickle lab ghi `xyxy` nhưng dữ liệu thật là `xywh` → bộ chuyển tự suy từ keypoint
  (trước khi sửa chỉ 29% frame hợp lệ). Score NaN → 0, score > 1 → 1.
- Tỷ lệ frame có pose: lab trung vị 98,8% (99,6% trong đoạn ngã), tại nhà 92,6%.
  Chi tiết từng video: `data/pose/<dataset>/_convert_report.csv`.
- Các lần bỏ sót của TCN đều có pose hợp lệ ≥ 50% quanh lúc ngã (trung vị 100%) → bỏ sót không do mất pose.

## 3. Split (theo người)

Split chính thức `splits/non_wheelchair_subject_{train,test}.txt`; 15% số người của train tách làm val (seed cố định
trong adapter). Mọi góc camera của một người nằm cùng split.

| Tập | Video | Người | Giờ video | Đoạn ngã (mọi góc) | Lần ngã độc lập (≈) | Giờ ADL đánh giá |
| --- | --- | --- | --- | --- | --- | --- |
| train | 315 | 26 | 55,0 | 2237 | ~280 | – |
| val | 56 | 5 | 8,9 | 656 | ~82 | 4,88 (mọi góc) |
| test | 96 | 7 | 19,6 | 1072 | ~134 | 9,10 mọi góc / **1,14 trên d04** |
| tại nhà (ngoài miền) | 30 | 5 | 6,4 | 270 | 45 | 3,04 |

- val: p010, p011, p019, p024, p031
- test: p009, p013, p016, p018, p022, p027, p032
- tại nhà: home_p01 … home_p05, 6 góc (c02, c03, c05, c06, c07, c08), toàn bộ là test

"Giờ ADL đánh giá" = thời lượng trừ cửa sổ ngã, vùng bỏ qua (loạng choạng trước ngã, trạng thái sau ngã, phần không nhãn).
Đây là mẫu số của FA/h.

## 4. Góc camera

- 8 góc lab d01–d08 (d01–d03: 57 video, d04/d05/d07: 60, d06/d08: 58), đều là camera góc trần nhìn chéo xuống.
- **Train và chọn ngưỡng trên mọi góc.** Val một góc chỉ có ~0,6 giờ ADL: một cảnh báo giả đã là 1,6/h, ngưỡng quá nhiễu.
- **Kết quả test chính trên `EVAL_CAM=d04`**: mỗi lần ngã chỉ đếm một lần (mọi góc quay cùng một lần ngã → không độc lập).
  Chọn d04 vì có đủ 60 video (đủ mọi buổi quay); quyết định trước khi chạy test lần nào.
  Số trên mọi góc báo cáo kèm làm số phụ.
- Hạn chế: test d04 chỉ có 1,14 giờ ADL nên FA/h trên d04 có độ phân giải 0,88/h mỗi cảnh báo; luôn ghi số tuyệt đối.

## 5. Nhãn

- Ánh xạ: `configs/label_map.yaml`, lý do ở `docs/label_mapping.md`.
- CSV có dòng trống → coi là ngắt ngữ cảnh, bỏ đi.
- Nhãn được gán lại theo ngữ cảnh: `unstable` ngay trước `fall` → bỏ qua; nằm/ngồi sàn/cúi ngay sau `fall` → bỏ qua.
  `unstable` không dẫn tới ngã, nằm/ngồi sàn chủ động → ADL (nguồn cảnh báo giả khó).

## 6. Vấn đề đã biết

- Cột `fps` trong `data/processed/safer/videos.csv` đang là 0 (manifest tạo trước khi thêm `SAFER_FPS`). Không ảnh hưởng
  kết quả vì pose lấy từ pickle với FPS gốc cố định 25; chạy lại `build_manifest.py` sẽ sửa.
- Tập tại nhà có các lần ngã liên tiếp cách nhau < 10 s; cooldown 10 s che mất một phần (xem PROGRESS.md, E2).
