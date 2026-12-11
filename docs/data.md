# Dữ liệu

## 1. Định dạng chuẩn

Mọi dataset phải được đổi về 3 file trong `data/processed/<dataset>/`. Code phía sau chỉ đọc định dạng này.

**videos.csv** — mỗi video (một góc camera) một dòng

| Cột | Ý nghĩa |
| --- | --- |
| `video_id` | Mã duy nhất, dùng làm tên file pose |
| `dataset` | Tên dataset |
| `subject_id` | Mã người thực hiện — **bắt buộc chính xác**, dùng để chia split |
| `session_id` | Mã buổi quay / trial (cùng một lần thực hiện nhìn từ nhiều camera thì cùng session) |
| `camera_id` | Mã góc camera |
| `video_path` | Đường dẫn file video hoặc thư mục ảnh |
| `fps` | FPS gốc (bắt buộc nếu là thư mục ảnh; 0 = đọc từ file video) |

**segments.csv** — mỗi đoạn nhãn một dòng

| Cột | Ý nghĩa |
| --- | --- |
| `video_id` | Khớp với videos.csv |
| `start_s`, `end_s` | Thời gian tính bằng giây từ đầu video |
| `label` | Nhãn gốc của dataset (giữ nguyên, ánh xạ sau bằng `configs/label_map.yaml`) |

**splits.csv** — `video_id, split` với `split ∈ {train, val, test}`; tạo bằng `scripts/make_splits.py`.

Nếu nhãn gốc theo frame, đổi sang giây bằng `frame / fps` và gộp các frame liên tiếp cùng nhãn thành một đoạn.

## 2. Hai cách tạo định dạng chuẩn

**Cách nhanh (khuyến nghị cho đồ án):** viết một script nhỏ (hoặc làm tay với dataset nhỏ) tạo
`<root>/annotations.csv` với các cột `video_path, subject_id, start_s, end_s, label`
(tùy chọn `session_id, camera_id, fps`), rồi chạy:

```bash
python scripts/build_manifest.py --dataset safer --adapter csv --root /data/SAFER
```

**Cách gọn hơn:** viết hàm `build_<tên>(root, dataset)` trong `src/falldet/data/adapters.py`, trả về hai
DataFrame `videos`, `segments`, rồi đăng ký vào `ADAPTERS`. Các khung `safer`, `imvia`, `urfd`, `upfall` đã có sẵn
nhưng chưa được điền, vì định dạng file nhãn phải kiểm tra trên bản tải về.

Sau khi chạy, script in danh sách nhãn gốc và số đoạn: dùng danh sách này để điền `configs/label_map.yaml`.

## 3. Checklist cho từng dataset

### SAFER-Activities (dữ liệu chính) — adapter đã viết xong

```bash
hf auth login
python scripts/download_safer.py                      # nhãn + split + pose có sẵn, chưa có video
python scripts/build_manifest.py --dataset safer --adapter safer --root data/raw_safer   # mọi góc camera
python scripts/inspect_safer_pose.py --root data/raw_safer   # xem cấu trúc pose có sẵn
python scripts/convert_safer_pose.py --dataset safer          # pose 2D có sẵn -> data/pose/safer/*.npz (~6-8 GB RAM)

python scripts/build_manifest.py --dataset safer_home --adapter safer_home --root data/raw_safer   # 30 video tại nhà
python scripts/convert_safer_pose.py --dataset safer_home --pickle aic_normal_test_set_with_split_3d.pkl
```

Pose có sẵn (đã kiểm tra 08/11/2026):
- **FPS gốc = 25**: metadata video và nhãn theo frame trong pickle khớp CSV (sai lệch trung vị 0,5 frame trên 407 video).
  Bộ chuyển resample nhân quả 25 -> 15 FPS (frame cuối cùng có timestamp <= mốc, không nội suy).
- Tọa độ tính trên ảnh 1920x1080 (kể cả khi video lab là 3072x2048); chuẩn hóa về [0, 1] nên vẽ lại đúng trên video gốc.
  Thứ tự khớp là COCO-17 (đã vẽ kiểm tra vai/hông trái-phải).
- **`bbox_format` trong pickle lab ghi `xyxy` nhưng dữ liệu là `xywh`**; bộ chuyển tự suy định dạng từ keypoint.
  Có vài score NaN và score > 1: đã thay bằng 0 / clip về [0, 1].
- Tỷ lệ frame có pose: lab trung vị 98,8% (99,6% trong đoạn ngã); tại nhà 92,6%. Báo cáo từng video:
  `data/pose/<dataset>/_convert_report.csv`.
- Số liệu (mọi góc; số lần ngã độc lập ~ chia 8 với lab, chia 6 với tại nhà):

  | Tập | Video | Người | Giờ | Đoạn ngã |
  | --- | --- | --- | --- | --- |
  | train | 315 | 26 | 55,0 | 2237 |
  | val | 56 | 5 | 8,9 | 656 |
  | test | 96 | 7 | 19,6 | 1072 |
  | tại nhà (test ngoài miền) | 30 | 5 | 6,4 | 270 (45 lần ngã x 6 góc) |

- Tên video `<kịch_bản>_pXXX_dYY.mp4`: `pXXX` = người, `dYY` = camera. Một CSV `<kịch_bản>_pXXX.csv` dùng chung cho mọi camera của buổi quay.
- Split: dùng `splits/non_wheelchair_subject_{train,test}.txt` (chính thức, theo người); adapter tách thêm 15% số người của train làm val.
- Giữ **mọi camera** để train (467 video: d01–d03 có 57, d04/d05/d07 có 60, d06/d08 có 58). Chọn ngưỡng và
  báo cáo trên một góc bằng `evaluate.py --camera <góc>` (xem `docs/logic.md` mục chia dữ liệu).
  `--camera` của `build_manifest.py` vẫn dùng được nếu muốn thử chỉ một góc.
- CSV thật có dòng trống (giữa file và phần đệm cuối file); adapter coi đó là chỗ ngắt ngữ cảnh rồi bỏ đi.
- Nhãn được gán lại theo ngữ cảnh rồi ánh xạ bằng `configs/label_map.yaml`; lý do ở `docs/label_mapping.md`.
- Phần xe lăn và `extracted_features/` không dùng.
- Tập quay tại nhà (ngoài miền): `--adapter safer_home` lấy tên 30 video từ pickle pose (không cần tải video).
  Tên `Day_02_P01_Camera_02` / `day_normal_p05_cam2` -> CSV `Day_02_P01.csv` / `day_normal_p05.csv`;
  người đặt mã `home_pXX`, camera `cXX`.
- Giấy phép CC BY-NC-SA 4.0: không phân phối lại dữ liệu, chỉ dùng phi thương mại.

### Le2i (ImViA) Fall Detection Dataset (test ngoài miền bổ sung) — adapter đã viết xong (15/11/2026)

Trang cũ imvia.u-bourgogne.fr đã 404; bản chính thức nay ở dat@UBFC
(https://search-data.ubfc.fr/imvia/FR-13002091000019-2024-04-09_Fall-Detection-Dataset.html,
doi:10.25666/DATAUBFC-2024-04-09), CC BY-NC-SA, tải tự do, `FallDataset.zip` 8,95 GB.

```bash
mkdir -p data/raw_le2i && cd data/raw_le2i
curl -L -C - -o FallDataset.zip "https://search-data.ubfc.fr/imvia/dl_data.php?file=101"
unzip FallDataset.zip && for s in Coffee_room_01 Coffee_room_02 Home_01 Home_02; do unzip $s.zip; done
cd ../..
python scripts/build_manifest.py --dataset le2i --adapter le2i --root data/raw_le2i
python scripts/extract_pose.py --dataset le2i
```

- 6 cảnh, nhưng chỉ 4 cảnh có nhãn (Coffee_room_01/02, Home_01/02): **130 video, 99 có ngã, 31 không ngã, 0,47 giờ**.
  Office và Lecture room không có file nhãn → không dùng (giống các bài báo khác).
- 320×240, 25 fps (Home_02: 24 fps, đọc từ file). `video (i).txt`: dòng 1/2 = frame bắt đầu/kết thúc ngã (1-based,
  `0,0` = không ngã), sau đó bbox theo frame (không dùng).
- Nhãn chỉ có ranh giới ngã: trước ngã → `adl`, ngã → `fall`, **sau ngã tới hết video → `post_fall_lying_down` (bỏ qua)**
  vì phần đó là nằm/đứng dậy chưa gán nhãn.
- Không có mã người → `subject_id` = mã video; `camera_id` = tên cảnh. Video tên `video (i).avi` → `le2i_<cảnh>_<i>`.
- Trung vị 5,9 s trước khi ngã (chỉ 5/99 dưới 2 s): ít bị vấn đề thiếu lịch sử hơn URFD. Vẫn ít giờ ADL → báo số clip ADL
  có cảnh báo giả bằng `scripts/analyze_clips.py`.

### URFD (test ngoài miền bổ sung) — adapter đã viết xong (15/11/2026)

Nguồn: http://fenix.ur.edu.pl/~mkepski/ds/uf.html (Kwolek & Kepski 2014), CC BY-NC-SA 4.0, tải tự do.

```bash
B=http://fenix.ur.edu.pl/~mkepski/ds/data; mkdir -p data/raw_urfd && cd data/raw_urfd
curl -O $B/urfall-cam0-falls.csv -O $B/urfall-cam0-adls.csv
for k in $(seq -w 1 30); do curl -O $B/fall-$k-cam0.mp4; done
for k in $(seq -w 1 40); do curl -O $B/adl-$k-cam0.mp4; done
cd ../..
python scripts/build_manifest.py --dataset urfd --adapter urfd --root data/raw_urfd   # tạo luôn rgb/*.avi
python scripts/extract_pose.py --dataset urfd                                         # ~5 phút trên CPU
```

- 70 chuỗi camera 0 (30 ngã, 40 ADL), 30 fps. `*-cam0.mp4` là 640×240 ghép **depth (trái) | RGB (phải)**: adapter cắt
  nửa RGB 320×240 sang `rgb/<seq>.avi` (FFV1, không nén thêm). Camera đặt ngang tầm ngực, nhìn ngang (khác SAFER đặt cao).
- Nhãn theo frame trong `urfall-cam0-{falls,adls}.csv` (cột 3): -1 không nằm, 0 đang ngã / đang nằm xuống, 1 nằm.
  Video ngã: -1 → `adl`, 0 → `fall` (luôn đúng 30 frame = 1 s), 1 → `post_fall_lying_down` (bỏ qua).
  Video ADL: 0 → `lie_down`, 1 → `lying_down` (chủ động nằm xuống sàn/giường: ADL khó, 16/40 clip).
  Frame đầu không có dòng nhãn → vùng bỏ qua.
- Không có mã người → `subject_id` = mã chuỗi; toàn bộ là test.
- **Clip rất ngắn** (1,8–13 s; tổng ~5 phút ADL): FA/h vô nghĩa, báo số clip ADL có cảnh báo giả. 25/30 clip ngã bắt đầu ngã
  khi chưa đủ 2 s lịch sử (cửa sổ mô hình) → `scripts/analyze_clips.py` báo thêm recall nhóm có ≥ 2 s trước ngã.
- Pose YOLO26n tự trích: mất pose trung bình 14,5% frame (người vào khung muộn, ra khỏi mép dưới khi ngã).

### UP-Fall (dự phòng cho dữ liệu chính, chỉ dùng nếu SAFER không khả dụng cuối tuần 2)

- [ ] Kiểm tra nhãn theo hoạt động và mã người; chia split theo người.

## 4. Trích pose

```bash
python scripts/extract_pose.py --dataset safer --camera cam1 --limit 3   # thử 3 video trước
python scripts/extract_pose.py --dataset safer --camera cam1             # toàn bộ (bỏ qua video đã có cache)
python scripts/inspect_data.py --dataset safer                           # kiểm tra tỷ lệ mất pose
```

Ước lượng thời gian trước khi chạy hết: đo số frame/giây ở lần thử 3 video, rồi tính
`tổng giờ × 3600 × 15 / (frame/s)`. Nếu quá lâu, giảm số người trong train hoặc chạy trên GPU (Colab/Kaggle).

## 5. Dữ liệu tổng hợp

`scripts/make_synthetic.py` sinh dataset `synth` và `synth_ood` trực tiếp dưới dạng pose (không có video).
Chỉ dùng để kiểm tra code; không dùng số liệu của nó trong báo cáo.
