# Logic của hệ thống

Tài liệu này giải thích *tại sao* và *làm thế nào* cho từng bước, kèm file code tương ứng.
Đọc theo thứ tự dữ liệu đi qua pipeline.

```
                ┌──────────── OFFLINE (train / đánh giá) ────────────┐
nhãn gốc ─► adapters ─► videos.csv + segments.csv ─► label_map ─► nhãn frame / sự kiện
video    ─► pose.py (YOLO, resample 15 FPS) ─► data/pose/*.npz
                                   │
                                   ▼
            features.py: forward-fill ─► đặc trưng khớp (17×3) + toàn thân (6)
                                   │
                ┌──────────────────┴──────────────────┐
                ▼                                     ▼
   dataset.py: cửa sổ train               inference.py: cửa sổ trượt mỗi 0,2 s
   (cân bằng lớp, augmentation)                      │
                │                                    ▼
          train.py ─► best.pt ───────────► p(ngã) theo thời gian
                                                     │
                                  postprocess.py: k-of-n + cooldown
                                                     │
                                  events.py: ghép sự kiện ─► recall, FA/h, độ trễ
```

Demo (`scripts/demo_webcam.py`) dùng **đúng các hàm này** theo chế độ trực tuyến: `OnlineForwardFill`,
`compute_features`, `Predictor`, `OnlineAlerter`. Vì vậy kết quả offline phản ánh hành vi của demo.

---

## 1. Dữ liệu và nhãn

**File:** `src/falldet/data/io.py`, `labels.py`, `adapters.py`

Mọi dataset được đổi về một định dạng chung (`docs/data.md`): mỗi video một dòng trong `videos.csv`,
mỗi đoạn nhãn một dòng trong `segments.csv` (`video_id, start_s, end_s, label`).

`configs/label_map.yaml` gộp nhãn gốc thành 3 giá trị:

| Giá trị | Ý nghĩa | Dùng khi train | Dùng khi đánh giá |
| --- | --- | --- | --- |
| 1 ngã | Chuyển động ngã | Cửa sổ dương | Mỗi đoạn ngã (sau gộp) là một sự kiện |
| 0 ADL | Mọi hoạt động khác | Cửa sổ âm | Cảnh báo ở đây là cảnh báo giả; thời gian ở đây tính vào giờ ADL |
| -1 bỏ qua | Ví dụ nằm sau ngã, xe lăn | Bị loại | Cảnh báo ở đây không tính; thời gian không tính vào giờ ADL |

Tại sao cần "bỏ qua": khoảng nằm bất động sau ngã không phải ADL bình thường. Nếu tính là ADL,
mô hình bị phạt vì báo ngã khi người còn nằm sau ngã, điều này không hợp lý.

Hai đoạn ngã cách nhau ≤ `merge_gap_s` (0,5 giây) được gộp thành một sự kiện, tránh việc một lần ngã
bị nhãn thành hai đoạn liền nhau làm tăng số sự kiện.

## 2. Chia dữ liệu

**File:** `scripts/make_splits.py`

- Chia **theo người** (`subject_id`), không theo video hay cửa sổ. Cùng một người xuất hiện ở cả train và test
  sẽ làm kết quả cao giả tạo, vì mô hình học được dáng người cụ thể.
- **Train trên mọi góc camera** của SAFER (8 góc, d01–d08). Không rò rỉ vì chia theo người: mọi góc của một
  người nằm cùng một split, nên không có lần ngã nào vừa ở train (góc A) vừa ở test (góc B). Lợi ích: mô hình
  thấy nhiều góc nhìn, nên kỳ vọng tổng quát tốt hơn sang góc lạ (tập tại nhà, webcam demo).
- **Báo cáo test chính trên một góc cố định** (`--camera`, ví dụ d04). 8 góc của cùng một lần ngã không phải
  8 sự kiện độc lập; tính trên mọi góc sẽ nhân số lần ngã và giờ ADL lên khoảng 8 lần và làm kết quả có vẻ chắc
  chắn hơn thực tế. Số liệu test trên mọi góc chỉ là số phụ (`camera=all`).
- **Chọn ngưỡng trên val với mọi góc.** Val một góc chỉ có ~0,6 giờ ADL (mỗi cảnh báo giả = ~1,6 FA/h), quá nhiễu
  để chọn ngưỡng theo ràng buộc FA/h <= 1. Val không dùng để báo cáo nên việc đếm lặp không gây hại.
- Lượng dữ liệu hữu ích tăng ít hơn 8 lần vì các góc tương quan mạnh; số người train không đổi.
- Script dừng với lỗi nếu một người nằm ở nhiều split.

## 3. Trích pose và resample

**File:** `src/falldet/pose.py`

- YOLO26n-Pose cho 17 khớp COCO, mỗi khớp `(x, y, confidence)`; tọa độ chia cho kích thước ảnh về [0, 1].
- **Chọn người chính:** frame đầu chọn box có `confidence × diện tích` lớn nhất; các frame sau chọn người có
  tâm hông gần vị trí cũ nhất. Đây là tracking tối giản, đủ cho phạm vi một người.
- **Resample nhân quả về 15 FPS:** tại mỗi mốc thời gian `k/15` giây, lấy frame đầu tiên có timestamp ≥ mốc.
  Không nội suy giữa hai frame, vì nội suy cần frame tương lai.
- Kết quả lưu ở `data/pose/<dataset>/<video_id>.npz` với `t, kpts (T,17,3), bbox (T,4), valid (T,), fps`.
  Train, test và demo đều dùng **cùng** bộ trích pose, nên không có lệch giữa pose lúc train và lúc chạy thật.

## 4. Đặc trưng

**File:** `src/falldet/features.py`

### 4.1 Forward-fill khớp thiếu (`OnlineForwardFill`)

Khớp có confidence < 0,05 hoặc frame không có người được thay bằng **vị trí quan sát gần nhất trong quá khứ**,
và confidence của nó đặt về 0 để mô hình biết đây là giá trị điền. Không nội suy bằng frame sau.

### 4.2 Đặc trưng khớp: `joints (T, 17, 3)`

```
hip    = trung điểm hông trái/phải
torso  = |trung điểm vai − hip|
scale  = max(torso, 0.25 × chiều cao bbox)        # tránh chia cho số rất nhỏ khi người nằm ngang
rel    = (xy − hip) / scale,  cắt về [−5, 5]
joints = [rel_x, rel_y, confidence]
```

Chuẩn hóa này làm đặc trưng không phụ thuộc vị trí và kích thước người trong ảnh.

### 4.3 Đặc trưng toàn thân: `glob (T, 6)`

| Tên | Công thức | Lý do |
| --- | --- | --- |
| `hip_x`, `hip_y` | Tâm hông theo tọa độ ảnh [0, 1] | Chuẩn hóa theo hông xóa mất vị trí tuyệt đối |
| `vx`, `vy` | `(hip[t] − hip[t−1]) × fps` | Ngã = hông hạ nhanh; sai phân lùi nên chỉ dùng quá khứ |
| `trunk_angle` | `atan2(|dx|, −dy) / π` của vector hông→vai | 0 đứng thẳng, 0,5 nằm ngang; không dấu nên không đổi khi lật ảnh |
| `log_aspect` | `log(rộng / cao)` của bbox | Bbox chuyển từ đứng sang ngang khi ngã |

Thí nghiệm E3 tắt nhóm này (`features.use_global=false`) để đo đóng góp của nó.

## 5. Mô hình

Mọi mô hình nhận cùng đầu vào: cửa sổ `W = 30` frame (2 giây) **kết thúc tại thời điểm hiện tại**, và
trả về một xác suất ngã cho frame cuối.

### 5.1 Baseline luật (`models/rule.py`)

```
score = min( max(vy trong 1 giây gần nhất) / th_vy ,  trunk_angle hiện tại / th_angle )
p     = score / (1 + score)          # p ≥ 0,5  <=>  cả hai điều kiện vượt ngưỡng
```

`th_vy`, `th_angle` chọn bằng grid search trên validation (`scripts/tune_rule.py`). Baseline này trả lời
câu hỏi hội đồng chắc chắn sẽ hỏi: "có cần deep learning không?".

### 5.2 Causal TCN (`models/tcn.py`) — mô hình chính

```
joints (B,30,17,3) ─flatten─► (B,30,51) ┐
glob   (B,30,6)  ───────────────────────┴─concat─► (B,30,57) ─transpose─► (B,57,30)
  ─► TCNBlock(d=1) ─► TCNBlock(d=2) ─► TCNBlock(d=4) ─► TCNBlock(d=8)       # 64 kênh
       mỗi block: [CausalConv1d(k=3,d) ─ BN ─ ReLU ─ Dropout] × 2  + residual
  ─► lấy bước thời gian cuối (B,64) ─► Linear ─► logit (B,)
```

- **Nhân quả:** `CausalConv1d` chỉ pad `(k−1)·d` phần tử bên trái, nên đầu ra tại bước t không dùng bước > t.
- **Receptive field:** `1 + 2·(k−1)·(1+2+4+8) = 61` frame, lớn hơn cửa sổ 30 frame, nên frame cuối nhìn thấy cả cửa sổ.
- Khoảng 100 nghìn tham số; train vài giây mỗi epoch trên CPU với dữ liệu nhỏ.

### 5.3 Causal ST-GCN (`models/gcn.py`) — đối chứng dạng graph

```
joints (B,30,17,3) ─► (B,3,30,17) ─► BN dữ liệu
  ─► STBlock(64) ─► STBlock(64) ─► STBlock(128)
       mỗi block: GraphConv(A + B) ─ BN ─ ReLU ─ TemporalConv(5×1, pad trái) ─ BN ─ +residual ─ ReLU
  ─► bước cuối, trung bình theo 17 khớp (B,128)
glob (B,30,6) ─flatten─► MLP ─► (B,64)
  ─► concat (B,192) ─► Linear ─► logit
```

- `A` là ma trận kề chuẩn hóa của đồ thị COCO-17 (có self-loop); `B` là ma trận học được, khởi tạo 0, cho phép
  mô hình học thêm liên kết giữa các khớp không nối trực tiếp (ý tưởng tinh chỉnh topology của AGCN/CTR-GCN).
- Muốn dùng **CTR-GCN gốc**: lấy `model/ctrgcn.py` từ repo tác giả, thay `Graph` NTU-25 bằng đồ thị COCO-17
  (danh sách `COCO_EDGES` trong `features.py`), thay temporal conv bằng bản pad trái, đổi đầu ra thành 1 logit
  tại bước cuối, rồi đăng ký trong `models/__init__.py`. Nếu không kịp, ST-GCN trong repo đủ làm đối chứng.

### 5.4 Mở rộng tùy chọn: USDRL (E5)

Chỉ làm khi E1–E4 xong trước tuần 10. USDRL được tiền huấn luyện chủ yếu trên skeleton 3D 25 khớp kiểu NTU,
nên trước khi viết code cần kiểm tra repo có checkpoint dùng được với COCO-17 2D không. Nếu có: bọc encoder
thành một `nn.Module` nhận `(B,30,17,3)`, thêm đầu dự đoán tuyến tính, so sánh frozen và fine-tune với cùng
kiến trúc khởi tạo ngẫu nhiên.

## 6. Huấn luyện

**File:** `scripts/train.py`, `src/falldet/data/dataset.py`

- **Cửa sổ:** trượt mỗi 3 frame trên từng video; nhãn = nhãn của **frame cuối** cửa sổ. Cửa sổ có frame cuối
  thuộc vùng "bỏ qua" bị loại. Đầu video được pad bằng cách lặp frame đầu.
- **Mất cân bằng lớp:** cửa sổ ngã chỉ chiếm khoảng 1–3%. Mỗi epoch giữ mọi cửa sổ ngã và lấy ngẫu nhiên tối đa
  `neg_ratio × số cửa sổ ngã` cửa sổ ADL (mỗi epoch một tập khác, nên vẫn dùng hết dữ liệu qua nhiều epoch).
  Loss là `BCEWithLogitsLoss` với `pos_weight = số ADL hiệu dụng / số ngã`.
- **Augmentation** (chỉ trên train): lật ngang có hoán đổi khớp trái/phải (và đổi `hip_x → 1 − hip_x`,
  `vx → −vx`), nhiễu Gaussian nhỏ lên tọa độ, đặt confidence = 0 cho một số khớp ngẫu nhiên. **Không** xoay ảnh,
  vì xoay làm mất hướng trọng lực, đúng thứ phân biệt nằm với ngã.
- **Tối ưu:** AdamW (lr 1e-3, weight decay 1e-4), cosine LR, gradient clipping 5, early stopping theo
  **PR-AUC cửa sổ** trên validation (PR-AUC phù hợp hơn accuracy khi lớp dương hiếm).

## 7. Suy luận trên video liên tục

**File:** `src/falldet/inference.py`, `scripts/predict.py`

Cứ 3 frame (0,2 giây) một lần cập nhật: lấy cửa sổ 30 frame kết thúc tại frame hiện tại, tính `p(ngã)`.
Kết quả mỗi video lưu `t, prob, label, conf, duration` vào `runs/<run>/preds/<dataset>_<split>/`.
Đánh giá (bước 8–9) chỉ đọc các file này, nên có thể đổi tham số hậu xử lý mà không chạy lại mô hình.

## 8. Hậu xử lý cảnh báo

**File:** `src/falldet/postprocess.py`

```
mỗi lần cập nhật: hist.append(p ≥ threshold)            # hist giữ n giá trị gần nhất
nếu đang trong cooldown: không báo
nếu sum(hist) ≥ k:       báo, bắt đầu cooldown
```

- `k = 3, n = 5`: cần 3 trong 5 lần cập nhật gần nhất (≈ 1 giây) vượt ngưỡng → lọc các đỉnh lẻ.
- `cooldown = 10 s`: một lần ngã chỉ sinh một cảnh báo.
- Đánh đổi: `k` lớn thì ít cảnh báo giả hơn nhưng độ trễ tăng. E3 so sánh với `k = n = 1, cooldown = 0`.

## 9. Đánh giá theo sự kiện

**File:** `src/falldet/events.py`, `src/falldet/evaluation.py`, `scripts/evaluate.py`

Với mỗi lần ngã `[s, e]`, cửa sổ hợp lệ là `[s, e + 2 giây]`. Duyệt cảnh báo theo thời gian:

| Trường hợp | Tính là |
| --- | --- |
| Cảnh báo đầu tiên trong cửa sổ của lần ngã chưa ghép | TP; độ trễ = thời điểm cảnh báo − s |
| Cảnh báo tiếp theo trong cửa sổ của lần ngã đã ghép | Duplicate (báo riêng, không tính FA) |
| Cảnh báo trong vùng "bỏ qua" | Bỏ qua |
| Còn lại | Cảnh báo giả (FA) |

```
event recall = TP / số lần ngã
FA/h         = số FA / số giờ ADL          (giờ ADL = thời lượng − cửa sổ ngã − vùng bỏ qua)
precision    = TP / (TP + FA)
độ trễ       = trung vị và P95 trên các lần ngã được phát hiện
```

**Chọn ngưỡng (chống rò rỉ):** quét ngưỡng 0,05 → 0,95 trên **validation**; chọn ngưỡng có recall cao nhất
trong số các ngưỡng có FA/h ≤ `eval.max_fa_per_hour` (mặc định 1); nếu không ngưỡng nào đạt thì chọn F1 cao nhất.
Ngưỡng được lưu vào `threshold.json`. Test cùng miền và ngoài miền **đọc lại** file này, không chọn lại.

Ngoài ra `evaluate.py` lưu toàn bộ đường recall–FA/h (`curve_*.csv/png`) và PR-AUC/F1 theo cửa sổ.

**Lưu ý thống kê:** tập ngoài miền nhỏ thì tỷ lệ dao động lớn (30 lần ngã: mỗi lần bỏ sót = −3,3% recall).
Luôn báo cáo số tuyệt đối. Với FA/h: nếu quan sát 0 cảnh báo giả trong H giờ, cận trên 95% xấp xỉ 3/H mỗi giờ.

## 10. Demo trực tuyến

**File:** `scripts/demo_webcam.py`

1. Đọc frame, lấy mẫu về 15 FPS theo thời gian thực.
2. YOLO-Pose → `OnlineForwardFill.step` → bộ đệm 31 frame.
3. Mỗi 3 mẫu: `compute_features` trên bộ đệm → cửa sổ 30 frame cuối → `p(ngã)` → `OnlineAlerter.update`.
4. Trạng thái: **bình thường**, **cảnh báo ngã** (trong thời gian cooldown), **quan sát kém** (mất người hoặc
   confidence trung bình < 0,3 liên tục quá 2 giây; hệ thống không mặc định là "bình thường" khi không thấy gì).
5. Hiển thị skeleton, xác suất, trạng thái và FPS toàn pipeline; ghi cảnh báo vào CSV. Không lưu video RGB
   trừ khi dùng `--save`.

## 11. Kiểm chứng tính đúng

`pytest -q` chạy 13 test, trong đó quan trọng nhất là `tests/test_causality.py`: thay đổi toàn bộ dữ liệu sau
thời điểm t và kiểm tra rằng đặc trưng và dự đoán tại mọi thời điểm ≤ t không đổi, cho cả luật, TCN và GCN.
Có thể đưa test này vào báo cáo như bằng chứng hệ thống không dùng thông tin tương lai.
