# Báo cáo sơ bộ: Phát hiện té ngã nhân quả từ chuỗi khung xương 2D

Ngày lập: 30/11/2026. Số liệu từ các lần chạy đến ngày 27/11/2026.

## 1. Tóm tắt

- **Bài toán:** từ video một camera, phát cảnh báo khi có người ngã, chỉ dùng thông tin hiện tại và quá khứ.
- **Cách làm:** YOLO-Pose lấy 17 khớp → đặc trưng → mạng TCN nhân quả → hậu xử lý thành cảnh báo.
- **Kết quả cơ sở (TCN, test cùng miền, góc d04):** recall 0,896 với 0,88 cảnh báo giả/giờ; luật thủ công chỉ đạt
  recall 0,201 ở cùng mức cảnh báo giả.
- **Cải tiến (chưng cất tri thức):** PR-AUC trên test d04 tăng 0,972 → 0,979; trên dữ liệu ngoài miền (quay tại nhà)
  tăng 0,551 → 0,658. Số tham số và cách suy luận không đổi.
- **Hạn chế lớn nhất:** sang môi trường mới, recall vẫn thấp (0,44 trên tập tại nhà).

## 2. Dữ liệu

| Tập | Vai trò | Nội dung | Nguồn pose |
| --- | --- | --- | --- |
| SAFER train | Huấn luyện | 315 video, 26 người, 8 góc camera | Có sẵn của SAFER (YOLOv8x + ViTPose-H) |
| SAFER val | Chọn ngưỡng, chọn tham số | 56 video, 5 người; 656 đoạn ngã; 4,88 giờ không ngã | như trên |
| SAFER test | Test cùng miền | 96 video, 7 người; mọi góc: 1072 đoạn ngã, 9,10 giờ; **góc d04: 134 lần ngã, 1,14 giờ** | như trên |
| SAFER tại nhà | Ngoài miền chính | 5 người × 6 góc; 270 đoạn ngã (45 lần ngã), 3,04 giờ | như trên |
| Le2i | Ngoài miền | 130 video, 99 lần ngã, 0,36 giờ không ngã | Tự trích bằng YOLO26n-Pose |
| URFD | Ngoài miền | 30 video ngã, 40 video không ngã (~5 phút) | Tự trích bằng YOLO26n-Pose |

- Chia train/val/test **theo người**: một người chỉ nằm trong một tập.
- Nhãn gồm ba nhóm: **ngã**; **bỏ qua** (loạng choạng ngay trước ngã, nằm/ngồi sàn/cúi ngay sau ngã, đoạn không nhãn
  hoặc quay hỏng); **sinh hoạt thường (ADL)** là mọi lớp còn lại, gồm cả chủ động nằm, ngồi sàn, cúi.
- Test chính dùng một góc (d04) để mỗi lần ngã chỉ đếm một lần.

## 3. Hệ thống và thuật toán

    Video ─► YOLO-Pose ─► 15 khung/s + điền khớp thiếu ─► đặc trưng ─► cửa sổ 2 s ─► TCN ─► 3-trong-5 + khóa 10 s ─► cảnh báo

### 3.1. Trích pose

- Demo, web app, Le2i, URFD dùng **YOLO26n-Pose** (ảnh vào 640, ngưỡng tin cậy 0,25), cho 17 khớp chuẩn COCO
  (x, y, độ tin cậy) và khung bao người. Huấn luyện dùng pose có sẵn của SAFER.
- Mỗi khung chỉ giữ **một người**: người có hông gần vị trí trước đó nhất; nếu chưa có thì người có
  (độ tin cậy × diện tích) lớn nhất.
- Chuỗi được đưa về 15 khung/s, không nội suy. Pose SAFER: lấy khung cuối không muộn hơn mốc thời gian. Pose tự trích
  từ file video: lấy khung đầu tiên không sớm hơn mốc (có thể muộn hơn mốc dưới một khung gốc, khoảng 40 ms).

### 3.2. Điền khớp thiếu

Khớp không thấy (độ tin cậy < 0,05) giữ **vị trí quan sát gần nhất trong quá khứ**, độ tin cậy đặt bằng 0. Cùng một
đoạn code dùng cho xử lý file và trực tuyến.

### 3.3. Đặc trưng (mỗi khung 57 giá trị)

| Nhóm | Số giá trị | Cách tính |
| --- | --- | --- |
| Khớp | 17 × 3 = 51 | (vị trí khớp − tâm hông) / tỷ lệ cơ thể, cắt trong [−5, 5]; kèm độ tin cậy. Tỷ lệ = max(chiều dài thân, 0,25 × chiều cao khung bao) |
| Toàn thân | 6 | tọa độ x, y của tâm hông; vận tốc x, y của hông (hiệu với khung trước); góc thân so với phương đứng; log(rộng/cao) khung bao |

### 3.4. Cửa sổ thời gian

Mô hình nhìn **30 khung gần nhất (2 giây)** và cập nhật mỗi **3 khung (0,2 giây)**. Đầu video chưa đủ 30 khung thì lặp
khung đầu. Đầu ra là xác suất ngã tại khung cuối của cửa sổ. Test tự động kiểm tra đầu ra không phụ thuộc khung tương lai.

### 3.5. Các mô hình

| Mô hình | Cấu trúc | Tham số | Vai trò |
| --- | --- | --- | --- |
| **TCN nhân quả** | 4 khối, mỗi khối 2 tích chập 1D (kernel 3, 64 kênh, giãn 1, 2, 4, 8) + BatchNorm, ReLU, dropout 0,2, nối tắt; đọc đầu ra ở bước cuối → 1 lớp tuyến tính | 102.273 | **Mô hình chính** |
| ST-GCN nhân quả | 3 khối (64, 64, 128 kênh): tích chập đồ thị trên 17 khớp (ma trận kề COCO + phần học được) + tích chập thời gian kernel 5; nhánh MLP cho 6 đặc trưng toàn thân | 158.218 | Đối chứng; thầy khi chưng cất |
| Luật thủ công | Điểm = min(vận tốc hạ hông lớn nhất trong 1 s / 0,3 ; (góc thân / 180°) / 0,4), đổi thành xác suất điểm/(1+điểm) | 0 | Mốc không học sâu; hai hằng số chọn trên val |

Tích chập chỉ đệm bên trái trục thời gian nên cả TCN và GCN đều nhân quả. TCN có vùng nhìn 61 khung, đủ phủ cửa sổ 30.

### 3.6. Huấn luyện

- Mẫu: cửa sổ trượt bước 3 khung; nhãn của cửa sổ là nhãn khung cuối; bỏ cửa sổ nhóm "bỏ qua".
- Train có 11.510 cửa sổ ngã và 493.785 cửa sổ ADL. Mỗi epoch lấy ngẫu nhiên 10 cửa sổ ADL cho 1 cửa sổ ngã (đổi
  tập ADL mỗi epoch), trọng số lớp ngã trong hàm mất mát BCE là 10.
- AdamW (lr 0,001, weight decay 0,0001), lịch cosine, cắt gradient 5, batch 256 (TCN) / 128 (GCN), tối đa 50 epoch,
  dừng sớm sau 8 epoch không tăng PR-AUC val.
- Tăng cường dữ liệu: lật ngang (50%), nhiễu tọa độ (độ lệch 0,01), bỏ ngẫu nhiên 5% khớp.
- Mỗi cấu hình chạy 3 seed (0, 1, 2), trên GPU RTX 4060 Laptop.

### 3.7. Hậu xử lý và chọn ngưỡng

- Cảnh báo khi **ít nhất 3 trong 5** lần cập nhật gần nhất vượt ngưỡng; sau đó khóa 10 giây.
- Ngưỡng chọn **trên val**: recall cao nhất với số cảnh báo giả ≤ 1/giờ. Nếu không ngưỡng nào đạt thì lấy ngưỡng có
  F1 theo sự kiện cao nhất. Ngưỡng được khóa trước khi chạy test.

### 3.8. Cách đánh giá

| Chỉ số | Ý nghĩa |
| --- | --- |
| Recall sự kiện | Tỷ lệ lần ngã có cảnh báo trong khoảng [bắt đầu ngã, kết thúc ngã + 2 s] |
| FA/h, số FA | Cảnh báo giả mỗi giờ sinh hoạt thường, và số tuyệt đối |
| Trễ trung vị | Thời gian từ lúc bắt đầu ngã đến cảnh báo |
| PR-AUC cửa sổ | Khả năng tách cửa sổ ngã và không ngã, **không phụ thuộc ngưỡng** |

## 4. Kết quả cơ sở (trước cải tiến)

Trung bình ± độ lệch chuẩn qua 3 seed (luật không có seed).

| Test d04 (134 lần ngã) | Recall | FA/h | Trễ trung vị | PR-AUC |
| --- | --- | --- | --- | --- |
| Luật | 0,201 | 0,88 | 1,02 s | 0,453 |
| **TCN** | **0,896 ± 0,020** | **0,88 ± 0,88** | 0,51 s | 0,972 |
| GCN | 0,893 ± 0,017 | 2,64 ± 2,64 | 0,42 s | 0,975 |

| Ngoài miền (ngưỡng giữ nguyên) | TCN: recall · FA/h hoặc số FA · PR-AUC | GCN: recall · FA/h hoặc số FA · PR-AUC |
| --- | --- | --- |
| Tại nhà | 0,415 · 9,10/h · 0,551 | 0,468 · 13,71/h · 0,542 |
| Le2i | 0,717 · 2,7 FA · 0,858 | 0,734 · 3,0 FA · 0,878 |
| URFD | 0,289 · 0,7 FA · 0,321 | 0,589 · 2,3 FA · 0,579 |

TCN được chọn làm mô hình chính vì ít cảnh báo giả hơn trên val và test d04, ổn định hơn giữa các seed và nhỏ hơn.
GCN tốt hơn trên URFD nhưng recall dao động 0,20–0,80 giữa các seed.

**Các thí nghiệm bổ trợ:**

| Thí nghiệm | Kết quả |
| --- | --- |
| Bỏ hậu xử lý | Cảnh báo giả trên val tăng khoảng 10 lần (0,68 → 7,17/h) |
| Bỏ 6 đặc trưng toàn thân | Trong miền kém hơn một chút (PR-AUC val 0,899 → 0,862); ngoài miền không khác rõ |
| Chỉ train một góc camera | Recall d04 như nhau, cảnh báo giả d04 tăng 0,88 → 5,86/h, tại nhà 9,1 → 48,9/h |
| Tăng cường "mất pose cả đoạn" | Không cải thiện, không dùng |
| Khóa 3 s thay 10 s | Recall tại nhà 0,415 → 0,536 (các lần ngã ở tập này quay sát nhau) |

## 5. Cải tiến: chưng cất tri thức từ ensemble vào một TCN

### 5.1. Vấn đề và ý tưởng

Mô hình đơn dao động mạnh giữa các seed, còn chạy nhiều mô hình cùng lúc thì tốn tính toán. Chưng cất tri thức cho
**một** mô hình "trò" học theo đầu ra của nhiều mô hình "thầy", nên lấy được một phần lợi ích của ensemble mà lúc suy
luận vẫn chỉ chạy một mạng.

    3 TCN + 3 GCN (đã train, cố định) ─► trung bình xác suất làm mềm q_T ─┐
    cửa sổ train ─► TCN trò ─► logit z ──────────────────────────────────┴─► hàm mất mát

    L = (1 − α) · BCE_có_trọng_số(z, y) + α · T² · BCE(z / T, q_T)
    q_T = trung bình qua 6 thầy của sigmoid(z_thầy / T)

- `y` là nhãn thật; `α` là trọng số phần học theo thầy; `T` là nhiệt độ làm mềm.
- `q_T` tính một lần trên cửa sổ train chưa tăng cường; thầy chỉ được train trên tập train.
- Chọn `α ∈ {0,5; 0,9}`, `T ∈ {1; 2}` bằng PR-AUC val (seed 0): được **α = 0,9; T = 2** (0,9153; ba ô còn lại
  0,9080–0,9125).
- Tiêu chí thành công được ghi ra **trước khi train** (mục 5.3).

Thầy được chọn trên val:

| Trên val | Recall | FA/h | PR-AUC |
| --- | --- | --- | --- |
| TCN đơn (trung bình 3 seed) | 0,734 | 0,68 | 0,899 |
| GCN đơn (trung bình 3 seed) | 0,765 | 1,71 | 0,909 |
| Ensemble 3 TCN | 0,773 | 0,82 | 0,909 |
| **Ensemble 3 TCN + 3 GCN (thầy)** | 0,776 | 0,61 | **0,925** |

Ensemble thầy chưa được đánh giá trên các tập test.

### 5.2. Kết quả trước và sau chưng cất (cùng cỡ mô hình, 102 nghìn tham số)

**PR-AUC cửa sổ:**

| Tập | Trước | Sau | Thay đổi |
| --- | --- | --- | --- |
| Val | 0,899 ± 0,007 | 0,915 ± 0,002 | +0,016 |
| Test d04 | 0,972 ± 0,002 | 0,979 ± 0,001 | +0,007 |
| Test mọi góc | 0,938 ± 0,005 | 0,950 ± 0,002 | +0,012 |
| **Tại nhà** | 0,551 ± 0,021 | **0,658 ± 0,011** | **+0,107** |
| Le2i | 0,858 ± 0,007 | 0,897 ± 0,007 | +0,039 |
| URFD | 0,321 ± 0,052 | 0,401 ± 0,034 | +0,080 |

**Theo sự kiện, ở ngưỡng đã khóa:**

| Tập | Recall trước → sau | Số FA trung bình trước → sau | FA/h trước → sau |
| --- | --- | --- | --- |
| Val | 0,734 ± 0,046 → 0,760 ± 0,016 | 3,3 → 2,3 | 0,68 → 0,48 |
| Test d04 | 0,896 ± 0,020 → 0,915 ± 0,019 | 1,0 → 1,0 | 0,88 → 0,88 |
| Test mọi góc | 0,860 ± 0,025 → 0,878 ± 0,009 | 13,0 → 10,3 | 1,43 → 1,14 |
| Tại nhà | 0,415 ± 0,055 → 0,437 ± 0,019 | 27,7 → 16,7 | 9,10 → 5,48 |
| Le2i | 0,717 ± 0,061 → 0,795 ± 0,056 | 2,7 → 2,3 | (ít giờ, không dùng) |
| URFD | 0,289 ± 0,051 → 0,400 ± 0,120 | **0,7 → 4,0** | (ít giờ, không dùng) |

**Từng seed (0 / 1 / 2):**

| Chỉ số | Trước | Sau |
| --- | --- | --- |
| Test d04: recall | 0,873 / 0,903 / 0,910 | 0,933 / 0,918 / 0,896 |
| Test d04: số FA | 0 / 1 / 2 | 2 / 0 / 1 |
| Tại nhà: PR-AUC | 0,548 / 0,574 / 0,531 | 0,645 / 0,667 / 0,660 |
| Tại nhà: recall | 0,352 / 0,437 / 0,456 | 0,448 / 0,448 / 0,415 |
| Tại nhà: số FA | 20 / 22 / 41 | 26 / 14 / 10 |
| URFD: số FA | 1 / 0 / 1 | 6 / 4 / 2 |

### 5.3. Đối chiếu tiêu chí

| Tiêu chí | Kết quả |
| --- | --- |
| Test d04: recall không thấp hơn quá 0,01 | Đạt (+0,019) |
| Test d04: PR-AUC không giảm | Đạt (+0,007) |
| Tại nhà: PR-AUC tăng ≥ 0,02, hoặc recall tăng ≥ 0,03 mà FA/h không tăng | Đạt ở nhánh PR-AUC (+0,107); nhánh recall không đạt (+0,022) |

### 5.4. Mô hình nhỏ: trước và sau chưng cất (32 kênh, 29.633 tham số ≈ 29%)

| Tập | PR-AUC trước → sau | Recall trước → sau | Số FA trước → sau |
| --- | --- | --- | --- |
| Val | 0,892 → 0,905 | 0,752 → 0,728 | 10,3 → 2,7 |
| Test d04 | 0,968 → 0,975 | 0,893 → 0,898 | 3,7 → 1,0 |
| Test mọi góc | 0,932 → 0,943 | 0,876 → 0,873 | 28,0 → 13,7 |
| Tại nhà | 0,532 → 0,576 | 0,452 → 0,399 | 66,3 → 28,0 |
| Le2i | 0,872 → 0,874 | 0,811 → 0,734 | 4,0 → 3,3 |
| URFD | 0,272 → 0,370 | 0,400 → 0,311 | 8,0 → 3,0 |

- Cột "trước" có seed 1 không đạt ràng buộc FA/h ≤ 1 trên val nên dùng ngưỡng theo F1 (thấp hơn). Vì vậy số theo sự
  kiện của hai cột không cùng kiểu điểm hoạt động; nên so bằng PR-AUC.
- Sau chưng cất, mô hình nhỏ có PR-AUC ngang mô hình gốc 102 nghìn tham số (val 0,905 so với 0,899; d04 0,975 so với
  0,972; tại nhà 0,576 so với 0,551); các phần hơn đều nhỏ.

### 5.5. Nhận xét

- Chưng cất tăng PR-AUC của TCN cùng cỡ trên mọi tập đã đo, rõ nhất ở tập tại nhà.
- Phần lớn chênh lệch recall và cảnh báo giả nhỏ cỡ dao động giữa các seed, **chưa kết luận được**.
- URFD: recall tăng nhưng cảnh báo giả cũng tăng; ngưỡng chọn trên val không giữ được mức cảnh báo giả ở tập này.
- Thu nhỏ TCN không làm cả hệ thống nhanh hơn đáng kể: trên CPU máy thử, pose tốn khoảng 45–59 ms mỗi khung, TCN
  khoảng 3 ms mỗi lần cập nhật (đo với mô hình gốc).

## 6. So sánh với một bài báo

Wang & Deng (2024), *Digital Health* 10, doi:10.1177/20552076241233690: 5 đặc trưng từ pose (rộng, cao, tỷ lệ khung
bao; độ cao trọng tâm; vận tốc của nó) và random forest 2 tầng. Bản tái hiện train và test trên cùng dữ liệu, cùng giao
thức với dự án.

| PR-AUC | Wang & Deng (tái hiện) | TCN trước chưng cất | TCN sau chưng cất |
| --- | --- | --- | --- |
| Test d04 | 0,714 | 0,972 | 0,979 |
| Tại nhà | 0,215 | 0,551 | 0,658 |
| Le2i | 0,360 | 0,858 | 0,897 |
| URFD | 0,100 | 0,321 | 0,401 |

Theo giao thức riêng của bài (chấm từng frame trên Le2i + URFD, cân bằng lớp, chia theo frame), bản tái hiện đạt
accuracy 85,4% so với 89,99% công bố. Bản tái hiện dùng 17 khớp COCO thay cho 33 khớp BlazePose, nên **không** kết luận
được về hệ thống gốc của tác giả.

## 7. Demo

- Web app chọn video hoặc camera, hiển thị skeleton, xác suất, cảnh báo.
- Mô hình mặc định hiện là TCN trước chưng cất (seed 0); chưa thử mô hình sau chưng cất trên web app.
- Đổi pose sang YOLO26n không làm thay đổi quyết định cảnh báo trên 3 video đã kiểm tra (2 video thuộc tập train,
  1 video không có ngã).

## 8. Hạn chế và việc còn lại

**Hạn chế**

- Ngã mô phỏng ở người trưởng thành; không phải thiết bị y tế.
- Khoảng cách miền lớn; mất pose khi ngã là nguyên nhân bỏ sót quan trọng trên Le2i.
- Test d04 chỉ 1,14 giờ không ngã (1 cảnh báo giả = 0,88/h); val chỉ 5 người, ngưỡng chọn dao động.
- Chưng cất: 3 seed dùng chung một bộ thầy; α, T chọn trên val nên số val hơi lạc quan; chưa tách được lợi ích đến từ
  việc trung bình nhiều mô hình hay từ việc có GCN trong thầy.

**Việc còn lại:** thử camera trực tiếp với các động tác dễ nhầm (ngồi phịch, cúi, nằm xuống); vẽ đường recall theo cảnh
báo giả; thử hiệu chỉnh xác suất cho dữ liệu ngoài miền; hoàn thiện báo cáo và slide.

## Phụ lục: nơi lưu và lệnh chạy lại

| Nội dung | Vị trí |
| --- | --- |
| Cấu hình | `configs/` (`tcn.yaml`, `gcn.yaml`, `distill.yaml`) |
| Mô hình, chỉ số từng lần chạy | `runs/` (`e1_*` cơ sở, `e6_*` chưng cất, `p1_wang_*` bài báo) |
| Bảng gộp | `results/summary.md` |
| Chi tiết cải tiến / bài báo | `docs/improvement_distill.md`, `docs/paper_wang2024.md` |

    bash scripts/run_experiments.sh e1     # luật, TCN, GCN
    bash scripts/run_experiments.sh e6     # chưng cất (cần e1 xong và đã có pose Le2i, URFD)
