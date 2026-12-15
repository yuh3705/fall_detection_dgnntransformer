# PROGRESS: Phát hiện té ngã nhân quả từ khung xương 2D

Cập nhật: 27/11/2026. File này ghi **đã làm gì, quyết định gì, kết quả ra sao, còn lại gì**.
Lệnh chạy chi tiết: `docs/run_plan.md`. Dữ liệu: `docs/data_audit.md`. Logic pipeline: `docs/logic.md`.

## 1. Tình trạng theo giai đoạn

| Giai đoạn | Trạng thái | Ghi chú |
| --- | --- | --- |
| Môi trường, smoke test | ✅ | `pytest -q`: 25 test qua (cả `.venv` và conda `torchenv`) |
| Dữ liệu SAFER + nhãn + split | ✅ | 467 video lab, 30 video tại nhà; split theo người; `docs/data_audit.md` |
| Pose | ✅ | Dùng pose có sẵn trong pickle của SAFER (không cần chạy YOLO trên video) |
| Baseline luật | ✅ | Lần 1 tune sai cách (xem mục 4); đã chạy lại 10/11 |
| E1: luật vs TCN vs GCN | ✅ | 3 seed, GPU |
| E2: ngoài miền (tại nhà) | ✅ | 3 seed, GPU; thêm phân tích cooldown |
| E2b: ngoài miền Le2i + URFD | ✅ | Pose YOLO tự trích; ngưỡng đã khóa; mục 3 E2b |
| E3: ablation đặc trưng toàn thân × hậu xử lý | ✅ | 3 seed, GPU |
| Phân tích lỗi | ✅ | `scripts/analyze_errors.py`, mục 5 |
| E4 (phụ): 1 góc vs nhiều góc | ✅ | 3 seed, GPU; mục 3 E4 |
| E5 (phụ): augment mất pose cả đoạn | ✅ | 3 seed, GPU; không cải thiện, không dùng; mục 3 E5 |
| Demo: tốc độ + kiểm tra nguồn pose | ✅ | Trên file video, mục 5b |
| Web app demo (video + camera) | ✅ | `scripts/webapp.py`, mục 5c |
| Demo webcam trực tiếp, ADL khó | ⬜ | Cần người thật trước camera; quy trình ở mục 5b |
| So sánh với bài báo (Wang & Deng 2024) | ✅ | TCN hơn ở mọi tập; `docs/paper_wang2024.md` |
| E6: chưng cất ensemble → TCN nhỏ | ✅ | 3 seed, GPU; đạt tiêu chí chốt trước; mục 3 E6, `docs/improvement_distill.md` |
| E7: DGNN + Transformer so với DGNN + LSTM | ✅ | 3 seed, GPU; không kết luận được (ngang nhau); `docs/improvement_dgnn_transformer.md` |
| E7 chạy lại 5 seed (RTX 3060) + TCN, ST-GCN, luật | ✅ | Vẫn không kết luận được; 3 seed đầu cho chênh lệch recall giả do lưới ngưỡng; `report/README.md` |
| Báo cáo, slide | ✅ | `report/` (Bao_cao_BTL_IT4653.pdf, Slide_bao_ve.pdf/.pptx, Kich_ban_bao_ve.md) |

Tất cả số liệu dưới đây: TCN/GCN train trên GPU (RTX 4060 Laptop, conda `torchenv`, torch 2.6.0+cu124), seed 0, 1, 2.
Các run cũ train trên CPU giữ ở `runs_cpu/` (không dùng trong báo cáo).

## 2. Quyết định đã chốt (và lý do)

1. **Dữ liệu ngoài miền chính = tập quay tại nhà của SAFER** (5 người × 6 góc, 45 lần ngã, 3,04 giờ ADL):
   có sẵn pose cùng định dạng, khác phòng, khác người, khác camera, đủ giờ ADL để tính FA/h.
   **Bổ sung (15/11/2026): Le2i và URFD** — khác hẳn nhóm tác giả, để trả lời câu hỏi "tập tại nhà vẫn là SAFER";
   clip ngắn nên chỉ báo recall, số FA, số clip ADL có FA (không báo FA/h).
2. **Dùng pose có sẵn của SAFER** thay vì tự trích YOLO26n-Pose: video lab 3072×2048 rất nặng, pose có sẵn đã kiểm tra kỹ.
   Demo trực tuyến vẫn dùng YOLO → có khác biệt nguồn pose giữa train và demo, phải ghi trong báo cáo.
3. **Học nhiều góc camera**: train trên cả 8 góc (gấp ~8 lần dữ liệu, đa dạng góc nhìn).
   - Chọn ngưỡng trên val **mọi góc** (4,88 giờ ADL; một góc chỉ 0,6 giờ → quá nhiễu).
   - **Kết quả test chính trên một góc `d04`** để mỗi lần ngã đếm một lần; mọi góc là số phụ.
4. **Tiêu chí chọn ngưỡng**: recall cao nhất với FA/h ≤ 1 trên val; lưới ngưỡng có thêm đuôi mịn 0,96–0,995
   vì FA/h thấp cần ngưỡng cao. Nếu không ngưỡng nào đạt → F1 sự kiện cao nhất (phải ghi rõ khi xảy ra).
5. **Hậu xử lý**: cảnh báo khi ≥ 3 trong 5 lần cập nhật (mỗi 0,2 s) vượt ngưỡng, khóa 10 s sau mỗi cảnh báo.
6. Nhãn `unstable` ngay trước ngã và trạng thái nằm/ngồi sàn sau ngã là **vùng bỏ qua**, không tính FA cũng không tính TP.
7. Báo cáo **trung bình ± độ lệch chuẩn qua 3 seed**, kèm số tuyệt đối từng seed (FA của test d04 rất ít, dễ nhiễu).

## 3. Kết quả (3 seed: trung bình ± độ lệch chuẩn; số trong ngoặc là từng seed 0/1/2)

### E1: test cùng miền: kết quả chính trên góc d04 (134 lần ngã, 1,14 giờ ADL)

| Mô hình | Recall | FA/h | Số FA | Trễ trung vị | PR-AUC cửa sổ |
| --- | --- | --- | --- | --- | --- |
| Luật (không có seed) | 0,201 (27/134) | 0,88 | 1 | 1,02 s | 0,453 |
| **TCN** | **0,896 ± 0,020** | **0,88 ± 0,88** | 0/1/2 | 0,51 s | 0,972 |
| GCN | 0,893 ± 0,017 | 2,64 ± 2,64 | 6/3/0 | **0,42 s** | **0,975** |

Số phụ: test mọi góc (1072 đoạn ngã, 9,10 giờ ADL):

| Mô hình | Recall | FA/h | Số FA |
| --- | --- | --- | --- |
| Luật | 0,104 | 1,32 | 12 |
| TCN | 0,860 ± 0,025 | 1,43 ± 0,72 | 6/14/19 |
| GCN | 0,885 ± 0,020 | 2,45 ± 1,71 | 37/24/6 |

Val (mọi góc, 656 đoạn ngã, 4,88 giờ ADL), nơi chọn ngưỡng:

| Mô hình | Recall | FA/h | Ngưỡng |
| --- | --- | --- | --- |
| Luật | 0,137 | 0,82 | 0,65 |
| TCN | 0,734 ± 0,046 | 0,68 ± 0,24 | 0,995/0,99/0,99 |
| GCN | 0,765 ± 0,065 | 1,71 ± 1,54 | 0,97 ⚠ / 0,97 / 0,995 |

⚠ GCN seed 0: trên val không ngưỡng nào đạt FA/h ≤ 1 → ngưỡng chọn theo F1 (17 FA trên val).

Luật (th_vy 0,3, th_angle 0,4, ngưỡng xác suất 0,65, chọn trên lưới 36 cặp): recall val cao nhất khi FA/h ≤ 1 chỉ 0,137.
Luật **thật sự yếu** ở mức FA/h thấp: cúi, ngồi phịch xuống cũng có hông hạ nhanh + thân nghiêng.
Bảng lưới: `runs/e1_rule/rule_search.csv`.

### E2: ngoài miền: tập tại nhà, ngưỡng đã khóa (270 đoạn ngã = 45 lần × 6 góc, 3,04 giờ ADL)

| Mô hình | Recall | FA/h | Số FA | PR-AUC cửa sổ |
| --- | --- | --- | --- | --- |
| Luật | 0,141 (38/270) | 6,58 | 20 | 0,205 |
| TCN | 0,415 ± 0,055 | 9,10 ± 3,81 | 20/22/41 | 0,551 |
| GCN | 0,468 ± 0,103 | 13,71 ± 11,68 | 77/42/6 | 0,542 |
| TCN không đặc trưng toàn thân | 0,443 ± 0,046 | 8,12 ± 3,33 | 13/31/30 | 0,584 |

**Ảnh hưởng của cooldown** (cùng ngưỡng đã khóa, chỉ đổi cooldown 10 s → 3 s, tag `cd3`):

| Mô hình | Recall tại nhà (cd 10 s → 3 s) | FA/h tại nhà (10 s → 3 s) | Test d04 thay đổi? |
| --- | --- | --- | --- |
| TCN | 0,415 → **0,536** | 9,10 → 10,31 | không (recall, FA giữ nguyên) |
| GCN | 0,468 → **0,620** | 13,71 → 15,35 | gần như không (GCN s0 +1 FA) |

Ở nhà các lần ngã được quay liên tiếp, cách nhau ~7 s, nên cooldown 10 s che mất lần ngã sau.
Khoảng **1/4 mức giảm recall ngoài miền là do giao thức đánh giá/cooldown**, không phải do mô hình.
Báo cáo E2 chính vẫn dùng cấu hình đã khóa (10 s); số `cd3` là phân tích bổ sung.

Khi sang môi trường mới: TCN recall giảm 0,90 → 0,42 (0,54 với cooldown 3 s), FA/h tăng ~10 lần.
GCN có recall cao hơn một chút nhưng FA/h dao động rất mạnh giữa các seed (6 → 77 FA): **không ổn định ngoài miền**.
Ngưỡng chọn rất cao (0,97–0,995) nên kết quả ngoài miền nhạy với ngưỡng: lệch một nấc lưới đổi recall/FA nhiều.

### E2b: ngoài miền bổ sung: Le2i và URFD (ngưỡng + hậu xử lý đã khóa, không chọn lại)

Hai dataset khác hẳn nhóm tác giả, phòng, camera; pose **tự trích bằng YOLO26n** (khác nguồn pose lúc train, xem mục 5b).
Cả hai là clip ngắn, ít giờ ADL → FA/h vô nghĩa; báo **số FA** và **số clip ADL có cảnh báo giả**.
Chi tiết dữ liệu: `docs/data.md`. Phân tích: `scripts/analyze_clips.py` → `results/clips_{le2i,urfd}.json`.

**Le2i** (4 cảnh có nhãn: 130 video, 99 lần ngã, 31 clip ADL, 0,36 giờ ADL; trung vị 5,9 s trước ngã):

| Mô hình | Recall | Số FA (seed 0/1/2) | Clip ADL có FA (/31) | Trễ trung vị | PR-AUC cửa sổ |
| --- | --- | --- | --- | --- | --- |
| Luật | 0,141 | 0 | 0 | 1,00 s | 0,748 |
| **TCN** | **0,717 ± 0,061** | **0/5/3** | **0/1/2** | 0,57 s | 0,858 |
| GCN | 0,734 ± 0,072 | 7/2/0 | 2/2/0 | 0,53 s | **0,878** |
| TCN không đặc trưng toàn thân | 0,747 ± 0,027 | 4/5/4 | 3/4/3 | 0,69 s | 0,838 |
| TCN train chỉ d04 (E4) | 0,731 ± 0,103 | 40/9/10 | 19/5/1 | 0,53 s | 0,791 |

**URFD** (camera 0: 30 lần ngã, 40 clip ADL, 16 clip có chủ động nằm xuống; ~5 phút ADL):

| Mô hình | Recall (30 clip ngã) | Recall nhóm ≥ 2 s trước ngã (15 = 5 × 3 seed) | Số FA (0/1/2) | Clip ADL có FA (/40) | PR-AUC |
| --- | --- | --- | --- | --- | --- |
| Luật | 0,067 | 1/5 | 2 | 2 | 0,250 |
| **TCN** | 0,289 ± 0,051 | **14/15** | **1/0/1** | **1/0/1** | 0,321 |
| GCN | 0,589 ± 0,337 (0,80/0,77/0,20) | 12/15 | 4/3/0 | 4/3/0 | 0,579 |
| TCN không đặc trưng toàn thân | 0,389 ± 0,038 | 14/15 | 2/0/2 | 2/0/2 | 0,311 |
| TCN train chỉ d04 (E4) | 0,467 ± 0,133 | 12/15 | 9/9/2 | 9/9/2 | 0,261 |

- **Le2i xác nhận kết luận chính**: TCN recall 0,72 với rất ít cảnh báo giả (0–5 FA, ≤ 2/31 clip ADL), luật chỉ 0,14.
  Le2i "dễ" hơn tập tại nhà SAFER (recall 0,42): một người, cú ngã rõ, ADL ngắn và đơn giản.
- **URFD bị chi phối bởi độ dài clip**: 25/30 clip bắt đầu ngã khi chưa đủ 2 s lịch sử (cửa sổ mô hình), phần thiếu được
  lặp frame đầu (trông như người đứng yên). Với 5 clip đủ lịch sử, TCN bắt được 14/15 (3 seed). Đây là hạn chế của
  giao thức clip cắt sẵn với mô hình nhân quả, không phải bằng chứng mô hình kém; báo cáo phải ghi cả hai số.
  ADL khó của URFD (chủ động nằm xuống sàn/giường) gần như không gây cảnh báo giả với TCN (0–1 clip).
- **Lợi ích train nhiều góc (E4) lặp lại trên cả hai dataset**: train chỉ d04 tăng FA ~7 lần (Le2i 19,7 vs 2,7 FA trung
  bình; URFD 6,7 vs 0,7), PR-AUC thấp hơn.
- **Đặc trưng toàn thân**: ngoài miền vẫn không giúp (Le2i recall 0,72 vs 0,75, FA 2,7 vs 4,3; URFD tương tự) — khớp E3.
- **GCN**: recall cao hơn ở seed có ngưỡng 0,97 nhưng dao động rất lớn giữa seed (URFD 0,20–0,80) → kết luận
  "TCN ổn định hơn" giữ nguyên.
- **Mất pose trong lúc ngã là nguyên nhân bỏ sót chính trên Le2i** (phát hiện khi xem `visualize_pose.py`, video
  `le2i_Home_01_5`: YOLO mất người từ 4,53 s tới hết video). Tỷ lệ frame có pose: 99% trong 2 s trước ngã, **78% trong lúc
  ngã**, 79% 2 s sau ngã. Recall TCN theo mức mất pose trong lúc ngã (seed 0 / seed 1):

  | Pose trong lúc ngã | Số lần ngã | Recall |
  | --- | --- | --- |
  | Đủ pose | 61 | 0,79 / 0,93 |
  | Mất 1–50% | 14 | 0,64 / 0,86 |
  | Mất > 50% | 24 | **0,33 / 0,33** |

  Theo cảnh: Coffee_room (pose 93–95% lúc ngã) recall 0,83–0,93; **Home_01/02 (pose chỉ ~50% lúc ngã) recall 0,43–0,57**.
  Nguyên nhân (xem frame): người nằm ngang, nhỏ trong ảnh 320×240, áo đỏ trùng thảm đỏ, bị bàn/ghế che. Thử YOLO26s/m-pose
  và imgsz 960 trên cùng frame: **không khắc phục được** (vẫn mất người lúc nằm). Mô hình train trên SAFER (pose có 98,8%
  frame) gần như chưa thấy cảnh "mất người giữa cú ngã" nên không học được tín hiệu này.

### E3: ablation TCN: đặc trưng toàn thân × hậu xử lý

Mỗi ô: recall / FA/h (số FA từng seed) / trễ trung vị. Ngưỡng chọn lại trên val cho từng ô (cùng tiêu chí).

| Test d04 | Có hậu xử lý (3-of-5, cooldown 10 s) | Không hậu xử lý ⚠ |
| --- | --- | --- |
| **Có đặc trưng toàn thân** | **0,896 ± 0,020 / 0,88 ± 0,88 (0/1/2) / 0,51 s** | 0,928 ± 0,026 / 4,98 ± 4,15 (4/2/11) / 0,16 s |
| **Không đặc trưng toàn thân** | 0,868 ± 0,011 / 1,46 ± 1,83 (0/1/4) / 0,58 s | 0,918 ± 0,013 / 14,35 ± 5,72 (23/16/10) / 0,18 s |

| Val | Có hậu xử lý | Không hậu xử lý ⚠ |
| --- | --- | --- |
| **Có đặc trưng toàn thân** | 0,734 ± 0,046 / 0,68 ± 0,24 · PR-AUC 0,899 | 0,820 ± 0,013 / 7,17 ± 1,98 |
| **Không đặc trưng toàn thân** | 0,717 ± 0,037 / 0,68 ± 0,24 · PR-AUC 0,862 | 0,825 ± 0,020 / 11,07 ± 4,64 |

⚠ Không hậu xử lý: cả 6 run đều không có ngưỡng nào đạt FA/h ≤ 1 trên val → ngưỡng chọn theo F1.

- **Hậu xử lý là yếu tố quyết định FA/h**: giảm cảnh báo giả ~10 lần trên val (7,17 → 0,68/h), đổi lại trễ thêm ~0,35 s.
- **Đặc trưng toàn thân giúp nhỏ nhưng nhất quán trong miền**: PR-AUC cửa sổ val 0,899 vs 0,862 (cả 3 seed),
  recall test d04 0,896 vs 0,868; không hậu xử lý thì giảm FA rõ (val 7,17 vs 11,07/h).
- **Ngoài miền đặc trưng toàn thân không giúp** (recall 0,415 vs 0,443, FA/h 9,10 vs 8,12, chênh lệch trong độ lệch chuẩn).
  Hợp lý vì các đặc trưng này gồm vị trí hông tuyệt đối trong ảnh, phụ thuộc cách đặt camera.
  (Kết luận "có lợi ngoài miền" của lần chạy 1 seed trên CPU **đã bị bác bỏ** khi chạy 3 seed.)

### E4 (phụ): TCN train một góc d04 vs mọi góc

`data.train_cameras=[d04]` (train và early stopping chỉ trên d04, ~1/8 dữ liệu); cùng split, cùng pose, cùng kiến trúc.
Run `e4_tcn_d04_s{0,1,2}`, log `runs/e4_single_cam.log`, lệnh `bash scripts/run_experiments.sh e4`.

**Giao thức chính** (giống E1: ngưỡng chọn trên val mọi góc → chỉ khác dữ liệu train):

| Tập | Train mọi góc (e1_tcn) | Train chỉ d04 (e4) |
| --- | --- | --- |
| Test d04: recall | 0,896 ± 0,020 | 0,898 ± 0,009 |
| Test d04: FA/h (số FA) | **0,88 ± 0,88 (0/1/2)** | 5,86 ± 2,68 (10/6/4) |
| Test d04: PR-AUC cửa sổ | **0,972** | 0,949 |
| Test mọi góc: recall / FA/h | 0,860 / **1,43** | 0,818 / 8,42 |
| Val mọi góc: recall / FA/h | 0,734 / 0,68 | 0,700 / 7,17 ⚠ |
| Tại nhà: recall / FA/h | 0,415 / **9,10** | 0,411 / 48,92 ± 25,0 (204/180/62 FA) |
| Tại nhà: PR-AUC cửa sổ | **0,551** | 0,302 |

⚠ Cả 3 seed train d04: không ngưỡng nào đạt FA/h ≤ 1 trên val mọi góc → ngưỡng theo F1 (0,9/0,99/0,99).

**Giao thức phụ** (tag `valcam`: ngưỡng chọn trên val **chỉ d04**, 0,61 giờ ADL, như khi thật sự chỉ có một camera; áp cho cả hai):

| Tập | Train mọi góc | Train chỉ d04 |
| --- | --- | --- |
| Test d04: recall / FA/h (số FA) | 0,908 / **3,52** (2/7/3) | 0,896 / 5,27 (6/8/4) |
| Tại nhà: recall / FA/h | **0,516** / **28,6** | 0,402 / 48,0 |

Ngưỡng chọn trên val một góc thấp hơn (0,95–0,98 thay vì 0,99–0,995) → FA/h test tăng mạnh với cả hai: xác nhận quyết định 3
(chọn ngưỡng trên val mọi góc).

- **Train nhiều góc không tăng recall trong miền** (0,896 vs 0,898) nhưng **giảm cảnh báo giả ~6–7 lần** ở cùng giao thức
  và tăng PR-AUC; tách lớp tốt hơn nên chạm được FA/h ≤ 1 trên val (train một góc thì không seed nào chạm được).
- **Ngoài miền lợi ích lớn nhất**: FA/h tại nhà 9,1 vs 48,9; PR-AUC 0,55 vs 0,30. Thấy nhiều góc nhìn giúp mô hình không bám
  vào hình dạng skeleton của một camera cụ thể.
- Hạn chế: nhánh d04 có ít dữ liệu hơn ~8 lần, nên thí nghiệm này đo **"thêm góc nhìn = thêm dữ liệu đa dạng"**, không tách
  được hiệu ứng "đa dạng góc" khỏi "nhiều dữ liệu hơn" (muốn tách phải train mọi góc với số cửa sổ bằng nhánh d04).

### E5 (phụ): TCN + augmentation mất pose cả đoạn (kết quả âm tính)

Mục đích: trên Le2i, pose YOLO mất 22% frame trong lúc ngã và recall giảm còn ~0,3 khi mất > 50% (mục E2b).
`augment.seq_drop=0.3`: 30% cửa sổ train (cả ngã lẫn ADL) bị xóa một đoạn 3–20 frame liên tiếp, 70% kéo đến hết cửa sổ.
Đoạn mất được tạo đúng như forward-fill tạo ra lúc suy luận (khớp đứng yên, conf 0, vận tốc 0; `tests/test_seq_drop.py`).
Mọi thứ khác giống E1 (train mọi góc, ngưỡng chọn trên val mọi góc). Run `e5_tcn_seqdrop_s{0,1,2}`, log `runs/e5_seqdrop.log`.

| Tập | e1_tcn | e5_tcn_seqdrop |
| --- | --- | --- |
| Test d04: recall / FA/h (số FA) | 0,896 / 0,88 (0/1/2) | 0,886 / 1,47 (3/0/2) |
| Test mọi góc: recall / FA/h | 0,860 / 1,43 | 0,860 / 1,79 |
| Tại nhà: recall / FA/h | 0,415 / 9,1 | 0,430 / 11,5 ± 9,9 |
| Le2i: recall (FA) | 0,717 (0/5/3) | 0,710 (3/3/1) |
| Le2i, mất > 50% pose lúc ngã (24 lần): số phát hiện | 8/8/5 (0,29) | 6/7/12 (0,35) |
| URFD: recall | **0,289** | 0,122 |

- Nhóm mục tiêu (mất pose nhiều) chỉ tăng ở seed 2; trung bình 0,29 → 0,35 với 24 lần ngã là trong mức nhiễu giữa các seed.
- URFD giảm rõ (số lần ngã có maxp ≥ ngưỡng: 10/13/15 → 7/7/9): mô hình bảo thủ hơn với clip ngắn.
- Giải thích khả dĩ: trên Le2i pose mất ngay đầu cú ngã, nên phần còn thấy chỉ là đầu pha hạ người; augmentation không tạo
  thêm thông tin, chỉ dạy mô hình bớt tin vào đoạn cuối cửa sổ.
- **Không dùng E5**; mô hình chính vẫn là `e1_tcn`. Mất pose khi ngã ghi là hạn chế (mục 6).

### E6: chưng cất ensemble (3 TCN + 3 GCN) vào một TCN

α = 0,9, T = 2 (chọn trên val, seed 0); tiêu chí thành công chốt trước. Chi tiết, số từng tập và giới hạn:
`docs/improvement_distill.md` mục 7. Log `runs/e6_distill.log`, lệnh `bash scripts/run_experiments.sh e6`.

| PR-AUC cửa sổ | e1_tcn (102K tham số) | e6_tcn_kd (cùng cỡ) | e6_tcn32_kd (30K) | e6_tcn32 (30K, không chưng cất) |
| --- | --- | --- | --- | --- |
| Val | 0,899 | **0,915** | 0,905 | 0,892 |
| Test d04 | 0,972 | **0,979** | 0,975 | 0,968 |
| Tại nhà | 0,551 | **0,658** | 0,576 | 0,532 |
| Le2i | 0,858 | **0,897** | 0,874 | 0,872 |
| URFD | 0,321 | **0,401** | 0,370 | 0,272 |

- **Đạt tiêu chí**: d04 không giảm (recall 0,896 → 0,915); PR-AUC tại nhà +0,107.
- Chênh lệch recall / FA theo sự kiện phần lớn trong mức dao động giữa seed. Trên URFD cảnh báo giả của bản chưng cất
  **tăng** (0,7 → 4,0).
- Mô hình 30K tham số ngang `e1_tcn`.
- Mọi số E1–E5 ở trên vẫn là của `e1_tcn`; demo và web app mặc định cũng vẫn dùng `e1_tcn_s0`.

### Kết luận

- Mô hình học sâu vượt xa luật thủ công: ở cùng FA/h ≈ 0,9 trên test d04, recall 0,90 so với 0,20.
- TCN và GCN ngang nhau về recall trong miền; **TCN ít cảnh báo giả hơn** (val 0,68 vs 1,71/h; test d04 0,88 vs 2,64/h)
  và ổn định hơn giữa các seed → **TCN là mô hình chính**. GCN phát hiện nhanh hơn ~0,1 s.
- Hậu xử lý k-of-n + cooldown là thành phần bắt buộc để đạt FA/h thấp.
- Train trên mọi góc camera giảm cảnh báo giả ~6 lần trong miền và ~5 lần ngoài miền so với chỉ một góc (recall như nhau).
- Khoảng cách miền là vấn đề lớn nhất: recall giảm còn ~0,4–0,5, FA/h tăng ~10 lần trên tập tại nhà; một phần do cooldown.
  Trên Le2i (dataset khác hoàn toàn, pose YOLO) TCN giữ recall 0,72 với rất ít cảnh báo giả.

## 4. Sự cố đã gặp và đã sửa

| Sự cố | Ảnh hưởng | Cách sửa |
| --- | --- | --- |
| Pickle lab ghi `bbox_format: xyxy` nhưng thực là `xywh` | Chỉ 29% frame có pose | Tự suy định dạng từ keypoint → 98,8% |
| Score NaN / > 1 trong pickle | Đặc trưng lỗi | `nan_to_num`, clip [0, 1] |
| CSV có dòng trống (pandas 3 giữ NaN) | Lỗi build manifest | Bỏ dòng trống, coi là ngắt ngữ cảnh |
| Chọn ngưỡng trên val chỉ d04 | Ngưỡng nhiễu (0,61 giờ ADL) | Chọn trên val mọi góc |
| Lưới ngưỡng dừng ở 0,95 | Không chạm được FA/h ≤ 1 | Thêm 0,96–0,995 |
| **Baseline luật tune ở xác suất cố định 0,5** rồi `evaluate.py` lại quét ngưỡng → chọn 0,8 | Recall luật chỉ 0,07, so sánh không công bằng | `tune_rule.py` quét toàn bộ ngưỡng cho từng cặp tham số; lưới rộng hơn → test d04 0,20. Run cũ: `runs_cpu/dev_rule_v1` |
| Windows: DataLoader worker sao chép toàn bộ dữ liệu | Chậm / hết RAM | `num_workers: 0` |
| `.venv` cài torch bản CPU (`2.15.0+cpu`) dù máy có RTX 4060 | GCN ~570 s/epoch | Train bằng conda `torchenv` (torch 2.6.0+cu124): GCN 41 s/epoch, TCN 13 s/epoch |
| Job dài bị ngắt khi máy ngủ / khởi động lại | Mất run đang train | `scripts/run_nosleep.ps1` (chặn ngủ trong lúc chạy); `run_experiments.sh` bỏ qua run đã có `best.pt` (`FORCE=1` để train lại). Run train dở phải xóa thư mục |
| **Máy sập (BSOD) 0x133 / 0x10E** | Mất GCN s2 lần 1 | Phân tích minidump: 0x133 có `vgk.sys` (Riot Vanguard) dày đặc trên stack mạng; 0x10E nằm ở `dxgmms2.sys` (quản lý bộ nhớ GPU); kèm lỗi PCIe WHEA từ GPU NVIDIA. Không do code. Tắt Vanguard khi train → chạy lại ổn |

## 5. Phân tích lỗi (TCN seed 0, ngưỡng 0,995)

Kết quả đầy đủ: `runs/e1_tcn_s0/errors_*/` (`false_alarms.csv`, `missed.csv`, `summary.txt`).

- **Val**: 2 cảnh báo giả (`walk`, `walk_abnormal`). 208 bỏ sót: trung vị xác suất cao nhất trong cửa sổ 0,989
  (sát ngưỡng 0,995), 34 lần < 0,5 (mô hình không nhận ra), pose hợp lệ ~100% → **không do mất pose**;
  phần lớn bỏ sót là "thấy nhưng chưa đủ chắc" do ngưỡng rất cao.
- **Tại nhà**: 20 cảnh báo giả, chủ yếu **`sitting_down` (8)**, `bend` (4), `walk` (4), nằm xuống (2): đúng các ADL "khó".
  175 bỏ sót; 81 lần xác suất đã vượt ngưỡng nhưng bị k-of-n/cooldown chặn (xem bảng cooldown ở E2).

## 5b. Demo: tốc độ và khoảng cách nguồn pose (12/11/2026)

Chạy `scripts/demo_webcam.py --no-show --trace` (TCN seed 0, ngưỡng 0,995) trên 3 video có sẵn, rồi
`scripts/compare_demo_pose.py` so với dự đoán từ pose SAFER trên **cùng video, cùng mô hình, cùng ngưỡng**.
Kết quả: `runs/demo/*.stats.json`, `*.compare.json`, `*.compare.png`.

**Tốc độ** (CPU Intel Raptor Lake, `.venv` torch CPU, YOLO26n-Pose imgsz 640; GPU chưa dùng vì `.venv` là torch CPU
và `torchenv` chưa có ultralytics):

| Video | Độ phân giải | Pose / mẫu | Mô hình / cập nhật | Tối đa mẫu/s (cần 15) | Hệ số thời gian thực |
| --- | --- | --- | --- | --- | --- |
| p005_d04 (lab) | 3072×2048 | 45,5 ms (p95 54,5) | 2,7 ms | 21,5 | 1,02 |
| p007_d04 (lab) | 3072×2048 | 58,5 ms (p95 80,2) | 3,5 ms | 16,7 | 0,81 |
| day_normal_p05_cam3 (nhà) | 1920×1080 | 59,1 ms (p95 72,6) | 3,8 ms | 16,5 | 0,98 |

- Nút thắt là pose (~95% thời gian); TCN chỉ ~3 ms. Đạt 15 mẫu/s trên CPU nhưng **sát giới hạn**; hệ số < 1 với video lab
  vì giải mã frame 3072×2048 tốn thêm 11–13 ms × 25 frame/s. Webcam 640×480 giải mã rẻ hơn nhiều.
- Muốn dư thời gian: chạy YOLO trên GPU (cài `ultralytics` vào `torchenv`, `--pose-device 0`) hoặc `pose.imgsz=480`.

**Nguồn pose** (pose SAFER YOLOv8x + ViTPose-H khi train vs YOLO26n trong demo):

| Video | Tương quan xác suất | Đồng ý vượt ngưỡng | Cảnh báo pose SAFER | Cảnh báo demo |
| --- | --- | --- | --- | --- |
| p005_d04 (7 lần ngã) | 0,87 | 98,4% | 1 TP, 0 FA | 1 TP, 0 FA (trễ hơn 0,2 s) |
| p007_d04 (8 lần ngã) | 0,97 | 98,3% | 8 TP, 0 FA | 8 TP, 0 FA (trễ hơn ~0,1 s) |
| nhà p05_cam3 (234 s ADL) | 0,20 * | 100% | 0 FA | 0 FA |

\* Video ADL: xác suất gần 0 suốt video nên tương quan thấp không có ý nghĩa; chênh lệch trung bình chỉ 0,05.

- **Đổi nguồn pose không làm thay đổi quyết định cảnh báo** trên các video này: cùng TP/FA, trễ hơn 0,1–0,2 s.
  YOLO26n phát hiện người ít nhất ngang pose SAFER (tỷ lệ frame có pose 100% / 91,6% so với 98,9% / 91,5%).
- p005: chỉ 1/7 lần ngã được báo với cả hai nguồn: xác suất lên ~0,99 nhưng không đủ 3/5 lần ≥ 0,995 (đúng hiện tượng
  "thấy nhưng chưa đủ chắc" ở mục 5).
- Hạn chế: 2 video lab thuộc **tập train** (chỉ có các video này trên máy), nên chỉ dùng để so nguồn pose, không phải
  số đo độ chính xác. Video tại nhà thuộc test nhưng không có lần ngã.

**Còn lại (cần người thật):** chạy webcam, thử ADL khó, ghi số cảnh báo giả.

```powershell
.\.venv\Scripts\python.exe scripts\demo_webcam.py --run runs\e1_tcn_s0 --trace runs\demo\webcam.csv
```

Trong cửa sổ demo, bấm phím số khi bắt đầu mỗi tình huống: `0` đi lại/đứng, `1` ngồi phịch xuống ghế, `2` cúi nhặt đồ,
`3` nằm xuống sofa, `4` ra khỏi khung hình, `5` ngã mô phỏng (có đệm), `6` khác; `q` thoát.
Mốc tình huống và cảnh báo (`FALL_ALERT <tình huống>`) ghi vào `runs/demo_alerts.csv`; thống kê tốc độ ở
`runs/demo/webcam.stats.json`. Gợi ý: mỗi tình huống ADL 5–10 lần, ghi số cảnh báo giả / số lần thử.

## 5c. Web app demo (20/11/2026)

`.\.venv\Scripts\python.exe scripts\webapp.py` → mở `http://127.0.0.1:8000` (thêm `--host 0.0.0.0` để xem từ máy khác trong LAN).
Chỉ dùng thư viện chuẩn (`http.server`, video truyền MJPEG); lõi xử lý ở `src/falldet/live.py`, cùng logic với `demo_webcam.py`.

- **Video**: chọn từ Le2i (130), URFD (70), SAFER có file trên máy, hoặc tải video lên (lưu ở `data/demo_videos/`);
  phát theo tốc độ thật 0,5×/1×/2×, tạm dừng, tua (bấm thanh tiến trình / biểu đồ, phím ← →; nạp lại 2 s lịch sử trước điểm tua
  nên dự đoán khớp lúc xem liên tục, sai khác ≤ 0,002). Video thuộc dataset hiện nhãn thật, đoạn ngã trên biểu đồ,
  và chấm từng cảnh báo (đúng / báo nhầm / vùng bỏ qua) và từng lần ngã (phát hiện sau x s / bỏ sót), dung sai 2 s như lúc đánh giá.
- **Camera**: dò camera 0–4 hoặc nhập URL rtsp/http (camera IP, app điện thoại); nút đánh dấu tình huống ADL như phím số
  của demo_webcam; mốc + cảnh báo ghi `runs/demo_alerts.csv` (UTF-8, cột cuối `web <nguồn>`).
- **Sửa lỗi (cả `demo_webcam.py`)**: nguồn chậm hơn 15 khung/s (một lần webcam chỉ đạt ~3,5 khung/s trong 220 s; nguyên nhân chưa rõ: camera hay máy chạy pin) trước đây bị coi là
  15 Hz → cửa sổ "2 s" thực ra ~8,5 s, vận tốc sai ~4 lần, xác suất không đủ 3/5 lần ≥ ngưỡng. Nay lặp pose cho mốc thiếu
  như resample offline; video 25 khung/s cho kết quả như cũ, video giả lập 5 khung/s vẫn cảnh báo (9,0 s so với 8,8 s).
  Giao diện cảnh báo khi camera < 12 khung/s và chỉ ra do camera (chờ khung lâu) hay do máy (YOLO chậm); hiện số lần vượt ngưỡng k/n, chấm đỏ các cập nhật ≥ ngưỡng.
- Camera: đọc + hiển thị chạy ở luồng riêng (`CameraReader`), YOLO lấy khung mới nhất ở 15 Hz → video mượt theo tốc độ
  camera (camera giả lập 25 khung/s: hiển thị 25 khung/s, cập nhật 0,2 s, cảnh báo 8,8 s như video file). Trước đó đọc và
  YOLO chung vòng lặp nên hình khựng mỗi lần YOLO chạy, chỉ thấy rõ khi có chuyển động.
- Chọn mô hình bất kỳ trong `runs/` (ngưỡng từ `threshold.json`); âm báo khi cảnh báo.
- Đã thử: Le2i Coffee_room_01_10 cảnh báo ở 8,8 s (ngã 8,4–9,5 s), pipeline ~1,0× thời gian thực trên CPU (pose ~33 ms);
  webcam 0 (640x480) chạy được.

## 6. Vấn đề đã biết / hạn chế

- Test d04 chỉ 1,14 giờ ADL: mỗi cảnh báo giả = 0,88/h → luôn ghi số tuyệt đối, và đối chiếu số mọi góc.
- Val chỉ 5 người → ngưỡng chọn dao động giữa các seed (0,97–0,995).
- Ngưỡng chọn rất cao (≥ 0,97): mô hình tự tin quá mức; có thể cân nhắc hiệu chỉnh xác suất (temperature scaling) nếu còn thời gian.
- Cột `fps` của `data/processed/safer/videos.csv` = 0 (không ảnh hưởng kết quả; chạy lại `build_manifest.py` khi rảnh).
- Pose train (pickle SAFER) khác pose demo (YOLO26n): đã kiểm tra trên 3 video (mục 5b), quyết định cảnh báo giống nhau;
  chưa kiểm tra trên webcam với góc nhìn ngang tầm người (khác camera SAFER đặt cao).
- Train dùng `torchenv` (GPU), trích pose/demo dùng `.venv` (có ultralytics, opencv); cùng code và dữ liệu.
- Dữ liệu là ngã mô phỏng ở người trưởng thành; không phải thiết bị y tế.
- Pose YOLO mất người trong lúc ngã (Le2i: 22% frame; cảnh Home ~50%) → bỏ sót; augmentation mất pose (E5) không khắc phục.

## 7. Việc tiếp theo (theo thứ tự ưu tiên)

1. Thử webcam trực tiếp với ADL khó (quy trình mục 5b), quay video demo 1–2 phút (`--save`).
2. Hình đường recall–FA/h ghép các mô hình (từ `runs/*/curve_*.csv`); viết báo cáo, slide.
3. (Tùy chọn) Bền vững với mất pose: augment xóa cả đoạn đã thử (E5), không cải thiện. Còn lại: cảnh báo phụ
   "mất người ngay sau khi hông hạ nhanh" (hậu xử lý, không train lại). Đánh giá lại trên Le2i (cảnh Home).
4. (Tùy chọn) Cài `ultralytics` vào `torchenv` để đo FPS với pose trên GPU.
5. (Tùy chọn) Hiệu chỉnh xác suất / hậu xử lý tốt hơn cho ngoài miền.

## 8. Lệnh tái lập

```powershell
# Dữ liệu và pose (.venv)
$env:PYTHONUTF8="1"
.\.venv\Scripts\python.exe scripts\build_manifest.py --dataset safer      --adapter safer      --root data\raw_safer
.\.venv\Scripts\python.exe scripts\build_manifest.py --dataset safer_home --adapter safer_home --root data\raw_safer
.\.venv\Scripts\python.exe scripts\convert_safer_pose.py --dataset safer
.\.venv\Scripts\python.exe scripts\convert_safer_pose.py --dataset safer_home --pickle aic_normal_test_set_with_split_3d.pkl

# Thí nghiệm trên GPU (torchenv), chặn máy ngủ; ~1,5 giờ cho E1+E2+E3 × 3 seed
powershell -ExecutionPolicy Bypass -File scripts\run_nosleep.ps1 -PyEnv D:\ANACONDA\envs\torchenv -Log runs\gpu_seeds.log `
  -Cmd "export DS=safer OOD=safer_home EVAL_CAM=d04 SEEDS='0 1 2'; bash scripts/run_experiments.sh e1 && bash scripts/run_experiments.sh e2 && bash scripts/run_experiments.sh e3"

# Phân tích lỗi và cooldown 3 s (ngưỡng giữ nguyên)
D:\ANACONDA\envs\torchenv\python.exe scripts\analyze_errors.py --run runs\e1_tcn_s0 --dataset safer_home --split test
copy runs\e1_tcn_s0\threshold.json runs\e1_tcn_s0\threshold_cd3.json
D:\ANACONDA\envs\torchenv\python.exe scripts\evaluate.py --run runs\e1_tcn_s0 --dataset safer_home --split test --tag cd3 --set postprocess.cooldown_s=3
D:\ANACONDA\envs\torchenv\python.exe scripts\summarize.py --group-seeds

# E4: train một góc (~15 phút GPU)
powershell -ExecutionPolicy Bypass -File scripts\run_nosleep.ps1 -PyEnv D:\ANACONDA\envs\torchenv -Log runs\e4_single_cam.log `
  -Cmd "export DS=safer OOD=safer_home EVAL_CAM=d04 SEEDS='0 1 2'; bash scripts/run_experiments.sh e4"

# E5: augment mất pose cả đoạn (~25 phút GPU, gồm cả stage clips)
powershell -ExecutionPolicy Bypass -File scripts\run_nosleep.ps1 -PyEnv D:\ANACONDA\envs\torchenv -Log runs\e5_seqdrop.log `
  -Cmd "export DS=safer OOD=safer_home EVAL_CAM=d04 SEEDS='0 1 2'; bash scripts/run_experiments.sh e5"

# Ngoài miền bổ sung: dữ liệu + pose (.venv), rồi đánh giá (torchenv) — cách tải ở docs/data.md
.\.venv\Scripts\python.exe scripts\build_manifest.py --dataset urfd --adapter urfd --root data\raw_urfd
.\.venv\Scripts\python.exe scripts\build_manifest.py --dataset le2i --adapter le2i --root data\raw_le2i
.\.venv\Scripts\python.exe scripts\extract_pose.py --dataset urfd    # ~5 phút CPU
.\.venv\Scripts\python.exe scripts\extract_pose.py --dataset le2i    # ~20 phút CPU
# (bash, PATH trỏ tới torchenv) SEEDS="0 1 2" bash scripts/run_experiments.sh clips

# Xem lại pose đã dùng để train/test vẽ lên video (+ nhãn, xác suất, cảnh báo nếu có --run)
.\.venv\Scripts\python.exe scripts\visualize_pose.py --dataset safer --list --split test
.\.venv\Scripts\python.exe scripts\visualize_pose.py --dataset le2i --video le2i_Home_01_5 --run runs\e1_tcn_s0

# Demo trên file video + so nguồn pose (.venv)
.\.venv\Scripts\python.exe scripts\demo_webcam.py --run runs\e1_tcn_s0 --source <video.mp4> --no-show --trace runs\demo\<vid>.csv
.\.venv\Scripts\python.exe scripts\compare_demo_pose.py --run runs\e1_tcn_s0 --dataset safer --video <vid> --trace runs\demo\<vid>.csv
```

Trước khi chạy dài: tắt Riot Vanguard (Exit Vanguard ở khay hệ thống), cắm sạc.

## 9. Nhật ký

| Ngày | Việc |
| --- | --- |
| 27/11/2026 | Tái hiện Wang & Deng 2024 (random forest 2 tầng) × 3 seed; E6: chưng cất ensemble → TCN × 3 seed, đạt tiêu chí |
| 07/12/2026 | E7: DGNN + Transformer vs DGNN + LSTM × 3 seed (`src/falldet/models/dgnn.py`, 29 test); không kết luận được, cả hai không vượt TCN |
| 15/12/2026 | Dựng lại `src/falldet/data/` (bị thiếu); chạy lại E7 × 5 seed, TCN/ST-GCN × 3 seed, luật trên RTX 3060; bootstrap, attention, lưới ngưỡng mịn, tốc độ; báo cáo + slide ở `report/` |
| 08/11/2026 | Tải SAFER (phần nhẹ), sửa adapter (dòng trống, nhiều góc, tập tại nhà), chuyển pose, kiểm tra pose bằng mắt |
| 08/11/2026 | Chạy thử TCN 3 epoch → sửa cách chọn ngưỡng (mọi góc val) và lưới ngưỡng |
| 08–09/11/2026 | E1 + E2 seed 0 trên CPU (TCN, GCN, luật lần 1) |
| 10/11/2026 | Phát hiện lỗi tune luật, sửa và chạy lại; phân tích lỗi; data audit; E3 seed 0 trên CPU |
| 10/11/2026 | Chạy seed 1–2 trên CPU bị ngắt; phát hiện torch bản CPU → chuyển sang `torchenv` (GPU) |
| 11/11/2026 | Máy sập 0x133 khi train GCN s2; phân tích minidump (Riot Vanguard, driver GPU); tắt Vanguard, chạy lại |
| 11/11/2026 | Hoàn tất E1–E3 × 3 seed trên GPU; phân tích cooldown 3 s; cập nhật PROGRESS |
| 12/11/2026 | E4: thêm `data.train_cameras`, train TCN chỉ d04 × 3 seed, so với mọi góc |
| 12/11/2026 | Demo: chế độ không cửa sổ + trace + thống kê tốc độ + phím đánh dấu tình huống; `compare_demo_pose.py`; đo trên 3 video |
| 15/11/2026 | Thêm ngoài miền: URFD (adapter cắt nửa RGB) và Le2i (trang ImViA cũ 404, tải từ dat@UBFC); trích pose YOLO; `analyze_clips.py`; stage `clips` |
| 19/11/2026 | `visualize_pose.py`; phân tích mất pose trên Le2i; E5: augmentation mất pose cả đoạn × 3 seed → không cải thiện |
| 20/11/2026 | Web app demo (`scripts/webapp.py`, `src/falldet/live.py`, `webapp/index.html`) |
