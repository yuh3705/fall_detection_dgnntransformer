# Kịch bản bảo vệ BTL IT4653: Phát hiện té ngã từ chuỗi khung xương 2D

*Bộ slide 35 trang (`Slide_bao_ve.pdf`, `Slide_bao_ve.pptx`: lời nói nằm ở phần ghi chú). Phần chính slide 1 đến 34 (khoảng 20 phút nếu nói khoảng 140 từ/phút), từ slide 35 là phụ lục, mở khi được hỏi. Mọi con số đọc từ `report/nguon/hinh/out/so_lieu.json` (sinh tự động từ `runs/`). Phân công người nói dưới đây là **đề xuất theo chương**; nhóm chỉnh lại theo phần mỗi người thực sự làm.*

| Người nói | Phần phụ trách | Slide |
|---|---|---|
| **Nguyễn Mai Huy** | Mở đầu, tổng quan; chương 1 Giới thiệu; chương 2 Phân tích bài toán | 1 đến 10 |
| **Đoàn Xuân Công Đạt** | Chương 3 Cơ sở lý thuyết; chương 4 Thiết kế và cài đặt | 11 đến 18 |
| **Nguyễn Đức Nhẫn** | Chương 5 Kết quả; chương 6 Kết luận; tài liệu tham khảo; kết thúc | 19 đến 34 |

**Câu hỏi dự kiến** (gợi ý trả lời có trong báo cáo):

- Vì sao không dùng accuracy? Video dài, ngã hiếm; một mô hình đúng 99% theo khung vẫn báo nhầm hàng chục lần mỗi giờ (mục 2.4).
- Vì sao Transformer không tốt hơn? Cửa sổ chỉ 2 giây, tín hiệu ngã ngắn; DGNN đã trích phần lớn thông tin; dữ liệu chưa đủ lớn (mục 5.11).
- Ngoài miền Transformer có tốt hơn không? Có dấu hiệu ở tập tại nhà và Le2i, nhưng nhỏ hơn dao động giữa các seed và đảo chiều trên URFD (mục 5.2, 5.5).
- Vì sao chạy 5 seed? Với 3 seed, chênh lệch recall ở ngưỡng khóa tưởng như rõ ràng; thêm 2 seed thì biến mất (mục 5.4).
- Làm sao biết mô hình không nhìn tương lai? Kiểm thử thay toàn bộ dữ liệu sau thời điểm t, dự đoán tại mọi thời điểm ≤ t không đổi (mục 4.3).
- Vì sao chia theo người và test trên một góc camera? Tránh rò rỉ dáng người; 8 góc của một lần ngã không độc lập (mục 2.3).
- Khác gì bài DGNN + LSTM gốc? Bài gốc dự đoán sớm trên URFD, accuracy theo khung; nhóm phát hiện trực tuyến, đánh giá theo sự kiện (mục 5.11).

---

**[1]** (Huy) Em chào thầy. Nhóm em gồm ba thành viên: Nguyễn Mai Huy, Đoàn Xuân Công Đạt và Nguyễn Đức Nhẫn. Đề tài của nhóm là phát hiện té ngã từ chuỗi khung xương 2D, trọng tâm là so sánh hai cách mô hình hóa thời gian: Transformer và LSTM, trên cùng một mạng nơ-ron đồ thị có hướng.

**[2]** Bài trình bày đi đúng sáu chương của báo cáo.

**[3]** Đây là toàn bộ bài trong một slide. Câu hỏi chính: thay LSTM bằng Transformer có làm phát hiện ngã tốt hơn không. Trong miền thì không: PR-AUC trên test d04 gần như bằng nhau, và ở cùng mức cảnh báo giả thì recall như nhau. Ngoài miền, Transformer nhỉnh hơn trên tập quay tại nhà và Le2i, nhưng chênh lệch nhỏ hơn dao động giữa các seed và đảo chiều trên URFD. Theo tiêu chí chốt trước, trong miền không kết luận được, ngoài miền không kết luận được. Bù lại, attention cho thấy Transformer học cách nhìn lùi về tư thế trước ngã.

**[4]** (Huy) Chương 1: giới thiệu đề tài.

**[5]** Té ngã là nguyên nhân hàng đầu gây tử vong do tai nạn ở người cao tuổi, khoảng 684 nghìn ca mỗi năm theo WHO. Nhóm dùng camera nhưng chỉ giữ khung xương 17 khớp, nên mô hình không nhìn thấy khuôn mặt hay căn phòng.

**[6]** Đầu vào là video từ một camera cố định, đầu ra là cảnh báo ngã chạy trực tuyến, chỉ dùng quá khứ. Câu hỏi chính: giữ nguyên bộ trích đặc trưng DGNN, thay LSTM bằng Transformer thì có tốt hơn không. Để tránh diễn giải theo kết quả, tiêu chí thành công được ghi ra trước khi train.

**[7]** Chương 2: phân tích bài toán.

**[8]** Dữ liệu chính là SAFER-Activities: 467 video lab quay bằng 8 camera, nhãn theo từng khung. Test chính là góc d04 với 134 lần ngã và 1,14 giờ sinh hoạt bình thường. Ba tập ngoài miền: SAFER quay tại nhà, Le2i và URFD.

**[9]** Nhãn được gán theo ngữ cảnh: ví dụ nằm sàn ngay sau ngã là vùng bỏ qua, còn chủ động nằm xuống là ADL khó. Dữ liệu chia theo người, và ngưỡng được chọn trên val rồi khóa.

**[10]** Video dài, chưa cắt, nên nhóm đánh giá theo sự kiện. Một mô hình đúng 99 phần trăm theo khung vẫn có thể báo nhầm hàng chục lần mỗi giờ. PR-AUC cửa sổ không phụ thuộc ngưỡng nên là thước đo chính để so hai biến thể.

**[11]** (Đạt) Em xin trình bày chương 3: cơ sở lý thuyết.

**[12]** DGNN biểu diễn khung xương thành đồ thị có hướng: mỗi xương là một cạnh từ khớp cha tới khớp con. Khác GCN, cả khớp và xương đều mang đặc trưng; mỗi khối cập nhật xương từ hai khớp đầu mút, rồi cập nhật khớp từ các xương vào và ra.

**[13]** LSTM truyền thông tin tuần tự qua trạng thái ẩn; Transformer cho mỗi bước nhìn thẳng mọi bước trước nó nhờ attention. Mặt nạ nhân quả bảo đảm bước i không nhìn tương lai. Với cửa sổ chỉ 30 khung, lợi thế này chưa chắc thành lợi ích đo được, nên cần đo.

**[14]** Chương 4: thiết kế và cài đặt.

**[15]** Pipeline: YOLO-Pose lấy 17 khớp, đưa về 15 khung mỗi giây, điền khớp thiếu bằng giá trị quá khứ, tính đặc trưng, cứ 0,2 giây cho mô hình xem 2 giây gần nhất. Bộ hậu xử lý 3 trong 5 cộng khóa 10 giây biến xác suất thành cảnh báo.

**[16]** Hai biến thể dùng chung DGNN từng khung và đầu ra; chỉ mô-đun thời gian khác nhau. Số tham số chênh khoảng 2 phần trăm, để so sánh công bằng. Một bộ kiểm thử thay toàn bộ dữ liệu tương lai và xác nhận dự đoán quá khứ không đổi.

**[17]** Mọi siêu tham số cố định trước và giống nhau cho hai biến thể, không dò lưới, để không thiên vị bên nào. Cửa sổ ngã chỉ khoảng 2 phần trăm nên mỗi epoch lấy 10 cửa sổ ADL cho một cửa sổ ngã và tăng trọng số lớp dương.

**[18]** Nhóm có web app demo: chọn video có nhãn, tải video lên hoặc mở camera; giao diện vẽ khung xương, đồ thị xác suất, ngưỡng và các cảnh báo.

**[19]** (Nhẫn) Em xin trình bày chương 5: kết quả và đánh giá.

**[20]** Bảng kết quả chính, mỗi ô là LSTM gạch chéo Transformer, trung bình 5 seed. Trong miền, hai biến thể gần như trùng nhau ở cả PR-AUC, recall và cảnh báo giả. Ngoài miền, Transformer nhỉnh hơn trên tập quay tại nhà: PR-AUC cao hơn, recall cao hơn và ít cảnh báo giả hơn; trên Le2i PR-AUC cũng cao hơn; còn trên URFD thì ngược lại. Tuy vậy dao động giữa các seed ngoài miền lớn ngang chênh lệch.

**[21]** Đối chiếu với tiêu chí đã chốt trước khi train. Trong miền: không kết luận được. Về số, cả hai điều kiện đều thỏa, nhưng chênh lệch gần bằng không, nên chỉ nói được là hai biến thể tương đương. Ngoài miền: không kết luận được. Chênh lệch nghiêng về Transformer, PR-AUC tại nhà tăng +0,038, vượt mức 0,02 đặt ra, nhưng vẫn nhỏ hơn dao động giữa các seed.

**[22]** Để tách ảnh hưởng của ngưỡng, nhóm so các mô hình ở cùng một số cảnh báo giả. Trong miền, đường recall của hai biến thể gần như trùng nhau. Tại nhà, đường của Transformer nằm trên đường của LSTM ở hầu hết các mức, nhưng dải giữa các seed chồng lên nhau. Đường nét đứt là TCN: cao nhất trong miền, ngang Transformer tại nhà. Chấm tròn là điểm làm việc ở ngưỡng khóa trên val.

**[23]** Đây là bài học về đánh giá. Khi mới có ba seed, recall trên d04 của Transformer thấp hơn LSTM 0,025, lớn hơn độ lệch chuẩn giữa các seed, nên tiêu chí trong miền khi đó là không đạt. Thêm hai seed, chênh lệch chỉ còn 0,006. Nguyên nhân: cả hai mô hình rất tự tin, vài cửa sổ ADL có xác suất ngã trên 0,995, nên ngưỡng phải đẩy sát 1, mà lưới ngưỡng chỉ tới 0,995; 5 run không đạt yêu cầu và phải chọn theo F1. Khi lặp lại giao thức với lưới mịn tới 0,99999, mọi run đều đạt và hai biến thể cho kết quả như nhau.

**[24]** Khoảng tin cậy bootstrap lấy mẫu lại theo người hoặc theo video. Trong miền, mọi khoảng đều chứa 0, tức không khác nhau. Tại nhà, Transformer có recall cao hơn và ít cảnh báo giả hơn có ý nghĩa; trên Le2i, PR-AUC và recall cao hơn có ý nghĩa nhưng nhiều cảnh báo giả hơn; trên URFD, LSTM có PR-AUC cao hơn. Bootstrap không tính dao động do seed, mà dao động này ngoài miền lớn ngang chênh lệch, nên lợi thế ngoài miền của Transformer chỉ là dấu hiệu.

**[25]** So với các mô hình tham chiếu chạy lại trong cùng điều kiện. Luật thủ công kém xa, PR-AUC trên d04 chỉ 0,453. Trong miền, TCN và ST-GCN nhỉnh hơn hai biến thể DGNN: PR-AUC 0,973 và 0,972. Ngoài miền không mô hình nào trội ở mọi tập: tại nhà, Transformer và TCN cao nhất; trên Le2i, ST-GCN và Transformer; trên URFD, ST-GCN cao vượt trội nhưng tập này chỉ có 30 lần ngã. TCN lại nhanh hơn các mô hình đồ thị hơn mười lần khi xử lý theo lô. Vậy với dữ liệu này, DGNN không đem lại lợi thế rõ ràng so với TCN đơn giản hơn.

**[26]** Attention của Transformer cho thấy nó học điều hợp lý. Với cửa sổ sinh hoạt bình thường, lớp 2 hơi nghiêng về các khung gần hiện tại. Với cửa sổ ngã, nó chú ý về các khung cũ, tức tư thế đứng trước khi ngã; khoảng nhìn lùi trung bình 1,09 giây so với 0,92 giây. Hình bên phải: khi cú ngã diễn ra, mô hình càng nhìn lùi xa hơn. Ngã chính là sự thay đổi nhanh từ đứng sang nằm.

**[27]** Ví dụ 60 giây của một video test. Cả hai biến thể báo đúng mọi lần ngã trong vòng chưa tới một giây. Các đỉnh xác suất ngắn bị luật 3 trong 5 chặn lại.

**[28]** Ngoài miền, nguồn cảnh báo giả lớn nhất là ngồi phịch xuống ghế hoặc sofa, sau đó là đi lại. Transformer ít báo nhầm hơn chủ yếu khi đi lại, 6,8 so với 18,6 lần mỗi seed, và khi ngồi xuống; nhưng báo nhầm nhiều hơn một chút khi nằm xuống và cúi.

**[29]** Mọi mô hình học sâu suy luận một cửa sổ trong một đến hai mili-giây trên một luồng CPU, rất nhỏ so với 200 mili-giây giữa hai lần cập nhật và so với khoảng 33 mili-giây mỗi khung của bước ước lượng tư thế. Transformer chậm hơn LSTM khoảng 13 phần trăm trên CPU. Nhóm chạy lại toàn bộ trên một máy khác: baseline luật cho số trùng khớp, PR-AUC của các mô hình học sâu lệch rất ít.

**[30]** Chương 6: kết luận.

**[31]** Kết luận. Thứ nhất, thay LSTM bằng Transformer không làm phát hiện ngã trong miền tốt hơn: hai biến thể tương đương. Thứ hai, ngoài miền có dấu hiệu Transformer tổng quát hóa tốt hơn, nhưng chưa đủ chắc chắn. Thứ ba, Transformer dễ diễn giải hơn nhờ attention. Thứ tư, vấn đề lớn nhất là khoảng cách miền, lớn hơn nhiều so với khác biệt giữa hai mô-đun thời gian. Và bài học về phương pháp: so mô hình theo sự kiện cần đủ seed và cần kiểm tra ở cùng điểm làm việc.

**[32]** Hạn chế: dữ liệu là ngã mô phỏng; siêu tham số cố định; ngưỡng phụ thuộc val chỉ có 5 người và số seed còn ít; và mất pose lúc ngã. Hướng phát triển: hiệu chỉnh xác suất, cửa sổ dài hơn để dự đoán sớm, thêm seed và dữ liệu ngoài miền để kiểm chứng dấu hiệu của Transformer, và thử với webcam thật.

**[33]** Tài liệu tham khảo chính; danh sách đầy đủ trong báo cáo.

**[34]** Nhóm em xin cảm ơn thầy đã lắng nghe, và mong nhận được câu hỏi.

**[35]** (Phụ lục, mở khi được hỏi) Đường học trên val của hai biến thể.
