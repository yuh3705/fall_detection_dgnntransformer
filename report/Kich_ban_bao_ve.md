# Kịch bản bảo vệ BTL IT4653: Phát hiện té ngã từ chuỗi khung xương 2D

*Bộ slide 22 trang (`Slide_bao_ve.pdf`, `Slide_bao_ve.pptx`: lời nói nằm ở phần ghi chú), khoảng 15 phút. Mọi con số đọc từ `report/nguon/hinh/out/so_lieu.json` (sinh tự động từ `runs/`). Phân công người nói dưới đây là **đề xuất theo chương**; nhóm chỉnh lại theo phần mỗi người thực sự làm.*

| Người nói | Phần phụ trách | Slide |
|---|---|---|
| **Nguyễn Mai Huy** | Mở đầu; chương 1 Giới thiệu; chương 2 Phân tích bài toán | 1 đến 6 |
| **Đoàn Xuân Công Đạt** | Chương 3 Cơ sở lý thuyết; chương 4 Thiết kế và cài đặt | 7 đến 11 |
| **Nguyễn Đức Nhẫn** | Chương 5 Kết quả; chương 6 Kết luận; tài liệu tham khảo; kết thúc | 12 đến 22 |

**Câu hỏi dự kiến** (gợi ý trả lời có trong báo cáo):

- Vì sao không dùng accuracy? Video dài, ngã hiếm; mô hình đúng 99% số cửa sổ vẫn báo nhầm hàng chục lần mỗi giờ (mục 2.1, 2.4).
- Vì sao chia theo người và test trên một góc camera? Tránh rò rỉ dáng người; 8 góc quay một lần ngã không độc lập (mục 2.3).
- Làm sao biết mô hình không nhìn tương lai? Kiểm thử thay dữ liệu sau thời điểm t bằng nhiễu, dự đoán tại mọi thời điểm ≤ t không đổi (mục 4.3).
- Vì sao cảnh báo giả trên test cao hơn mục tiêu 1/giờ? Xác suất quá tự tin, ngưỡng phải sát 1, val chỉ 5 người (mục 5.3).
- Vì sao Transformer không tốt hơn LSTM? Cú ngã ngắn, nằm gọn trong cửa sổ 2 giây; DGNN đã trích phần lớn thông tin; dữ liệu chưa lớn (mục 5.7).
- TCN tốt ngang, vậy dùng DGNN làm gì? Nhóm theo hướng bài DGNN + LSTM gốc; kết quả cho thấy với dữ liệu này cấu trúc đồ thị chưa đem lại lợi thế rõ, TCN là lựa chọn thực dụng (mục 5.2, 5.7).
- Làm sao giảm cảnh báo giả ở nhà? Bổ sung dữ liệu tại nhà và ADL khó (ngồi phịch xuống ghế), tăng cường góc nhìn, hiệu chỉnh xác suất (mục 5.7, 6.3).

---

**[1]** (Huy) Em chào thầy. Nhóm em gồm ba thành viên: Nguyễn Mai Huy, Đoàn Xuân Công Đạt và Nguyễn Đức Nhẫn. Đề tài của nhóm là phát hiện té ngã từ chuỗi khung xương 2D.

**[2]** Bài trình bày đi theo sáu chương của báo cáo.

**[3]** Té ngã là nguyên nhân hàng đầu gây chấn thương và tử vong do tai nạn ở người cao tuổi, khoảng 684 nghìn ca tử vong mỗi năm theo WHO. Người sống một mình có thể nằm hàng giờ trước khi được phát hiện. Nhóm dùng camera nhưng chỉ giữ khung xương 17 khớp, nên mô hình không nhìn thấy khuôn mặt hay căn phòng. Khi đó phát hiện ngã là bài toán phân loại chuỗi khung xương.

**[4]** Đầu vào là video từ một camera cố định, đầu ra là các cảnh báo ngã. Hệ thống phải chạy trực tuyến và nhân quả, tức chỉ dùng quá khứ. Yêu cầu là phát hiện được nhiều lần ngã, ít cảnh báo giả và cảnh báo nhanh. Mục tiêu của nhóm gồm ba phần: xây dựng pipeline hoàn chỉnh, cài đặt mô hình DGNN với mô-đun thời gian LSTM hoặc Transformer, và đánh giá nghiêm túc theo sự kiện, so với các mô hình tham chiếu.

**[5]** Dữ liệu chính là SAFER-Activities: video quay trong lab bằng 8 camera, có nhãn từng khung, gồm ngã mô phỏng và nhiều hoạt động dễ nhầm. Test chính là góc d04 với 134 lần ngã. Để kiểm tra khả năng tổng quát, nhóm dùng ba tập ngoài miền: SAFER quay tại nhà, Le2i và URFD. Nhãn được gán theo ngữ cảnh: đoạn ngay trước và sau cú ngã được bỏ qua, còn các động tác chủ động như tự nằm xuống là mẫu khó mà mô hình phải phân biệt.

**[6]** Video dài và chưa cắt, phần lớn thời gian là sinh hoạt bình thường, nên đo độ chính xác theo khung không có ý nghĩa: một mô hình đúng 99 phần trăm số cửa sổ vẫn có thể báo nhầm hàng chục lần mỗi giờ. Nhóm đánh giá theo sự kiện: tỉ lệ lần ngã được báo, số cảnh báo giả mỗi giờ và độ trễ. PR-AUC không phụ thuộc ngưỡng nên dùng để so mô hình. Dữ liệu chia theo người, và ngưỡng được chọn trên val rồi khóa.

**[7]** (Đạt) Em xin trình bày cơ sở lý thuyết. Mạng nơ-ron đồ thị có hướng, DGNN, biểu diễn khung xương thành một cây: mỗi xương là một cạnh đi từ khớp cha tới khớp con. Khác với GCN, cả khớp và xương đều mang đặc trưng. Mỗi khối cập nhật xương từ hai khớp đầu mút, rồi cập nhật khớp từ các xương đi vào và đi ra.

**[8]** Sau DGNN, mỗi khung thành một vector; mô-đun thời gian đọc chuỗi 30 vector. LSTM truyền thông tin tuần tự qua trạng thái ẩn, còn Transformer cho mỗi bước nhìn trực tiếp các bước trước nó. Mặt nạ nhân quả bảo đảm không nhìn tương lai. Với cửa sổ chỉ 30 khung, chưa rõ cách nào tốt hơn, nên nhóm thử cả hai. Ngoài ra nhóm so với luật thủ công, TCN và ST-GCN.

**[9]** Pipeline: YOLO-Pose lấy 17 khớp, đưa về 15 khung mỗi giây, điền khớp thiếu bằng giá trị quá khứ và tính đặc trưng. Cứ 0,2 giây mô hình xem 2 giây gần nhất và cho xác suất ngã. Cảnh báo chỉ phát khi 3 trong 5 lần cập nhật vượt ngưỡng, kèm thời gian khóa 10 giây. Mọi bước đều nhân quả và có kiểm thử tự động.

**[10]** DGNN ba khối xử lý từng khung độc lập; vector khung được ghép với đặc trưng toàn thân rồi đưa vào LSTM hoặc Transformer hai lớp. Hai biến thể có số tham số gần bằng nhau. Cửa sổ ngã chỉ khoảng 2 phần trăm dữ liệu, nên mỗi epoch lấy 10 cửa sổ sinh hoạt cho một cửa sổ ngã và tăng trọng số lớp ngã trong hàm mất mát.

**[11]** Web app chạy toàn bộ pipeline trên video có nhãn, video tải lên hoặc camera. Ước lượng tư thế mất khoảng 33 mili-giây mỗi khung trên CPU, còn mô hình ngã chỉ một đến hai mili-giây, nên hệ thống chạy được thời gian thực ngay trên CPU.

**[12]** (Nhẫn) Em xin trình bày kết quả. Hình này so PR-AUC của năm mô hình trên các tập. Luật thủ công kém xa, PR-AUC trên d04 chỉ 0,453. Trong miền, bốn mô hình học sâu gần như ngang nhau, quanh 0,97. Ngoài miền, mọi mô hình đều giảm mạnh, tại nhà chỉ còn khoảng 0,53 đến 0,6, và không mô hình nào tốt nhất ở mọi tập.

**[13]** Ở ngưỡng chọn trên val, các mô hình học sâu phát hiện khoảng 89 đến 90 phần trăm số lần ngã trên d04, với độ trễ dưới nửa giây, và vài cảnh báo giả trong 1,14 giờ. Luật thủ công chỉ phát hiện 0,201. Tại nhà, recall chỉ còn khoảng 0,5 và số cảnh báo giả tăng lên 7,35 đến 22,05 mỗi giờ: ngưỡng chọn trong miền không giữ được khi đổi môi trường.

**[14]** Hình này so các mô hình ở cùng số cảnh báo giả, để loại ảnh hưởng của việc chọn ngưỡng. Trong miền, khi chấp nhận khoảng 3 cảnh báo giả, các mô hình phát hiện 88 đến 92 phần trăm số lần ngã. Tại nhà, ngay cả khi chấp nhận 10 cảnh báo giả mỗi giờ, recall cũng dưới một nửa. Xác suất của các mô hình rất tự tin nên ngưỡng phải đặt sát 1; hiệu chỉnh xác suất là một hướng cải thiện.

**[15]** So riêng hai mô-đun thời gian, mỗi mô hình 5 seed. Trong miền, PR-AUC và recall ở cùng mức cảnh báo giả gần như trùng nhau. Tại nhà, Transformer nhỉnh hơn và ít cảnh báo giả hơn, nhưng chênh lệch nhỏ hơn dao động giữa các seed và đảo chiều trên URFD. Khi mới có ba seed, nhóm từng thấy một chênh lệch recall tưởng rõ ràng, nhưng nó biến mất khi thêm seed, nên kết luận là chưa có bằng chứng Transformer tốt hơn LSTM.

**[16]** Ưu điểm của Transformer là dễ diễn giải. Với cửa sổ sinh hoạt bình thường, bước cuối hơi nghiêng về các khung gần hiện tại. Với cửa sổ ngã, nó chú ý về các khung cũ hơn, tức tư thế đứng trước khi ngã. Mô hình học cách so tư thế hiện tại với tư thế trước đó, đúng với bản chất cú ngã là sự thay đổi nhanh từ đứng sang nằm.

**[17]** Ví dụ 60 giây của một video test. Cả hai mô hình báo đúng mọi lần ngã trong vòng chưa tới một giây. Một số đỉnh xác suất ngắn xuất hiện nhưng không đủ 3 trong 5 lần cập nhật vượt ngưỡng nên không thành cảnh báo.

**[18]** Phân tích lỗi trên tập tại nhà: nguồn cảnh báo giả lớn nhất là ngồi phịch xuống ghế hoặc sofa, khoảng 26,2 đến 32,2 lần mỗi seed, sau đó là đi lại. Đây là các động tác có hông hạ nhanh, rất giống pha đầu của cú ngã. Nhà thật có nhiều loại ghế và sofa hơn trong lab, nên đây là điểm cần bổ sung dữ liệu.

**[19]** Kết luận. Thứ nhất, hệ thống phát hiện ngã từ khung xương 2D hoạt động tốt trong miền và chạy được thời gian thực. Thứ hai, học sâu vượt xa luật thủ công, còn các kiến trúc học sâu khác nhau không nhiều. Thứ ba, LSTM và Transformer cho kết quả tương đương, Transformer dễ diễn giải hơn. Thứ tư, thách thức lớn nhất là khoảng cách miền khi chuyển sang môi trường gia đình.

**[20]** Hạn chế: dữ liệu là ngã mô phỏng; xác suất quá tự tin và tập val nhỏ khiến ngưỡng dao động; số seed còn ít; và có thể mất pose lúc ngã. Hướng phát triển: bổ sung dữ liệu tại nhà và các động tác dễ nhầm, hiệu chỉnh xác suất, xử lý mất pose và thử nghiệm với người thật.

**[21]** Tài liệu tham khảo chính; danh sách đầy đủ trong báo cáo.

**[22]** Nhóm em xin cảm ơn thầy đã lắng nghe, và mong nhận được câu hỏi.
