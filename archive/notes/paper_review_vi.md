# Báo cáo phản biện bản thảo

Bản thảo: reports/final/final_report.pdf (12 trang, IEEEtran, 2 cột), nguồn LaTeX trong reports/final/sections/.
Loại bài: (C) Research/Experimental. Phạm vi: toàn bài. Venue: bài cuối kỳ ELEC5130, định dạng IEEE, 6 đến 12 trang.
Quy ước: [QS] = quan sát có bằng chứng, [ĐX] = đề xuất. "ĐÃ SỬA" = đã áp dụng vào bản hiện tại.

## PHẦN 0. THÔNG TIN NHANH

- Tiêu đề: Question-Conditioned Region Allocation for Byte-Capped Medical Visual Question Answering.
- Lĩnh vực: goal-oriented communication, tối ưu tổ hợp (MCKP), medical VQA.
- Luận điểm trung tâm: khi đã loại bỏ phần byte lãng phí, phân bổ vùng theo câu hỏi vẫn không giúp MedGemma 1.5 trả lời
  đúng nhiều hơn codec một luồng ở cùng giới hạn byte. Mỗi dB có giá trị hơn, nhưng payload theo vùng có ít dB hơn.
- Ba đóng góp (Section I, đoạn 4):
  - Mở rộng bộ phân bổ: BRACE gồm compact container và tinh chỉnh lớp nền, biến thể BRACE-Acc dùng accuracy-aware target.
  - So sánh có đăng ký trước trên hai tập ngoài, năm họ codec, PGP, receiver thứ hai và kênh mất gói.
  - Phân tích quan hệ giữa byte, PSNR, lựa chọn crop và accuracy.
- Độc giả: người nghiên cứu semantic communication và coding for machines, giảng viên môn tối ưu cho truyền thông.

## PHẦN 1. TÓM TẮT ĐIỀU HÀNH

Một client gửi ảnh y khoa và câu hỏi tới VLM cố định qua đường lên có giới hạn byte chính xác. Bộ phân bổ QCAIN trước đó
thua ảnh resize + JPEG, và chưa rõ lỗi nằm ở định dạng payload hay ở chính chiến lược chọn vùng. Bài tách hai nguyên nhân
bằng cách loại bỏ overhead rồi so sánh lại. Trên VQA-RAD, bản mở rộng hơn baseline 1,2 điểm (CI [+0,6; +1,8]) nhưng không
hơn compact JPEG (-0,5; CI [-1,2; +0,3]). Trên OmniMedVQA, mức tăng là 4,0 điểm và mức thua là 2,2 điểm.

Ba điểm mạnh:
- Giả thuyết, phương pháp chính và quy tắc Holm được cố định trước khi chạy test (Section V-C).
- Nghiệm MILP được đối chiếu với quy hoạch động chính xác trên 29.232 bài toán, 0 trên 353.784 payload vượt cap (Table II).
- Kết quả âm được đặt ở trung tâm và có giải thích định lượng (Section VI-D, VII-A).

Rủi ro chính:
- Must Fix: bản trước viết theo giọng báo cáo môn học thay vì bài nghiên cứu (chi tiết ở Phần 2). ĐÃ SỬA.
- Should Fix: diễn giải nằm lẫn trong Results. ĐÃ SỬA.
- Optional Enhancement: phương pháp chính chưa có tên riêng, "QCAIN + U1 + U2" đọc như mã cấu hình. ĐÃ SỬA, tên mới là
  BRACE (Base-Refined Allocation of Crops under an Exact cap).

## PHẦN 2. ĐÁNH GIÁ CẤU TRÚC

| Mục | Đạt mục tiêu | Vấn đề ở bản trước | Trạng thái |
|---|---|---|---|
| Title | Có | Không | Giữ nguyên |
| Abstract | Có | Thiếu "The Past", câu kiểm toán solver đọc như checklist | ĐÃ SỬA |
| I. Introduction | Có | Chia "a reproduced part and a new part", không nêu đóng góp | ĐÃ SỬA |
| II. Related Work | Có | Câu mở đầu chỉ dẫn đường, chưa kết ở khoảng trống | ĐÃ SỬA |
| III. System Model | Có | Câu "This section defines" | ĐÃ SỬA |
| IV. Methodology | Có | Câu nối lặp một kiểu ("With the costs settled", "Given these costs") | ĐÃ SỬA |
| V. Experimental Setup | Có | Tái lập baseline và kiểm tra solver nằm ở đầu Results | ĐÃ SỬA, chuyển thành V-E và V-F |
| VI. Results | Có | Mở đầu bằng kiểm tra thay vì phát hiện chính | ĐÃ SỬA, mở đầu bằng accuracy |
| VII. Discussion | Có | Tiêu đề kiểu checklist ("Answer to the Research Question", "Protocol Deviation") | ĐÃ SỬA, còn ba tiểu mục |
| VIII. Conclusion | Có | Liệt kê kiểm tra, không nêu bước tiếp theo | ĐÃ SỬA |
| References | Có | 44 mục, 0 undefined | Giữ nguyên |

Kiểm tra đóng mục và cầu nối:
- II kết thúc ở khoảng trống nghiên cứu, III mở đầu bằng bài toán tương ứng.
- III-E kết thúc ở quy tắc chung cho mọi codec, IV mở đầu bằng ba yếu tố quyết định chất lượng nghiệm.
- V-F kết thúc bằng kết luận rằng khác biệt accuracy không đến từ solver, dẫn thẳng vào VI-A.
- VI-B nêu kết quả kiểm định, VI-C tách nguồn của mức tăng, VI-D so fidelity, VI-E xem crop được chọn.
- VII-A quay lại hai cách giải thích đã nêu ở Section I.
- [ĐX] Không thêm khối "Synthesis" in đậm theo mẫu, vì tác giả đã yêu cầu bỏ tiêu đề in đậm trong đoạn. Câu kết bằng văn
  xuôi giữ cùng chức năng.

Hạn chế nêu inline: VI-B (P3 không qua Holm), VI-C (U3 không có tác dụng), VI-D (so sánh chỉ cho hướng của hiệu ứng), VI-G
(receiver thứ hai có độ phân giải thấp), VI-H (lớp nền mất trong 44% trường hợp).

## PHẦN 2.5. KIỂM TRA IMRaD

Abstract: Context, Gap, The Past, Innovation và Outcome đều có. Không overselling, kết quả âm nêu rõ kèm CI.

Introduction: đi từ VLM từ xa, tới bài toán phân bổ, tới bộ phân bổ còn thua, tới hai cách giải thích, rồi mục tiêu. Bài
toán xuất hiện ngay đoạn 1 và 2. Đoạn 4 tách rõ phần mới và phần tái lập, đúng yêu cầu của môn học.

Methods: có mẫu, cách chọn câu hỏi, siêu tham số, prompt, thống kê, phần cứng và câu về đạo đức dữ liệu. Seed và revision
của mô hình nằm trong configs/ và README, không nằm trong bài.

Results: giải thích về nhãn U3 bão hòa, nền phẳng rẻ và nguy cơ của một crop sắc nét đã chuyển sang Discussion. ĐÃ SỬA.

Discussion: trả lời trực tiếp câu hỏi, có limitations, kết quả âm được thừa nhận. Sai lệch so với kế hoạch được nêu ở V-C.

## PHẦN 3. KIỂM TRA NỘI DUNG VÀ LOGIC

| Vị trí | Phát biểu ở bản trước | Vấn đề | Trạng thái |
|---|---|---|---|
| VI, small caps | "The deficit is confined to small caps" | CI chứa 0 không chứng minh không có khác biệt | Đổi thành "concentrated" |
| VII-A | "property of the allocation itself" | Không tách được chiến lược và cách mã hóa | Đổi thành "region allocation in this form" |
| VIII | "modern codec remains as accurate or more accurate" | mbt2018 thấp hơn trên OmniMedVQA | Giới hạn ở AVIF và WebP |
| VI-H | U2 làm lớp nền tăng tới "a median of three packets" | Trung vị gộp là 2, trung bình là 3,1 | Đổi thành "about three packets on average" |
| VII-C | Thời gian tìm kiếm 1,4 s và 0,6 s | Trung bình lẫn lần gọi từ cache | Đổi thành 5,4 s và 2,4 s |
| IV-B | Tiết kiệm 147 B (31%) và 169 B | Tính lại trên SLAKE dev cho số khác | Đổi thành 145 B (29%) và 159 B |

Red flag 100%: mọi bài toán đều tối ưu là hợp lý, vì chỉ có 48 biến nhị phân và đã đối chiếu với quy hoạch động.

## PHẦN 4C. TIÊU CHÍ BÀI NGHIÊN CỨU

- Baseline mạnh và công bằng: cùng cap, cùng quy tắc tối đa PSNR, compact container áp dụng cho cả JPEG.
- Ablation tách U1, U2, U3 từng bước.
- Thống kê: bootstrap theo ảnh, 2.000 mẫu, Holm cho P1 đến P3. Phương sai accuracy giữa các lần huấn luyện: KHÔNG TÌM THẤY
  TRONG BẢN THẢO. Mức lo ngại thấp, vì bộ gửi dùng trung bình của ba mạng.
- Limitations: có ở VII-C.

## PHẦN 5. HÌNH, BẢNG, PHƯƠNG TRÌNH

- Chín hình và năm bảng đều được gọi trong văn bản, có caption tự đứng được, bảng dùng booktabs.
- Fig. 4 chia thành ba panel theo tập dữ liệu, màu chỉ hướng của khoảng tin cậy. Caption nêu rõ màu chưa hiệu chỉnh đa kiểm định.
- [ĐX] Table IV và Fig. 4 trùng một phần số liệu. Giữ cả hai vì bảng có p-value và hình có CI của hai tập còn lại.
- Phương trình (1) đến (4) có định nghĩa biến, đơn vị là byte.

## PHẦN 5.5. VỆ SINH MÃ LaTeX

- Không có khối comment lớn, không có \usepackage trong file section, không có em dash trong văn bản.
- Biên dịch: 0 undefined, 1 overfull hbox 1,3 pt, không nhìn thấy khi in.

## PHẦN 6. NGÔN NGỮ

Mười câu đã viết lại:
1. "The work has a reproduced part and a new part." -> "The study makes three contributions."
2. "This section defines the link and the payload" -> "The sender faces a discrete resource allocation problem."
3. "This section describes the datasets and receivers" -> bỏ.
4. "With the link and the cap fixed, the formulation rests on five assumptions." -> "Five assumptions underlie the formulation."
5. "Given these costs, the sender has to decide which crops are worth sending." -> "Ideally, the sender would maximize the
   probability of a correct answer."
6. "Solver status, objective value, and runtime are recorded for every call" -> bỏ, đã có Table II.
7. "The two labels lead to two training targets." -> nêu thẳng target của baseline và của U3.
8. "Two examples show how such choices can help or harm" -> "Fig. 7 shows one success and one failure."
9. "How far these conclusions reach depends on three groups of limitations." -> mở đầu bằng hạn chế cụ thể.
10. "The evidence says that it should not" -> nêu kết quả bằng số.

Năm đoạn đã rút gọn: abstract (câu kiểm tra solver), mở đầu Results, V-F (gộp hai đoạn), VII-A (gộp trả lời và nguyên
nhân), VIII (bỏ danh sách kiểm tra).

Năm chỗ cần tác giả để ý khi đọc lại:
- "Receiver inputs" (V-D) gồm cả ảnh gốc và trường hợp không có ảnh.
- "Primary method" được định nghĩa ở V-C, trước khi dùng trong Results.
- BD-rate tính trên accuracy, không phải PSNR (V-D).
- "Valid payload" trong VI-C nghĩa là có ít nhất lớp nền vừa cap.
- Nhận định rằng các công trình đã xét chưa làm phép so sánh này (cuối II) chỉ đúng trong phạm vi tài liệu được trích dẫn.

## PHẦN 6.5. AI DISCLOSURE VÀ DẤU HIỆU AI

- Must Fix cho tác giả: tuyên bố AI đã được bỏ khỏi bài theo yêu cầu và sẽ được thêm thành trang riêng. Môn học bắt buộc có
  phần này, nên cần thêm trước khi nộp. Bản chi tiết nằm trong ai_use_declaration.md.
- Dấu hiệu văn phong: bản trước có quá nhiều đoạn mở đầu bằng cùng một kiểu câu nối. ĐÃ SỬA.
- Hình là biểu đồ từ dữ liệu và sơ đồ vector, không có ảnh do AI tạo.

## PHẦN 7. KẾ HOẠCH CHỈNH SỬA

1. Tái cấu trúc Introduction theo vấn đề, khoảng trống, mục tiêu, đóng góp. ĐÃ SỬA.
2. Chuyển tái lập và kiểm tra solver sang Section V. ĐÃ SỬA.
3. Mở đầu Results bằng phát hiện chính. ĐÃ SỬA.
4. Chuyển diễn giải sang Discussion. ĐÃ SỬA.
5. Bỏ tiêu đề kiểu checklist trong Discussion. ĐÃ SỬA.
6. Thêm "The Past" vào abstract. ĐÃ SỬA.
7. Giới hạn các phát biểu vượt dữ liệu (Phần 3). ĐÃ SỬA.
8. Viết lại kết luận, thêm bước tiếp theo. ĐÃ SỬA.
9. Đặt tên riêng cho phương pháp chính (BRACE). ĐÃ SỬA.
10. Tác giả đọc lại toàn bài và thêm trang tuyên bố AI theo mẫu của môn học. Chờ tác giả.

Vòng 1 (cấu trúc, mục 1 đến 5) và vòng 2 (nội dung, mục 6 đến 8) đã xong. Vòng 3 còn mục 10.

## PHẦN 8. BẢNG ĐIỂM (0 đến 5)

- Novelty/Significance: 3. Phương pháp là mở rộng gia tăng, giá trị chính nằm ở so sánh và kết quả âm.
- Technical correctness: 4,5.
- Organization/Clarity: 4,5.
- Evidence/Citations: 4,5.
- Reproducibility/Transparency: 5.
- IMRaD Compliance: 4,5.
- AI Disclosure & Integrity: chưa chấm, chờ trang tuyên bố AI.
- Honest Representation: 5.
- Khuyến nghị: Minor revision.

## PHẦN 9. TIN CẬY KHOA HỌC VÀ ĐẠO ĐỨC

- Phần tái lập dựa trên báo cáo trước của chính tác giả, được trích dẫn và tách rõ khỏi phần mới.
- P1 không đạt, U3 không có tác dụng và việc không chuyển giao sang Qwen3-VL đều được báo cáo.
- Dữ liệu công khai, đã khử định danh.

## KẾT LUẬN

Bản thảo đã có cấu trúc và giọng văn của một bài nghiên cứu thực nghiệm. Để nộp, tác giả cần đọc lại toàn bài và thêm
trang tuyên bố AI. Rủi ro lớn nhất còn lại là tác giả không giải thích được một phát biểu khi vấn đáp, nhất là về MCKP, Holm và
so sánh ở cùng PSNR.
