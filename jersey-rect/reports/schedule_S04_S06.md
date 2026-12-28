# Lịch S04–S06 mới

- **Lập:** 21/12/2026 · **Trạng thái:** Chờ thầy xác nhận
- **Giả định:** khoảng 15 giờ/tuần (plan mục giả định); S03 xong 10/12, PR #31 (sửa tiếp #7), #29, #30 sửa xong trong tuần 21–27/12

## Lịch đề xuất

Dời cả khối P1 thêm 5 tuần so với plan (G1 từ 03/01 sang 07/02/2027). Tuần 28/12–03/01 vướng nghỉ Tết Dương lịch nên S04 kéo dài 3 tuần.

| Sprint | Plan cũ | Đề xuất | Đầu ra | Ngày xong dự kiến |
|---|---|---|---|---|
| S04 Baseline 1 (Koshkina) | 23/11 – 06/12 | 21/12/2026 – 10/01/2027 | `baselines/koshkina_wrapper`, chạy val + test một lần, `reports/S04_baseline1.md`, chênh lệch val–test (mục 2 góp ý S03) | 10/01/2027 |
| S05 Baseline 2 (PARSeq fine-tune + vote) | 07/12 – 20/12 | 11/01 – 24/01/2027 | `results/baseline2.csv` 3 seed, độ rộng CI kỳ vọng cho G2 | 24/01/2027 |
| S06 Phân tích lỗi + G1 | 21/12 – 03/01 | 25/01 – 07/02/2027 | taxonomy 200 lỗi gán tay, oracle v0.2 + mốc null, novelty memo | **G1: 07/02/2027** |

## Nơi chạy fine-tune PARSeq ở S05

Fine-tune chạy trên **Kaggle Notebooks**, dữ liệu để ở **dataset private**. RTX 3050 6 GB trên máy cá nhân mới thử inference (`reports/S01.md`), nên chỉ dùng để viết code, chạy thử vài batch và chạy inference.

| Mục | Kế hoạch |
|---|---|
| GPU | T4 ×2, miễn phí, khoảng 30 giờ mỗi tuần, tối đa 12 giờ mỗi phiên (kiểm lại hạn mức trên tài khoản đầu S05) |
| Dữ liệu tải lên | Chỉ crop vùng số từ thư mục train của SoccerNet, kèm file split. Dataset để private, không chia sẻ cho ai |
| Dữ liệu giữ trên máy | SoccerNet test (chạy inference một lần trên máy) và toàn bộ Hockey (tác giả yêu cầu không phân phối lại) |
| Cấu hình thử | PARSeq-S, ảnh 32×128, mixed precision |
| Phiên bị ngắt | Lưu checkpoint sau mỗi epoch, train tiếp được từ checkpoint |

Đầu S05 chạy thử 1 epoch để đo thời gian. S05 có 2 tuần, tức khoảng 60 giờ GPU, nên 3 seed cần nằm trong khoảng 50 giờ (tối đa khoảng 16 giờ mỗi seed) để còn giờ dự phòng. Nếu vượt, giảm số frame lấy mẫu mỗi tracklet, áp dụng như nhau cho cả 3 seed. Kết quả đo ghi vào `reports/S05.md`.
