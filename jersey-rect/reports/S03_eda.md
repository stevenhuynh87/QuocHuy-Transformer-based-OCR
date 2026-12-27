# Báo cáo Sprint S03: EDA và bộ đánh giá

- **Thời gian:** 09/11/2026 – 22/11/2026 (thực hiện 07/12/2026)
- **Người thực hiện:** Huỳnh Quốc Huy
- **Số liệu:** `notebooks/01_eda.ipynb`; hình ở `reports/figures/S03_*.png`

## Kết quả

- [x] `docs/protocol.md` v1.1 (sửa theo góp ý PR #30): metric, nhãn −1, cách tách val, frame accuracy, oracle, thống kê; thầy đã xác nhận ngày 25/12/2026 (mục 10 của protocol)
- [x] `data/soccernet_jersey.py`: chế độ frame và tracklet; tách val theo khối 100 id liên tiếp (1.127 / 300, protocol v0.2); kiểm tra không rò rỉ mỗi lần đọc split
- [x] `eval/metrics.py`: tracklet accuracy, báo cáo lỗi chi tiết, frame accuracy, oracle, majority vote, bootstrap CI, McNemar
- [x] Test: 43 test pass (`reports/logs/S03_pytest.txt`), gồm 26 test metric, 12 test loader (dataset giả và file split đã commit) và 5 test seed
- [x] Note R07, R08, R39

## 1. SoccerNet: quy mô và nhãn

| Split | Tracklet | Frame | Frame/tracklet (median, p10–p90) | −1 | 1 chữ số | 2 chữ số | Số lớp |
|---|---:|---:|---|---:|---:|---:|---:|
| train | 1.427 | 733.001 | 544 (209–750) | 403 (28,2%) | 398 | 626 | 44 |
| test | 1.211 | 564.547 | 490 (150–750) | 355 (29,3%) | 248 | 608 | 48 |
| challenge | 1.426 | 748.666 | 561 (219–750) | ẩn | | | |

- Tracklet dài tối đa 750 frame (bị cắt ở mốc này); 5–10 tracklet mỗi split chỉ có ≤ 10 frame.
- Tracklet −1 ngắn hơn: median 446 so với 584 frame (train).
- Phân bố số lệch mạnh: 10 số phổ biến nhất chiếm 55% tracklet có số (train). Số nhiều nhất: 10, 1, 9, 14, 8.
- **10 số chỉ có ở test** (12, 43, 45, 53, 59, 60, 69, 76, 78, 99), nhưng chỉ ứng với 16 tracklet (1,3% test). Mô hình phân loại 100 lớp mất tối đa 1,3 điểm vì lý do này; ảnh hưởng nhỏ hơn S02 dự đoán.
- Theo chữ số: hàng chục 7 và 9 gần như không có ở train (1 tracklet mỗi loại) nhưng test có 17 tracklet hàng chục 9. Hàng đơn vị 8 và 9 hiếm ở test. Bộ nhận dạng theo chữ số (PARSeq) vẫn thấy đủ 10 chữ số ở vị trí khác nên chịu được.

## 2. Phát hiện quan trọng: tracklet quả bóng mang nhãn số

Khi đo kích thước crop, 83 tracklet train và 64 tracklet test có đường chéo median dưới 40 px. Xem ảnh mẫu thì phần lớn là **quả bóng**, không phải cầu thủ, nhưng chúng mang nhãn số:

| Split | Tracklet nhỏ | Nhãn 1 | Nhãn 2 | Nhãn 3 | Nhãn −1 | Tỷ lệ tracklet nhãn 1 là bóng |
|---|---:|---:|---:|---:|---:|---:|
| train | 83 (5,8%) | 57 | 13 | 0 | 13 | 57/72 (79%) |
| test | 64 (5,3%) | 49 | 8 | 1 | 6 | 49/58 (84%) |
| challenge | 80 (5,6%) | ẩn | | | | |

Nhãn −1 trong nhóm này chủ yếu là cầu thủ ở rất xa. R06 phát hiện bóng theo kích thước; R07 bỏ chúng khỏi train hoặc gán nhãn 1 khi suy luận. Hệ quả:
- Một luật kích thước đơn giản "đoán 1" đã đúng khoảng 49/1.211 = 4% test. Mọi mô hình phải xử lý nhóm này giống nhau thì so sánh mới công bằng.
- Đã chốt trong protocol (mục 5.1): metric chính vẫn tính mọi tracklet; báo cáo thêm accuracy trên tập "bỏ tracklet nhỏ", tức bỏ các tracklet trong `data/splits/soccernet_small_tracklets.json`. Ngưỡng 40 px chốt dựa trên train: mọi tracklet nhỏ nhãn 1 hoặc 2 ở train đều dưới 35 px, từ 35 đến 60 px không có tracklet nào nhãn 1 hoặc 2.
- Lớp "1" ở train chỉ còn 15 tracklet cầu thủ thật, không phải 72.

## 3. Độ phân giải và legibility

| | Rộng median (p10–p90) | Cao median (p10–p90) |
|---|---|---|
| train | 44 px (26–62) | 96 px (60–130) |
| test | 48 px (30–70) | 106 px (67–150) |
| challenge | 42 px (24–61) | 92 px (58–134) |

Tỷ lệ −1 giảm rõ khi crop lớn lên. Ngưỡng nhóm là tứ phân vị chiều cao của train, áp nguyên cho test (protocol mục 5.2):

| Chiều cao h | < 78,5 px | 78,5–96,5 px | 96,5–113,5 px | ≥ 113,5 px |
|---|---:|---:|---:|---:|
| Tỷ lệ −1 ở train | 54,5% | 31,4% | 14,6% | 12,8% |
| Tỷ lệ −1 ở test | 44,1% | 42,1% | 26,6% | 18,3% |
| Số tracklet test | 195 | 247 | 293 | 476 |

Độ phân giải là yếu tố chính quyết định đọc được hay không. Điều này ủng hộ việc đánh giá H3 theo nhóm độ phân giải (protocol mục 5.2), và cảnh báo: crop cao ~100 px phải phóng lên 256×192 cho ViTPose (R39), chưa biết pose còn ổn không (đo ở S08).

## 4. Thứ tự id và tách val (cập nhật 20/12/2026, protocol v0.2)

**Id tracklet đi theo thứ tự clip.** SoccerNet không cho id trận, nhưng:
- Mỗi clip tracking có một tracklet quả bóng. Các tracklet bóng (nhãn 1 hoặc 2, đường chéo < 40 px) cách nhau median 22 id ở cả train (70 tracklet) và test (57 tracklet), nên khoảng 22 id liên tiếp là một clip.
- Độ giống histogram màu giữa hai tracklet giảm dần theo khoảng cách id (train): 0,80 (cách 1 id) → 0,75 (10) → 0,71 (50) → 0,64 (200), so với 0,59 cho cặp ngẫu nhiên. Test cho cùng xu hướng.

Vì vậy tách val ngẫu nhiên theo tracklet (v0.1) đặt tracklet cùng clip, cùng cầu thủ, cùng camera ở cả train và val. Protocol v0.2 tách theo khối 100 id liên tiếp (seed 0):

| Split | Train | Val | −1 ở val | Lớp ở val | Val có tracklet train gần trùng (độ giống > 0,95) |
|---|---:|---:|---:|---:|---:|
| v0.1 phân tầng theo nhãn | 1.142 | 285 | 28,4% | 37 | 68,8% |
| **v0.2 khối 100 id** | **1.127** | **300** | 26,0% | 35 | **38,0%** |

Mọi lớp ở val v0.2 đều có ở train. Độ giống màu chỉ là thước đo thô (hai trận có cùng màu áo cũng giống nhau), nên val v0.2 vẫn có thể lạc quan; S04 đo chênh lệch accuracy giữa val và test.

## 5. Hockey

| | Legibility: ảnh (đọc được) | Jersey: ảnh có nhãn | Số lớp | 1 chữ số |
|---|---|---:|---:|---:|
| train | 94.036 (5,0%) | 3.531 | 54 | 15,6% |
| val | 14.137 (6,5%) | 233 | 12 | 33,0% |
| test | 24.809 (8,7%) | 486 | 50 | 16,3% |

- Crop vùng số rất nhỏ: median khoảng 38×44 px. Ảnh cầu thủ median 64×135 px, lớn hơn SoccerNet.
- 12 số chỉ có ở jersey test.
- Split của tác giả **không hoàn toàn tách theo trận**: trận `PIT` có ở cả legibility val và test, và ở cả jersey train và test. Vẫn dùng nguyên split để so với R06, có ghi chú.
- Xác nhận lại các lỗi đã ghi ở S02: 1 dòng thiếu nhãn ở legibility val; 19/178/10 ảnh jersey không có trong file nhãn.

## 6. Bộ đánh giá

- Metric chính khớp cách chấm của SoccerNet (R08) và code của R06: −1 là một lớp, thiếu dự đoán tính −1, so theo số nguyên.
- Frame accuracy dùng label yếu (mỗi frame mượn nhãn tracklet), chỉ trên tracklet có số; là cận dưới, chỉ để so nội bộ.
- Oracle-frame accuracy cho G1 (v0.2): chỉ tính trên frame qua legibility filter, so với mốc null (xáo trộn dự đoán giữa các tracklet), báo riêng tracklet có số và −1 (`oracle_report`).
- Bootstrap theo cặp và McNemar cho G2.

## Phát hiện so với plan

- Plan chưa tính đến tracklet quả bóng mang nhãn 1/2 (~5% mỗi split).
- R07 dùng SoccerNet test để chọn mô hình; số test của R07 lạc quan. R08 ghi số tracklet các split khác với bản phát hành trên Hugging Face (2.853 + 1.211 so với 1.427 / 1.211 / 1.426).


## Thầy đã xác nhận (25/12/2026)

Cách tách val theo khối 100 id và định nghĩa oracle mới (`docs/protocol.md` mục 10). Phân bố label sau khi tách và 17 lớp test không có ở val: protocol mục 2.1.
