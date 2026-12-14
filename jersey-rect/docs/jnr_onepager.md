# Jersey Number Recognition (JNR): tóm tắt 1 trang

## Bài toán

- **Đầu vào:** ảnh cắt một cầu thủ (cấp ảnh), hoặc một tracklet gồm nhiều frame của cùng một cầu thủ (cấp tracklet).
- **Đầu ra:** số áo 0–99, hoặc "không đọc được" (−1).
- **Vì sao khó:**
  - Số áo nhỏ, độ phân giải thấp, đặc biệt khi quay từ camera toàn cảnh.
  - Ảnh bị nhòe chuyển động, cầu thủ đổi tư thế, góc nhìn méo, áo có nếp gấp.
  - Bị cầu thủ khác che, hoặc tự che khi xoay người.
  - Phần lớn frame không thấy số: khoảng 95% ảnh hockey là không đọc được (R06), khoảng 90% ảnh của SJN-210K là mẫu âm (R02).
  - Phân bố lớp rất lệch: tỷ lệ giữa lớp nhiều nhất và ít nhất là 86 (R01) và 92 (R04).

## Dataset chính

| Dataset | Môn | Quy mô | Đơn vị đánh giá | Nguồn |
|---|---|---|---|---|
| SoccerNet jersey | Bóng đá | 4.064 tracklet, ~2,05M frame | tracklet | R06 |
| Hockey (Koshkina & Elder) | Khúc côn cầu | 132.983 ảnh legibility, 4.250 ảnh có số | ảnh | R06 |
| Hockey NHL (Vats et al.) | Khúc côn cầu | 54.251 ảnh, 81 lớp, chưa công khai | ảnh | R04 |
| SJN-210K | Bóng đá | 215.036 ảnh, ~90% âm | ảnh | R02 |
| Gerke | Bóng đá | ~8.000 ảnh, không công khai | ảnh | R01 |

## Các hướng tiếp cận và SOTA

| Mã | Paper | Ý tưởng chính | Kết quả chính (ghi rõ dataset/protocol) |
|---|---|---|---|
| R01 | Gerke et al. 2015 | CNN nhỏ, phân loại holistic (mỗi số một lớp) | 0,83 acc, dataset riêng; 32,57% SoccerNet test |
| R02 | Li et al. 2018 | CNN + STN, bán giám sát bằng nhãn tứ giác | 0,867 number acc trên SJN-210K; 47,85% SoccerNet test |
| R03 | Liu & Bhanu 2019 | Faster R-CNN, RPN 3 lớp, dùng pose để định vị chữ số | 92,14% number acc trên dataset 3.567 ảnh |
| R04 | Vats et al. 2021 | ResNet34, loss multi-task (holistic + digit-wise) | 89,6% acc trên NHL 54K ảnh; 46,73% SoccerNet test |
| R06 | Koshkina & Elder 2024 | ReID lọc → legibility → pose crop → PARSeq → gộp | 91,4% hockey (ảnh); **87,45%** SoccerNet test, 79,31% challenge |

Các con số đo trên dataset và protocol khác nhau nên không so trực tiếp được. Chỉ dòng SoccerNet (số do Balaji et al. cài lại, trích trong R06) là cùng protocol.

**SOTA hiện tại (theo các paper đã đọc):** pipeline của R06, 87,45% trên SoccerNet test. Hướng đi đã chuyển từ train bộ phân loại riêng sang fine-tune mô hình scene text recognition (PARSeq).

## 3 câu hỏi mở

1. **Nắn ảnh trước khi đọc có giúp không?**
2. **Gộp thông tin nhiều frame ở mức đặc trưng có tốt hơn bỏ phiếu ở mức nhãn không?**
3. **Khâu legibility ảnh hưởng tới kết quả cuối bao nhiêu?**
