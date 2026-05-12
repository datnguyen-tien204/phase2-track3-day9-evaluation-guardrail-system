# Failure Cluster Analysis

## Bottom 10 Questions

| # | ID | Question (rút gọn) | Type | Faithfulness | Answer Rel. | Context Prec. | Context Rec. | Avg | Cluster |
|---|---|---|---|---|---|---|---|---|---|
| 1 | q002 | VinERP có bao nhiêu doanh nghiệp đang sử… | simple | 0.32 | 0.51 | 0.63 | 0.78 | 0.56 | C2 |
| 2 | q017 | VinTech được thành lập vào năm nào? | simple | 0.46 | 0.51 | 0.63 | 0.66 | 0.57 | C2 |
| 3 | q005 | Chính sách hoàn tiền của VinTech áp dụng… | simple | 0.26 | 0.46 | 0.94 | 0.75 | 0.60 | C2 |
| 4 | q011 | Tại sao VinTech lại đặt mục tiêu IPO vào… | reasoning | 0.36 | 0.58 | 0.66 | 0.87 | 0.62 | C2 |
| 5 | q044 | VinERP có bao nhiêu doanh nghiệp đang sử… | simple | 0.44 | 0.42 | 0.94 | 0.67 | 0.62 | C2 |
| 6 | q043 | Doanh thu năm 2023 của VinTech là bao nh… | simple | 0.45 | 0.45 | 0.79 | 0.87 | 0.64 | C2 |
| 7 | q050 | Chính sách hoàn tiền của VinTech như thế… | multi_context | 0.51 | 0.56 | 0.91 | 0.76 | 0.69 | C2 |
| 8 | q038 | VinCloud ra mắt vào năm nào? | simple | 0.56 | 0.51 | 0.90 | 0.82 | 0.70 | C2 |
| 9 | q009 | Tại sao VinTech sử dụng mã hóa AES-256 c… | reasoning | 0.72 | 0.72 | 0.64 | 0.73 | 0.70 | C3 |
| 10 | q024 | VinTech được thành lập vào năm nào và bở… | multi_context | 0.83 | 0.65 | 0.71 | 0.66 | 0.71 | C2 |

## Clusters Identified
### Cluster C1: good
**Pattern:** Hiệu suất ổn định (PASS)
**Examples:**
- VinAI Platform hỗ trợ bao nhiêu model deployments trong gói …
- Chính sách hoàn tiền của VinTech là gì?
- Tại sao VinTech lại đặt mục tiêu IPO vào Q3 2025?
**Root cause:** Các metric đều đạt ngưỡng.
**Proposed fix:**
- Không cần thay đổi

### Cluster C2: Multi‑failure (≥2 metrics fail)
**Pattern:** Cùng lúc có nhiều vấn đề: hallucination + off-topic + precision/recall.
**Examples:**
- VinTech được thành lập vào năm nào? [đã chỉnh sửa]
- VinERP có bao nhiêu doanh nghiệp đang sử dụng?
- Chính sách hoàn tiền của VinTech áp dụng trong bao lâu?
**Root cause:** Hệ thống retrieval & generation tổng thể yếu, không tối ưu cho ngữ cảnh phức tạp.
**Proposed fix:**
- Tổng hợp tất cả các biện pháp trên
- Huấn luyện lại embedding và cấu hình re-ranker
