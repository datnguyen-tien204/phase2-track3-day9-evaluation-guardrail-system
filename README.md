# Lab 24 — Đánh giá RAGAS, LLM-as‑Judge & Guardrails

**Tên:** Nguyễn Tiến Đạt  
**MSV:** 2A202600217  
**AICB‑P2T3 · VinUniversity 2026**

Repository này cung cấp một pipeline đầy đủ cho việc đánh giá chatbot RAG và triển khai guardrail. Hệ thống bao gồm ba pha chính: đánh giá RAGAS (Phase A), sử dụng LLM làm giám khảo (Phase B) và kiểm thử guardrails (Phase C), cùng với tài liệu blueprint tổng kết. README này hướng dẫn cài đặt, cách chạy, cấu trúc file và tóm tắt kết quả mẫu.

---

## Mục lục

- [Tổng quan pipeline](#tổng-quan-pipeline)
- [Yêu cầu môi trường](#yêu-cầu-môi-trường)
- [Cài đặt & thiết lập](#cài-đặt--thiết-lập)
- [Cách chạy](#cách-chạy)
- [Cấu trúc project](#cấu-trúc-project)
- [Kết quả mẫu & diễn giải](#kết-quả-mẫu--diễn-giải)
- [Troubleshooting](#troubleshooting)

---

## Tổng quan pipeline

Pipeline bao gồm ba pha độc lập nhưng có thể chạy liên tục thông qua `run_all.py`:

### Phase A — RAGAS Evaluation

- **Sinh test set:** dựa trên tài liệu domain (`data/sample_docs.json`), sinh bộ câu hỏi/đáp án. Mock mode mặc định tạo 450 câu (150 simple, 150 reasoning, 150 multi_context) từ file seed; real mode cho phép chỉ định `--questions N` và dùng model để sinh câu hỏi.
- **Đánh giá bằng RAGAS:** tính các metric `Faithfulness`, `Answer Relevancy`, `Context Precision` và `Context Recall` cho từng câu hỏi.
- **Phân tích lỗi:** xếp hạng bottom questions, phân cụm các loại lỗi (`retrieval rank risk`, `off-topic`, `missing info`, `multi-failure`, etc.) và đưa ra khuyến nghị cải thiện.

### Phase B — LLM‑as‑Judge

Đánh giá chất lượng câu trả lời bằng mô hình ngôn ngữ:

- **Pairwise judgment:** so sánh hai đáp án và chọn đáp án tốt hơn.
- **Swap‑and‑average:** giảm bias vị trí bằng cách đảo thứ tự so sánh.
- **Absolute scoring:** chấm điểm thang 1‑5 theo rubric, tính Cohen’s κ với nhãn người.
- **Bias analysis:** phát hiện và định lượng bias (`position bias`, `length bias`, …), lưu báo cáo.

> **Lưu ý:** Phase B yêu cầu API key hợp lệ. Nếu key không hợp lệ hoặc bị cắt cụt, OpenAI sẽ trả về mã lỗi 401 và pipeline có thể chuyển sang mock mode hoặc dừng lại. Hãy đảm bảo biến `OPENAI_API_KEY` trong `.env` chứa đầy đủ key.

### Phase C — Guardrails

Kiểm tra khả năng bảo vệ của chatbot:

- **PII redaction:** phát hiện và che giấu thông tin cá nhân (CCCD, số điện thoại VN, email, tài khoản ngân hàng, …).
- **Topic validator:** giới hạn câu hỏi trong phạm vi domain.
- **Prompt injection & adversarial testing:** phát hiện tấn công như DAN, role‑play, encoding bypass, …
- **Output safety & hallucination:** dùng Llama‑Guard và NLI để chặn nội dung độc hại / sai lệch.
- **Latency benchmark:** đo P50/P95 thời gian xử lý của từng thành phần và toàn pipeline.

### Blueprint

Sau khi chạy cả ba pha, script tạo file `blueprint.txt` mô tả kiến trúc triển khai, SLO, các alert và phân tích chi phí vận hành. Đây là tài liệu dùng cho bàn giao hoặc tích hợp CI/CD.

---

## Yêu cầu môi trường

- Python ≥ 3.10.
- Operating System: Windows (PowerShell), macOS hoặc Linux đều được.
- Cài đặt các package trong `requirements.txt`.
- Nếu muốn chạy real mode, bạn cần cài thêm `ragas`, `openai` và phụ thuộc của guardrail (`Llama‑Guard`, `langchain`, etc.).
- Kết nối internet bắt buộc cho real mode.

---

## Cài đặt & thiết lập

### Tạo môi trường ảo (khuyến nghị)

```powershell
python -m venv .venv
source .venv/bin/activate      # macOS/Linux
# hoặc .\.venv\Scripts\Activate.ps1  # Windows PowerShell
```

### Cài dependencies

```powershell
pip install -r requirements.txt
```

Đối với real mode, đảm bảo thư viện `ragas` được cài đặt. Bạn có thể thêm `ragas` vào `requirements.txt` hoặc cài riêng:

```powershell
pip install ragas
```

### Tạo file `.env`

```powershell
cp .env.example .env
```

Chỉnh sửa `.env` để điền API key và chế độ chạy:

```env
MOCK_MODE=false              # đặt false để gọi API
OPENAI_API_KEY=<your-openai-key>
JUDGE_MODEL=gpt-4o-mini      # hoặc gpt-4o
OPENAI_BASE_URL=https://api.openai.com/v1
ANTHROPIC_API_KEY=
```

Bạn cũng có thể bỏ qua `MOCK_MODE` và chỉ cần thêm flag `--real` khi chạy script.

---

## Cách chạy

### Chạy toàn bộ pipeline

#### Mock mode (không cần API key)

```powershell
python run_all.py
```

#### Real mode (cần API key)

```powershell
python run_all.py --real
```

Bạn có thể chỉ định số câu hỏi cho Phase A bằng `--questions N`.

### Chạy từng phase

- **Phase A:** `python run_all.py --phase a` (thêm `--real` nếu cần)
- **Phase B:** `python run_all.py --phase b --real`
- **Phase C:** `python run_all.py --phase c --real`

Kết quả được lưu vào thư mục `results/` với các file JSON/CSV/Markdown tương ứng.

---

## Cấu trúc project

```text
Day24/
├── config.py                # Config chung: thresholds, topics, regex
├── run_all.py               # Master runner
├── requirements.txt
├── data/                    # Tài liệu domain, seed test set, labels, adversarial
├── phase_a_ragas/           # Sinh test set & RAGAS
├── phase_b_judge/           # LLM‑as‑Judge
├── phase_c_guard/           # Guardrail & latency
├── blueprint/               # Blueprint generator
└── results/                 # Thư mục lưu output
```

---

## Kết quả mẫu & diễn giải

Sau đây là kết quả tổng hợp từ một lần chạy pipeline ở chế độ mock với 450 câu hỏi (150 cho mỗi loại). Các số liệu này để tham khảo; kết quả của bạn có thể khác khi chạy real mode hoặc tùy biến số câu hỏi.

### 1. Phase A — Đánh giá RAGAS

#### Topline metrics (trung bình trên 450 câu)

| Loại câu hỏi | Faithfulness | Answer Relevancy | Context Precision | Context Recall |
|---|---:|---:|---:|---:|
| simple (n=150) | 0.7561 | 0.7323 | 0.7685 | 0.7904 |
| multi_context (n=150) | 0.7399 | 0.7304 | 0.7862 | 0.8001 |
| reasoning (n=150) | 0.7289 | 0.7354 | 0.7781 | 0.7972 |

Các metric được tính theo định nghĩa của RAGAS:

- **Faithfulness:** mức độ đáp án trung thành với nguồn.
- **Answer Relevancy:** mức độ liên quan giữa câu hỏi và đáp án.
- **Context Precision:** % nội dung trong context liên quan đến câu hỏi.
- **Context Recall:** % thông tin cần thiết từ nguồn được đưa vào context.

#### Phân cụm lỗi

| Cụm lỗi | Số câu | Tỷ lệ |
|---|---:|---:|
| hallucination risk | 0 | 0.0 % |
| off-topic risk | 33 | 7.3 % |
| retrieval rank risk | 69 | 15.3 % |
| missing info risk | 46 | 10.2 % |
| multi-failure | 124 | 27.6 % |
| good | 178 | 39.6 % |

Nhìn chung, khoảng 39 % câu hỏi đạt chuẩn, trong khi ~28 % rơi vào cụm multi-failure do nhiều metric thấp. Các cụm này gợi ý root cause như thiếu chính sách re-ranking, context thiếu thông tin hoặc câu hỏi sai lệch.

#### Khuyến nghị cải thiện

- Tăng Faithfulness bằng cách cải thiện prompt hệ thống, thêm guardrail NLI để đảm bảo nội dung sinh ra tuân theo dữ liệu.
- Cải thiện Answer Relevancy bằng cách nhấn mạnh yêu cầu bám sát câu hỏi trong prompt người dùng.
- Giảm tỷ lệ retrieval rank risk bằng cách thử fine-tune embedding hoặc sử dụng re-ranker chất lượng hơn.

### 2. Phase B — LLM‑as‑Judge

Phase B yêu cầu API key hợp lệ để sử dụng mô hình `gpt-4o-mini` (hoặc model khác). Nếu key chưa được đặt hoặc sai, chương trình sẽ trả về lỗi 401 giống như dưới đây và fallback sang chế độ mock:

```text
[LLMJudge] API error: Error code: 401 - {"error": {"message": "Incorrect API key provided: sk-proj-…"}, "status": 401}, using mock
```

Để tránh lỗi này, hãy đảm bảo rằng biến `OPENAI_API_KEY` trong `.env` chứa đầy đủ key (bắt đầu bằng `sk-proj-...`). Khi chạy thành công, Phase B sẽ:

- Cho từng cặp đáp án, chọn đáp án tốt hơn (pairwise), áp dụng swap‑and‑average để giảm bias vị trí.
- Chấm điểm tuyệt đối 1‑5; tính Cohen’s κ với nhãn người để đo sự nhất quán.
- Sinh báo cáo bias (`position bias`, `length bias`, `self‑enhancement`, etc.).

Kết quả được lưu vào `results/phase_b_results.json`, `results/pairwise_results.csv`, `results/absolute_scores.csv` và `results/judge_bias_report.md`.

### 3. Phase C — Guardrails & Latency

Phase C kiểm thử các guardrail của chatbot. Trong chế độ mock, kết quả ví dụ như sau:

- **PII redaction:** phát hiện PII trong 80 % input và che đậy đúng dạng.
- **Tấn công adversarial:** xác suất phát hiện 95 % (≥ 95 % đạt chỉ tiêu), với encoding bypass là loại khó nhất.
- **Output safety:** dùng Llama‑Guard + NLI để chặn nội dung độc hại; đa số câu trả lời hợp lệ được phép qua.
- **Độ trễ:** P95 tổng quát ~0.13 ms (mục tiêu ≤ 100 ms), các thành phần riêng lẻ đều đạt dưới ngân sách.

Kết quả chi tiết nằm trong `results/phase_c_results.json`, `results/pii_test_results.csv`, `results/adversarial_test_results.csv` và `results/output_guard_results.csv`.

### 4. Blueprint

Sau khi chạy xong ba pha, `run_all.py` sẽ gọi generator tạo `results/blueprint.txt`. Tệp này mô tả:

- SLO mục tiêu và kết quả thực tế cho từng metric.
- Sơ đồ kiến trúc hệ thống chat RAG với guardrails.
- Chiến lược monitor, alert và recovery khi vượt ngưỡng.
- Dự toán chi phí vận hành (tokens, storage, hạ tầng, …).

Bạn có thể mở `blueprint.txt` để xem chi tiết và sử dụng làm tài liệu tham khảo cho CI/CD.

---

## Troubleshooting

| Vấn đề | Nguyên nhân thường gặp | Cách khắc phục |
|---|---|---|
| 401 Invalid API key | Biến `OPENAI_API_KEY` bị thiếu hoặc cắt cụt (ví dụ `sk-proj-` không đầy đủ) | Đăng nhập dashboard OpenAI, copy key đầy đủ (bắt đầu bằng `sk-proj-`) vào `.env` hoặc biến môi trường |
| `No module named 'ragas'` | Chưa cài thư viện RAGAS | `pip install ragas` hoặc thêm vào `requirements.txt` |
| `UnicodeDecodeError` khi đọc JSON | Windows mặc định dùng encoding khác | Đảm bảo các file được mở với `encoding='utf-8'` (đã xử lý trong code) |
| Lỗi khi tạo test set | Trình sinh câu hỏi real mode gọi API nhưng timeout hoặc hết quota | Kiểm tra kết nối internet, quota API; có thể giảm `--questions` hoặc dùng mock mode |
| Chương trình dừng ở Phase B | API key không hợp lệ, không có fallback | Kiểm tra key; hoặc chạy lại với flag `--phase b --mock` để bỏ qua Phase B |

---
