# Phân loại câu hỏi TREC: truyền thống, LLM API, mô hình mở, BERT

So sánh 4 nhóm phương pháp phân loại văn bản trên bộ dữ liệu **TREC** (6 nhãn lớn, 5.452 câu train, 500 câu test).
Mọi phương pháp được đánh giá trên **cùng 500 câu test**.
Báo cáo chi tiết và bảng so sánh: [report.md](report.md).

| Notebook | Nội dung |
|---|---|
| `01_traditional.ipynb` | Bag-of-Words / TF-IDF + Naive Bayes, Logistic Regression, Linear SVM, grid search 5-fold |
| `02_llm_api.ipynb` | Claude Haiku / Sonnet qua API, zero-shot và few-shot |
| `03_open_model.ipynb` | Qwen2.5-0.5B-Instruct (open-weight) với transformers trên GPU, zero-shot và few-shot |
| `04_bert_finetune.ipynb` | Fine-tune DistilBERT và BERT-base |
| `05_comparison.ipynb` | Bảng so sánh, F1 theo nhãn, ma trận nhầm lẫn, phân tích lỗi |

Mã dùng chung nằm trong `textcls/`:
`data.py` (tải và đọc TREC, chọn ví dụ few-shot), `metrics.py` (đánh giá thống nhất, lưu kết quả), `llm.py` (prompt, client Claude và transformers, cache dự đoán), `finetune.py` (fine-tune BERT).

## Cài đặt

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Dữ liệu TREC được tự động tải về `data/trec/` ở lần chạy đầu (không commit vào git).

## Chạy

Chạy notebook theo thứ tự từ thư mục gốc của repo, ví dụ:

```bash
jupyter nbconvert --to notebook --execute --inplace 01_traditional.ipynb
```

- **Notebook 2 (LLM API)** gọi Claude qua `claude -p` (Claude Code CLI) với tài khoản đã đăng nhập, hoặc `ANTHROPIC_API_KEY` nếu đặt trong `.env` (xem `.env.sample`).
  Dự đoán đã được cache trong `results/predictions/`, nên notebook chạy lại được mà không cần mạng hay API key.
- **Notebook 3 (mô hình mở)** cần GPU CUDA khi chưa có cache.
  Có thể chạy riêng `python scripts/run_open_model.py --model Qwen/Qwen2.5-0.5B-Instruct` (hoặc `Qwen/Qwen2.5-7B-Instruct` nếu GPU còn trống ~16 GB) trên máy GPU rồi chép `results/` về.
  Nếu mạng chặn kho Xet của Hugging Face, đặt `HF_HUB_DISABLE_XET=1`.
  Cache đã có sẵn trong repo, nên notebook chạy lại được trên máy không có GPU.
- **Notebook 4 (BERT)** chạy trên Apple Silicon (MPS), CUDA hoặc CPU; khoảng 5 phút trên MacBook M-series.
- **Notebook 5** chỉ đọc `results/metrics/*.json`.

## Cấu trúc kết quả

- `results/metrics/<method>.json`: accuracy, macro-F1, thời gian, chi phí, ma trận nhầm lẫn và dự đoán của từng phương pháp.
- `results/predictions/<method>.json`: câu trả lời thô của từng LLM cho từng câu hỏi (cache).
