# Báo cáo: Phân loại văn bản trên bộ dữ liệu TREC

- **Bài tập:** Phân loại văn bản bằng phương pháp truyền thống, LLM API, mô hình mở và BERT

## 1. Checklist các yêu cầu

| # | Yêu cầu | Trạng thái | Notebook |
|---|---|---|---|
| 1 | Huấn luyện mô hình phân loại văn bản bằng các phương pháp truyền thống | ✅ Đã làm | `01_traditional.ipynb` |
| 2 | Sử dụng API của LLM để phân loại văn bản | ✅ Đã làm | `02_llm_api.ipynb` |
| 3 | Sử dụng các mô hình mở để phân loại văn bản | ✅ Đã làm | `03_open_model.ipynb`, `scripts/run_open_model.py` |
| 4 | Huấn luyện mô hình phân loại dựa trên kiến trúc BERT | ✅ Đã làm | `04_bert_finetune.ipynb` |
| - | Mã nguồn sạch + notebook sạch (đã chạy, giữ output, không lỗi) | ✅ Đã làm | `textcls/`, `*.ipynb` |
| - | Báo cáo và so sánh kết quả các phương pháp | ✅ Đã làm | `report.md`, `05_comparison.ipynb` |

## 2. Dữ liệu

Bộ dữ liệu **TREC Question Classification** (Li & Roth, 2002), dùng nhãn lớn (coarse) gồm 6 lớp:

| Nhãn | Ý nghĩa | Ví dụ | Train | Test |
|---|---|---|---|---|
| ABBR | Viết tắt | What does NASA stand for? | 86 | 9 |
| DESC | Mô tả, định nghĩa, lý do, cách thức | Why is the sky blue? | 1.162 | 138 |
| ENTY | Thực thể (động vật, màu, món ăn, sự kiện...) | What color is a giraffe's tongue? | 1.250 | 94 |
| HUM | Người, nhóm người, tổ chức | Who invented the telephone? | 1.223 | 65 |
| LOC | Địa điểm | Where is the Eiffel Tower? | 835 | 81 |
| NUM | Giá trị số (ngày, số lượng, khoảng cách...) | How many trees go into paper making in a year? | 896 | 113 |

- Tập train 5.452 câu, tập test chính thức 500 câu (TREC 10).
- Dữ liệu được tải tự động từ trang gốc của Cognitive Computation Group (`textcls/data.py`).
- **Mọi phương pháp đều được đánh giá trên cùng 500 câu test**, không lấy mẫu con.
- Tập test chỉ dùng cho đánh giá cuối.
  Chọn siêu tham số dùng cross-validation trên train (phương pháp 1) hoặc 10% train làm dev (phương pháp 4).
  Ví dụ few-shot cho LLM cũng lấy từ train.
- Dữ liệu lệch lớp: ABBR chỉ có 9 câu test, nên ngoài accuracy báo cáo thêm **macro-F1** (trung bình F1 của 6 lớp, mỗi lớp trọng số như nhau).

## 3. Cài đặt và cách chạy

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace 01_traditional.ipynb   # tương tự cho 02..05
```

Cấu trúc mã nguồn:

| File | Vai trò |
|---|---|
| `textcls/data.py` | Tải và đọc TREC, danh sách nhãn và mô tả nhãn, chọn ví dụ few-shot cố định (seed 42) |
| `textcls/metrics.py` | Hàm đánh giá dùng chung: accuracy, macro-F1, ma trận nhầm lẫn, thời gian, chi phí; lưu `results/metrics/<method>.json` |
| `textcls/llm.py` | Prompt, chuẩn hoá câu trả lời, client Claude (API) và client transformers (mô hình mở), cache dự đoán |
| `textcls/finetune.py` | Fine-tune BERT với HuggingFace `Trainer` |
| `scripts/run_open_model.py` | Chạy mô hình mở trên máy có GPU CUDA |

Môi trường thực nghiệm:

- Phương pháp 1, 2, 4: MacBook Apple Silicon, 16 GB RAM; BERT chạy trên GPU Apple (MPS).
- Phương pháp 3: máy chủ GPU NVIDIA H100 80GB (MIG 7g.80gb) dùng chung với người khác; lúc thực nghiệm chỉ còn trống 3,5 GB VRAM.
- Phương pháp 2 gọi Claude qua `claude -p` (Claude Code CLI, chế độ headless) bằng tài khoản đã đăng nhập; có thể dùng `ANTHROPIC_API_KEY` thay thế (xem `.env.sample`).
  Không có API key nào nằm trong repo.
- Dự đoán của LLM được cache trong `results/predictions/`, nên notebook 2 và 3 chạy lại được mà không cần mạng, API key hay GPU.

## 4. Các phương pháp

### 4.1. Phương pháp truyền thống (notebook 1)

- Biểu diễn: `CountVectorizer` (bag-of-words) hoặc `TfidfVectorizer` (sublinear TF), unigram hoặc unigram+bigram.
- Bộ phân loại: Multinomial Naive Bayes, Logistic Regression, Linear SVM.
- Chọn siêu tham số bằng `GridSearchCV`, 5-fold stratified trên tập train, tiêu chí accuracy.
  Lưới: loại vectorizer × n-gram × (`alpha` ∈ {0.1, 0.5, 1} cho NB; `C` ∈ {10, 100, 1000} cho LR; `C` ∈ {0.1, 1, 10} cho SVM).
- Cấu hình tốt nhất:

| Mô hình | Vectorizer | n-gram | Tham số | CV accuracy |
|---|---|---|---|---|
| Naive Bayes | Count | (1, 2) | alpha = 0.5 | 0.812 |
| Logistic Regression | TF-IDF | (1, 2) | C = 100 | 0.858 |
| Linear SVM | TF-IDF | (1, 2) | C = 10 | 0.866 |

- **Không bỏ stop words.**
  Các từ *what, who, where, when, how many* là tín hiệu quan trọng nhất của bài toán.
  Thí nghiệm phụ: thêm `stop_words="english"` vào Linear SVM tốt nhất làm accuracy giảm từ 0,892 xuống 0,724.

### 4.2. LLM qua API (notebook 2)

- Mô hình: Claude Haiku 5.5 (`claude-haiku-5-5`) và Claude Sonnet 5.5 (`claude-sonnet-5-5`), không huấn luyện.
- System prompt gồm mô tả ngắn của 6 nhãn và yêu cầu trả lời đúng một nhãn; user message là `Question: <câu hỏi>\nLabel:`.
- **Zero-shot:** chỉ có mô tả nhãn.
  **Few-shot:** thêm 18 ví dụ (3 câu mỗi nhãn) chọn ngẫu nhiên có seed từ tập train.
- Câu trả lời được chuẩn hoá bằng regex, lấy nhãn hợp lệ đầu tiên; nếu không có thì tính là sai (`INVALID`).
  Trong thực tế không có câu trả lời nào không hợp lệ.
- Gọi 1 request cho mỗi câu, 8 request song song.
  Chi phí lấy từ trường `total_cost_usd` của API (giá niêm yết).

### 4.3. Mô hình mở (notebook 3)

- Mô hình: **Qwen2.5-0.5B-Instruct** (open-weight, giấy phép Apache-2.0), chạy cục bộ bằng HuggingFace `transformers` trên GPU, bf16, giải mã greedy, batch 16.
- Dùng **đúng cùng prompt, cùng 18 ví dụ few-shot và cùng cách chuẩn hoá** như phần 4.2, để so sánh công bằng giữa mô hình đóng và mô hình mở.
- Prompt được đưa qua chat template của chính mô hình.
- Chạy bằng `scripts/run_open_model.py` trên GPU; dự đoán được cache và notebook 3 đọc lại cache.
- **Giới hạn (cắt giảm phạm vi):** kế hoạch ban đầu là Qwen2.5-7B-Instruct (cần khoảng 16 GB VRAM).
  Trọng số 7B đã tải về nhưng không nạp được lên GPU vì GPU dùng chung chỉ còn trống 3,5 GB, nên bản 7B bị bỏ qua và thay bằng bản 0,5B.
  Mã nguồn hỗ trợ sẵn 7B: chỉ cần chạy `python scripts/run_open_model.py --model Qwen/Qwen2.5-7B-Instruct` trên GPU còn trống.

### 4.4. Fine-tune BERT (notebook 4)

- Mô hình: `distilbert-base-uncased` (66M tham số) và `bert-base-uncased` (110M tham số), thêm một lớp linear phân loại 6 nhãn, fine-tune toàn bộ.
- Train trên 90% tập train, 10% còn lại làm dev để chọn epoch tốt nhất (`load_best_model_at_end`).
- 3 epoch, batch 32, learning rate 5e-5, warmup 10%, weight decay 0,01, `max_length = 64` (câu hỏi TREC dài trung bình khoảng 10 từ).
- Huấn luyện trên GPU Apple (MPS): khoảng 1,2 phút (DistilBERT) và 2,1 phút (BERT-base), tính cả thời gian dự đoán.

## 5. Kết quả so sánh

Tất cả trên 500 câu test TREC.
Thời gian là thời gian thực (wall-clock) để có dự đoán cho 500 câu: với phương pháp có huấn luyện thì gồm cả huấn luyện (và grid search); với LLM là thời gian gọi 500 request.

| Nhóm | Phương pháp | Accuracy | Macro-F1 | Thời gian | Chi phí API |
|---|---|---|---|---|---|
| 4. BERT | BERT-base fine-tune | **0,972** | 0,958 | 129 s (MPS) | 0 |
| 4. BERT | DistilBERT fine-tune | 0,970 | **0,959** | 74 s (MPS) | 0 |
| 2. LLM API | Claude Sonnet 5.5, zero-shot | 0,960 | 0,950 | 204 s | $1,71 |
| 2. LLM API | Claude Sonnet 5.5, few-shot | 0,958 | 0,954 | 201 s | $1,16 |
| 2. LLM API | Claude Haiku 5.5, zero-shot | 0,932 | 0,916 | 167 s | $0,09 |
| 2. LLM API | Claude Haiku 5.5, few-shot | 0,924 | 0,917 | 181 s | $0,06 |
| 1. Truyền thống | TF-IDF + Linear SVM | 0,892 | 0,888 | 3 s (CPU) | 0 |
| 1. Truyền thống | TF-IDF + Logistic Regression | 0,890 | 0,887 | 11 s (CPU) | 0 |
| 1. Truyền thống | Count + Naive Bayes | 0,816 | 0,802 | 5 s (CPU) | 0 |
| 3. Mô hình mở | Qwen2.5-0.5B-Instruct, few-shot | 0,376 | 0,323 | 2 s (H100) | 0 |
| 3. Mô hình mở | Qwen2.5-0.5B-Instruct, zero-shot | 0,342 | 0,382 | 2 s (H100) | 0 |

Với Qwen2.5-0.5B, có 27 câu (zero-shot) và 3 câu (few-shot) trả lời không phải nhãn hợp lệ (ví dụ `HEMO`, `SHAMAN`), được tính là sai.
Thời gian của mô hình mở không gồm thời gian nạp mô hình.

![Accuracy và macro-F1](results/figures/accuracy_f1.png)

### F1 theo từng nhãn

| Phương pháp | ABBR | DESC | ENTY | HUM | LOC | NUM |
|---|---|---|---|---|---|---|
| BERT-base | 0,889 | 0,982 | 0,939 | 0,977 | 0,975 | 0,987 |
| DistilBERT | 0,889 | 0,968 | 0,951 | 0,985 | 0,981 | 0,978 |
| Claude Sonnet, zero-shot | 0,900 | 0,968 | 0,906 | 0,970 | 0,969 | 0,987 |
| Claude Sonnet, few-shot | 0,947 | 0,975 | 0,898 | 0,954 | 0,962 | 0,987 |
| Claude Haiku, zero-shot | 0,842 | 0,944 | 0,849 | 0,937 | 0,943 | 0,978 |
| Claude Haiku, few-shot | 0,900 | 0,936 | 0,827 | 0,922 | 0,938 | 0,978 |
| TF-IDF + Linear SVM | 0,875 | 0,901 | 0,793 | 0,915 | 0,899 | 0,944 |
| TF-IDF + Logistic Regression | 0,875 | 0,901 | 0,800 | 0,922 | 0,888 | 0,934 |
| Count + Naive Bayes | 0,714 | 0,814 | 0,634 | 0,861 | 0,893 | 0,895 |
| Qwen2.5-0.5B, few-shot | 0,082 | 0,014 | 0,355 | 0,103 | 0,794 | 0,588 |
| Qwen2.5-0.5B, zero-shot | 0,667 | 0,000 | 0,328 | 0,114 | 0,761 | 0,423 |

## 6. Phân tích lỗi

![Ma trận nhầm lẫn của phương pháp tốt nhất mỗi nhóm](results/figures/confusion_best.png)

- **ENTY là lớp khó nhất với mọi phương pháp.**
  ENTY là lớp "thực thể khác" rất rộng, nhiều câu dạng *What is ...?* về hình thức giống DESC (định nghĩa).
  Cộng dồn trên 9 phương pháp của nhóm 1, 2, 4, cặp nhầm lẫn nhiều nhất là ENTY → DESC (84 lần), sau đó là DESC → ENTY (32), LOC → ENTY (31) và ENTY → HUM (28).
  Qwen2.5-0.5B được tách riêng vì nó sai quá nhiều và sẽ lấn át thống kê.
- **Câu khó do cách gán nhãn của TREC.**
  4 câu bị cả 9 phương pháp này làm sai, ví dụ *"What is the sales tax in Minnesota?"* và *"What is the electrical output in Madrid, Spain?"* được gán ENTY:other, trong khi hầu hết mô hình (và cả người đọc) nghĩ tới NUM hoặc DESC.
  *"What are the twin cities?"* được gán LOC nhưng các mô hình thường trả lời DESC.
  Đây là giới hạn của nhãn, không hẳn là lỗi của mô hình.
- **Phương pháp truyền thống** dựa vào từ bề mặt: tốt với các mẫu rõ ràng (*how many* → NUM, *who* → HUM) nhưng yếu với ENTY (F1 khoảng 0,80) và với câu hiếm, ví dụ ABBR.
  Naive Bayes kém nhất do giả định độc lập giữa các từ và bị lệch về lớp lớn.
- **LLM** hiểu ngữ nghĩa nên vượt xa phương pháp truyền thống mà không cần huấn luyện.
  Tuy vậy LLM theo "định nghĩa thường thức" của nhãn hơn là quy ước gán nhãn riêng của TREC, nên vẫn thua mô hình fine-tune ở ENTY.
- **Few-shot không giúp tăng accuracy** với Claude ở bài toán này (Haiku 0,932 → 0,924; Sonnet 0,960 → 0,958), chỉ tăng nhẹ macro-F1 nhờ ABBR tốt hơn.
  18 ví dụ ngẫu nhiên quá ít để dạy quy ước ENTY/DESC của TREC.
- **Mô hình mở 0,5B quá nhỏ cho bài toán này.**
  Nó gần như không bao giờ chọn DESC (F1 ≈ 0) mà dồn câu hỏi vào ENTY, ví dụ trả lời *What is an atom?* → ENTY; đôi khi còn bịa nhãn không tồn tại.
  Few-shot giảm số câu trả lời không hợp lệ (27 → 3) nhưng accuracy chỉ tăng từ 0,342 lên 0,376.
  Mô hình chỉ làm tốt các nhãn có dấu hiệu bề mặt rõ như LOC (*where*) và NUM (*how many*).
- **BERT fine-tune** học được chính quy ước gán nhãn từ 5.000 câu train nên đạt kết quả tốt nhất, đặc biệt ở ENTY (F1 0,94-0,95).
- Kết quả fine-tune trên MPS không hoàn toàn tất định giữa các lần chạy (dao động khoảng ±0,002 accuracy) dù đã cố định seed.

## 7. Kết luận

- **Tốt nhất:** fine-tune BERT (accuracy 0,97, macro-F1 0,96), chỉ mất 1-2 phút trên laptop và không tốn chi phí API.
  DistilBERT gần như ngang BERT-base với một nửa thời gian.
- **LLM API** là lựa chọn tốt khi không có dữ liệu gán nhãn: Claude Sonnet zero-shot đạt 0,96 mà không cần huấn luyện, nhưng tốn tiền theo số câu, chậm hơn và phụ thuộc dịch vụ bên ngoài.
  Claude Haiku rẻ hơn khoảng 20 lần, đổi lại accuracy thấp hơn khoảng 3 điểm.
- **Mô hình mở** cho phép chạy cục bộ, không gửi dữ liệu ra ngoài và rất nhanh (500 câu trong khoảng 2 giây trên H100), nhưng chất lượng phụ thuộc mạnh vào kích thước.
  Bản 0,5B chạy được trong 3,5 GB VRAM nhưng chỉ đạt khoảng 0,35-0,38 accuracy, thấp hơn cả Naive Bayes.
  Muốn cạnh tranh với LLM API cần mô hình lớn hơn (7B trở lên) và GPU còn trống tương ứng.
- **Phương pháp truyền thống** (TF-IDF + Linear SVM) vẫn là baseline rất mạnh so với chi phí: 0,89 accuracy, huấn luyện trong vài giây trên CPU.
- Với bài toán có sẵn vài nghìn câu gán nhãn như TREC, fine-tune một mô hình encoder nhỏ cho kết quả tốt nhất trên mọi tiêu chí: độ chính xác, tốc độ dự đoán và chi phí.
