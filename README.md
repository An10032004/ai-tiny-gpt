# AI Tiny GPT

Dự án học tập xây dựng chatbot Q&A nhỏ gọn bằng **RAG** (Retrieval-Augmented Generation): tìm kiếm ngữ cảnh từ kho tri thức, rồi dùng mô hình **GPT-2** đã fine-tune để sinh câu trả lời.

Phù hợp cho người mới muốn hiểu luồng AI end-to-end mà không cần hạ tầng lớn (OpenAI API, Kubernetes, v.v.).

---

## Tổng quan luồng xử lý

Khi người dùng đặt câu hỏi, hệ thống đi qua **4 bước chính**:

```
Câu hỏi
   │
   ▼
┌─────────────────────┐
│ 1. RETRIEVE         │  Tìm đoạn văn liên quan trong vector DB (Qdrant)
│    embedding/rag.py │
└─────────┬───────────┘
          │ context
          ▼
┌─────────────────────┐
│ 2. BUILD PROMPT     │  Ghép context + câu hỏi thành prompt
│    retriever/       │
│    generate.py      │
└─────────┬───────────┘
          │ prompt
          ▼
┌─────────────────────┐
│ 3. GENERATE         │  GPT-2 fine-tune sinh câu trả lời
│    llm/ai_model.py  │
└─────────┬───────────┘
          │
          ▼
      Câu trả lời
```

### Sơ đồ chi tiết hơn

```mermaid
flowchart LR
    subgraph Offline["Chuẩn bị (chạy một lần)"]
        D[data/*.txt] --> I[embedding/ingest.py]
        I --> Q[(qdrant_db)]
        T[Fine-tune GPT-2] --> M[model/]
    end

    subgraph Online["Khi có câu hỏi"]
        Q2[Câu hỏi] --> R[embedding/rag.py]
        Q --> R
        R --> P[retriever/generate.py]
        P --> G[llm/ai_model.py]
        M --> G
        G --> A[Câu trả lời]
    end
```

---

## Cấu trúc thư mục

```
ai-tiny-gpt/
├── README.md
├── .vscode/settings.json      # Cấu hình Python path cho IDE
└── ai-service/
    ├── data/                  # Kho tri thức (file .txt)
    │   ├── java.txt
    │   ├── spring.txt
    │   └── angular.txt
    ├── model/                 # GPT-2 đã fine-tune (weights + tokenizer)
    └── src/
        ├── app.py             # API FastAPI — endpoint /chat
        ├── schemas.py         # Định nghĩa request/response
        ├── test.py            # Script thử luồng RAG đầy đủ
        ├── embedding/
        │   ├── ingest.py      # Đưa dữ liệu vào Qdrant
        │   └── rag.py         # Tìm kiếm ngữ cảnh theo câu hỏi
        ├── llm/
        │   └── ai_model.py    # Load model & sinh text
        ├── retriever/
        │   └── generate.py    # Ghép context + câu hỏi → prompt
        └── qdrant_db/         # Vector database (tạo sau khi chạy ingest)
```

---

## Các thành phần — giải thích cho người mới

### 1. Kho tri thức (`data/`)

Các file `.txt` chứa thông tin ngắn về Java, Spring Boot, Angular. Đây là nguồn mà hệ thống **tra cứu** trước khi trả lời — không phải model “nhớ” sẵn.

Ví dụ nội dung `spring.txt`:

```
Spring Boot là framework Java.
Spring Boot hỗ trợ Dependency Injection.
Spring Boot giúp xây dựng REST API nhanh chóng.
```

### 2. Index dữ liệu (`embedding/ingest.py`)

**Chạy một lần** (hoặc khi thêm/sửa file trong `data/`):

1. Đọc tất cả file trong `data/`
2. Chuyển mỗi file thành vector bằng model `all-MiniLM-L6-v2` (384 chiều)
3. Lưu vào Qdrant collection `knowledge`

```bash
cd ai-service/src
python embedding/ingest.py
# In ra: DONE
```

### 3. Tìm kiếm ngữ cảnh (`embedding/rag.py`)

Hàm `retrieve_context(query)`:

- Encode câu hỏi thành vector (cùng model embedding)
- Tìm **1 document** gần nhất trong Qdrant (cosine similarity)
- Trả về nội dung text của document đó

### 4. Tạo prompt (`retriever/generate.py`)

Hàm `build_prompt(question)` ghép ngữ cảnh tìm được với câu hỏi:

```
Context:
<nội dung từ Qdrant>

Question:
<câu hỏi người dùng>

Answer:
```

GPT-2 sẽ tiếp tục sinh text sau dòng `Answer:`.

### 5. Sinh câu trả lời (`llm/ai_model.py`)

- Load GPT-2 fine-tune từ `ai-service/model/`
- Model nhỏ: 6 layer, embedding 384 dim (`config.json`)
- `generate_answer(prompt)` dùng sampling (`temperature=0.8`, `top_k=50`, `top_p=0.95`), tối đa 30 token mới

### 6. API (`app.py`)

FastAPI expose endpoint:

| Method | Path   | Body                          | Response        |
|--------|--------|-------------------------------|-----------------|
| POST   | `/chat`| `{ "message": "câu hỏi" }`   | `{ "answer": … }`|

> **Lưu ý:** `app.py` hiện gọi thẳng `generate_answer(message)` — **chưa qua RAG**. Luồng đầy đủ (có retrieve + build prompt) nằm ở `test.py`. Khi tích hợp production, nên gọi `build_prompt()` trước `generate_answer()`.

---

## Luồng chuẩn bị dự án (làm lần đầu)

### Bước 0 — Yêu cầu

- Python 3.10+
- RAM đủ để load GPT-2 + SentenceTransformer (~2–4 GB)

### Bước 1 — Cài môi trường

```bash
cd ai-service
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install fastapi uvicorn transformers sentence-transformers qdrant-client torch
```

### Bước 2 — Index dữ liệu vào Qdrant

```bash
cd src
python embedding/ingest.py
```

Sau bước này, thư mục `src/qdrant_db/` chứa vector database.

### Bước 3 — Thử luồng RAG (khuyến nghị cho người mới)

```bash
cd src
python test.py
```

`test.py` minh họa đúng flow:

```python
question = "Dependency Injection là gì"
prompt = build_prompt(question)   # RAG: tìm context + ghép prompt
answer = generate_answer(prompt)  # GPT-2 sinh câu trả lời
```

Câu hỏi về Dependency Injection sẽ retrieve `spring.txt` vì có dòng liên quan.

### Bước 4 — Chạy API server

```bash
cd src
uvicorn app:app --reload --port 8000
```

Gọi thử:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d "{\"message\": \"Angular là gì?\"}"
```

Docs tự động: http://localhost:8000/docs

---

## Fine-tune GPT-2 (đã có sẵn trong repo)

Thư mục `model/` chứa GPT-2 đã fine-tune (có `trainer_state.json` — 3 epochs, batch size 8). Bước training **không nằm trong source code** của repo này; model đã được export sẵn để bạn tập trung học phần RAG + inference.

Nếu muốn tự train lại, cần:

1. Chuẩn bị dataset dạng text/QA
2. Fine-tune `gpt2` (hoặc `distilgpt2`) bằng Hugging Face `Trainer`
3. Lưu checkpoint vào `ai-service/model/`

---

## Công nghệ sử dụng

| Thành phần      | Công nghệ                          | Vai trò                          |
|-----------------|-------------------------------------|----------------------------------|
| LLM             | GPT-2 (fine-tuned)                  | Sinh câu trả lời                 |
| Embedding       | `all-MiniLM-L6-v2`                  | Chuyển text → vector             |
| Vector DB       | Qdrant (local file `./qdrant_db`)   | Lưu & tìm kiếm ngữ cảnh          |
| API             | FastAPI + Uvicorn                   | Expose HTTP endpoint             |
| Framework ML    | Hugging Face Transformers           | Load model & generate            |

---

## Mở rộng gợi ý (sau khi nắm luồng cơ bản)

1. **Nối RAG vào API** — sửa `app.py` dùng `build_prompt()` thay vì truyền thẳng `message`
2. **Thêm dữ liệu** — bổ sung file `.txt` trong `data/`, chạy lại `ingest.py`
3. **Tăng `limit`** trong `rag.py` — lấy nhiều đoạn context hơn (hiện `limit=1`)
4. **Chunking** — chia document dài thành nhiều đoạn nhỏ trước khi embed
5. **Đổi model** — thử `distilgpt2` hoặc model lớn hơn nếu có GPU

---

## Xử lý lỗi thường gặp

| Lỗi | Nguyên nhân | Cách xử lý |
|-----|-------------|------------|
| `Collection knowledge not found` | Chưa chạy ingest | `python embedding/ingest.py` |
| `No module named ...` | Sai working directory | Chạy lệnh từ `ai-service/src/` |
| Model load chậm / OOM | GPT-2 + embedding cùng lúc | Đóng app khác, hoặc dùng CPU với ít process |
| Câu trả lời không liên quan | API chưa dùng RAG | Dùng flow như `test.py`, hoặc sửa `app.py` |

---

## Tóm tắt nhanh

```
Chuẩn bị:  data/*.txt  →  ingest.py  →  qdrant_db/
Hỏi đáp:   câu hỏi  →  rag.py  →  generate.py  →  ai_model.py  →  trả lời
API:       POST /chat  →  app.py  (cần nối RAG để đầy đủ)
```

Bắt đầu từ `python test.py` để thấy toàn bộ pipeline hoạt động trước khi chạy API.
