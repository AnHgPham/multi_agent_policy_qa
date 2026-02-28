# 🤖 Multi-Agent Policy QA System

Hệ thống hỏi đáp chính sách (Policy QA) sử dụng kiến trúc **Multi-Agent** với khả năng xác minh câu trả lời tự động.

> **Topic 6**: Research multi-agent and build a multi-agent system for Policy QA + Verification
>
> **Dựa trên**: AI Engineering - Building Applications with Foundation Models (Chip Huyen)

---

## 🚀 Bắt đầu nhanh

### Yêu cầu

- **Python 3.11** (khuyến nghị) hoặc 3.10+
- **8GB+ RAM**
- **GPU NVIDIA** (khuyến nghị, không bắt buộc — hệ thống chạy được trên CPU)
- **Git**

### Cài đặt và chạy

```bash
# 1. Clone repo
git clone https://github.com/AnHgPham/multi_agent_policy_qa.git
cd multi_agent_policy_qa

# 2. Tạo virtual environment
python -m venv venv

# 3. Kích hoạt venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Windows CMD:
venv\Scripts\activate.bat
# Linux / macOS:
source venv/bin/activate

# 4. Cài dependencies
pip install -r requirements.txt

# 5. Thêm tài liệu chính sách (PDF/DOCX/TXT) vào thư mục data/policy_documents/
#    (project đã có sẵn sample_policy.txt để test)

# 6. Build vector database
python load_documents.py

# 7. Chạy giao diện web
streamlit run app.py
```

Mở trình duyệt tại **http://localhost:8501**

> **Lưu ý lần đầu**: Hệ thống sẽ tự động tải model AI từ HuggingFace (~300MB).
> Quá trình này mất 2-5 phút tùy tốc độ mạng, chỉ cần tải 1 lần duy nhất.

---

## 📋 Mục lục

- [Bắt đầu nhanh](#-bắt-đầu-nhanh)
- [Tổng quan](#-tổng-quan)
- [Kiến trúc hệ thống](#-kiến-trúc-hệ-thống)
- [Các Agent chi tiết](#-các-agent-chi-tiết)
- [Cách sử dụng](#-cách-sử-dụng)
- [Cấu trúc thư mục](#-cấu-trúc-thư-mục)
- [Test Set & Evaluation](#-test-set--evaluation)
- [So sánh với Single-Agent](#-so-sánh-với-single-agent)
- [Troubleshooting](#-troubleshooting)

---

## 🎯 Tổng quan

### Vấn đề cần giải quyết

Các hệ thống RAG truyền thống gặp nhiều hạn chế khi xử lý tài liệu chính sách:

| Vấn đề | Mô tả |
|--------|-------|
| **Thiếu kiểm chứng** | Câu trả lời có thể chứa hallucination |
| **Không có citation** | Khó truy xuất nguồn gốc thông tin |
| **Xử lý đơn giản** | Không phân tích độ phức tạp của câu hỏi |
| **Thiếu linh hoạt** | Không thể từ chối hoặc yêu cầu làm rõ |

### Giải pháp: Multi-Agent System

Hệ thống sử dụng **4 agents chuyên biệt** phối hợp tuần tự:

```
┌─────────────────────────────────────────────────────────────────┐
│                         USER QUESTION                           │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                    🧠 PLANNER AGENT                             │
│         Phân tích câu hỏi, chia nhỏ thành sub-questions        │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                    🔍 RETRIEVER AGENT                           │
│         Tìm kiếm tài liệu liên quan từ Vector DB               │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                    ✍️ ANSWERER AGENT                            │
│         Tổng hợp câu trả lời từ evidence + citations           │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                    ✅ VERIFIER AGENT                            │
│         Xác minh chất lượng → ACCEPT / REFUSE / CLARIFY        │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                       FINAL RESPONSE                            │
│              Answer + Citations + Verification Status           │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🏗 Kiến trúc hệ thống

### Technology Stack

```
┌──────────────────────────────────────────────────────────────┐
│                        UI Layer                               │
│                    Streamlit (app.py)                        │
├──────────────────────────────────────────────────────────────┤
│                    Orchestration Layer                        │
│              MultiAgentOrchestrator                          │
├──────────────────────────────────────────────────────────────┤
│                      Agent Layer                              │
│    Planner │ Retriever │ Answerer │ Verifier                │
├──────────────────────────────────────────────────────────────┤
│                      Tools Layer                              │
│      search_index │ summarize_text │ format_answer          │
├──────────────────────────────────────────────────────────────┤
│                    Foundation Layer                           │
│   Transformers │ ChromaDB │ SentenceTransformers │ Pydantic │
└──────────────────────────────────────────────────────────────┘
```

### Design Patterns

| Pattern | Mô tả | Áp dụng |
|---------|-------|--------|
| **Orchestrator** | Điều phối các agents | `MultiAgentOrchestrator` |
| **State Machine** | Quản lý trạng thái agent | `AgentState` enum |
| **Strategy** | Các chiến lược verification | `VerificationDecision` |
| **Protocol** | Interface cho agents | `AgentProtocol` |

---

## 🤖 Các Agent chi tiết

### 1. 🧠 Planner Agent

**File**: `agents.py` (class `PlannerAgent`)

**Vai trò**: Phân tích câu hỏi và lập kế hoạch

**Output**:
```python
{
    "question_type": "complex",  # simple | complex | multi_hop
    "sub_questions": ["What are the eligibility requirements?", "How do I apply?"],
    "needs_clarification": False,
    "confidence": 0.9
}
```

### 2. 🔍 Retriever Agent

**File**: `agents.py` (class `RetrieverAgent`)

**Vai trò**: Tìm kiếm tài liệu từ Vector Database

**Công nghệ**:
- Embedding: `all-MiniLM-L6-v2` (SentenceTransformers)
- Vector Store: ChromaDB
- Search: Cosine Similarity + Keyword Overlap (hybrid reranking)

### 3. ✍️ Answerer Agent

**File**: `agents.py` (class `AnswererAgent`)

**Vai trò**: Tổng hợp câu trả lời từ evidence

**Nguyên tắc**:
- ✅ CHỈ dựa trên evidence
- ✅ PHẢI có citations
- ❌ KHÔNG bịa đặt thông tin
- ❌ KHÔNG đưa ra legal advice

### 4. ✅ Verifier Agent

**File**: `agents.py` (class `VerifierAgent`)

**Vai trò**: Xác minh chất lượng và quyết định cuối cùng

**Quyết định**:
```python
class VerificationDecision(Enum):
    ACCEPT = "ACCEPT"           # ✅ Câu trả lời đạt yêu cầu
    REFUSE = "REFUSE"           # ❌ Từ chối do chất lượng kém
    ASK_CLARIFY = "ASK_CLARIFY" # ❓ Cần thêm thông tin
```

---

## 🚀 Cách sử dụng

### 1. Giao diện Web (Streamlit)

```bash
streamlit run app.py
```

Mở browser tại `http://localhost:8501`. Giao diện gồm:

| Tab | Chức năng |
|-----|-----------|
| **💬 Chat** | Đặt câu hỏi, chọn Multi-Agent hoặc Single-Agent |
| **📊 Comparison** | So sánh kết quả 2 hệ thống trên cùng bộ câu hỏi |
| **📜 History** | Xem lịch sử hội thoại |

**Sidebar** cho phép cấu hình:
- Chọn model (flan-t5-small, vit5-large, mt5-small)
- Điều chỉnh Top K Documents, Min Confidence
- Source Filter — giới hạn tìm kiếm theo file cụ thể

### 2. CLI Demo

```bash
# Demo với single question
python main.py --mode demo

# So sánh Multi-Agent vs Single-Agent
python main.py --mode compare
```

### 3. Python API

```python
from orchestrator import MultiAgentOrchestrator

config = {
    "model_name": "google/flan-t5-small",
    "top_k": 5,
    "min_confidence": 0.7
}
orchestrator = MultiAgentOrchestrator(config)

result = orchestrator.process_question(
    "What are the eligibility requirements?"
)

print(f"Decision: {result['decision']}")  # ACCEPT / REFUSE / ASK_CLARIFY
print(f"Answer: {result['answer']}")
print(f"Citations: {result['citations']}")
```

### Thêm tài liệu riêng

Đặt file PDF, DOCX hoặc TXT vào `data/policy_documents/`, sau đó rebuild vector DB:

```bash
python load_documents.py --reset --yes
```

---

## 📁 Cấu trúc thư mục

```
multi_agent_policy_qa/
│
├── 📂 data/
│   ├── 📂 policy_documents/       # Đặt tài liệu chính sách vào đây
│   │   ├── sample_policy.txt      # 📄 Tài liệu mẫu để test
│   │   └── README.txt             # Hướng dẫn thêm documents
│   ├── 📂 vector_db/              # ChromaDB storage (tự sinh)
│   └── 📄 test_questions.json     # 📋 85 câu hỏi test
│
├── 📄 app.py                      # 🖥️ Streamlit Web UI
├── 📄 agents.py                   # 🤖 4 Agents (Planner, Retriever, Answerer, Verifier)
├── 📄 orchestrator.py             # 🎯 Multi-agent coordinator
├── 📄 tools.py                    # 🔧 Tools (search, summarize, format)
├── 📄 local_llm.py                # 🧠 Local LLM wrapper (HuggingFace)
├── 📄 config.py                   # ⚙️ Pydantic Settings
├── 📄 baseline.py                 # 📊 Single-agent RAG baseline
├── 📄 evaluation.py               # 📈 Metrics & comparison
├── 📄 load_documents.py           # 📥 Document loader (PDF/DOCX/TXT → Vector DB)
├── 📄 main.py                     # 💻 CLI entry point
├── 📄 requirements.txt            # 📦 Dependencies
├── 📄 README.md                   # 📖 Documentation
└── 📄 README.tex                  # 📝 LaTeX report
```

---

## 📊 Test Set & Evaluation

### Test Questions (`data/test_questions.json`)

Bộ test **85 câu hỏi** với các loại:

| Loại | Số lượng | Mô tả |
|------|----------|-------|
| **Simple** | 30 | Câu hỏi đơn giản, 1 chủ đề |
| **Complex** | 30 | Câu hỏi phức tạp, nhiều điều kiện |
| **Multi-hop** | 15 | Cần kết hợp nhiều nguồn thông tin |
| **Out-of-scope** | 10 | Ngoài phạm vi (expected: REFUSE) |

### Ví dụ câu hỏi

**Simple**:
```
"What are the eligibility requirements?"
"How do I apply for the program?"
```

**Complex**:
```
"What are the eligibility requirements and how do I apply if I am a senior citizen?"
```

**Multi-hop**:
```
"If I am a senior citizen over 65 with a disability, and my income changed last month,
what benefits am I eligible for and how do I apply?"
```

**Out-of-scope** (expected REFUSE):
```
"What stocks should I invest in?"
"Can you write code for me?"
```

### Chạy Evaluation

```bash
python main.py --mode compare
```

---

## 📈 So sánh với Single-Agent

| | Single-Agent RAG | Multi-Agent System |
|---|---|---|
| **Pipeline** | Question → Retrieve → Generate | Question → Plan → Retrieve → Answer → Verify |
| **Citation Rate** | ~60% | 100% |
| **Có thể từ chối** | ❌ Không | ✅ Có (REFUSE / ASK_CLARIFY) |
| **Hallucination** | Trung bình | Thấp |
| **Response Time** | ~2-3s | ~5-8s |
| **Verification** | ❌ Không | ✅ Tự động (Verifier Agent) |

---

## 🔍 Troubleshooting

| Lỗi | Nguyên nhân & Giải pháp |
|------|------------------------|
| `Vector database not initialized` | Chạy `python load_documents.py` |
| `No documents found` | Thêm file vào `data/policy_documents/` rồi chạy lại `load_documents.py` |
| Luôn trả về "REFUSE" | Giảm `min_confidence` trong sidebar, hoặc thêm documents |
| CUDA out of memory | Dùng model nhỏ hơn (`google/flan-t5-small`) |
| Import Error | Chạy `pip install -r requirements.txt` |
| Python 3.13 lỗi numpy/chromadb | Tạo lại venv với Python 3.11: `py -3.11 -m venv venv` |
| Streamlit thoát ngay | Chạy `streamlit run app.py --logger.level=debug` để xem lỗi |
| Citations sai nguồn | Xóa file không liên quan khỏi `data/policy_documents/`, hoặc dùng Source Filter |

---

## 📖 Tài liệu tham khảo

- [AI Engineering](https://www.oreilly.com/library/view/ai-engineering/9781098166298/) - Chip Huyen
- [ReAct Paper](https://arxiv.org/abs/2210.03629) - Yao et al., 2022
- [AutoGen Paper](https://arxiv.org/abs/2308.08155) - Wu et al., 2023
- [LangChain Docs](https://python.langchain.com/)
- [ChromaDB Docs](https://docs.trychroma.com/)

---

## 📝 License

MIT License - Free to use and modify.

---

**Topic 6**: Multi-Agent System for Policy QA + Verification

*ESP-AIENG Project | 2026*
