# 🤖 Multi-Agent Policy QA System

Hệ thống hỏi đáp chính sách (Policy QA) sử dụng kiến trúc **Multi-Agent** với khả năng xác minh câu trả lời tự động.

> **Topic 6**: Research multi-agent and build a multi-agent system for Policy QA + Verification
>
> **Dựa trên**: AI Engineering - Building Applications with Foundation Models (Chip Huyen)

---

## 📋 Mục lục

- [Tổng quan](#-tổng-quan)
- [Kiến trúc hệ thống](#-kiến-trúc-hệ-thống)
- [Các Agent chi tiết](#-các-agent-chi-tiết)
- [Cài đặt](#-cài-đặt)
- [Cách sử dụng](#-cách-sử-dụng)
- [Cấu trúc thư mục](#-cấu-trúc-thư-mục)
- [Test Set & Evaluation](#-test-set--evaluation)
- [So sánh với Single-Agent](#-so-sánh-với-single-agent)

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

Hệ thống sử dụng **4 agents chuyên biệt**:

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
- Search: Cosine Similarity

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

## 💻 Cài đặt

### Yêu cầu hệ thống

- Python 3.10+
- 8GB+ RAM (cho local models)
- GPU (khuyến nghị): NVIDIA với CUDA support

### Bước 1: Cài dependencies

```bash
cd multi_agent_policy_qa

# Tạo virtual environment
python -m venv venv

# Kích hoạt (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# Cài đặt
pip install -r requirements.txt
```

### Bước 2: Load documents

```bash
# Project đã có sẵn sample_policy.txt để test
# Hoặc thêm file PDF/DOCX/TXT vào data/policy_documents/

python load_documents.py

# Reset vector DB and re-index (fast refresh)
python load_documents.py --reset

# Reset without confirmation
python load_documents.py --reset --yes
```

---

## Standard Run Procedure (Windows PowerShell)

Use this sequence when starting from a fresh clone or after changing Python.
Replace the path with your project folder if needed.

```powershell
cd multi_agent_policy_qa

# Create venv with Python 3.11 (required for numpy/chromadb wheels)
py -3.11 -m venv venv

# Activate venv
.\venv\Scripts\Activate.ps1
python -V   # must be 3.11.x

# Install dependencies
pip install -r requirements.txt

# Build vector DB (required for both Multi-Agent and Single-Agent)
python load_documents.py

# Run Streamlit UI
streamlit run app.py
```

If you need a clean rebuild of the vector DB:

```powershell
python load_documents.py --reset --yes
```

If you want Single-Agent only, open the UI and click the "Single-Agent" button.

---

## Quick Start (5 steps)

Note: If you downloaded to a different folder, replace `multi_agent_policy_qa` with your path.

```powershell
cd multi_agent_policy_qa
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python load_documents.py
streamlit run app.py
```

---


## 🚀 Cách sử dụng


### CLI Demo

```bash
# Demo với single question
python main.py --mode demo

# So sánh Multi-Agent vs Single-Agent
python main.py --mode compare
```

### Streamlit Web UI

```bash
streamlit run app.py
```

**UI note:** You can restrict retrieval to specific files using *Source Filter* in the sidebar.


Mở browser tại `http://localhost:8501`

### Python API

```python
from orchestrator import MultiAgentOrchestrator

config = {
    "model_name": "VietAI/vit5-base",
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

---

## 📁 Cấu trúc thư mục

```
multi_agent_policy_qa/
│
├── 📂 data/
│   ├── 📂 policy_documents/
│   │   ├── sample_policy.txt      # 📄 Sample policy document (190 dòng)
│   │   └── README.txt             # Hướng dẫn thêm documents
│   ├── 📂 vector_db/              # ChromaDB storage
│   └── 📄 test_questions.json     # 📋 85 câu hỏi test
│
├── 📄 agents.py                   # 🤖 TẤT CẢ AGENTS (708 dòng)
│                                  # BaseAgent, PlannerAgent, RetrieverAgent
│                                  # AnswererAgent, VerifierAgent
│
├── 📄 tools.py                    # 🔧 TẤT CẢ TOOLS (724 dòng)
│                                  # search_index, summarize_text, format_answer
│
├── 📄 local_llm.py                # Local LLM wrapper (HuggingFace)
├── 📄 config.py                   # Pydantic Settings
├── 📄 orchestrator.py             # Multi-agent coordinator
├── 📄 baseline.py                 # Single-agent RAG baseline
├── 📄 evaluation.py               # Metrics & comparison
├── 📄 load_documents.py           # Document loader (PDF/DOCX/TXT)
├── 📄 main.py                     # CLI entry point
├── 📄 app.py                      # Streamlit Web UI
├── 📄 requirements.txt            # Dependencies
└── 📄 README.md                   # Documentation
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

### Sample Questions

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

### Single-Agent RAG (Baseline)

```
Question → Retrieve → Generate → Answer
```

- ✅ Nhanh
- ❌ Không có verification
- ❌ Dễ hallucination

### Multi-Agent System

```
Question → Plan → Retrieve → Answer → Verify → Final
```

- ✅ Xác minh chất lượng tự động
- ✅ Citations bắt buộc
- ✅ Có thể từ chối câu trả lời kém
- ❌ Chậm hơn

### Kết quả so sánh

| Metric | Multi-Agent | Single-Agent |
|--------|-------------|--------------|
| Citation Rate | 100% | ~60% |
| Can Refuse | ✅ Yes | ❌ No |
| Hallucination | Thấp | Trung bình |
| Response Time | ~5-8s | ~2-3s |

---


## Data Hygiene (avoid wrong citations)

- Keep only policy documents inside `data/policy_documents/`.
- Remove unrelated PDFs (e.g., books) to avoid citations from the wrong source.
- In Streamlit, use **Source Filter** to restrict retrieval to specific files.


## Troubleshooting (short)

- `Vector database not initialized` → run `python load_documents.py` first.
- Wrong sources in citations → remove unrelated files or use Source Filter.
- Python 3.13 errors (numpy/chromadb) → recreate venv with Python 3.11.
- Streamlit exits immediately → run `streamlit run app.py --logger.level=debug`.

## 🔍 Troubleshooting

| Issue | Giải pháp |
|-------|----------|
| "Vector database not initialized" | Chạy `python load_documents.py` |
| "No documents found" | Thêm documents vào `data/policy_documents/` |
| Luôn "REFUSE" | Giảm `min_confidence` hoặc thêm documents |
| CUDA out of memory | Dùng model nhỏ hơn |
| Import Error | Chạy `pip install -r requirements.txt` |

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

*ESP-AIENG Project | January 2026*
