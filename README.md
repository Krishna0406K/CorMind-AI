# 🧠 CorpMind AI — Advanced Corporate RAG System

An enterprise-grade **Retrieval-Augmented Generation (RAG)** system with persistent memory, role-based access control, and a beautiful Streamlit UI. Ask questions about your company's internal documents and get accurate, cited answers powered by Llama 4 Scout via Groq.

---

## ✨ Features

### 🔍 Advanced RAG Pipeline
- Loads and chunks documents from multiple departments using `RecursiveCharacterTextSplitter`
- Embeds documents with `sentence-transformers/all-mpnet-base-v2` via HuggingFace
- Stores and retrieves vectors using **ChromaDB** with department-level metadata filtering
- Retrieves top-3 most relevant chunks per query using cosine similarity search

### 🧠 Persistent Memory (Mem0)
- Each user session gets a unique ID
- Previous interactions are stored in a local **Mem0** vector store
- Memory is searched on every query to provide contextual, personalized responses
- Memory persists across the session and informs future answers

### 🔐 Role-Based Access Control
- 5 departments, each with isolated document access:
  | Department | Icon | Documents |
  |---|---|---|
  | Engineering | ⚙️ | Architecture, tech specs, systems |
  | Finance | 💰 | Quarterly reports, financial summaries |
  | General | 🏢 | Employee handbook, company policies |
  | Human Resources | 👥 | HR data, employee records |
  | Marketing | 📣 | Campaign reports, market analysis |
- Vector search is filtered by `department` metadata — users only see their department's data

### 🤖 LLM — Llama 4 Scout via Groq
- Uses `meta-llama/llama-4-scout-17b-16e-instruct` for fast, accurate responses
- Operates in two modes:
  - **Social Mode** — handles greetings and small talk naturally
  - **Expert Mode** — answers factual questions strictly from retrieved context with source citations
- Refuses to answer out-of-scope or hallucinated responses

### 🌐 FastAPI Backend
- RESTful API with CORS enabled
- Endpoints: `/health`, `/session/new`, `/roles`, `/chat`
- Pydantic request/response validation
- Fully stateless — session state managed via `user_id`

### 🎨 Streamlit Frontend
- Dark glassmorphism UI with gradient accents
- Animated chat bubbles with typing indicator
- Source citation chips on every AI response
- Per-department quick-suggestion prompts
- Session stats, session ID display, clear/new session controls
- Live backend health indicator

---

## 🗂️ Project Structure

```
Advanced_Rag/
│
├── Backend/              
│   └── rag_backend.py          # Standalone RAG + memory pipeline (dev/notebook use)
│
│
├── dataset/
│   ├── engineering/
│   │   └── engineering_master_doc.md
│   ├── finance/
│   │   ├── financial_summary.md
│   │   └── quarterly_financial_report.md
│   ├── general/
│   │   └── employee_handbook.md
│   ├── hr/
│   │   └── hr_data.csv
│   └── marketing/
│       ├── marketing_report_2024.md
│       ├── marketing_report_q1_2024.md
│       ├── marketing_report_q2_2024.md
│       ├── marketing_report_q3_2024.md
│       └── market_report_q4_2024.md
│
├── chroma_db/                  # ChromaDB vector store (auto-generated)
├── mem0_local_db/              # Mem0 memory store (auto-generated)
├── Adv_Rag.ipynb               # Jupyter notebook for experimentation
├── .env                        # API keys and environment variables
├── requirements.txt            # Python dependencies
└── README.md
```

---

## 🔄 System Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────┐
│                  Streamlit Frontend                  │
│  Role Selector → Chat UI → Source Citations Display  │
└──────────────────────┬──────────────────────────────┘
                       │  HTTP POST /chat
                       ▼
┌──────────────────────────────────────────────────┐
│                  FastAPI Backend                 │
│                                                  │
│  ┌─────────────┐        ┌──────────────────────┐ │
│  │  Mem0 Memory│        │   ChromaDB Vector DB │ │
│  │  (local)    │        │   (department filter)│ │
│  └──────┬──────┘        └──────────┬───────────┘ │
│         │ search memory            │ similarity  │
│         │ (user_id)                │ search (k=3)│
│         └──────────┬───────────────┘             │
│                    ▼                             │
│         ┌─────────────────────┐                  │
│         │  Prompt Assembly    │                  │
│         │  user_memory +      │                  │
│         │  retrieved_context +│                  │
│         │  user_question      │                  │
│         └──────────┬──────────┘                  │
│                    │                             │
│                    ▼                             │
│         ┌─────────────────────┐                  │
│         │  Llama 4 Scout      │                  │
│         │  (via Groq API)     │                  │
│         └──────────┬──────────┘                  │
│                    │                             │
│                    ▼                             │
│         Save interaction → Mem0                  │
└──────────────────────┬───────────────────────────┘
                       │  JSON response + sources
                       ▼
              Streamlit Chat UI
```

---

## 🚀 Local Setup

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd Advanced_Rag
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
HF_TOKEN=your_huggingface_token_here

# Optional — for LangSmith tracing
LANGSMITH_TRACING_V2=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=your_langsmith_api_key_here
LANGSMITH_PROJECT=Advanced RAG
```

- Get a free Groq API key at [console.groq.com](https://console.groq.com)
- Get a HuggingFace token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)

### 5. Run the assistant from the command line

From the project root, run:

```bash
python Backend/rag_backend.py
```

You'll see a prompt like this:

```
==================================================
   🧠 CorpMind AI — Corporate Knowledge Assistant
==================================================

Available departments:
  1. engineering
  2. finance
  3. general
  4. hr
  5. marketing

Enter your department: finance

✅ Session started | Department: FINANCE | ID: a3f9c1b2...
Type your question below. Type 'exit' or 'quit' to end.

--------------------------------------------------

You: What was the revenue in Q1 2024?

🧠 Assistant: According to the quarterly_financial_report.md, the revenue in Q1 2024 was...
```

Type `exit` or `quit` to end the session.

---

## �️ Tech Stackt

| Layer | Technology |
|---|---|
| LLM | Llama 4 Scout 17B via Groq |
| Embeddings | `sentence-transformers/all-mpnet-base-v2` |
| Vector Store | ChromaDB (local) |
| Memory | Mem0 (local ChromaDB backend) |
| RAG Framework | LangChain |
| Interface | Python CLI (`rag_backend.py`) |
| Env Management | python-dotenv |

---

## 📝 Adding New Documents

1. Place `.md` files inside the appropriate folder under `dataset/`
2. Restart the backend — documents are loaded and re-embedded on startup
3. The new content will automatically be available for that department's queries

---

## ⚠️ Notes

- The `chroma_db/` and `mem0_local_db/` folders are auto-created on first run — do not delete them during a session
- The backend re-embeds all documents on every restart; for large document sets consider persisting the vector store and skipping re-ingestion
- CSV files (like `hr_data.csv`) are not loaded by the current markdown loader — convert to `.md` or add a CSV loader if needed
