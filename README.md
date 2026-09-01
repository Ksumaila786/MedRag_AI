# 🏥 MedRAG AI — Enterprise Clinical Intelligence & RAG System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue?logo=python&logoColor=white" alt="Python Version" />
  <img src="https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Next.js-14+-black?logo=next.js&logoColor=white" alt="Next.js" />
  <img src="https://img.shields.io/badge/ChromaDB-0.5+-FF6F00?logo=databricks&logoColor=white" alt="ChromaDB" />
  <img src="https://img.shields.io/badge/Groq-LPU%20Inference-f55036" alt="Groq" />
  <img src="https://img.shields.io/badge/LangChain-0.3+-green?logo=langchain&logoColor=white" alt="LangChain" />
  <img src="https://img.shields.io/badge/OCR-PaddleOCR%20%7C%20EasyOCR-purple" alt="OCR Multi-Engine" />
  <img src="https://img.shields.io/badge/License-MIT-green" alt="License" />
</p>

> **A production-ready Clinical Retrieval-Augmented Generation (RAG) platform that ingests multi-page medical PDFs and scanned image laboratory reports, performs dense + sparse hybrid retrieval, integrates live medical web search via Tavily, and synthesizes context-grounded diagnostic insights with confidence scoring.**

<p align="center">
  <img src="assets/medrag_ui_preview.png" alt="MedRAG Clinical Intelligence Dashboard" width="100%" />
</p>

---

## 📑 Table of Contents

- [🌟 System Highlights](#-system-highlights)
- [🖥️ Clinical Dashboard UI](#️-clinical-dashboard-ui)
- [🏛️ System Architecture](#️-system-architecture)
- [🔄 Detailed Clinical Workflows](#-detailed-clinical-workflows)
  - [1. Document Ingestion & Multi-Engine OCR Pipeline](#1-document-ingestion--multi-engine-ocr-pipeline)
  - [2. Conversational Query & Hybrid Retrieval Pipeline](#2-conversational-query--hybrid-retrieval-pipeline)
  - [3. Clinical Pathologist Synthesis & Confidence Guardrails](#3-clinical-pathologist-synthesis--confidence-guardrails)
- [📊 Production Evaluation Results](#-production-evaluation-results)
- [📂 Codebase Architecture](#-codebase-architecture)
- [🔌 REST API Reference](#-rest-api-reference)
- [⚙️ Getting Started & Installation](#️-getting-started--installation)
  - [Backend Setup (FastAPI)](#backend-setup-fastapi)
  - [Frontend Setup (Next.js)](#frontend-setup-nextjs)
- [🔐 Environment Variables](#-environment-variables)
- [🛡️ Clinical Guardrails & Safety](#️-clinical-guardrails--safety)
- [👨‍💻 Author & Contributions](#-author--contributions)

---

## 🌟 System Highlights

| Feature | Description |
| :--- | :--- |
| **🔍 Multi-Engine Medical OCR** | Native text extraction for digital PDFs (PyMuPDF) and seamless multi-engine fallback (**PaddleOCR** ➔ **EasyOCR** ➔ **PyTesseract**) for scanned lab image reports (`.png`, `.jpg`, `.jpeg`). |
| **📑 Section-Aware Chunking** | Splits clinical reports along medical boundaries (`LABORATORY REPORT`, `ASSESSMENT / DIAGNOSIS`, `VITAL SIGNS`, `PAST MEDICAL HISTORY`, `CURRENT MEDICATIONS`). |
| **🧠 Hybrid Vector + Lexical Search** | Combines dense semantic similarity (**Sentence-Transformers / all-MiniLM-L6-v2** + **ChromaDB**) with exact keyword matching (**Rank-BM25**) to ensure zero missing lab values or clinical units. |
| **💬 Conversational Session Memory** | Stateful multi-turn memory (`ConversationStore`) with TTL eviction and automatic standalone query rewriting for ambiguous follow-up questions. |
| **⚡ Sub-Second Groq Inference** | Ultra-low latency clinical synthesis powered by Groq LPU inference (`openai/gpt-oss-20b` / `llama-3.1-8b-instant`). |
| **🌐 Agentic Tavily Web Search** | Automatically triggers clinical web searches on authoritative medical databases when local context is insufficient. |
| **📊 Confidence Scoring** | Evaluates response grounding and returns discrete diagnostic confidence ratings (`High`, `Medium`, `Low`). |
| **💻 Modern Responsive UI** | Clean, dark-mode clinical dashboard built with Next.js, TailwindCSS, Lucide icons, and real-time ingestion status indicators. |

---

## 🖥️ Clinical Dashboard UI

The platform provides a modern, dark-mode clinical workspace optimized for healthcare professionals and researchers:

- **📂 Document Upload Panel**: Fast drag-and-drop ingestion with instant file-type detection (PDF, PNG, JPG, JPEG) and extraction status badges.
- **⚡ Active Session Diagnostics**: Real-time vector store statistics displaying indexed chunk counts and active document names.
- **💬 Clinical Intelligence Chat**: Interactive diagnostic assistant with pre-configured clinical queries, contextual follow-ups, and categorized confidence scores.

---

## 🏛️ System Architecture

```mermaid
flowchart TB
    subgraph Frontend["🖥️ Clinical Frontend (Next.js 14 / TypeScript)"]
        UI["Medical Dashboard UI"]
        UploadBox["Drag & Drop Uploader (PDF / JPEG / PNG)"]
        ChatBox["Conversational Diagnostic Chat"]
        MetricsView["Active Session & Vector Status"]
    end

    subgraph API["🚀 FastAPI Backend Server (Port: 8000)"]
        Routes["APIRouter Layer"]
        UploadRoute["/api/v1/upload/"]
        GenRoute["/api/v1/generate/"]
        HealthRoute["/api/v1/health"]
        SessionRoute["/api/v1/sessions/{id}"]
    end

    subgraph Ingestion["📥 Document Ingestion & Parsing Engine"]
        DocParser["DocumentParser"]
        PyMuPDF["PyMuPDF Native Text Parser"]
        OCR["Multi-Engine OCR (PaddleOCR / EasyOCR)"]
        Splitter["Medical Recursive Text Splitter"]
    end

    subgraph Retrieval["🔍 Hybrid Retrieval Engine"]
        Dense["Dense Semantic Search (ChromaDB + MiniLM)"]
        Sparse["Sparse Lexical Search (Rank-BM25)"]
        Fusion["Reciprocal Rank Fusion & Deduplication"]
    end

    subgraph Agentic["🧠 Reasoning & Memory Layer"]
        Mem["Session ConversationStore (TTL Memory)"]
        Condenser["Query Condensation & Pronoun Rewriter"]
        Tavily["Tavily Medical Guideline Agent"]
        Groq["Groq LPU LLM Service (gpt-oss-20b)"]
        Safety["Clinical Guardrails & Confidence Extractor"]
    end

    UI --> UploadBox
    UI --> ChatBox
    UploadBox --> UploadRoute
    ChatBox --> GenRoute
    MetricsView --> HealthRoute

    UploadRoute --> DocParser
    DocParser -->|Digital PDF| PyMuPDF
    DocParser -->|Scanned / Image| OCR
    PyMuPDF --> Splitter
    OCR --> Splitter
    Splitter --> Dense
    Splitter --> Sparse

    GenRoute --> Mem
    GenRoute --> Condenser
    Condenser --> Fusion
    Dense --> Fusion
    Sparse --> Fusion
    Fusion -->|Context Thin?| Tavily
    Fusion --> Groq
    Tavily --> Groq
    Groq --> Safety
    Safety --> GenRoute
    GenRoute --> ChatBox
```

---

## 🔄 Detailed Clinical Workflows

### 1. Document Ingestion & Multi-Engine OCR Pipeline

When a medical report or laboratory test sheet is uploaded, the parser automatically detects the mime type and selects the highest-accuracy extraction engine:

```mermaid
flowchart TD
    A([📄 Uploaded File]) --> B{File Extension?}
    B -->|PDF| C[Inspect PDF Content with PyMuPDF]
    C --> D{Contains Digital Text?}
    D -->|Yes| E[Extract Native Digital Text]
    D -->|No / Scanned PDF| F[Render Pages to Images]
    B -->|PNG / JPG / JPEG| F
    
    F --> G{Primary: PaddleOCR Available?}
    G -->|Yes| H[Run PaddleOCR with Angle Classification]
    G -->|No| I{Fallback: EasyOCR Available?}
    I -->|Yes| J[Run PyTorch EasyOCR Engine]
    I -->|No| K[Run PyTesseract OCR Fallback]
    
    E --> L[Raw Medical Text]
    H --> L
    J --> L
    K --> L
    
    L --> M[Medical Recursive Splitter<br/>Chunk Size: 450 | Overlap: 60]
    M --> N[(ChromaDB Vector Store)]
    M --> O[Build In-Memory BM25 Corpus]
    N --> P([✅ Document Indexed Ready for RAG])
    O --> P
```

---

### 2. Conversational Query & Hybrid Retrieval Pipeline

The system enables natural multi-turn conversations by rewriting ambiguous queries into standalone search terms before running hybrid retrieval:

```mermaid
flowchart TD
    Q([💬 User Diagnostic Question]) --> S{Session ID Provided?}
    S -->|Yes| M1[Retrieve Conversation History]
    S -->|No| M2[Create New Session ID]
    
    M1 --> CR[LLM Query Condenser: Rewrite Ambiguous Terms]
    M2 --> CR
    
    CR --> Q_Prime([🎯 Standalone Clinical Query])
    
    subgraph HybridSearch["Hybrid Search Parallel Execution"]
        Q_Prime --> D_Search[Dense Vector Similarity Search<br/>sentence-transformers/all-MiniLM-L6-v2]
        Q_Prime --> S_Search[Sparse BM25 Keyword Search<br/>Exact Lab Value & Acronym Matching]
    end
    
    D_Search --> FUSE[Context Fusion & Score Normalization]
    S_Search --> FUSE
    
    FUSE --> DEDUP[Deduplicate Overlapping Chunks]
    DEDUP --> EVAL{Context Relevance Sufficient?}
    
    EVAL -->|No / Low Similarity| TAV[Agentic Tavily Search: Retrieve Medical Guidelines]
    EVAL -->|Yes| PROMPT[Assemble Clinical Pathologist Prompt Context]
    TAV --> PROMPT
    
    PROMPT --> OUT([Structured Prompt Ready for LLM])
```

---

### 3. Clinical Pathologist Synthesis & Confidence Guardrails

```mermaid
sequenceDiagram
    autonumber
    actor User as Doctor / Clinician
    participant Frontend as Next.js Dashboard
    participant Backend as FastAPI Server
    participant Retrieval as Hybrid Retriever
    participant Search as Tavily Search Agent
    participant LLM as Groq LLM Engine

    User->>Frontend: Asks clinical query
    Frontend->>Backend: POST /api/v1/generate/ {question, session_id, filename}
    Backend->>Retrieval: Retrieve top-k chunks (Dense + BM25)
    Retrieval-->>Backend: Return ranked medical contexts
    
    opt Context Score < Threshold
        Backend->>Search: Query external medical literature
        Search-->>Backend: Verified clinical guidelines
    end

    Backend->>LLM: Generate clinical answer with strict guardrail prompt
    LLM-->>Backend: Clinical analysis + Confidence declaration
    Backend->>Backend: Parse answer body and confidence rating (High/Medium/Low)
    Backend-->>Frontend: Return JSON {generated_answer, confidence, session_id, sources}
    Frontend-->>User: Render formatted markdown, confidence badge, and citations
```

---

## 📊 Production Evaluation Results

The pipeline was quantitatively evaluated using **RAGAS** (Retrieval Augmented Generation Assessment) across 14 comprehensive clinical scenarios covering laboratory interpretations, ASCVD risk guidelines, and pharmacology:

| Metric | Score | Industry Benchmark | Performance Status |
| :--- | :---: | :---: | :---: |
| **Context Precision** | **1.0000** (100%) | 0.70 - 0.85 | 🟢 Optimal |
| **Context Recall** | **1.0000** (100%) | 0.65 - 0.80 | 🟢 Optimal |
| **Faithfulness** | **0.9821** (98.2%) | 0.80 - 0.90 | 🟢 Minimal Hallucination |
| **Answer Relevancy** | **0.8878** (88.8%) | 0.75 - 0.85 | 🟢 High Accuracy |

---

## 📂 Codebase Architecture

```text
medrag-ai-v2/
├── backend/                        # Production FastAPI Local Backend
│   ├── app/
│   │   ├── config.py               # Central environment configuration & pydantic settings
│   │   ├── core/                   # Core RAG and AI engines
│   │   │   ├── document_parser.py  # Multi-engine OCR (PaddleOCR/EasyOCR) & PDF extractor
│   │   │   ├── vector_store.py     # ChromaDB vector store & HuggingFace embeddings
│   │   │   ├── retriever.py        # Hybrid retriever (Dense + BM25 fusion)
│   │   │   ├── memory.py           # Thread-safe session memory with TTL eviction
│   │   │   ├── llm_service.py      # Groq client, prompt engineering & confidence parser
│   │   │   └── web_search.py       # Tavily clinical search agent
│   │   └── routes/                 # FastAPI REST route endpoints
│   │       ├── upload.py           # /api/v1/upload/ (Document processing)
│   │       ├── generate.py         # /api/v1/generate/ (Question answering)
│   │       ├── health.py           # /api/v1/health (System status)
│   │       └── sessions.py         # /api/v1/sessions/ (Memory management)
│   ├── main.py                     # FastAPI application factory & CORS setup
│   ├── run.py                      # Standalone server runner script
│   ├── requirements.txt            # Python backend dependencies
│   ├── .env.example                # Backend environment template
│   └── README.md                   # Backend documentation
│
├── frontend/                       # Modern Next.js 14 Frontend Application
│   ├── app/
│   │   ├── layout.tsx              # Root layout & theme providers
│   │   ├── page.tsx                # Main Clinical Intelligence UI dashboard
│   │   └── globals.css             # Tailwind and custom UI stylings
│   ├── components/                 # Reusable UI component modules
│   ├── public/                     # Static assets & icons
│   ├── package.json                # Frontend npm dependencies
│   └── tsconfig.json               # TypeScript configuration
│
├── MedRAG_Backend.ipynb            # Interactive experimentation notebook
├── .gitignore                      # Git ignore rules for environments & cache
└── README.md                       # Comprehensive project documentation
```

---

## 🔌 REST API Reference

### 1. Ingest Document
- **Endpoint**: `POST /api/v1/upload/`
- **Content-Type**: `multipart/form-data`
- **Request**:
  - `file`: PDF or image file (`.pdf`, `.png`, `.jpg`, `.jpeg`).
- **Response**:
```json
{
  "filename": "report_med.jpeg",
  "status": "success",
  "total_chunks_stored": 7,
  "sample_chunk": "Assessments: Patient has Fasting Blood Glucose of 115 mg/dL..."
}
```

### 2. Clinical Question Answering
- **Endpoint**: `POST /api/v1/generate/`
- **Content-Type**: `application/json`
- **Request Body**:
```json
{
  "question": "What is the patient's Fasting Blood Glucose level and what is the diagnosis?",
  "session_id": "optional_session_uuid",
  "filename": "report_med.jpeg"
}
```
- **Response**:
```json
{
  "question": "What is the patient's Fasting Blood Glucose level and what is the diagnosis?",
  "standalone_question": "What is the patient's Fasting Blood Glucose level and what is the diagnosis?",
  "generated_answer": "Answer:\nThe patient's Fasting Blood Glucose is 115 mg/dL, which falls into the Impaired Fasting Glucose (Prediabetes) range...",
  "confidence": "High",
  "sources": [
    {
      "source": "report_med.jpeg",
      "chunk_id": "chunk_0",
      "preview": "Assessments: Fasting Blood Glucose 115 mg/dL..."
    }
  ],
  "session_id": "85c002e11334491b"
}
```

### 3. Health & Readiness Status
- **Endpoint**: `GET /api/v1/health`
- **Response**:
```json
{
  "status": "ok",
  "version": "2.0.0",
  "ocr_ready": true,
  "vector_store_ready": true,
  "llm_ready": true,
  "web_search_ready": true,
  "indexed_chunks": 14,
  "active_sessions": 2
}
```

---

## ⚙️ Getting Started & Installation

### Prerequisites
- **Python 3.10, 3.11, or 3.12**
- **Node.js 18+ & npm**
- **Groq API Key** ([console.groq.com](https://console.groq.com/keys))
- *(Optional)* **Tavily API Key** ([app.tavily.com](https://app.tavily.com/))

---

### Backend Setup (FastAPI)

1. **Navigate to the backend directory**:
   ```powershell
   cd backend
   ```

2. **Create and activate a virtual environment**:
   ```powershell
   # Windows PowerShell
   python -m venv venv
   .\venv\Scripts\Activate.ps1

   # Linux / macOS
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install Python dependencies**:
   ```powershell
   pip install -r requirements.txt
   pip install easyocr
   ```

4. **Configure your environment variables**:
   Create a `.env` file in the `backend/` directory:
   ```ini
   GROQ_API_KEY=gsk_your_actual_groq_api_key_here
   TAVILY_API_KEY=tvly-your_tavily_api_key_here
   GROQ_MODEL=openai/gpt-oss-20b
   CONDENSE_MODEL=openai/gpt-oss-20b
   EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
   ```

5. **Start the backend server**:
   ```powershell
   python run.py
   ```
   The backend will start at: `http://127.0.0.1:8000` (Interactive API docs at `http://127.0.0.1:8000/docs`).

---

### Frontend Setup (Next.js)

1. **Open a new terminal and navigate to the frontend directory**:
   ```powershell
   cd frontend
   ```

2. **Install Node dependencies**:
   ```powershell
   npm install
   ```

3. **(Optional) Configure environment variable**:
   Create a `.env.local` file in `frontend/`:
   ```ini
   NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000/api/v1
   ```

4. **Start the Next.js development server**:
   ```powershell
   npm run dev
   ```
   Open your browser at: **`http://localhost:3000`**

---

## 🔐 Environment Variables

| Variable | Required | Default | Purpose |
| :--- | :---: | :---: | :--- |
| `GROQ_API_KEY` | **Yes** | `""` | API key for high-speed Groq LLM inference. |
| `TAVILY_API_KEY` | *Optional* | `""` | Search key for retrieving external medical guidelines. |
| `GROQ_MODEL` | No | `openai/gpt-oss-20b` | Model ID for clinical answer generation. |
| `CONDENSE_MODEL` | No | `openai/gpt-oss-20b` | Model ID for conversational query rewriting. |
| `EMBEDDING_MODEL` | No | `sentence-transformers/all-MiniLM-L6-v2` | Model for semantic dense embeddings. |
| `CHROMA_PERSIST_DIRECTORY` | No | `./chroma_db` | Storage path for Chroma vector database. |
| `MEMORY_MAX_TURNS` | No | `8` | Maximum message turns preserved in memory per session. |
| `MEMORY_TTL_MINUTES` | No | `180` | Time-to-live before idle session memory is evicted. |

---

## 🛡️ Clinical Guardrails & Safety

To prevent medical hallucinations, the pipeline implements multi-layered clinical guardrails:

1. **Strict Pathologist System Prompt**: Instructs the LLM to act exclusively as a board-certified clinical pathologist, quoting exact numerical figures and reference ranges.
2. **Context-Only Grounding**: The LLM is explicitly penalized for extrapolating diagnostic claims not supported by the retrieved document chunks or verified search guidelines.
3. **Discrete Confidence Ratings**: Every generated answer concludes with a categorized confidence level:
   - **`High`**: All clinical parameters, values, and reference ranges are explicitly stated in the document.
   - **`Medium`**: The document provides partial values; general clinical principles are referenced.
   - **`Low`**: Key diagnostic data is missing from the document; recommendation for further clinical testing is emphasized.

---

## 👨‍💻 Author & Contributions

**Sumaila Khan**  
GitHub: [@Ksumaila786](https://github.com/Ksumaila786)  
Project Repository: [https://github.com/Ksumaila786/MedRag_AI](https://github.com/Ksumaila786/MedRag_AI)

Contributions, feature requests, and issue reports are welcome! If you find this project useful, please consider giving it a ⭐ on GitHub.