# 🏥 MedRAG AI — Local Backend

This directory contains the production-ready local FastAPI backend for **MedRAG AI**, converted from the Colab notebook (`MedRAG_backend.ipynb`) to run directly on your local machine.

---

## 🌟 Key Features

- **Device Agnostic Document Ingestion**: Supports multi-page medical PDFs (via fast PyMuPDF native extraction) and image reports (PNG/JPG/JPEG via PaddleOCR / OCR fallback).
- **Medical Chunking**: Splits reports along clinical boundaries (`Assessments`, `Vital Signs`, `Past Medical History`, `Current Medications`, etc.).
- **Hybrid Retrieval Pipeline**: Dense vector similarity search with ChromaDB + HuggingFace Embeddings combined with Sparse BM25 lexical keyword search and deduplication.
- **Conversational Memory**: Session-based memory (`ConversationStore`) with TTL expiration and automatic follow-up query rewriting.
- **Groq LLM Synthesis**: Sub-second answers powered by `llama-3.1-8b-instant` with strict clinical pathologist safety guardrails, hallucination prevention, and confidence classification (`High` / `Medium` / `Low`).
- **Agentic Tavily Search**: Automatically triggers external medical guideline search when local document context is thin.

---

## 🛠️ Step-by-Step Local Setup

### 1. Create and Activate a Python Virtual Environment

It is recommended to use Python 3.10, 3.11, or 3.12:

**Windows (PowerShell / Command Prompt):**
```bash
# Navigate to backend directory
cd backend

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows PowerShell:
.\venv\Scripts\Activate.ps1
# On Windows Command Prompt:
.\venv\Scripts\activate.bat
```

**macOS / Linux:**
```bash
cd backend
python3 -m venv venv
source venv/bin/activate
```

---

### 2. Install Dependencies

Install the required packages from `requirements.txt`:
```bash
pip install -r requirements.txt
```

*(Optional)* If you need OCR extraction for image-only scans on local machine:
```bash
pip install paddlepaddle paddleocr
```

---

### 3. Configure Environment Variables (`.env`)

Copy the example environment file:
```bash
cp .env.example .env
```
*(On Windows Command Prompt: `copy .env.example .env`)*

Open `.env` and fill in your API keys:
```ini
# Required: Your Groq API Key (Get at https://console.groq.com/keys)
GROQ_API_KEY=gsk_your_groq_api_key_here

# Optional: Your Tavily API Key for web search fallback (Get at https://app.tavily.com/)
TAVILY_API_KEY=tvly-your_tavily_api_key_here

# LLM & Embedding Settings
GROQ_MODEL=llama-3.1-8b-instant
CONDENSE_MODEL=llama-3.1-8b-instant
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

# Server Port
HOST=127.0.0.1
PORT=8000
```

---

### 4. Run the Backend Server

Start the local server using the runner script:
```bash
python run.py
```

Or using `uvicorn` directly:
```bash
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

Once running, you can access:
- **Interactive Swagger Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **Alternative Redoc API**: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)
- **Health Check**: [http://127.0.0.1:8000/api/v1/health](http://127.0.0.1:8000/api/v1/health)

---

## 📡 API Endpoints Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Root information & status |
| `GET` | `/api/v1/health` | System health, vector DB chunk count, and active sessions |
| `POST` | `/api/v1/upload/` | Upload medical document (`multipart/form-data`) |
| `POST` | `/api/v1/generate/` | Ask clinical question with hybrid RAG, memory, and web search |
| `GET` | `/api/v1/sessions/{session_id}` | Get conversational history for a session |
| `DELETE` | `/api/v1/sessions/{session_id}` | Clear conversation memory for a session |
| `DELETE` | `/api/v1/documents/{filename}` | Remove indexed vectors for a document |

---

## 🔗 Connecting with Frontend

The Next.js frontend in `../frontend` will automatically communicate with this backend at `http://127.0.0.1:8000/api/v1`.

In `frontend/`:
```bash
cd ../frontend
npm run dev
```
Open [http://localhost:3000](http://localhost:3000) in your browser.
