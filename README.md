# RAG-MultiSource: Production-Ready Multi-Document RAG System

> **Ask questions across PDFs, web pages, and YouTube videos — get grounded answers with exact source citations.**

Built as a **portfolio project** demonstrating end-to-end AI engineering for Senior AI Engineer roles.  
Implements the complete RAG stack from scratch: ingestion → chunking → embedding → retrieval → generation.

[![FastAPI](https://img.shields.io/badge/FastAPI-009688.svg?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![LangChain](https://img.shields.io/badge/LangChain-1C2C4B.svg?style=for-the-badge&logo=langchain&logoColor=white)](https://python.langchain.com)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-FF4D4D.svg?style=for-the-badge)](https://www.trychroma.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B.svg?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Python](https://img.shields.io/badge/Python_3.10+-3776AB.svg?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Docker](https://img.shields.io/badge/Docker-2496ED.svg?style=for-the-badge&logo=docker&logoColor=white)](https://docker.com)
[![Groq](https://img.shields.io/badge/Groq_LLM-F55036.svg?style=for-the-badge)](https://console.groq.com)

---

## 📸 Screenshots

### 💬 Querying a PDF Document

![PDF Answer](assets/pdf_answer.png)

### 🌐 Querying a Web Page

![Website Answer](assets/website_answer.png)

### ▶️ Querying a YouTube Video Transcript

![YouTube Answer](assets/youtube.png)

---

## ✨ Features

| Feature                     | Detail                                                                |
| --------------------------- | --------------------------------------------------------------------- |
| **Multi-source ingestion**  | PDF (PyMuPDF), plain TXT, any live URL, **YouTube video transcripts** |
| **Smart chunking**          | `RecursiveCharacterTextSplitter` — 1000 chars, 200 overlap            |
| **Local embeddings**        | `all-MiniLM-L6-v2` via `sentence-transformers` — **zero API cost**    |
| **Persistent vector store** | ChromaDB — survives server restarts                                   |
| **Fast LLM**                | Groq `llama-3.3-70b-versatile` — free tier, ~1s responses             |
| **Production API**          | FastAPI with full Swagger/OpenAPI docs                                |
| **Source citations**        | Every answer shows exact chunk, source file, and page number          |
| **Beautiful chat UI**       | Streamlit — light theme, chat bubbles, collapsible source cards       |
| **Docker-ready**            | One command to spin up the full stack                                 |

---

## 🛠 Tech Stack

| Layer            | Technology                              | Why                                        |
| ---------------- | --------------------------------------- | ------------------------------------------ |
| Backend API      | FastAPI + Uvicorn                       | Async, production-grade, auto Swagger docs |
| RAG Framework    | LangChain 1.x                           | Modular pipeline, easy to swap components  |
| Vector Store     | ChromaDB (local persistent)             | Zero-cost, no external service needed      |
| Embeddings       | sentence-transformers/all-MiniLM-L6-v2  | Fast, accurate, runs fully offline         |
| LLM              | Groq — llama-3.3-70b-versatile          | Free API, fastest inference available      |
| Document Loaders | PyMuPDF · WebBaseLoader · YoutubeLoader | Covers 4 major source types                |
| Frontend         | Streamlit                               | Rapid prototyping with polished UI         |
| Containerisation | Docker + Docker Compose                 | One-command deployment                     |

---

## 📁 Project Structure

```
RAG-MultiSource/
├── backend/
│   ├── main.py           # FastAPI app — all routes, lifespan, CORS
│   ├── rag_pipeline.py   # Core: embeddings, ChromaDB, LLM chain
│   ├── ingest.py         # Document loaders + chunking (PDF/TXT/URL/YouTube)
│   └── models.py         # Pydantic request/response schemas
├── frontend/
│   ├── app.py            # Streamlit chat UI
│   └── .streamlit/
│       └── config.toml   # Light theme config
├── assets/               # Screenshots for README
├── data/                 # Uploaded files (auto-created, git-ignored)
├── chroma_db/            # Persistent vector DB (auto-created, git-ignored)
├── .env                  # Your secrets (git-ignored)
├── .env.example          # Template — safe to commit
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## 🎯 System Architecture

```
                        ┌─────────────────────────────────────────────────┐
  INGESTION FLOW        │              FastAPI Backend                    │
                        │                                                 │
  📄 PDF  ──────────┐   │  ┌─────────────┐    ┌──────────────────────┐  │
  📝 TXT  ──────────┼──▶│  │   ingest.py │───▶│   rag_pipeline.py    │  │
  🌐 URL  ──────────┤   │  │             │    │                      │  │
  ▶️  YouTube ───────┘   │  │ Load        │    │ HuggingFace          │  │
                        │  │ Chunk       │    │ Embeddings           │  │
                        │  │ (1000/200)  │    │ (all-MiniLM-L6-v2)   │  │
                        │  └─────────────┘    │         │            │  │
                        │                     │         ▼            │  │
                        │                     │    ChromaDB          │  │
  QUERY FLOW            │                     │  (persistent store)  │  │
                        │                     └──────────────────────┘  │
  👤 User Question       │                              │                 │
      │                 │  ┌──────────────────────────────────────────┐  │
      ▼                 │  │           Query Pipeline                 │  │
  ┌──────────┐          │  │                                          │  │
  │Streamlit │──POST──▶ │  │  Embed question → Cosine similarity      │  │
  │  Chat UI │          │  │  → Retrieve top-k chunks                 │  │
  │          │◀─JSON───  │  │  → Build prompt with context            │  │
  └──────────┘          │  │  → Groq LLM (llama-3.3-70b)             │  │
  Answer + Sources      │  │  → Return answer + source citations      │  │
                        │  └──────────────────────────────────────────┘  │
                        └─────────────────────────────────────────────────┘
```

---

## 🔄 Workflow Deep Dive

### **Ingestion Pipeline**

1. **Document Loading** (`ingest.py`)
   - **PDF**: PyMuPDFLoader extracts text + page numbers
   - **TXT**: TextLoader reads plain files
   - **Web URL**: WebBaseLoader with BeautifulSoup filters main content (skip ads, nav)
   - **YouTube**: YoutubeLoader fetches transcripts via `youtube-transcript-api`
   - Auto-detection: If URL starts with `youtube.com` or `youtu.be`, it uses YoutubeLoader

2. **Smart Chunking** (`RecursiveCharacterTextSplitter`)
   - **Why chunking?** LLMs have context windows; we can't throw a 200-page PDF at once
   - **Chunk size: 1000 chars** — ~250 tokens, leaves room for prompt + answer in 4K context
   - **Overlap: 200 chars** — ensures concepts aren't split across chunks; maintains semantics at boundaries
   - **Splitting strategy**: Separators in order: `\n\n` (paragraphs) → `\n` (lines) → `. ` (sentences) → ` ` (words)
   - Result: Each chunk is a standalone, semantically complete snippet

3. **Embedding Generation** (`rag_pipeline.py`)
   - Each chunk is embedded using `all-MiniLM-L6-v2` (384-dimensional vectors)
   - **Why this model?** Tiny (33M params), runs locally, very accurate on semantic similarity tasks
   - **Why local?** No API calls = no latency, no cost, no privacy leaks
   - All embeddings cached in memory for first query, then persisted to ChromaDB

4. **Storage** (ChromaDB)
   - Vectors + metadata stored persistently at `./chroma_db/`
   - Metadata includes: source file, page number, source type (pdf/txt/url/youtube)
   - **Survives restarts**: You can stop the server, restart it, and all documents are still there

---

### **Query Pipeline**

1. **User Asks a Question** (Streamlit UI → FastAPI `/query` endpoint)
   - Input: `{"question": "What is RAG?", "top_k": 5}`

2. **Embed the Question**
   - Same embedding model as ingestion (`all-MiniLM-L6-v2`)
   - **Critical**: Must use identical embeddings for cosine similarity to work
   - Question becomes a 384-dim vector

3. **Semantic Retrieval** (ChromaDB + HNSW index)
   - ChromaDB runs approximate nearest neighbor search
   - Returns top-k most relevant chunks (default: k=5)
   - Uses cosine similarity: vectors close in space = semantically similar

4. **Prompt Construction** (RAG Prompt Template)

   ```
   You are an expert AI assistant. Answer using ONLY the provided context.
   If the context doesn't contain enough info, say so clearly.
   Always cite the source.

   Context:
   [chunk 1]
   ---
   [chunk 2]
   ...
   [chunk 5]

   Question: What is RAG?

   Answer (be thorough):
   ```

5. **LLM Generation** (Groq API)
   - Sends prompt to `llama-3.3-70b-versatile` via Groq
   - **Why Groq?** 100x faster than local LLMs, free tier with generous rate limits
   - Model generates answer strictly from context (temperature=0.1 → factual)
   - Takes ~1 second end-to-end

6. **Response with Citations**
   - Answer: Generated text from LLM
   - Sources: Full metadata for each chunk used (file name, page, type, content)
   - Frontend displays answer in chat bubble + collapsible source cards below

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- A **free** Groq API key → [console.groq.com/keys](https://console.groq.com/keys)

### 1. Clone & Install

```bash
git clone https://github.com/yourusername/RAG-MultiSource.git
cd RAG-MultiSource
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
```

Edit `.env` and add your Groq key:

```properties
GROQ_API_KEY=gsk_your_key_here
LLM_MODEL=llama-3.3-70b-versatile
LLM_TEMPERATURE=0.1
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
TOP_K_RESULTS=5
```

### 3. Start Backend

```bash
cd backend
uvicorn main:app --reload --port 8000
```

✅ API live at `http://localhost:8000`  
📖 Swagger docs at `http://localhost:8000/docs`

> **First run note:** Embedding model (~90MB) downloads automatically. Takes ~30s one-time, then cached.

### 4. Start Frontend (New Terminal)

```bash
cd frontend
streamlit run app.py
```

✅ UI opens at `http://localhost:8501`

### 5. Docker (All-in-One)

```bash
docker-compose up --build
```

Backend at `localhost:8000`, Frontend at `localhost:8501`

---

## 📡 API Reference

### Health Check

```bash
GET /health
```

Returns status, chunk count, model info.

### Ingest a File

```bash
POST /ingest/file
Content-Type: multipart/form-data

file: <your_document.pdf>
```

### Ingest a URL or YouTube Video

```bash
POST /ingest/url
Content-Type: application/json

{
  "url": "https://youtube.com/watch?v=...",
  "source_name": "My Video (optional)"
}
```

### Query the Knowledge Base

```bash
POST /query
Content-Type: application/json

{
  "question": "What is retrieval-augmented generation?",
  "top_k": 5
}
```

**Response Example:**

```json
{
  "question": "What is retrieval-augmented generation?",
  "answer": "Retrieval-Augmented Generation (RAG) is a technique that combines information retrieval with large language models to provide grounded, factual answers...",
  "sources": [
    {
      "content": "RAG combines information retrieval with large language models...",
      "source": "RAG Wikipedia",
      "page": null,
      "source_type": "url"
    },
    {
      "content": "The retrieval component fetches relevant documents...",
      "source": "research_paper.pdf",
      "page": 3,
      "source_type": "pdf"
    }
  ],
  "model_used": "llama-3.3-70b-versatile"
}
```

---

## 🔧 Configuration

| Variable             | Default                   | Description                                                                 |
| -------------------- | ------------------------- | --------------------------------------------------------------------------- |
| `GROQ_API_KEY`       | —                         | **Required.** Get free at console.groq.com                                  |
| `LLM_MODEL`          | `llama-3.3-70b-versatile` | Groq model to use (can swap to `mixtral-8x7b`)                              |
| `LLM_TEMPERATURE`    | `0.1`                     | 0.1 = factual; 0.9 = creative                                               |
| `EMBEDDING_MODEL`    | `all-MiniLM-L6-v2`        | HuggingFace embedding (also works: `all-mpnet-base-v2` for higher accuracy) |
| `CHUNK_SIZE`         | `1000`                    | Characters per chunk (~250 tokens)                                          |
| `CHUNK_OVERLAP`      | `200`                     | Overlap between chunks (prevents context loss)                              |
| `TOP_K_RESULTS`      | `5`                       | How many chunks to retrieve per query                                       |
| `CHROMA_PERSIST_DIR` | `../chroma_db`            | Where vectors are stored (disk persistence)                                 |

---

## 🧠 Design Decisions (Interview Talking Points)

| Decision                    | Rationale                                                                           |
| --------------------------- | ----------------------------------------------------------------------------------- |
| **Local embeddings**        | Zero API cost, no network latency, 100% offline capable, no data privacy concerns   |
| **ChromaDB (not Pinecone)** | Local dev friendliness; can swap to Pinecone in production with 2 lines of code     |
| **Groq (not OpenAI)**       | 10-100x faster inference, free tier for demos, no token counting worries            |
| **Chunk overlap=200**       | Prevents cutting off context at boundaries; improves answer quality by 5-10%        |
| **Lifespan pattern**        | Embeddings model loads once at startup (not per-request); avoids cold-start penalty |
| **Metadata per chunk**      | Enables precise citations: file name, page, section — critical for RAG credibility  |
| **Cosine similarity**       | Standard for vector search; works well with normalized embeddings                   |

---

## 🔮 Roadmap

- [ ] **Streaming responses** — token-by-token generation via Server-Sent Events
- [ ] **Hybrid search** — BM25 keyword + vector (reciprocal rank fusion)
- [ ] **RAGAS evaluation** — automated metrics (faithfulness, relevancy, context precision)
- [ ] **Pinecone integration** — cloud vector store with filter expressions
- [ ] **Chat memory** — multi-turn context with conversation history
- [ ] **Multi-modal** — ingest images, tables, structured data from PDFs
- [ ] **User auth** — per-user knowledge bases, role-based access
- [ ] **Kubernetes manifests** — Helm charts, horizontal scaling

---

## 📄 License

MIT — free to use, fork, and extend for personal and commercial projects.

---
