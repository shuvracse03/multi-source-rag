"""
FastAPI backend — production-ready RAG API.

Endpoints:
  POST /ingest/file   — Upload a PDF or TXT file
  POST /ingest/url    — Ingest a webpage by URL
  POST /query         — Ask a question, get answer + sources
  GET  /health        — Health check
  GET  /stats         — Vector store statistics
  DELETE /reset       — Wipe the vector store (dev/demo use)
"""
import os
import logging
import tempfile
import shutil
from pathlib import Path

from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from dotenv import load_dotenv

from models import (
    IngestURLRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SourceDocument,
    HealthResponse,
    StatsResponse,
    DeleteResponse,
)
from ingest import load_pdf, load_txt, load_url, load_youtube, is_youtube_url
from rag_pipeline import RAGPipeline

load_dotenv()

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── Singleton pipeline (loaded once at startup) ───────────────────────────────
_pipeline: RAGPipeline | None = None


def get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()
    return _pipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting RAG-MultiSource API…")
    get_pipeline()
    logger.info("API ready ✓")
    yield


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="RAG-MultiSource API",
    description=(
        "Production-ready Retrieval-Augmented Generation API. "
        "Ingest PDFs, TXT files, and web pages, then query them with LLM-powered answers."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", tags=["Root"])
async def root():
    return {
        "message": "RAG-MultiSource API is running 🚀",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health(pipeline: RAGPipeline = Depends(get_pipeline)):
    return HealthResponse(
        status="ok",
        version="1.0.0",
        vector_store_docs=pipeline.get_collection_count(),
        llm_provider="groq",
        embedding_model=pipeline.embedding_model,
    )


@app.get("/stats", response_model=StatsResponse, tags=["System"])
async def stats(pipeline: RAGPipeline = Depends(get_pipeline)):
    return StatsResponse(
        total_documents=pipeline.get_collection_count(),
        collection_name=os.getenv("CHROMA_COLLECTION_NAME", "rag_documents"),
        embedding_model=pipeline.embedding_model,
        llm_provider="groq",
        llm_model=pipeline.model_name,
    )


@app.post("/ingest/file", response_model=IngestResponse, tags=["Ingestion"])
async def ingest_file(
    file: UploadFile = File(...),
    pipeline: RAGPipeline = Depends(get_pipeline),
):
    """Upload a PDF or TXT file to ingest into the knowledge base."""
    filename = file.filename or "unknown"
    ext = Path(filename).suffix.lower()

    if ext not in {".pdf", ".txt"}:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Only .pdf and .txt are allowed.",
        )

    # Save to temp file
    tmp_dir = tempfile.mkdtemp()
    tmp_path = os.path.join(tmp_dir, filename)

    try:
        with open(tmp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        if ext == ".pdf":
            chunks, pages = load_pdf(tmp_path)
            source_type = "pdf"
            extra = f" ({pages} pages)"
        else:
            chunks = load_txt(tmp_path)
            source_type = "txt"
            extra = ""

        count = pipeline.add_documents(chunks)

        return IngestResponse(
            success=True,
            message=f"Successfully ingested '{filename}'{extra} → {count} chunks added.",
            source_name=filename,
            chunks_added=count,
            source_type=source_type,
        )

    except Exception as e:
        logger.exception(f"Ingestion failed for {filename}")
        raise HTTPException(status_code=500, detail=f"Ingestion error: {str(e)}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.post("/ingest/url", response_model=IngestResponse, tags=["Ingestion"])
async def ingest_url(
    request: IngestURLRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
):
    """Ingest a live webpage or YouTube video URL into the knowledge base."""
    try:
        if is_youtube_url(request.url):
            chunks = load_youtube(request.url, source_name=request.source_name)
            source_type = "youtube"
        else:
            chunks = load_url(request.url, source_name=request.source_name)
            source_type = "url"

        count = pipeline.add_documents(chunks)
        display = request.source_name or request.url

        return IngestResponse(
            success=True,
            message=f"Successfully ingested {'YouTube video' if source_type == 'youtube' else 'URL'} '{display}' → {count} chunks added.",
            source_name=display,
            chunks_added=count,
            source_type=source_type,
        )

    except Exception as e:
        logger.exception(f"URL ingestion failed: {request.url}")
        raise HTTPException(status_code=500, detail=f"URL ingestion error: {str(e)}")


@app.post("/query", response_model=QueryResponse, tags=["Query"])
async def query(
    request: QueryRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
):
    """Ask a question — returns a grounded answer with source citations."""
    try:
        answer, source_docs = pipeline.query(request.question, top_k=request.top_k)

        sources = [
            SourceDocument(
                content=doc.page_content,
                source=doc.metadata.get("source", "unknown"),
                page=doc.metadata.get("page"),
                source_type=doc.metadata.get("source_type", "unknown"),
            )
            for doc in source_docs
        ]

        return QueryResponse(
            question=request.question,
            answer=answer,
            sources=sources,
            model_used=pipeline.model_name,
        )

    except Exception as e:
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail=f"Query error: {str(e)}")


@app.delete("/reset", response_model=DeleteResponse, tags=["System"])
async def reset_vector_store(pipeline: RAGPipeline = Depends(get_pipeline)):
    """⚠️ Wipe the entire vector store. Use with caution."""
    success = pipeline.delete_collection()
    return DeleteResponse(
        success=success,
        message="Vector store wiped successfully." if success else "Reset failed.",
    )


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=os.getenv("BACKEND_HOST", "0.0.0.0"),
        port=int(os.getenv("BACKEND_PORT", "8000")),
        reload=True,
        log_level="info",
    )
