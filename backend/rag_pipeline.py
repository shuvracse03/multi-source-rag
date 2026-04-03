"""
Core RAG pipeline: embeddings, vector store, retrieval, and generation.
"""
import os
import logging
from typing import List, Tuple
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
EMBEDDING_MODEL   = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "../chroma_db")
COLLECTION_NAME   = os.getenv("CHROMA_COLLECTION_NAME", "rag_documents")
TOP_K             = int(os.getenv("TOP_K_RESULTS", "5"))
LLM_MODEL         = os.getenv("LLM_MODEL", "llama-3.1-70b-versatile")
LLM_TEMPERATURE   = float(os.getenv("LLM_TEMPERATURE", "0.1"))
GROQ_API_KEY      = os.getenv("GROQ_API_KEY", "")

# ── RAG Prompt ─────────────────────────────────────────────────────────────────
RAG_PROMPT = ChatPromptTemplate.from_template(
    """You are an expert AI assistant. Answer the question using ONLY the provided context.
If the context doesn't contain enough information, say so clearly — do NOT make things up.
Always be accurate, concise, and cite the source when possible.

Context:
{context}

Question: {question}

Answer (be thorough and structured, use bullet points where appropriate):"""
)


class RAGPipeline:
    """Manages the full RAG lifecycle: embed, store, retrieve, generate."""

    def __init__(self):
        logger.info("Initialising RAG pipeline…")
        self._embeddings = self._load_embeddings()
        self._vectorstore = self._load_vectorstore()
        self._llm = self._load_llm()
        logger.info("RAG pipeline ready ✓")

    # ── Private helpers ───────────────────────────────────────────────────────

    def _load_embeddings(self) -> HuggingFaceEmbeddings:
        logger.info(f"Loading embeddings: {EMBEDDING_MODEL}")
        return HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    def _load_vectorstore(self) -> Chroma:
        persist_path = str(Path(CHROMA_PERSIST_DIR).resolve())
        logger.info(f"Loading Chroma DB at: {persist_path}")
        return Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=self._embeddings,
            persist_directory=persist_path,
        )

    def _load_llm(self) -> ChatGroq:
        if not GROQ_API_KEY or GROQ_API_KEY == "your_groq_api_key_here":
            logger.warning("GROQ_API_KEY not set — LLM calls will fail until you add one.")
        logger.info(f"Loading LLM: {LLM_MODEL}")
        return ChatGroq(
            model=LLM_MODEL,
            temperature=LLM_TEMPERATURE,
            groq_api_key=GROQ_API_KEY,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def add_documents(self, documents: List[Document]) -> int:
        """Add pre-chunked documents to the vector store. Returns chunk count."""
        if not documents:
            return 0
        self._vectorstore.add_documents(documents)
        logger.info(f"Added {len(documents)} chunks to Chroma")
        return len(documents)

    def query(self, question: str, top_k: int = TOP_K) -> Tuple[str, List[Document]]:
        """
        Run the full RAG chain.
        Returns (answer_text, source_documents).
        """
        retriever = self._vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": top_k},
        )

        # Retrieve relevant chunks
        source_docs = retriever.invoke(question)

        if not source_docs:
            return (
                "I couldn't find any relevant information in the knowledge base. "
                "Please ingest some documents first.",
                [],
            )

        # Build context string
        context = "\n\n---\n\n".join(
            f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
            for doc in source_docs
        )

        # Run LLM
        chain = RAG_PROMPT | self._llm | StrOutputParser()
        answer = chain.invoke({"context": context, "question": question})

        return answer, source_docs

    def get_collection_count(self) -> int:
        """Return total number of chunks stored."""
        try:
            return self._vectorstore._collection.count()
        except Exception:
            return 0

    def delete_collection(self) -> bool:
        """Wipe the entire collection (use with care)."""
        try:
            self._vectorstore.delete_collection()
            self._vectorstore = self._load_vectorstore()
            logger.info("Collection wiped and recreated.")
            return True
        except Exception as e:
            logger.error(f"Delete failed: {e}")
            return False

    @property
    def model_name(self) -> str:
        return LLM_MODEL

    @property
    def embedding_model(self) -> str:
        return EMBEDDING_MODEL
