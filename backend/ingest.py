"""
Ingestion service: handles PDF, TXT, URL, and YouTube video loading,
chunking, and storing into ChromaDB.
"""
import os
import re
import logging
from pathlib import Path
from typing import List, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyMuPDFLoader,
    TextLoader,
    WebBaseLoader,
    YoutubeLoader,
)
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))


def _get_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def load_pdf(file_path: str) -> Tuple[List[Document], int]:
    """Load a PDF and split into chunks. Returns (chunks, page_count)."""
    logger.info(f"Loading PDF: {file_path}")
    loader = PyMuPDFLoader(file_path)
    raw_docs = loader.load()

    page_count = len(raw_docs)

    # Add metadata
    for doc in raw_docs:
        doc.metadata["source_type"] = "pdf"
        doc.metadata["source"] = Path(file_path).name

    splitter = _get_splitter()
    chunks = splitter.split_documents(raw_docs)
    logger.info(f"PDF split into {len(chunks)} chunks from {page_count} pages")
    return chunks, page_count


def load_txt(file_path: str) -> List[Document]:
    """Load a plain text file and split into chunks."""
    logger.info(f"Loading TXT: {file_path}")
    loader = TextLoader(file_path, encoding="utf-8")
    raw_docs = loader.load()

    for doc in raw_docs:
        doc.metadata["source_type"] = "txt"
        doc.metadata["source"] = Path(file_path).name
        doc.metadata["page"] = 0

    splitter = _get_splitter()
    chunks = splitter.split_documents(raw_docs)
    logger.info(f"TXT split into {len(chunks)} chunks")
    return chunks


def load_url(url: str, source_name: str = None) -> List[Document]:
    """Load a webpage via URL and split into chunks."""
    logger.info(f"Loading URL: {url}")

    # Use a proper User-Agent to avoid blocks
    import bs4
    loader = WebBaseLoader(
        web_paths=[url],
        bs_kwargs={
            "parse_only": bs4.SoupStrainer(
                ["article", "main", "div", "p", "h1", "h2", "h3", "section"]
            )
        },
        requests_kwargs={"headers": {"User-Agent": "Mozilla/5.0 (compatible; RAG-Bot/1.0)"}},
    )
    raw_docs = loader.load()

    display_name = source_name or url
    for doc in raw_docs:
        doc.metadata["source_type"] = "url"
        doc.metadata["source"] = display_name
        doc.metadata["url"] = url
        doc.metadata["page"] = 0

    splitter = _get_splitter()
    chunks = splitter.split_documents(raw_docs)
    logger.info(f"URL split into {len(chunks)} chunks")
    return chunks


def is_youtube_url(url: str) -> bool:
    """Check if a URL is a YouTube video link."""
    youtube_patterns = [
        r"(https?://)?(www\.)?(youtube\.com/watch\?v=|youtu\.be/)[\w-]+",
    ]
    return any(re.match(p, url) for p in youtube_patterns)


def load_youtube(url: str, source_name: str = None) -> List[Document]:
    """Load a YouTube video transcript and split into chunks."""
    logger.info(f"Loading YouTube video: {url}")
    try:
        loader = YoutubeLoader.from_youtube_url(
            url,
            add_video_info=True,
            language=["en", "en-US"],
        )
        raw_docs = loader.load()
    except Exception as e:
        # Fallback: try without video info (avoids pytube issues)
        logger.warning(f"YoutubeLoader with video info failed ({e}), retrying without info…")
        loader = YoutubeLoader.from_youtube_url(url, add_video_info=False)
        raw_docs = loader.load()

    display_name = source_name or raw_docs[0].metadata.get("title", url) if raw_docs else url

    for doc in raw_docs:
        doc.metadata["source_type"] = "youtube"
        doc.metadata["source"] = display_name
        doc.metadata["url"] = url
        doc.metadata["page"] = 0

    splitter = _get_splitter()
    chunks = splitter.split_documents(raw_docs)
    logger.info(f"YouTube video split into {len(chunks)} chunks")
    return chunks
