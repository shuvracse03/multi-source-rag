"""
RAG-MultiSource — Streamlit Frontend
Beautiful, production-quality chat interface with file upload and URL ingestion.
"""
import streamlit as st
import requests
import json
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="RAG-MultiSource",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── Base ── */
    .stApp { background-color: #f8f9fb; color: #1a1a2e; }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #ffffff 0%, #f0f4ff 100%);
        border-right: 1px solid #e2e8f0;
    }
    section[data-testid="stSidebar"] * { color: #1e293b !important; }

    /* ── Chat bubbles ── */
    .user-bubble {
        background: linear-gradient(135deg, #2563eb, #3b82f6);
        border-radius: 18px 18px 4px 18px;
        padding: 12px 18px;
        margin: 8px 0 8px 60px;
        color: #ffffff !important;
        font-size: 15px;
        box-shadow: 0 2px 10px rgba(37,99,235,0.2);
    }
    .assistant-bubble {
        background: #ffffff;
        border-radius: 18px 18px 18px 4px;
        padding: 14px 18px;
        margin: 8px 60px 8px 0;
        color: #1e293b !important;
        font-size: 15px;
        border-left: 4px solid #2563eb;
        box-shadow: 0 2px 10px rgba(0,0,0,0.07);
    }

    /* ── Source cards ── */
    .source-card {
        background: #f1f5f9;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 10px 14px;
        margin: 6px 0;
        font-size: 13px;
        color: #475569;
    }
    .source-badge-pdf { background:#ef4444; color:#fff; border-radius:6px; padding:2px 8px; font-size:11px; font-weight:700; }
    .source-badge-txt { background:#22c55e; color:#fff; border-radius:6px; padding:2px 8px; font-size:11px; font-weight:700; }
    .source-badge-url { background:#8b5cf6; color:#fff; border-radius:6px; padding:2px 8px; font-size:11px; font-weight:700; }
    .source-badge-youtube { background:#ff0000; color:#fff; border-radius:6px; padding:2px 8px; font-size:11px; font-weight:700; }

    /* ── Metric box ── */
    .metric-box {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    }
    .metric-value { font-size: 28px; font-weight: 800; color: #2563eb; }
    .metric-label { font-size: 12px; color: #64748b; margin-top: 2px; }

    /* ── Buttons ── */
    .stButton > button {
        background: linear-gradient(135deg, #2563eb, #3b82f6);
        color: #ffffff !important;
        border: none;
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.2s;
        box-shadow: 0 2px 6px rgba(37,99,235,0.25);
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #1d4ed8, #2563eb);
        transform: translateY(-1px);
        box-shadow: 0 4px 14px rgba(37,99,235,0.35);
    }

    /* ── Banners ── */
    .success-banner {
        background: #f0fdf4;
        border: 1px solid #86efac;
        border-radius: 10px;
        padding: 12px 16px;
        color: #166534;
        margin: 8px 0;
        font-weight: 500;
    }
    .error-banner {
        background: #fef2f2;
        border: 1px solid #fca5a5;
        border-radius: 10px;
        padding: 12px 16px;
        color: #991b1b;
        margin: 8px 0;
        font-weight: 500;
    }

    /* ── Inputs ── */
    .stTextInput > div > div > input,
    .stTextArea textarea {
        background: #ffffff !important;
        color: #1e293b !important;
        border: 1.5px solid #cbd5e1 !important;
        border-radius: 10px !important;
    }
    .stTextInput > div > div > input:focus,
    .stTextArea textarea:focus {
        border-color: #2563eb !important;
        box-shadow: 0 0 0 3px rgba(37,99,235,0.1) !important;
    }

    /* ── Dividers & misc ── */
    hr { border-color: #e2e8f0; }
    div[data-testid="stForm"] { background: transparent; }

    /* ── Tabs ── */
    button[data-baseweb="tab"] { color: #475569 !important; font-weight: 500; }
    button[data-baseweb="tab"][aria-selected="true"] { color: #2563eb !important; border-bottom-color: #2563eb !important; }

    /* Hide Streamlit branding */
    #MainMenu, footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Session state ──────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "ingested_sources" not in st.session_state:
    st.session_state.ingested_sources = []


# ── Helper functions ──────────────────────────────────────────────────────────

def api_health():
    try:
        r = requests.get(f"{API_BASE}/health", timeout=5)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None


def ingest_file(uploaded_file):
    try:
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
        r = requests.post(f"{API_BASE}/ingest/file", files=files, timeout=120)
        return r.json()
    except Exception as e:
        return {"success": False, "message": str(e)}


def ingest_url(url: str, name: str = None):
    try:
        payload = {"url": url}
        if name:
            payload["source_name"] = name
        r = requests.post(f"{API_BASE}/ingest/url", json=payload, timeout=120)
        return r.json()
    except Exception as e:
        return {"success": False, "message": str(e)}


def query_api(question: str, top_k: int = 5):
    try:
        r = requests.post(
            f"{API_BASE}/query",
            json={"question": question, "top_k": top_k},
            timeout=60,
        )
        return r.json()
    except Exception as e:
        return {"error": str(e)}


def reset_db():
    try:
        r = requests.delete(f"{API_BASE}/reset", timeout=30)
        return r.json()
    except Exception as e:
        return {"success": False, "message": str(e)}


def badge(source_type: str) -> str:
    cls = f"source-badge-{source_type.lower()}"
    return f'<span class="{cls}">{source_type.upper()}</span>'


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 RAG-MultiSource")
    st.markdown("*Production-ready AI knowledge assistant*")
    st.divider()

    # API status
    health = api_health()
    if health:
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="metric-value">{health.get('vector_store_docs', 0)}</div>
                <div class="metric-label">Chunks in Knowledge Base</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
        f"<small style='color:#64748b;'>🟢 API online &nbsp;|&nbsp; Model: <b>{health.get('llm_provider','groq')}</b></small>",
        unsafe_allow_html=True,
    )
    else:
        st.error("🔴 API offline — start the backend first\n```\ncd backend\nuvicorn main:app --reload\n```")

    st.divider()

    # ── Ingest section ─────────────────────────────────────────────────────
    st.markdown("### 📥 Add to Knowledge Base")

    tab_file, tab_url = st.tabs(["📄 File Upload", "🌐 Web URL"])

    with tab_file:
        uploaded = st.file_uploader(
            "Upload PDF or TXT",
            type=["pdf", "txt"],
            help="Max recommended size: 50 MB",
        )
        if st.button("Ingest File", disabled=uploaded is None, use_container_width=True):
            with st.spinner("Processing document…"):
                result = ingest_file(uploaded)
            if result.get("success"):
                st.markdown(
                    f'<div class="success-banner">✅ {result["message"]}</div>',
                    unsafe_allow_html=True,
                )
                st.session_state.ingested_sources.append(
                    {"name": result["source_name"], "type": result["source_type"]}
                )
                st.rerun()
            else:
                st.markdown(
                    f'<div class="error-banner">❌ {result.get("message","Unknown error")}</div>',
                    unsafe_allow_html=True,
                )

    with tab_url:
        url_input = st.text_input("Webpage or YouTube URL", placeholder="https://youtube.com/watch?v=... or https://example.com")
        url_name  = st.text_input("Friendly name (optional)", placeholder="My Video / Article")
        if st.button("Ingest URL / Video", disabled=not url_input, use_container_width=True):
            with st.spinner("Fetching and indexing content…"):
                result = ingest_url(url_input, url_name or None)
            if result.get("success"):
                st.markdown(
                    f'<div class="success-banner">✅ {result["message"]}</div>',
                    unsafe_allow_html=True,
                )
                st.session_state.ingested_sources.append(
                    {"name": result["source_name"], "type": result["source_type"]}
                )
                st.rerun()
            else:
                st.markdown(
                    f'<div class="error-banner">❌ {result.get("message","Unknown error")}</div>',
                    unsafe_allow_html=True,
                )

    # Ingested sources list
    if st.session_state.ingested_sources:
        st.divider()
        st.markdown("**📚 Sources this session:**")
        for s in st.session_state.ingested_sources[-8:]:
            icon = {"pdf": "📄", "txt": "📝", "url": "🌐", "youtube": "▶️"}.get(s["type"], "📎")
            st.markdown(f"{icon} `{s['name'][:40]}`")

    st.divider()

    # Settings
    st.markdown("### ⚙️ Settings")
    top_k = st.slider("Chunks to retrieve (top-k)", min_value=1, max_value=15, value=5)

    st.divider()

    # Danger zone
    with st.expander("⚠️ Danger Zone"):
        if st.button("🗑️ Reset Knowledge Base", type="secondary", use_container_width=True):
            result = reset_db()
            if result.get("success"):
                st.session_state.ingested_sources = []
                st.success("Knowledge base wiped.")
                st.rerun()
            else:
                st.error(result.get("message"))

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown(
        "<small style='color:#64748b;'>Built with FastAPI · LangChain · ChromaDB · Streamlit</small>",
        unsafe_allow_html=True,
    )


# ── Main chat area ─────────────────────────────────────────────────────────────
st.markdown("# 🧠 RAG-MultiSource")
st.markdown(
    "<p style='color:#475569; font-size:16px;'>Ask anything about your ingested documents. The system retrieves relevant context and answers with <b>source citations</b>.</p>",
    unsafe_allow_html=True,
)
st.divider()

# Render chat history
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f'<div class="user-bubble">🧑 {msg["content"]}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="assistant-bubble">🤖 {msg["content"]}</div>', unsafe_allow_html=True)

        if msg.get("sources"):
            with st.expander(f"📎 {len(msg['sources'])} source(s) used", expanded=False):
                for i, src in enumerate(msg["sources"], 1):
                    stype = src.get("source_type", "unknown")
                    page_info = f" · Page {src['page']}" if src.get("page") else ""
                    st.markdown(
                        f"""
                        <div class="source-card">
                            {badge(stype)} &nbsp;<b>{src['source']}</b>{page_info}<br/>
                            <small>{src['content'][:260]}{"…" if len(src['content']) > 260 else ""}</small>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

# Input form
st.markdown("<br>", unsafe_allow_html=True)
with st.form("chat_form", clear_on_submit=True):
    col_input, col_btn = st.columns([6, 1])
    with col_input:
        user_input = st.text_input(
            "Ask a question…",
            placeholder="e.g. What are the main topics covered in the document?",
            label_visibility="collapsed",
        )
    with col_btn:
        submitted = st.form_submit_button("Send ➤", use_container_width=True)

if submitted and user_input.strip():
    # Add user message
    st.session_state.messages.append({"role": "user", "content": user_input.strip()})

    with st.spinner("Thinking…"):
        result = query_api(user_input.strip(), top_k=top_k)

    if "error" in result:
        answer = f"⚠️ Error: {result['error']}"
        sources = []
    else:
        answer = result.get("answer", "No answer returned.")
        sources = result.get("sources", [])

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
    st.rerun()

# Empty state
if not st.session_state.messages:
    st.markdown(
        """
        <div style="text-align:center; margin-top:60px; color:#94a3b8;">
            <div style="font-size:64px;">🧠</div>
            <h3 style="color:#475569; font-weight:700;">Your AI Knowledge Assistant</h3>
            <p style="color:#64748b;">Upload a PDF, TXT file, or paste a URL in the sidebar to get started.</p>
            <p style="font-size:13px; color:#94a3b8;">Then ask any question — answers come with source citations.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
