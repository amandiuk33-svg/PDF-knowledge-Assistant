from __future__ import annotations

import hashlib
import html
import os
from dataclasses import dataclass

import faiss
import numpy as np
import streamlit as st
from groq import APIConnectionError, APIStatusError, AuthenticationError, Groq, RateLimitError
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

st.set_page_config(page_title="DocuMind AI", page_icon="📚", layout="wide")

CSS = '''
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700;800&family=Space+Grotesk:wght@600;700&display=swap');
:root{--muted:#aab6d0;--line:rgba(170,190,240,.17)}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:radial-gradient(ellipse at 10% 0%,#20295a 0%,transparent 36%),radial-gradient(ellipse at 95% 8%,#17404b 0%,transparent 30%),#080d1a;color:#edf2ff}
[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#101a30,#0b1222);border-right:1px solid var(--line)}
.block-container{max-width:1450px;padding-top:1.5rem}
.hero{padding:2rem;border-radius:23px;border:1px solid #ffffff33;background:linear-gradient(115deg,#4657be,#13979b 58%,#8449aa);box-shadow:0 18px 55px #0005;animation:fade .7s ease both}
.hero h1{font:700 clamp(2rem,4vw,3.2rem) 'Space Grotesk';color:white;margin:0 0 .5rem;letter-spacing:-1px}
.hero p{color:#e8f5ff;margin:0;max-width:750px}
.tag{display:inline-block;padding:.35rem .7rem;border-radius:99px;background:#ffffff26;font-size:.76rem;letter-spacing:.08em;text-transform:uppercase;animation:float 3s ease-in-out infinite}
.metric{background:linear-gradient(145deg,#1a2743,#10192c);border:1px solid var(--line);border-radius:16px;padding:1rem;min-height:100px;animation:fade .5s ease both}
.metric-label{font-size:.75rem;color:var(--muted);text-transform:uppercase;letter-spacing:.08em}
.metric-value{font:700 1.7rem 'Space Grotesk';color:white;margin-top:.2rem}
div[data-testid="stChatMessage"]{background:#131d33c9;border:1px solid var(--line);border-radius:17px;animation:fade .3s ease both}
.stButton>button{border-radius:11px;background:linear-gradient(100deg,#3479a5,#6856b7);color:white;border:1px solid #5adcdc66;font-weight:700}
.stButton>button:hover{filter:brightness(1.15);transform:translateY(-1px)}
.stTextInput input,.stSelectbox div[data-baseweb="select"]{background:#101a2d;color:#f1f5ff;border-color:var(--line);border-radius:10px}
.stExpander{border:1px solid var(--line)!important;border-radius:13px!important;background:#101a2d99}
.source{padding:.9rem;margin:.5rem 0;border-radius:12px;background:#142139;border:1px solid var(--line)}
.source-meta{font-size:.78rem;color:#72e2d8;font-weight:700;margin-bottom:.4rem}
.source-body{font-size:.9rem;color:#d5def3;white-space:pre-wrap;line-height:1.5}
.hint{color:var(--muted);font-size:.88rem}
@keyframes fade{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:translateY(0)}}
@keyframes float{0%,100%{transform:translateY(0)}50%{transform:translateY(-4px)}}
@media(max-width:700px){.block-container{padding:1rem .7rem}.hero{padding:1.4rem;border-radius:17px}.metric{min-height:82px;padding:.75rem}.metric-value{font-size:1.35rem}}

/* =========================================
   CHAT TEXT VISIBILITY FIX
   ========================================= */

/* User questions and AI answers */
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"],
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] strong,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h1,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h2,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h3 {
    color: #FFFFFF !important;
    opacity: 1 !important;
}

/* Chat message backgrounds */
[data-testid="stChatMessage"] {
    background-color: #17243B !important;
    border: 1px solid #52658A !important;
    border-radius: 16px !important;
}

/* Chat input text */
[data-testid="stChatInput"] textarea {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

/* Chat input placeholder */
[data-testid="stChatInput"] textarea::placeholder {
    color: #B9C5DD !important;
    -webkit-text-fill-color: #B9C5DD !important;
    opacity: 1 !important;
}

/* Retrieved sources */
.stExpander,
.stExpander summary,
.stExpander summary p {
    color: #FFFFFF !important;
}

.source-meta {
    color: #55E6DC !important;
}

.source-body {
    color: #F4F7FF !important;
}

</style>
'''
st.markdown(CSS, unsafe_allow_html=True)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODELS = ["llama-3.1-8b-instant", "llama-3.3-70b-versatile", "openai/gpt-oss-20b"]

@dataclass
class Page:
    filename: str
    page_number: int
    text: str

@st.cache_resource(show_spinner="Loading CPU embedding model...")
def embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL, device="cpu")

@st.cache_resource(show_spinner="Loading tokenizer...")
def tokenizer():
    return AutoTokenizer.from_pretrained(EMBEDDING_MODEL)

def configured_key():
    try:
        secret = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        secret = ""
    return (secret or os.getenv("GROQ_API_KEY") or "").strip()

def extract_pages(files):
    pages, warnings = [], []
    total_pages = 0
    for file in files:
        try:
            reader = PdfReader(file)
            found = False
            for number, page in enumerate(reader.pages, start=1):
                total_pages += 1
                text = (page.extract_text() or "").strip()
                if text:
                    pages.append(Page(file.name, number, text))
                    found = True
            if not found:
                warnings.append(f"{file.name}: no extractable text; this may be a scanned PDF. OCR it and upload a searchable PDF.")
        except Exception as exc:
            warnings.append(f"{file.name}: PDF could not be read ({type(exc).__name__}: {exc}).")
    return pages, warnings, total_pages

def split_pages(pages, size, overlap):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = []
    for page in pages:
        for text in splitter.split_text(page.text):
            if text.strip():
                chunks.append({"text": text.strip(), "filename": page.filename, "page": page.page_number})
    return chunks

def count_tokens(chunks):
    tok = tokenizer()
    return sum(len(tok.encode(c["text"], add_special_tokens=False)) for c in chunks)

def build_index(chunks):
    vectors = embedding_model().encode(
        [c["text"] for c in chunks], convert_to_numpy=True,
        normalize_embeddings=True, show_progress_bar=False
    )
    vectors = np.asarray(vectors, dtype=np.float32)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index

def retrieve(question, top_k):
    query_vector = embedding_model().encode(
        [question], convert_to_numpy=True, normalize_embeddings=True
    )
    scores, ids = st.session_state.index.search(
        np.asarray(query_vector, dtype=np.float32),
        min(top_k, len(st.session_state.chunks))
    )
    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx >= 0:
            item = dict(st.session_state.chunks[int(idx)])
            item["score"] = float(score)
            results.append(item)
    return results

def ask_groq(question, sources, model_id, api_key):
    context = "\n\n---\n\n".join(
        f"[File: {s['filename']} | Page: {s['page']}]\n{s['text']}" for s in sources
    )
    system = (
        "You are a careful PDF question-answering assistant. Answer ONLY from the "
        "retrieved context below. Do not use outside knowledge or guess. Cite every "
        "factual claim inline as [filename, p. X], using the exact filename and page "
        "metadata supplied. Never invent citations. If the answer is absent or the "
        "context is insufficient, clearly say: 'I could not find this information "
        "in the uploaded documents.' Distinguish supported facts from missing details."
    )
    response = Groq(api_key=api_key, timeout=60, max_retries=1).chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": f"RETRIEVED CONTEXT:\n{context}\n\nQUESTION:\n{question}"}
        ],
        temperature=0.15, max_tokens=1200
    )
    return response.choices[0].message.content or "The model returned an empty answer."

def signature(files, size, overlap):
    h = hashlib.sha256()
    for f in files:
        data = f.getvalue()
        h.update(f.name.encode())
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)
    h.update(f"{size}:{overlap}:{EMBEDDING_MODEL}".encode())
    return h.hexdigest()

def render_sources(sources):
    with st.expander("📚 Retrieved Sources", expanded=False):
        for i, src in enumerate(sources, 1):
            st.markdown(
                f'<div class="source"><div class="source-meta">SOURCE {i} · '
                f'{html.escape(src["filename"])} · PAGE {src["page"]} · '
                f'SIMILARITY {src["score"]:.3f}</div><div class="source-body">'
                f'{html.escape(src["text"])}</div></div>',
                unsafe_allow_html=True
            )

for key, value in {
    "messages": [], "index": None, "chunks": [], "signature": None,
    "stats": {"files": 0, "pages": 0, "chunks": 0, "tokens": 0}
}.items():
    if key not in st.session_state:
        st.session_state[key] = value

with st.sidebar:
    st.markdown("## ⚙️ RAG Control Center")
    user_key = st.text_input("Groq API key", type="password", placeholder="Paste your gsk_... key")
    fallback_key = configured_key()
    api_key = user_key.strip() or fallback_key
    if user_key.strip():
        st.success("Using your sidebar key.")
    elif fallback_key:
        st.info("Using GROQ_API_KEY from secrets/environment.")
    else:
        st.warning("Enter a key here or configure GROQ_API_KEY in Streamlit secrets.")
    st.markdown("---")
    st.markdown("### 🤖 Language model")
    model_choice = st.selectbox("Groq model", MODELS, index=0)
    custom_model = st.text_input("Custom model ID (optional)", placeholder="provider/model-id")
    model_id = custom_model.strip() or model_choice
    st.markdown("---")
    st.markdown("### 🧩 RAG settings")
    chunk_size = st.slider("Chunk size (characters)", 300, 2000, 1000, 100)
    chunk_overlap = st.slider("Chunk overlap (characters)", 0, min(500, chunk_size - 1), 150, 25)
    top_k = st.slider("Retrieved chunks (top-k)", 1, 10, 4)
    st.markdown("---")
    if st.button("🧹 Clear chat history", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    if st.button("♻️ Clear document index", use_container_width=True):
        st.session_state.index = None
        st.session_state.chunks = []
        st.session_state.signature = None
        st.session_state.stats = {"files": 0, "pages": 0, "chunks": 0, "tokens": 0}
        st.rerun()
    st.caption("PDF extraction, embeddings and FAISS search run locally. Your question and retrieved text are sent to Groq for generation.")

st.markdown(
    '<div class="hero"><div class="tag">✦ Local indexing · Grounded AI answers</div>'
    '<h1>Chat with your documents.</h1><p>Upload PDFs, build a searchable knowledge base '
    'locally, and get clear answers with page-level citations — powered by FAISS and Groq.</p></div>',
    unsafe_allow_html=True
)
st.write("")
col_a, col_b = st.columns([1.2, 1], gap="large")
with col_a:
    st.markdown("### 📄 Your knowledge base")
    files = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)
    build = st.button("⚡ Build / update knowledge base", type="primary", disabled=not files, use_container_width=True)
with col_b:
    st.markdown("### 🔎 Pipeline")
    st.markdown('<div class="hint">1. Extract PDF text page-by-page<br>2. Split into overlapping chunks<br>3. Embed locally with MiniLM<br>4. Search with FAISS cosine similarity<br>5. Generate a cited answer with Groq</div>', unsafe_allow_html=True)

if build and files:
    current_sig = signature(files, chunk_size, chunk_overlap)
    if current_sig == st.session_state.signature and st.session_state.index is not None:
        st.info("The same PDFs and chunk settings are already indexed. Reusing the existing FAISS index.")
    else:
        with st.spinner("Reading PDFs and building the local index..."):
            pages, warnings, page_count = extract_pages(files)
            for warning in warnings:
                st.warning(warning)
            if not pages:
                st.error("No extractable text found. Scanned PDFs must be OCR-processed before indexing.")
            else:
                chunks = split_pages(pages, chunk_size, chunk_overlap)
                try:
                    if not chunks:
                        raise ValueError("No text chunks were created.")
                    index = build_index(chunks)
                    token_total = count_tokens(chunks)
                    st.session_state.index = index
                    st.session_state.chunks = chunks
                    st.session_state.signature = current_sig
                    st.session_state.stats = {
                        "files": len(files), "pages": page_count,
                        "chunks": len(chunks), "tokens": token_total
                    }
                    st.session_state.messages = []
                    st.success("Your local FAISS knowledge base is ready.")
                except Exception as exc:
                    st.error(f"Indexing failed: {type(exc).__name__}: {exc}")

stats = st.session_state.stats
st.markdown("#### Knowledge base overview")
metric_cols = st.columns(4)
for col, label, value in zip(
    metric_cols, ["PDF files", "Pages", "Chunks", "Tokens"],
    [stats["files"], stats["pages"], stats["chunks"], f'{stats["tokens"]:,}']
):
    with col:
        st.markdown(
            f'<div class="metric"><div class="metric-label">{label}</div>'
            f'<div class="metric-value">{value}</div></div>', unsafe_allow_html=True
        )

st.write("")
st.markdown("### 💬 Ask your documents")
if st.session_state.index is None:
    st.info("Upload one or more PDFs and build the knowledge base to start chatting.")
else:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources"):
                render_sources(message["sources"])

    question = st.chat_input("Ask a question about your uploaded PDFs...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            if not api_key:
                answer = "Please enter a Groq API key in the sidebar or configure GROQ_API_KEY in Streamlit secrets."
                st.error(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer, "sources": []})
            else:
                try:
                    with st.spinner("Retrieving evidence and generating an answer..."):
                        sources = retrieve(question, top_k)
                        answer = ask_groq(question, sources, model_id, api_key) if sources else "I could not find relevant text in the uploaded documents."
                    st.markdown(answer)
                    if sources:
                        render_sources(sources)
                    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
                except AuthenticationError:
                    st.error("Groq rejected the active API key. Paste your own valid key in the sidebar, then ask the question again.")
                    st.session_state.messages.append({"role": "assistant", "content": "The Groq API key was rejected. Enter a valid key in the sidebar and retry.", "sources": []})
                except RateLimitError:
                    st.error("Groq rate limit reached for this key/model. Try again later, or enter your own key in the sidebar and retry.")
                    st.session_state.messages.append({"role": "assistant", "content": "Groq rate limit reached. Please retry later or use your own key.", "sources": []})
                except APIStatusError as exc:
                    st.error(f"Groq API error ({exc.status_code}): {exc.message}")
                    st.session_state.messages.append({"role": "assistant", "content": f"Groq API error ({exc.status_code}). Check the model ID/key and retry.", "sources": []})
                except APIConnectionError:
                    st.error("Could not connect to Groq. Check your internet connection.")
                    st.session_state.messages.append({"role": "assistant", "content": "Connection to Groq failed. Please retry.", "sources": []})
                except Exception as exc:
                    st.error(f"Unexpected error: {type(exc).__name__}: {exc}")
                    st.session_state.messages.append({"role": "assistant", "content": "An unexpected error occurred. Check the app logs and retry.", "sources": []})
