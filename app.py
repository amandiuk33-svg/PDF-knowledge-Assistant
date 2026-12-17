
from __future__ import annotations

import hashlib
import html
import os
from dataclasses import dataclass

import faiss
import numpy as np
import streamlit as st
from groq import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    Groq,
    RateLimitError,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="DocuMind AI | Chat with PDFs",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 2. CUSTOM CSS - IMPROVED TEXT VISIBILITY
# ============================================================

CSS = """
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@600;700&display=swap');

:root {
    --text-color: #F4F7FF;
    --muted-color: #B9C5DD;
    --line-color: rgba(170,190,240,.22);
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 10% 0%, #20295a 0%, transparent 36%),
        radial-gradient(ellipse at 95% 8%, #17404b 0%, transparent 30%),
        #080d1a !important;
    color: #F4F7FF !important;
}

/* GLOBAL TEXT VISIBILITY */

.stApp p,
.stApp li,
.stApp label,
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp strong {
    color: #F4F7FF;
}

/* HEADER */

[data-testid="stHeader"] {
    background: transparent;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101a30, #0b1222) !important;
    border-right: 1px solid var(--line-color);
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #F4F7FF !important;
}

/* HERO BANNER */

.hero {
    padding: 2rem;
    border-radius: 23px;
    border: 1px solid #ffffff33;
    background: linear-gradient(
        115deg,
        #4657be,
        #13979b 58%,
        #8449aa
    );
    box-shadow: 0 18px 55px #0005;
    animation: fade 0.7s ease both;
}

.hero h1 {
    font: 700 clamp(2rem, 4vw, 3.2rem) 'Space Grotesk';
    color: #FFFFFF !important;
    margin: 0 0 .5rem;
    letter-spacing: -1px;
}

.hero p {
    color: #FFFFFF !important;
    font-size: 1rem;
    line-height: 1.6;
}

.tag {
    display: inline-block;
    padding: .35rem .7rem;
    border-radius: 99px;
    background: #ffffff26;
    color: #FFFFFF !important;
    font-size: .76rem;
    letter-spacing: .08em;
    text-transform: uppercase;
    animation: float 3s ease-in-out infinite;
}

/* CHAT MESSAGE CONTAINERS */

div[data-testid="stChatMessage"] {
    background: #17243B !important;
    border: 1px solid rgba(170,190,240,.28) !important;
    border-radius: 17px !important;
    padding: 1rem !important;
    animation: fade .3s ease both;
}

/* USER QUESTIONS AND AI ANSWERS */

div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"],
div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li,
div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] strong,
div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] span,
div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h1,
div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h2,
div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h3 {
    color: #FFFFFF !important;
    opacity: 1 !important;
    font-size: 1rem;
    line-height: 1.75 !important;
}

/* CHAT INPUT AREA */

[data-testid="stChatInput"] {
    background: #17243B !important;
    border: 1px solid #52658A !important;
    border-radius: 14px !important;
}

[data-testid="stChatInput"] textarea {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    caret-color: #55E6DC !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #B9C5DD !important;
    -webkit-text-fill-color: #B9C5DD !important;
    opacity: 1 !important;
}

/* METRIC CARDS */

.metric {
    background: linear-gradient(145deg, #1a2743, #10192c);
    border: 1px solid var(--line-color);
    border-radius: 16px;
    padding: 1rem;
    min-height: 100px;
    animation: fade .5s ease both;
}

.metric-label {
    font-size: .75rem;
    color: #B9C5DD !important;
    text-transform: uppercase;
    letter-spacing: .08em;
}

.metric-value {
    font: 700 1.7rem 'Space Grotesk';
    color: #FFFFFF !important;
    margin-top: .2rem;
}

/* RETRIEVED SOURCES */

.stExpander {
    background: #111D32 !important;
    border: 1px solid #52658A !important;
    border-radius: 13px !important;
}

.stExpander summary,
.stExpander summary p,
.stExpander summary span {
    color: #FFFFFF !important;
}

.source {
    padding: .9rem;
    margin: .5rem 0;
    border-radius: 12px;
    background: #1C2B46;
    border: 1px solid var(--line-color);
}

.source-meta {
    font-size: .8rem;
    color: #55E6DC !important;
    font-weight: 700;
    margin-bottom: .4rem;
}

.source-body {
    font-size: .95rem;
    color: #F4F7FF !important;
    white-space: pre-wrap;
    line-height: 1.7;
}

/* BUTTONS */

.stButton > button {
    border-radius: 11px;
    background: linear-gradient(100deg, #3479a5, #6856b7);
    color: #FFFFFF !important;
    border: 1px solid #5adcdc66;
    font-weight: 700;
}

.stButton > button:hover {
    filter: brightness(1.15);
    transform: translateY(-1px);
}

/* INPUT FIELDS */

.stTextInput input,
.stSelectbox div[data-baseweb="select"] {
    background: #101a2d !important;
    color: #FFFFFF !important;
    border-color: var(--line-color);
    border-radius: 10px;
}

/* GENERAL HINT TEXT */

.hint {
    color: #C4D0E7 !important;
    font-size: .95rem;
    line-height: 1.8;
}

/* ANIMATIONS */

@keyframes fade {
    from {
        opacity: 0;
        transform: translateY(8px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes float {
    0%, 100% {
        transform: translateY(0);
    }
    50% {
        transform: translateY(-4px);
    }
}

/* MOBILE RESPONSIVENESS */

@media(max-width: 700px) {

    .block-container {
        padding: 1rem .7rem;
    }

    .hero {
        padding: 1.4rem;
        border-radius: 17px;
    }

    .metric {
        min-height: 82px;
        padding: .75rem;
    }

    .metric-value {
        font-size: 1.35rem;
    }

    div[data-testid="stChatMessage"] {
        padding: .75rem !important;
    }
}

</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


# ============================================================
# 3. MODEL CONFIGURATION
# ============================================================

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

MODELS = [
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-20b",
]


@dataclass
class Page:
    filename: str
    page_number: int
    text: str


# ============================================================
# 4. CACHED MODELS
# ============================================================

@st.cache_resource(show_spinner="Loading CPU embedding model...")
def embedding_model():

    return SentenceTransformer(
        EMBEDDING_MODEL,
        device="cpu"
    )


@st.cache_resource(show_spinner="Loading tokenizer...")
def tokenizer():

    return AutoTokenizer.from_pretrained(
        EMBEDDING_MODEL
    )


# ============================================================
# 5. GROQ API KEY MANAGEMENT
# ============================================================

def configured_key():

    try:
        secret = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        secret = ""

    return (
        secret or os.getenv("GROQ_API_KEY") or ""
    ).strip()


# ============================================================
# 6. PDF EXTRACTION
# ============================================================

def extract_pages(files):

    pages = []
    warnings = []
    total_pages = 0

    for file in files:

        try:

            reader = PdfReader(file)

            found = False

            for number, page in enumerate(
                reader.pages,
                start=1
            ):

                total_pages += 1

                text = (
                    page.extract_text() or ""
                ).strip()

                if text:

                    pages.append(
                        Page(
                            filename=file.name,
                            page_number=number,
                            text=text
                        )
                    )

                    found = True

            if not found:

                warnings.append(
                    f"{file.name}: No extractable text. "
                    "This may be a scanned PDF. "
                    "Please OCR it and upload a searchable PDF."
                )

        except Exception as exc:

            warnings.append(
                f"{file.name}: PDF could not be read "
                f"({type(exc).__name__}: {exc})."
            )

    return pages, warnings, total_pages


# ============================================================
# 7. TEXT CHUNKING
# ============================================================

def split_pages(pages, size, overlap):

    splitter = RecursiveCharacterTextSplitter(

        chunk_size=size,

        chunk_overlap=overlap,

        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    chunks = []

    for page in pages:

        page_chunks = splitter.split_text(
            page.text
        )

        for text in page_chunks:

            if text.strip():

                chunks.append({

                    "text": text.strip(),

                    "filename": page.filename,

                    "page": page.page_number

                })

    return chunks


# ============================================================
# 8. TOKEN COUNTING
# ============================================================

def count_tokens(chunks):

    tok = tokenizer()

    total = sum(

        len(
            tok.encode(
                chunk["text"],
                add_special_tokens=False
            )
        )

        for chunk in chunks

    )

    return total


# ============================================================
# 9. FAISS VECTOR DATABASE
# ============================================================

def build_index(chunks):

    vectors = embedding_model().encode(

        [c["text"] for c in chunks],

        convert_to_numpy=True,

        normalize_embeddings=True,

        show_progress_bar=False

    )

    vectors = np.asarray(
        vectors,
        dtype=np.float32
    )

    index = faiss.IndexFlatIP(
        vectors.shape[1]
    )

    index.add(vectors)

    return index


# ============================================================
# 10. SEMANTIC RETRIEVAL
# ============================================================

def retrieve(question, top_k):

    query_vector = embedding_model().encode(

        [question],

        convert_to_numpy=True,

        normalize_embeddings=True

    )

    query_vector = np.asarray(
        query_vector,
        dtype=np.float32
    )

    scores, ids = st.session_state.index.search(

        query_vector,

        min(
            top_k,
            len(st.session_state.chunks)
        )

    )

    results = []

    for score, idx in zip(
        scores[0],
        ids[0]
    ):

        if idx >= 0:

            item = dict(
                st.session_state.chunks[int(idx)]
            )

            item["score"] = float(score)

            results.append(item)

    return results


# ============================================================
# 11. GROQ RESPONSE GENERATION
# ============================================================

def ask_groq(
    question,
    sources,
    model_id,
    api_key
):

    context = "\n\n---\n\n".join(

        f"[File: {s['filename']} | Page: {s['page']}]\n"
        f"{s['text']}"

        for s in sources

    )

    system = """
You are a careful PDF question-answering assistant.

Your task is to answer questions using ONLY the retrieved
document context supplied by the application.

STRICT RULES:

1. Do not use outside knowledge.
2. Do not guess or invent information.
3. Cite factual claims using this format:

   [filename, p. X]

4. Use the exact filename and page number provided.
5. Never invent citations or page numbers.
6. If the answer is not available in the context,
   explicitly state:

   "I could not find this information in the uploaded documents."

7. If only part of the answer is available, explain
   which information is supported and which is missing.

8. Present answers in clear, well-organized language.

9. Use bullet points or headings when appropriate.
"""

    client = Groq(

        api_key=api_key,

        timeout=60,

        max_retries=1

    )

    response = client.chat.completions.create(

        model=model_id,

        messages=[

            {
                "role": "system",
                "content": system
            },

            {
                "role": "user",

                "content": (
                    f"RETRIEVED DOCUMENT CONTEXT:\n"
                    f"{context}\n\n"
                    f"USER QUESTION:\n"
                    f"{question}"
                )
            }

        ],

        temperature=0.15,

        max_tokens=1200

    )

    return (
        response.choices[0].message.content
        or "The model returned an empty answer."
    )


# ============================================================
# 12. FILE SIGNATURE
# ============================================================

def signature(files, size, overlap):

    h = hashlib.sha256()

    for file in files:

        data = file.getvalue()

        h.update(file.name.encode())

        h.update(
            len(data).to_bytes(8, "big")
        )

        h.update(data)

    h.update(
        f"{size}:{overlap}:{EMBEDDING_MODEL}".encode()
    )

    return h.hexdigest()


# ============================================================
# 13. RETRIEVED SOURCES DISPLAY
# ============================================================

def render_sources(sources):

    with st.expander(
        "📚 Retrieved Sources",
        expanded=False
    ):

        for i, src in enumerate(
            sources,
            start=1
        ):

            st.markdown(

                f"""
                <div class="source">

                    <div class="source-meta">
                        SOURCE {i} ·
                        {html.escape(src["filename"])} ·
                        PAGE {src["page"]} ·
                        SIMILARITY {src["score"]:.3f}
                    </div>

                    <div class="source-body">
                        {html.escape(src["text"])}
                    </div>

                </div>
                """,

                unsafe_allow_html=True

            )


# ============================================================
# 14. SESSION STATE INITIALIZATION
# ============================================================

defaults = {

    "messages": [],

    "index": None,

    "chunks": [],

    "signature": None,

    "stats": {

        "files": 0,

        "pages": 0,

        "chunks": 0,

        "tokens": 0

    }

}

for key, value in defaults.items():

    if key not in st.session_state:

        st.session_state[key] = value


# ============================================================
# 15. SIDEBAR CONFIGURATION
# ============================================================

with st.sidebar:

    st.markdown("## ⚙️ RAG Control Center")

    st.caption(
        "Configure your AI model and retrieval settings."
    )

    user_key = st.text_input(

        "Groq API key",

        type="password",

        placeholder="Paste your gsk_... key"

    )

    fallback_key = configured_key()

    api_key = user_key.strip() or fallback_key

    if user_key.strip():

        st.success(
            "Using your sidebar API key."
        )

    elif fallback_key:

        st.info(
            "Using GROQ_API_KEY from secrets/environment."
        )

    else:

        st.warning(
            "Enter your API key here or configure "
            "GROQ_API_KEY in Streamlit secrets."
        )

    st.markdown("---")

    st.markdown("### 🤖 Language model")

    model_choice = st.selectbox(

        "Groq model",

        MODELS,

        index=0

    )

    custom_model = st.text_input(

        "Custom model ID (optional)",

        placeholder="provider/model-id"

    )

    model_id = (
        custom_model.strip() or model_choice
    )

    st.markdown("---")

    st.markdown("### 🧩 RAG settings")

    chunk_size = st.slider(

        "Chunk size (characters)",

        300,

        2000,

        1000,

        100

    )

    chunk_overlap = st.slider(

        "Chunk overlap (characters)",

        0,

        min(500, chunk_size - 1),

        150,

        25

    )

    top_k = st.slider(

        "Retrieved chunks (top-k)",

        1,

        10,

        4

    )

    st.markdown("---")

    if st.button(
        "🧹 Clear chat history",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()

    if st.button(
        "♻️ Clear document index",
        use_container_width=True
    ):

        st.session_state.index = None

        st.session_state.chunks = []

        st.session_state.signature = None

        st.session_state.messages = []

        st.session_state.stats = {

            "files": 0,

            "pages": 0,

            "chunks": 0,

            "tokens": 0

        }

        st.rerun()

    st.markdown("---")

    st.caption(
        "PDF extraction, embeddings and FAISS search run "
        "locally on the Streamlit server. Questions and "
        "retrieved document text are sent to Groq."
    )


# ============================================================
# 16. MAIN HERO BANNER
# ============================================================

st.markdown(

    """
    <div class="hero">

        <div class="tag">
            ✦ Local indexing · Grounded AI answers
        </div>

        <h1>
            Chat with your documents.
        </h1>

        <p>
            Upload PDFs, build a searchable knowledge base
            locally, and get clear answers with page-level
            citations — powered by FAISS and Groq.
        </p>

    </div>
    """,

    unsafe_allow_html=True

)

st.write("")


# ============================================================
# 17. PDF UPLOAD SECTION
# ============================================================

col_a, col_b = st.columns(
    [1.2, 1],
    gap="large"
)

with col_a:

    st.markdown("### 📄 Your knowledge base")

    files = st.file_uploader(

        "Upload PDF files",

        type=["pdf"],

        accept_multiple_files=True,

        help="Text-based PDFs are supported. Scanned PDFs need OCR."

    )

    build = st.button(

        "⚡ Build / update knowledge base",

        type="primary",

        disabled=not files,

        use_container_width=True

    )


with col_b:

    st.markdown("### 🔎 RAG Pipeline")

    st.markdown(

        """
        <div class="hint">

        1. Extract PDF text page-by-page.

        2. Split text into overlapping chunks.

        3. Generate embeddings locally with MiniLM.

        4. Search using FAISS cosine similarity.

        5. Generate grounded answers using Groq.

        </div>
        """,

        unsafe_allow_html=True

    )


# ============================================================
# 18. BUILD / UPDATE KNOWLEDGE BASE
# ============================================================

if build and files:

    current_sig = signature(
        files,
        chunk_size,
        chunk_overlap
    )

    if (
        current_sig == st.session_state.signature
        and st.session_state.index is not None
    ):

        st.info(
            "These PDFs and chunk settings are already indexed. "
            "Reusing the existing FAISS index."
        )

    else:

        with st.spinner(
            "Reading PDFs and building the local FAISS index..."
        ):

            pages, warnings, page_count = extract_pages(files)

            for warning in warnings:

                st.warning(warning)

            if not pages:

                st.error(
                    "No extractable PDF text found. "
                    "Scanned PDFs must be OCR-processed first."
                )

            else:

                chunks = split_pages(

                    pages,

                    chunk_size,

                    chunk_overlap

                )

                try:

                    if not chunks:

                        raise ValueError(
                            "No text chunks were created."
                        )

                    index = build_index(chunks)

                    token_total = count_tokens(chunks)

                    st.session_state.index = index

                    st.session_state.chunks = chunks

                    st.session_state.signature = current_sig

                    st.session_state.stats = {

                        "files": len(files),

                        "pages": page_count,

                        "chunks": len(chunks),

                        "tokens": token_total

                    }

                    st.session_state.messages = []

                    st.success(
                        "Your local FAISS knowledge base is ready!"
                    )

                except Exception as exc:

                    st.error(
                        f"Indexing failed: {type(exc).__name__}: {exc}"
                    )


# ============================================================
# 19. KNOWLEDGE BASE METRICS
# ============================================================

stats = st.session_state.stats

st.markdown("#### Knowledge base overview")

metric_cols = st.columns(4)

metric_data = [

    ("PDF files", stats["files"]),

    ("Pages", stats["pages"]),

    ("Chunks", stats["chunks"]),

    ("Tokens", f'{stats["tokens"]:,}')

]

for col, (label, value) in zip(
    metric_cols,
    metric_data
):

    with col:

        st.markdown(

            f"""
            <div class="metric">

                <div class="metric-label">
                    {label}
                </div>

                <div class="metric-value">
                    {value}
                </div>

            </div>
            """,

            unsafe_allow_html=True

        )


# ============================================================
# 20. CHAT INTERFACE
# ============================================================

st.write("")

st.markdown("### 💬 Ask your documents")


if st.session_state.index is None:

    st.info(
        "Upload one or more PDFs and build the knowledge "
        "base to start chatting."
    )

else:

    # Display previous conversation

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if (
                message["role"] == "assistant"
                and message.get("sources")
            ):

                render_sources(
                    message["sources"]
                )

    # New user question

    question = st.chat_input(
        "Ask a question about your uploaded PDFs..."
    )

    if question:

        st.session_state.messages.append({

            "role": "user",

            "content": question

        })

        with st.chat_message("user"):

            st.markdown(question)

        with st.chat_message("assistant"):

            if not api_key:

                answer = (
                    "Please enter a Groq API key in the sidebar "
                    "or configure GROQ_API_KEY in Streamlit secrets."
                )

                st.error(answer)

                st.session_state.messages.append({

                    "role": "assistant",

                    "content": answer,

                    "sources": []

                })

            else:

                try:

                    with st.spinner(
                        "Retrieving evidence and generating an answer..."
                    ):

                        sources = retrieve(
                            question,
                            top_k
                        )

                        if sources:

                            answer = ask_groq(

                                question,

                                sources,

                                model_id,

                                api_key

                            )

                        else:

                            answer = (
                                "I could not find relevant text "
                                "in the uploaded documents."
                            )

                    st.markdown(answer)

                    if sources:

                        render_sources(sources)

                    st.session_state.messages.append({

                        "role": "assistant",

                        "content": answer,

                        "sources": sources

                    })

                except AuthenticationError:

                    st.error(

                        "Groq rejected the active API key. "
                        "Paste your own valid key in the sidebar "
                        "and submit the question again."

                    )

                    st.session_state.messages.append({

                        "role": "assistant",

                        "content": (
                            "The Groq API key was rejected. "
                            "Enter a valid key in the sidebar and retry."
                        ),

                        "sources": []

                    })

                except RateLimitError:

                    st.error(

                        "Groq rate limit reached for this key/model. "
                        "Try again later or enter your own API key "
                        "in the sidebar and retry."

                    )

                    st.session_state.messages.append({

                        "role": "assistant",

                        "content": (
                            "Groq rate limit reached. "
                            "Please retry later or use your own key."
                        ),

                        "sources": []

                    })

                except APIStatusError as exc:

                    st.error(

                        f"Groq API error ({exc.status_code}): "
                        f"{exc.message}"

                    )

                    st.session_state.messages.append({

                        "role": "assistant",

                        "content": (
                            f"Groq API error ({exc.status_code}). "
                            "Check the model ID and API key, then retry."
                        ),

                        "sources": []

                    })

                except APIConnectionError:

                    st.error(

                        "Could not connect to Groq. "
                        "Check your internet connection."

                    )

                    st.session_state.messages.append({

                        "role": "assistant",

                        "content": (
                            "Connection to Groq failed. Please retry."
                        ),

                        "sources": []

                    })

                except Exception as exc:

                    st.error(

                        f"Unexpected error: "
                        f"{type(exc).__name__}: {exc}"

                    )

                    st.session_state.messages.append({

                        "role": "assistant",

                        "content": (
                            "An unexpected error occurred. "
                            "Please check the application logs and retry."
                        ),

                        "sources": []

                    })
