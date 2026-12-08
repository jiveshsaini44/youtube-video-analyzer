"""Streamlit UI for YouTube Transcript Search.  Run with:  streamlit run app.py"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import streamlit as st

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

from ytsearch.chunking import chunk_transcript
from ytsearch.gemini import (
    DEFAULT_DAILY_LIMIT,
    DEFAULT_MODEL,
    BudgetExceeded,
    GeminiError,
    GeminiService,
    get_youtube_transcript,
)
from ytsearch.index import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_RERANK_MODEL,
    MULTILINGUAL_EMBEDDING_MODEL,
    VideoIndex,
    get_embedder,
    get_reranker,
)
from ytsearch.transcript import Transcript, TranscriptError, transcribe_local_media, transcript_from_file
from ytsearch.usage import UsageTracker
from ytsearch.utils import extract_video_id, format_timestamp, is_youtube_id, slugify, timestamp_url

st.set_page_config(page_title="YouTube Transcript Search", page_icon="🔎", layout="wide")

SUBTITLE_EXTS = {".srt", ".vtt", ".txt", ".md"}
MEDIA_EXTS = {".mp3", ".wav", ".m4a", ".mp4", ".mkv", ".webm"}

ss = st.session_state
ss.setdefault("transcripts", {})  # video_id -> Transcript
ss.setdefault("index", None)
ss.setdefault("models", [])
ss.setdefault("answers", {})
ss.setdefault("last", None)
tracker = UsageTracker()


@st.cache_resource(show_spinner="Loading embedding model (first run downloads ~130 MB)...")
def load_embedder(name: str):
    return get_embedder(name)


@st.cache_resource(show_spinner="Loading reranker model...")
def load_reranker(name: str):
    return get_reranker(name)


def _secret_key() -> str:
    try:
        return st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        return ""


def _pick_default(models: list[str]) -> int:
    if DEFAULT_MODEL in models:
        return models.index(DEFAULT_MODEL)
    for needle in ("flash-lite", "flash"):
        for i, m in enumerate(models):
            if needle in m:
                return i
    return 0


# ----------------------------- sidebar -----------------------------
st.sidebar.header("Gemini (free tier)")
env_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or _secret_key()
typed_key = st.sidebar.text_input(
    "API key", type="password", help="Free key from https://aistudio.google.com/apikey. Never committed or saved."
)
api_key = typed_key or env_key
if env_key and not typed_key:
    st.sidebar.caption("Using the key from the environment / secrets.")

if st.sidebar.button("Load available models"):
    try:
        ss["models"] = GeminiService(api_key or None, usage=tracker).list_models()
    except GeminiError as exc:
        st.sidebar.error(str(exc))

if ss["models"]:
    model = st.sidebar.selectbox("Model", ss["models"], index=_pick_default(ss["models"]))
else:
    model = st.sidebar.text_input("Model", DEFAULT_MODEL, help="Names change often; use 'Load available models'.")

daily_limit = int(st.sidebar.number_input("Daily request budget", 1, 1000, DEFAULT_DAILY_LIMIT))
used = tracker.used_today()
st.sidebar.progress(min(1.0, used / daily_limit), text=f"{used}/{daily_limit} Gemini requests used today (Pacific day)")
st.sidebar.caption("1 request = 1 new video transcript, or 1 written answer. Cached videos are free.")
service = GeminiService(api_key or None, model=model, daily_limit=daily_limit, usage=tracker)

use_gemini = st.sidebar.checkbox("Write answers with Gemini (1 request per question)", value=True)

with st.sidebar.expander("Indexing (applies on rebuild)"):
    embed_label = st.selectbox("Embedding model", ["English (fast)", "Multilingual (Hindi + others)"])
    embed_model = DEFAULT_EMBEDDING_MODEL if embed_label.startswith("English") else MULTILINGUAL_EMBEDDING_MODEL
    window = st.slider("Chunk length (seconds)", 20, 120, 45, step=5)
    overlap = st.slider("Chunk overlap (seconds)", 0, 30, 10, step=5)

st.sidebar.subheader("Search")
mode_label = st.sidebar.radio("Retrieval mode", ["Hybrid (meaning + keywords)", "Semantic only", "Keyword only (BM25)"])
mode = {"Hybrid": "hybrid", "Semantic": "vector", "Keyword": "bm25"}[mode_label.split(" ")[0]]
use_rerank = st.sidebar.checkbox("Rerank results (more accurate, slower)", value=False)
top_k = st.sidebar.slider("Results to show", 1, 10, 5)


# ----------------------------- indexing -----------------------------
def rebuild_index() -> None:
    chunks = []
    for t in ss["transcripts"].values():
        chunks.extend(chunk_transcript(t, window=window, overlap=overlap))
    ss["last"] = None
    if not chunks:
        ss["index"] = None
        return
    with st.spinner("Embedding chunks and building the index..."):
        embedder = load_embedder(embed_model)
        reranker = load_reranker(DEFAULT_RERANK_MODEL) if use_rerank else None
        ss["index"] = VideoIndex(chunks, embedder, reranker)


# ----------------------------- main -----------------------------
st.title("🔎 YouTube Transcript Search")
st.caption(
    "Ask a question about videos and jump to the exact moment. Retrieval runs locally and free; "
    "Gemini (free tier) transcribes public YouTube links and writes answers."
)

tab_yt, tab_files = st.tabs(["▶ YouTube links (via Gemini)", "📄 My own files"])

with tab_yt:
    urls_text = st.text_area(
        "Public YouTube links (one per line)",
        placeholder="https://www.youtube.com/watch?v=...",
        height=110,
    )
    st.caption(
        "Uses 1 Gemini request per new video (already-cached videos are free). Only public videos work. "
        "Gemini timestamps are approximate."
    )
    if st.button("Add videos & build index", type="primary"):
        urls = [u.strip() for u in urls_text.splitlines() if u.strip()]
        if not urls:
            st.warning("Paste at least one YouTube link.")
        else:
            added = spent = 0
            for url in urls:
                try:
                    with st.spinner(f"Getting transcript for {url} (new videos can take a minute)..."):
                        t, used_request = get_youtube_transcript(url, service)
                    ss["transcripts"][t.video_id] = t
                    added += 1
                    spent += int(used_request)
                except BudgetExceeded as exc:
                    st.error(str(exc))
                    break
                except (TranscriptError, GeminiError) as exc:
                    st.error(f"{url}: {exc}")
            if added:
                rebuild_index()
                st.success(f"Added {added} video(s); {spent} Gemini request(s) used.")

with tab_files:
    st.write(
        "Use transcripts you already have (**.srt**, **.vtt**, or **.txt** with lines like `[12:34] words`), "
        "or audio/video files **you own** (transcribed locally with Whisper if installed)."
    )
    files = st.file_uploader(
        "Files", accept_multiple_files=True, type=[e.lstrip(".") for e in sorted(SUBTITLE_EXTS | MEDIA_EXTS)]
    )
    link = st.text_input(
        "Optional: the YouTube link for this file (only when uploading one file)",
        placeholder="https://www.youtube.com/watch?v=...",
        help="Lets results open the video at the right second.",
    )
    if st.button("Add files & build index"):
        if not files:
            st.warning("Choose at least one file.")
        else:
            added = 0
            video_id = None
            if len(files) == 1 and link.strip():
                try:
                    video_id = extract_video_id(link)
                except ValueError as exc:
                    st.error(str(exc))
                    files = []
            for f in files:
                ext = Path(f.name).suffix.lower()
                try:
                    if ext in SUBTITLE_EXTS:
                        t = transcript_from_file(f.name, f.getvalue(), video_id=video_id)
                    else:
                        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                            tmp.write(f.getvalue())
                            path = tmp.name
                        try:
                            with st.spinner(f"Transcribing {f.name} locally (slow on CPU)..."):
                                segs = transcribe_local_media(path)
                        finally:
                            os.unlink(path)
                        t = Transcript(video_id or f"file:{slugify(f.name)}", Path(f.name).stem, segs)
                    ss["transcripts"][t.video_id] = t
                    added += 1
                except TranscriptError as exc:
                    st.error(f"{f.name}: {exc}")
            if added:
                rebuild_index()
                st.success(f"Added {added} file(s).")

index: VideoIndex | None = ss["index"]

if index is None:
    st.info("Add a YouTube link or a transcript file above to start.")
else:
    top_row = st.columns([4, 1])
    with top_row[0]:
        with st.expander(f"Indexed sources ({len(ss['transcripts'])})"):
            for t in ss["transcripts"].values():
                st.write(f"- {t.title}")
    with top_row[1]:
        if st.button("Rebuild index"):
            rebuild_index()
            st.rerun()
        if st.button("Clear all"):
            ss["transcripts"], ss["index"], ss["last"] = {}, None, None
            st.rerun()

    with st.form("ask"):
        question = st.text_input("Ask a question", placeholder="e.g. What is gradient descent?")
        submitted = st.form_submit_button("Search")

    if submitted and question.strip():
        if use_rerank and index.reranker is None:
            index.reranker = load_reranker(DEFAULT_RERANK_MODEL)
        hits = index.search(question, top_k=top_k, mode=mode, rerank=use_rerank)
        answer, error = None, None
        if use_gemini and hits:
            key = (question.strip(), tuple((h.chunk.video_id, h.chunk.start) for h in hits), model)
            if key in ss["answers"]:
                answer = ss["answers"][key]
            else:
                try:
                    with st.spinner("Asking Gemini..."):
                        answer = service.answer(question, hits)
                    ss["answers"][key] = answer
                except GeminiError as exc:
                    error = str(exc)
        ss["last"] = {"question": question, "hits": hits, "answer": answer, "error": error}
        st.rerun()

    last = ss["last"]
    if last:
        if last["answer"]:
            st.markdown("### Answer")
            st.write(last["answer"])
        elif last["error"]:
            st.warning(f"{last['error']}  Showing matching moments instead.")

        hits = last["hits"]
        if not hits:
            st.info("No relevant moments found. Try different words.")
        else:
            st.markdown("### Best moments")
            top = hits[0].chunk
            if is_youtube_id(top.video_id):
                st.video(f"https://www.youtube.com/watch?v={top.video_id}", start_time=int(top.start))
            for n, h in enumerate(hits, start=1):
                c = h.chunk
                label = f"[{n}] {c.title}  •  {format_timestamp(c.start)}–{format_timestamp(c.end)}"
                with st.expander(label, expanded=(n == 1)):
                    st.write(c.text)
                    if is_youtube_id(c.video_id):
                        st.markdown(f"[▶ Open at {format_timestamp(c.start)}]({timestamp_url(c.video_id, c.start)})")
                    bits = []
                    if h.vector_rank:
                        bits.append(f"semantic rank #{h.vector_rank}")
                    if h.bm25_rank:
                        bits.append(f"keyword rank #{h.bm25_rank}")
                    if h.rerank_score is not None:
                        bits.append(f"rerank score {h.rerank_score:.2f}")
                    if bits:
                        st.caption(" • ".join(bits))
