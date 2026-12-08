"""YouTube Transcript Search: a small, free, legally-sourced RAG pipeline."""

from .chunking import Chunk, chunk_transcript
from .gemini import BudgetExceeded, GeminiError, GeminiService, get_youtube_transcript
from .index import Hit, VideoIndex, get_embedder, get_reranker, reciprocal_rank_fusion
from .transcript import Transcript, TranscriptError, transcript_from_file
from .usage import UsageTracker
from .utils import extract_video_id, format_timestamp, parse_timestamp, timestamp_url

__all__ = [
    "Chunk", "chunk_transcript", "BudgetExceeded", "GeminiError", "GeminiService",
    "get_youtube_transcript", "Hit", "VideoIndex", "get_embedder", "get_reranker",
    "reciprocal_rank_fusion", "Transcript", "TranscriptError", "transcript_from_file",
    "UsageTracker", "extract_video_id", "format_timestamp", "parse_timestamp", "timestamp_url",
]
