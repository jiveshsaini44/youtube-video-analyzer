"""Measure retrieval quality so you can put real numbers on your resume.

Retrieval is local, so this uses ZERO Gemini requests for videos that are already cached
(indexed once in the app) or provided as subtitle files. A new YouTube video costs 1 request.

Usage (from the project root):
    cp eval/eval_set.example.json eval/eval_set.json     # then edit with YOUR videos/questions
    python eval/evaluate.py --eval-file eval/eval_set.json --rerank --out eval/results.md

A question is a HIT if a retrieved chunk from the right video lies within `tolerance` seconds of the
moment where the answer actually is. Metrics: Hit@1/3/5 and MRR over the top 10 results.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ytsearch.chunking import chunk_transcript  # noqa: E402
from ytsearch.gemini import GeminiService, get_youtube_transcript  # noqa: E402
from ytsearch.index import (  # noqa: E402
    DEFAULT_EMBEDDING_MODEL, DEFAULT_RERANK_MODEL, VideoIndex, get_embedder, get_reranker,
)
from ytsearch.transcript import load_cached, transcript_from_file  # noqa: E402
from ytsearch.utils import extract_video_id, parse_timestamp, slugify  # noqa: E402


def entry_key(entry: str) -> str:
    """Stable id for a video entry: the YouTube id, or 'file:<slug>' for a subtitle file path."""
    try:
        return extract_video_id(entry)
    except ValueError:
        return f"file:{slugify(Path(entry).name)}"


def is_hit(hit, video_id: str, t: float, tol: float) -> bool:
    c = hit.chunk
    return c.video_id == video_id and (c.start - tol) <= t <= (c.end + tol)


def score_rankings(rankings: list[list[bool]]) -> dict:
    """rankings[q] = list of booleans (is each retrieved result correct?), best first."""
    n = len(rankings)
    if n == 0:
        return {"Hit@1": 0.0, "Hit@3": 0.0, "Hit@5": 0.0, "MRR": 0.0}

    def hit_at(k):
        return sum(any(r[:k]) for r in rankings) / n

    mrr = 0.0
    for r in rankings:
        for pos, ok in enumerate(r, start=1):
            if ok:
                mrr += 1.0 / pos
                break
    return {"Hit@1": hit_at(1), "Hit@3": hit_at(3), "Hit@5": hit_at(5), "MRR": mrr / n}


def load_entry(entry: str):
    key = entry_key(entry)
    if key.startswith("file:"):
        p = Path(entry)
        return transcript_from_file(p.name, p.read_bytes())
    cached = load_cached(key)
    if cached:
        return cached
    service = GeminiService()
    if not service.api_key:
        raise SystemExit(f"{entry} is not cached. Index it once in the app, or set GEMINI_API_KEY (1 request).")
    transcript, _ = get_youtube_transcript(entry, service)
    return transcript


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-file", default="eval/eval_set.json")
    ap.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    ap.add_argument("--window", type=float, default=45)
    ap.add_argument("--overlap", type=float, default=10)
    ap.add_argument("--rerank", action="store_true", help="also evaluate hybrid + cross-encoder reranking")
    ap.add_argument("--out", default=None, help="write the results table to this markdown file")
    args = ap.parse_args()

    spec = json.loads(Path(args.eval_file).read_text(encoding="utf-8"))

    chunks = []
    for entry in spec["videos"]:
        chunks.extend(chunk_transcript(load_entry(entry), args.window, args.overlap))
    print(f"Indexed {len(chunks)} chunks from {len(spec['videos'])} video(s).")

    reranker = get_reranker(DEFAULT_RERANK_MODEL) if args.rerank else None
    index = VideoIndex(chunks, get_embedder(args.embedding_model), reranker)

    configs = [
        ("Keyword only (BM25)", dict(mode="bm25", rerank=False)),
        ("Semantic only", dict(mode="vector", rerank=False)),
        ("Hybrid (RRF)", dict(mode="hybrid", rerank=False)),
    ]
    if args.rerank:
        configs.append(("Hybrid + rerank", dict(mode="hybrid", rerank=True)))

    rows = []
    for name, kwargs in configs:
        rankings = []
        for q in spec["questions"]:
            vid = entry_key(q["video"])
            t = parse_timestamp(q["time"])
            tol = float(q.get("tolerance", 30))
            hits = index.search(q["question"], top_k=10, **kwargs)
            rankings.append([is_hit(h, vid, t, tol) for h in hits])
        rows.append((name, score_rankings(rankings)))

    lines = [
        f"Questions: {len(spec['questions'])}  |  Chunks: {len(chunks)}  |  Embedding model: {args.embedding_model}",
        "",
        "| Method | Hit@1 | Hit@3 | Hit@5 | MRR |",
        "|---|---|---|---|---|",
    ]
    for name, m in rows:
        lines.append(f"| {name} | {m['Hit@1']:.0%} | {m['Hit@3']:.0%} | {m['Hit@5']:.0%} | {m['MRR']:.2f} |")
    report = "\n".join(lines)
    print("\n" + report)
    if args.out:
        Path(args.out).write_text(report + "\n", encoding="utf-8")
        print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
