"""Download the free local models once (used at build time on Render, or to prepare offline use).

    python scripts/download_models.py                 # English embedder + reranker
    python scripts/download_models.py --multilingual  # also Hindi/multilingual embedder
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ytsearch.index import (  # noqa: E402
    DEFAULT_EMBEDDING_MODEL, DEFAULT_RERANK_MODEL, MULTILINGUAL_EMBEDDING_MODEL,
    get_embedder, get_reranker,
)

ap = argparse.ArgumentParser()
ap.add_argument("--multilingual", action="store_true")
ap.add_argument("--no-rerank", action="store_true")
args = ap.parse_args()

print("Downloading", DEFAULT_EMBEDDING_MODEL)
get_embedder(DEFAULT_EMBEDDING_MODEL)
if args.multilingual:
    print("Downloading", MULTILINGUAL_EMBEDDING_MODEL)
    get_embedder(MULTILINGUAL_EMBEDDING_MODEL)
if not args.no_rerank:
    print("Downloading", DEFAULT_RERANK_MODEL)
    get_reranker(DEFAULT_RERANK_MODEL)
print("Done.")
