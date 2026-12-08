"""Turn short caption lines into ~45-second overlapping chunks that keep their timestamps."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .transcript import Transcript

_BRACKETS = re.compile(r"\[[^\]]*\]")  # [Music], [Applause]
_SPACES = re.compile(r"\s+")


@dataclass
class Chunk:
    video_id: str
    title: str
    text: str
    start: float  # seconds
    end: float    # seconds


def clean_text(text: str) -> str:
    text = _BRACKETS.sub(" ", text).replace(">>", " ")
    return _SPACES.sub(" ", text).strip()


def chunk_transcript(transcript: Transcript, window: float = 45.0, overlap: float = 10.0) -> list[Chunk]:
    """Sliding time window over caption segments.

    window  - target chunk length in seconds
    overlap - seconds shared with the next chunk (so answers on a boundary aren't cut in half)
    """
    if window <= 0:
        raise ValueError("window must be > 0")
    if not 0 <= overlap < window:
        raise ValueError("overlap must be >= 0 and smaller than window")

    segs = []
    for s in transcript.segments:
        text = clean_text(s["text"])
        if text:
            segs.append({**s, "text": text})

    chunks: list[Chunk] = []
    n = len(segs)
    i = 0
    while i < n:
        start = segs[i]["start"]
        j = i
        while j < n and segs[j]["start"] - start < window:
            j += 1
        group = segs[i:j]
        last = group[-1]
        end = last["start"] + last.get("duration", 0.0)
        chunks.append(Chunk(
            video_id=transcript.video_id,
            title=transcript.title,
            text=" ".join(s["text"] for s in group),
            start=start,
            end=end,
        ))
        if j >= n:
            break
        # Step back so the next chunk re-uses the last `overlap` seconds (always moves forward).
        nxt = j
        while nxt > i + 1 and segs[nxt - 1]["start"] >= end - overlap:
            nxt -= 1
        i = nxt
    return chunks
