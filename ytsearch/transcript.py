"""Transcript data + legal ways to get one.

Supported sources (no scraping of YouTube):
  1. Gemini API reads a public YouTube link (see gemini.py) - the officially supported route.
  2. Subtitle / transcript files you provide (.srt, .vtt, or .txt with timestamps).
  3. Your own audio/video files, transcribed locally with Whisper (optional install).
"""

from __future__ import annotations

import html
import json
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .utils import parse_timestamp, slugify

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "transcripts"
DEFAULT_LAST_SEGMENT_SECONDS = 30.0


class TranscriptError(Exception):
    """A transcript could not be obtained (message is safe to show to the user)."""


@dataclass
class Transcript:
    video_id: str          # YouTube id, or 'file:<slug>' for uploaded files
    title: str
    segments: list[dict]   # each: {"text": str, "start": float, "duration": float}


# ----------------------------- cache -----------------------------

def _safe_name(video_id: str) -> str:
    return video_id.replace(":", "_")


def load_cached(video_id: str, cache_dir: Path | str = DEFAULT_CACHE_DIR) -> Transcript | None:
    path = Path(cache_dir) / f"{_safe_name(video_id)}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return Transcript(data["video_id"], data["title"], data["segments"])
    except (ValueError, KeyError):
        return None


def save_cached(t: Transcript, cache_dir: Path | str = DEFAULT_CACHE_DIR) -> None:
    path = Path(cache_dir) / f"{_safe_name(t.video_id)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"video_id": t.video_id, "title": t.title, "segments": t.segments}, ensure_ascii=False),
        encoding="utf-8",
    )


def fetch_title(video_id: str) -> str:
    """Video title via YouTube's public oEmbed endpoint (no key). Falls back to the id."""
    try:
        watch = f"https://www.youtube.com/watch?v={video_id}"
        url = "https://www.youtube.com/oembed?format=json&url=" + urllib.parse.quote(watch, safe="")
        with urllib.request.urlopen(url, timeout=5) as resp:
            return json.load(resp).get("title") or video_id
    except Exception:
        return video_id


# ----------------------------- shared helpers -----------------------------

def add_durations(items: list[dict]) -> list[dict]:
    """items: [{'text','start'}] -> sorted segments with 'duration' filled from the next start."""
    segs = sorted(({"text": i["text"], "start": float(i["start"])} for i in items), key=lambda s: s["start"])
    for n, s in enumerate(segs):
        if n + 1 < len(segs):
            gap = segs[n + 1]["start"] - s["start"]
            s["duration"] = gap if gap > 0 else 1.0
        else:
            s["duration"] = DEFAULT_LAST_SEGMENT_SECONDS
    return segs


# ----------------------------- Gemini JSON output -----------------------------

_SALVAGE = re.compile(r'\{\s*"start"\s*:\s*"([^"]*)"\s*,\s*"text"\s*:\s*"((?:[^"\\]|\\.)*)"\s*\}', re.S)


def parse_transcript_json(raw: str) -> list[dict]:
    """Parse the JSON array Gemini returns. Salvages complete items if the output was cut off."""
    raw = (raw or "").strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.S).strip()
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            data = data.get("segments") or data.get("transcript") or []
    except json.JSONDecodeError:
        data = []
        for start, text in _SALVAGE.findall(raw):
            try:
                data.append({"start": start, "text": json.loads(f'"{text}"')})
            except json.JSONDecodeError:
                continue

    items = []
    for it in data if isinstance(data, list) else []:
        try:
            start = parse_timestamp(it["start"])
            text = str(it["text"]).strip()
        except (KeyError, TypeError, ValueError):
            continue
        if text:
            items.append({"text": text, "start": start})
    return add_durations(items)


# ----------------------------- subtitle / text files -----------------------------

_TIME = r"(?:(\d+):)?(\d{1,2}):(\d{2})(?:[.,](\d{1,3}))?"
_CUE = re.compile(rf"^\s*{_TIME}\s*-->\s*{_TIME}")
_TAGS = re.compile(r"<[^>]+>")
_TXT_LINE = re.compile(r"^\s*[\[(]?(\d{1,2}:\d{2}(?::\d{2})?)[\])]?\s*[-–—:]?\s*(.*)$")


def _secs(g) -> float:
    h, m, s, ms = g
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + int((ms or "0").ljust(3, "0")) / 1000


def parse_subtitles(text: str) -> list[dict]:
    """Parse SRT or WebVTT into segments."""
    text = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    cues, cur = [], None
    for line in text.split("\n"):
        m = _CUE.match(line)
        if m:
            if cur:
                cues.append(cur)
            g = m.groups()
            start, end = _secs(g[:4]), _secs(g[4:])
            cur = {"start": start, "duration": max(0.0, end - start), "lines": []}
        elif cur is not None:
            if not line.strip():
                cues.append(cur)
                cur = None
            else:
                cur["lines"].append(line)
    if cur:
        cues.append(cur)

    segs, last_text = [], None
    for c in cues:
        t = html.unescape(_TAGS.sub("", " ".join(c["lines"])))
        t = re.sub(r"\s+", " ", t).strip()
        if not t or t == last_text:  # auto-captions often repeat the previous line
            continue
        last_text = t
        segs.append({"text": t, "start": c["start"], "duration": c["duration"] or 1.0})
    return segs


def parse_timed_text(text: str) -> list[dict]:
    """Plain text where lines start with a timestamp: '[12:34] words' or '12:34 words'."""
    items: list[dict] = []
    for line in text.replace("\r\n", "\n").split("\n"):
        m = _TXT_LINE.match(line)
        if m:
            try:
                items.append({"start": parse_timestamp(m.group(1)), "text": m.group(2).strip()})
                continue
            except ValueError:
                pass
        if items and line.strip():
            items[-1]["text"] += " " + line.strip()
    items = [i for i in items if i["text"]]
    return add_durations(items)


def transcript_from_file(filename: str, data: bytes, video_id: str | None = None, title: str | None = None) -> Transcript:
    """Build a Transcript from an uploaded .srt/.vtt/.txt file."""
    ext = Path(filename).suffix.lower()
    text = data.decode("utf-8", errors="replace")
    if ext in (".srt", ".vtt"):
        segments = parse_subtitles(text)
    elif ext in (".txt", ".md"):
        segments = parse_timed_text(text)
    else:
        raise TranscriptError(f"Unsupported file type '{ext}'. Use .srt, .vtt or .txt with timestamps.")
    if not segments:
        raise TranscriptError(
            f"No timestamped text found in {filename}. Use .srt/.vtt, or a .txt where lines start "
            "with a time like [12:34] or 1:02:03."
        )
    return Transcript(video_id or f"file:{slugify(filename)}", title or Path(filename).stem, segments)


# ----------------------------- your own audio/video (optional) -----------------------------

def transcribe_local_media(path: str, model_size: str = "base") -> list[dict]:
    """Transcribe an audio/video file YOU own with faster-whisper (runs locally, free)."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise TranscriptError(
            "Local transcription needs an extra package: pip install -r requirements-optional.txt"
        ) from exc
    try:
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        segments, _info = model.transcribe(path, vad_filter=True)
        return [
            {"text": s.text.strip(), "start": float(s.start), "duration": float(s.end - s.start)}
            for s in segments
            if s.text.strip()
        ]
    except Exception as exc:
        raise TranscriptError(f"Local transcription failed: {exc}") from exc
