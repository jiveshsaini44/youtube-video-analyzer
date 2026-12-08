"""Small helpers: URL parsing and timestamp formatting."""

from __future__ import annotations

import re
from urllib.parse import parse_qs, urlparse

_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


def extract_video_id(url_or_id: str) -> str:
    """Return the 11-character video ID from a YouTube URL (or a bare ID)."""
    s = url_or_id.strip()
    if _ID_RE.match(s):
        return s

    u = urlparse(s)
    host = (u.netloc or "").lower()
    for prefix in ("www.", "m."):
        if host.startswith(prefix):
            host = host[len(prefix):]

    candidate = ""
    if host == "youtu.be":
        candidate = u.path.lstrip("/").split("/")[0]
    elif host in ("youtube.com", "music.youtube.com", "youtube-nocookie.com"):
        if u.path == "/watch":
            candidate = parse_qs(u.query).get("v", [""])[0]
        else:
            parts = [p for p in u.path.split("/") if p]
            if len(parts) >= 2 and parts[0] in ("embed", "shorts", "live", "v"):
                candidate = parts[1]

    if _ID_RE.match(candidate):
        return candidate
    raise ValueError(f"Could not find a YouTube video ID in: {url_or_id!r}")


def format_timestamp(seconds: float) -> str:
    """90 -> '1:30', 3725 -> '1:02:05'."""
    total = int(max(0, seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def parse_timestamp(value) -> float:
    """Accept 872, '872', '14:32' or '1:02:05' and return seconds."""
    if isinstance(value, (int, float)):
        return float(value)
    parts = str(value).strip().split(":")
    if len(parts) > 3 or not all(p.strip().replace(".", "", 1).isdigit() for p in parts):
        raise ValueError(f"Bad timestamp: {value!r}")
    seconds = 0.0
    for p in parts:
        seconds = seconds * 60 + float(p)
    return seconds


def timestamp_url(video_id: str, seconds: float) -> str:
    """Link that opens the video at the given second."""
    return f"https://www.youtube.com/watch?v={video_id}&t={int(max(0, seconds))}s"


def is_youtube_id(value: str) -> bool:
    """True for a real YouTube video ID (uploaded files use ids like 'file:my-notes')."""
    return bool(_ID_RE.match(value or ""))


def slugify(name: str) -> str:
    """'My Lecture (1).srt' -> 'my-lecture-1'."""
    stem = re.sub(r"\.[A-Za-z0-9]{1,5}$", "", name.strip())
    slug = re.sub(r"[^A-Za-z0-9]+", "-", stem).strip("-").lower()
    return slug or "untitled"
