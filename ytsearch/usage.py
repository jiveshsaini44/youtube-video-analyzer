"""Tiny persistent counter so the app never blows through the Gemini free-tier daily limit.

Google resets daily quotas at midnight Pacific time, so we count per Pacific calendar day.
The counter is per *project* on Google's side; this local file is a safety guard, not the source
of truth (check https://aistudio.google.com/rate-limit for your real limits).
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

DEFAULT_USAGE_PATH = Path(os.environ.get("USAGE_FILE") or Path(__file__).resolve().parent.parent / "data" / "usage.json")


def pacific_today() -> str:
    return datetime.now(ZoneInfo("America/Los_Angeles")).date().isoformat()


class UsageTracker:
    def __init__(self, path: Path | str = DEFAULT_USAGE_PATH):
        self.path = Path(path)

    def _read(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if data.get("date") == pacific_today() else {"date": pacific_today(), "count": 0}
        except (OSError, ValueError):
            return {"date": pacific_today(), "count": 0}

    def used_today(self) -> int:
        return int(self._read()["count"])

    def record(self, n: int = 1) -> int:
        data = self._read()
        data["count"] = int(data["count"]) + n
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(data), encoding="utf-8")
        except OSError:
            pass  # read-only filesystem: the guard just becomes best-effort
        return data["count"]

    def remaining(self, daily_limit: int) -> int:
        return max(0, daily_limit - self.used_today())
