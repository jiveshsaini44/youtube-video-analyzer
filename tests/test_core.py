import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from evaluate import entry_key, score_rankings  # noqa: E402
from ytsearch import gemini as gemini_mod  # noqa: E402
from ytsearch.chunking import chunk_transcript, clean_text  # noqa: E402
from ytsearch.gemini import (  # noqa: E402
    BudgetExceeded, GeminiError, GeminiService, build_answer_prompt, get_youtube_transcript, map_error,
)
from ytsearch.index import Hit, VideoIndex, reciprocal_rank_fusion, tokenize  # noqa: E402
from ytsearch.transcript import (  # noqa: E402
    Transcript, TranscriptError, add_durations, load_cached, parse_subtitles, parse_timed_text,
    parse_transcript_json, transcript_from_file,
)
from ytsearch.usage import UsageTracker  # noqa: E402
from ytsearch.utils import (  # noqa: E402
    extract_video_id, format_timestamp, is_youtube_id, parse_timestamp, slugify, timestamp_url,
)


class FakeEmbedder:
    """Bag-of-words hashing embedder so tests run offline without downloading models."""
    dim = 256

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for r, t in enumerate(texts):
            for tok in tokenize(t):
                out[r, hash(tok) % self.dim] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return out / norms


def make_transcript(lines, step=5.0, vid="abcdefghijk"):
    segs = [{"text": t, "start": i * step, "duration": step} for i, t in enumerate(lines)]
    return Transcript(vid, "Test video", segs)


# ---------- utils ----------
@pytest.mark.parametrize("url", [
    "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    "https://youtu.be/dQw4w9WgXcQ?t=42",
    "https://m.youtube.com/watch?v=dQw4w9WgXcQ&list=xyz",
    "https://www.youtube.com/embed/dQw4w9WgXcQ",
    "https://www.youtube.com/shorts/dQw4w9WgXcQ",
    "dQw4w9WgXcQ",
])
def test_extract_video_id(url):
    assert extract_video_id(url) == "dQw4w9WgXcQ"


def test_extract_video_id_rejects_garbage():
    for bad in ("https://example.com/watch?v=dQw4w9WgXcQ", "not a url"):
        with pytest.raises(ValueError):
            extract_video_id(bad)


def test_timestamps_and_ids():
    assert format_timestamp(90) == "1:30"
    assert format_timestamp(3725) == "1:02:05"
    assert parse_timestamp("14:32") == 872
    assert parse_timestamp("1:02:05") == 3725
    assert parse_timestamp(30) == 30
    assert timestamp_url("abc", 130.7) == "https://www.youtube.com/watch?v=abc&t=130s"
    with pytest.raises(ValueError):
        parse_timestamp("abc")
    assert is_youtube_id("dQw4w9WgXcQ") and not is_youtube_id("file:my-notes")
    assert slugify("My Lecture (1).srt") == "my-lecture-1"


# ---------- subtitle / transcript parsing ----------
SRT = """1
00:00:01,000 --> 00:00:04,000
Hello and welcome.

2
00:00:04,500 --> 00:00:09,000
Today: gradient descent
and the loss function.
"""

VTT = """WEBVTT

NOTE this is a comment

00:01.000 --> 00:03.500 align:start position:0%
<c.colorE5E5E5>Hello</c> <00:00:02.000>there &amp; welcome

00:03.500 --> 00:05.000
Hello there &amp; welcome

1:02:03.000 --> 1:02:08.000
Late segment
"""


def test_parse_srt():
    segs = parse_subtitles(SRT)
    assert [s["start"] for s in segs] == [1.0, 4.5]
    assert segs[1]["text"] == "Today: gradient descent and the loss function."
    assert segs[0]["duration"] == pytest.approx(3.0)


def test_parse_vtt_strips_tags_dedupes_and_handles_hours():
    segs = parse_subtitles(VTT)
    assert segs[0]["text"] == "Hello there & welcome"
    assert len(segs) == 2                      # repeated caption line removed
    assert segs[1]["start"] == 3723.0


def test_parse_timed_text():
    segs = parse_timed_text("[0:10] intro line\ncontinues here\n1:05 next part\n(1:02:03) late")
    assert [s["start"] for s in segs] == [10, 65, 3723]
    assert segs[0]["text"] == "intro line continues here"
    assert segs[0]["duration"] == 55


def test_transcript_from_file_errors_and_ids():
    t = transcript_from_file("My Talk.srt", SRT.encode())
    assert t.video_id == "file:my-talk" and t.title == "My Talk"
    assert transcript_from_file("a.srt", SRT.encode(), video_id="dQw4w9WgXcQ").video_id == "dQw4w9WgXcQ"
    with pytest.raises(TranscriptError):
        transcript_from_file("notes.txt", b"no timestamps here")
    with pytest.raises(TranscriptError):
        transcript_from_file("x.pdf", b"")


# ---------- Gemini JSON output ----------
def test_parse_transcript_json_variants():
    clean = json.dumps([{"start": "00:00", "text": "hi"}, {"start": "1:05", "text": "there"}])
    segs = parse_transcript_json(clean)
    assert [s["start"] for s in segs] == [0, 65] and segs[0]["duration"] == 65 and segs[1]["duration"] == 30

    fenced = "```json\n" + clean + "\n```"
    assert len(parse_transcript_json(fenced)) == 2

    numeric = json.dumps([{"start": 12.5, "text": "x"}])
    assert parse_transcript_json(numeric)[0]["start"] == 12.5

    wrapped = json.dumps({"segments": [{"start": "0:01", "text": "y"}]})
    assert len(parse_transcript_json(wrapped)) == 1


def test_parse_transcript_json_salvages_truncated_output():
    cut = '[{"start": "00:00", "text": "first \\"quoted\\" part"}, {"start": "00:30", "text": "second"}, {"start": "01:0'
    segs = parse_transcript_json(cut)
    assert [s["text"] for s in segs] == ['first "quoted" part', "second"]


def test_parse_transcript_json_garbage():
    assert parse_transcript_json("sorry, I can't do that") == []
    assert parse_transcript_json("") == []
    assert parse_transcript_json('[{"start": "bad", "text": "x"}, {"nope": 1}]') == []


def test_add_durations_handles_equal_starts():
    segs = add_durations([{"text": "a", "start": 5}, {"text": "b", "start": 5}])
    assert all(s["duration"] > 0 for s in segs)


# ---------- chunking ----------
def test_clean_text():
    assert clean_text("[Music] hello\nworld  >> hi") == "hello world hi"


def test_chunking_overlap_and_progress():
    t = make_transcript([f"line {i}" for i in range(60)])
    chunks = chunk_transcript(t, window=45, overlap=10)
    assert len(chunks) > 3
    starts = [c.start for c in chunks]
    assert starts == sorted(set(starts))
    assert chunks[1].start < chunks[0].end
    assert "59" in {w for c in chunks for w in c.text.split()}


def test_chunking_no_overlap_validation_and_empty_captions():
    t = make_transcript([f"x{i}" for i in range(20)])
    chunks = chunk_transcript(t, window=20, overlap=0)
    assert chunks[1].start == chunks[0].end
    with pytest.raises(ValueError):
        chunk_transcript(t, window=10, overlap=10)
    assert chunk_transcript(make_transcript(["[Music]", "real words", "[Applause]"]))[0].text == "real words"


# ---------- retrieval ----------
def test_rrf_prefers_docs_in_both_lists():
    fused = dict(reciprocal_rank_fusion([[1, 2, 3], [3, 4, 1]]))
    assert fused[1] > fused[2] and fused[3] > fused[4]


def build_index():
    lines = (
        ["gradient descent updates the model weights to reduce the loss"] * 3
        + ["today we cook pasta with tomato sauce and basil"] * 3
        + ["overfitting happens when the model memorizes training data use dropout"] * 3
        + ["the football match ended with a late goal"] * 3
    )
    chunks = chunk_transcript(make_transcript(lines, step=15.0), window=45, overlap=0)
    return VideoIndex(chunks, FakeEmbedder()), chunks


@pytest.mark.parametrize("mode", ["hybrid", "vector", "bm25"])
def test_search_finds_right_topic(mode):
    index, _ = build_index()
    assert "overfitting" in index.search("what is overfitting and dropout", top_k=1, mode=mode)[0].chunk.text
    assert "gradient" in index.search("gradient descent loss", top_k=1, mode=mode)[0].chunk.text


def test_search_edge_cases_and_dedupe():
    index, _ = build_index()
    assert index.search("   ") == []
    assert index.search("zzzzqqq", mode="bm25") == []
    with pytest.raises(ValueError):
        index.search("x", mode="nope")
    with pytest.raises(ValueError):
        VideoIndex([], FakeEmbedder())
    assert len(index.search("pasta tomato", top_k=10, mode="bm25", dedupe_gap=1000)) == 1


def test_rerank_hook_reorders():
    class FlipReranker:
        def predict(self, pairs):
            return list(range(len(pairs)))

    index, _ = build_index()
    index.reranker = FlipReranker()
    q = "model weights loss training"
    plain = index.search(q, top_k=3, mode="vector", dedupe_gap=0)
    reranked = index.search(q, top_k=3, mode="vector", rerank=True, dedupe_gap=0)
    assert [h.chunk.start for h in plain] != [h.chunk.start for h in reranked]


# ---------- usage budget ----------
def test_usage_tracker(tmp_path):
    u = UsageTracker(tmp_path / "usage.json")
    assert u.used_today() == 0 and u.remaining(20) == 20
    u.record()
    u.record(2)
    assert u.used_today() == 3 and u.remaining(20) == 17 and u.remaining(2) == 0
    (tmp_path / "usage.json").write_text(json.dumps({"date": "2000-01-01", "count": 99}))
    assert u.used_today() == 0     # a new Pacific day resets the counter


# ---------- Gemini service (fake client, no network, no quota) ----------
class FakeModels:
    def __init__(self, text="[]", exc=None, models=()):
        self.text, self.exc, self._models, self.calls = text, exc, models, []

    def generate_content(self, model, contents, config):
        self.calls.append((model, contents, config))
        if self.exc:
            raise self.exc
        return SimpleNamespace(text=self.text)

    def list(self):
        return list(self._models)


def real_hit(text="gradient descent is great"):
    return Hit(chunk_transcript(make_transcript([text]))[0], 1.0)


def make_service(tmp_path, **kw):
    models = FakeModels(**kw)
    svc = GeminiService("key", model="m", daily_limit=3, usage=UsageTracker(tmp_path / "u.json"),
                        client=SimpleNamespace(models=models))
    return svc, models


def test_transcribe_youtube_counts_one_request(tmp_path):
    payload = json.dumps([{"start": "00:00", "text": "hello"}, {"start": "00:30", "text": "world"}])
    svc, models = make_service(tmp_path, text=payload)
    segs = svc.transcribe_youtube("https://youtu.be/dQw4w9WgXcQ")
    assert [s["text"] for s in segs] == ["hello", "world"]
    assert len(models.calls) == 1 and svc.usage.used_today() == 1
    part = models.calls[0][1].parts[0]
    assert part.file_data.file_uri == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


def test_no_speech_raises(tmp_path):
    svc, _ = make_service(tmp_path, text="[]")
    with pytest.raises(TranscriptError):
        svc.transcribe_youtube("dQw4w9WgXcQ")


def test_budget_blocks_requests_before_sending(tmp_path):
    svc, models = make_service(tmp_path, text="ok")
    svc.usage.record(3)
    hit = real_hit("some words")
    with pytest.raises(BudgetExceeded):
        svc.answer("q?", [hit])
    assert models.calls == []


def test_answer_and_empty_hits(tmp_path):
    svc, models = make_service(tmp_path, text="  The answer [1].  ")
    hit = real_hit()
    assert svc.answer("what?", [hit]) == "The answer [1]."
    assert svc.answer("what?", []).startswith("I couldn't find")
    assert len(models.calls) == 1          # empty hits never cost a request
    prompt = build_answer_prompt("what?", [hit])
    assert "[1] (Test video, 0:00)" in prompt and "Question: what?" in prompt


def test_missing_key_and_error_mapping(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(GeminiError, match="No Gemini API key"):
        GeminiService(None, usage=UsageTracker(tmp_path / "u.json")).answer("q", [real_hit()])

    class Err(Exception):
        def __init__(self, code, message=""):
            self.code, self.message = code, message

    assert "quota" in str(map_error(Err(429))).lower()
    assert "Model not found" in str(map_error(Err(404)))
    assert "public" in str(map_error(Err(400, "bad video")))
    assert "temporarily" in str(map_error(Err(503)))

    svc, _ = make_service(tmp_path, exc=Err(429))
    with pytest.raises(GeminiError, match="rate limit"):
        svc.answer("q", [real_hit("a b c")])


def test_list_models_filters(tmp_path):
    ms = [
        SimpleNamespace(name="models/gemini-a-flash", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-embedding", supported_actions=["embedContent"]),
        SimpleNamespace(name="models/other", supported_actions=["generateContent"]),
    ]
    svc, _ = make_service(tmp_path, models=ms)
    assert svc.list_models() == ["gemini-a-flash"]


def test_youtube_transcript_is_cached_so_second_call_is_free(tmp_path, monkeypatch):
    monkeypatch.setattr(gemini_mod, "fetch_title", lambda vid: "Cached title")
    payload = json.dumps([{"start": "00:00", "text": "hello"}])
    svc, models = make_service(tmp_path, text=payload)
    t1, used1 = get_youtube_transcript("dQw4w9WgXcQ", svc, cache_dir=tmp_path)
    t2, used2 = get_youtube_transcript("https://youtu.be/dQw4w9WgXcQ", svc, cache_dir=tmp_path)
    assert (used1, used2) == (True, False) and t2.title == "Cached title"
    assert len(models.calls) == 1
    assert load_cached("dQw4w9WgXcQ", tmp_path).segments[0]["text"] == "hello"
    with pytest.raises(TranscriptError):
        get_youtube_transcript("not-a-link", svc, cache_dir=tmp_path)


# ---------- evaluation helpers ----------
def test_score_rankings_and_entry_key():
    m = score_rankings([[True, False], [False, True], [False, False]])
    assert m["Hit@1"] == pytest.approx(1 / 3) and m["Hit@3"] == pytest.approx(2 / 3)
    assert m["MRR"] == pytest.approx((1 + 0.5 + 0) / 3)
    assert score_rankings([])["MRR"] == 0.0
    assert entry_key("https://youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert entry_key("eval/My Lecture.srt") == "file:my-lecture"
