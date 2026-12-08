# 🔎 YouTube Transcript Search (RAG, free + legally sourced)

Ask a question about videos and jump to the **exact moment** it is answered.

## How it stays legal and free

| Concern | What this project does |
|---|---|
| Getting transcripts | **No scraping.** Public YouTube links are passed to the **official Gemini API**, which supports YouTube URLs as input. Or you upload your own subtitle files (`.srt`, `.vtt`, `.txt`), or your own audio/video (local Whisper, optional). |
| Cost | Gemini **free tier** (no credit card). Everything else runs locally for free. |
| Quota | A built-in **daily request budget** (default 20) counts every Gemini request *before* sending it. Transcripts are cached, so each video costs 1 request, ever. |
| Libraries | Only mainstream, permissively licensed open-source packages (table below). |
| Secrets | API key comes from `.env` / environment / the sidebar box. It is git-ignored and never saved. |

> This is not legal advice. Only process videos you own or have the right to use, and follow YouTube's and Google's current terms.
> Gemini's free tier may use your prompts to improve Google's products (check Google's current terms), so don't send private content.

## How it works

```
Public YouTube link --(1 Gemini request, cached)--> timestamped transcript
Your .srt/.vtt/.txt  ---------------------------->  timestamped transcript
        -> 45s overlapping chunks -> local embeddings (FAISS) + BM25 keywords
Question -> hybrid search (Reciprocal Rank Fusion) -> optional reranker
        -> best moments with clickable timestamps
        -> (optional, 1 Gemini request) short cited answer
```

Searching, chunking, embeddings and reranking are all **local and unlimited**. Gemini is used only for transcribing new YouTube videos and writing answers.

## Setup (about 10 minutes)

Needs **Python 3.10 to 3.12**.

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell
source .venv/bin/activate           # Mac / Linux

pip install -r requirements.txt
```

### Get a free Gemini API key
1. Open https://aistudio.google.com/apikey and sign in with a Google account.
2. Create a key (free tier, no card needed).
3. Copy `.env.example` to `.env` and paste the key:
   ```
   GEMINI_API_KEY=your_key_here
   ```
   (Or skip this and paste the key into the app's sidebar.)

### Run
```bash
streamlit run app.py
```

1. In the sidebar click **Load available models** and pick a Flash / Flash-Lite model. Google renames models often, so don't trust any hard-coded name.
2. Paste a **public** YouTube link and click **Add videos & build index**. The first run downloads a ~130 MB embedding model.
3. Ask a question. You get the best moments, a player starting at that second, and timestamp links.

**No Gemini at all?** Use the **My own files** tab with an `.srt`/`.vtt` file (YouTube Studio lets you download captions for your own videos). Searching works with no key; untick "Write answers with Gemini".

## Staying inside the free quota

- Free-tier limits differ per model and change without notice. Check yours at https://aistudio.google.com/rate-limit and set **Daily request budget** in the sidebar to match (default 20, override with `GEMINI_DAILY_LIMIT`).
- 1 request = 1 *new* video transcript **or** 1 written answer. Re-asking the same question, re-searching, evaluating and cached videos cost nothing.
- Google's free tier also caps YouTube video input per day (documented as 8 hours of video per day at the time of writing). Very long videos may fail or come back truncated; prefer videos under about an hour.
- When Gemini returns a rate-limit error, the app still shows the matching moments.
- Gemini timestamps are approximate (usually seconds off). Use subtitle files if you need exact times.

## Deploy on Render (free)

A `render.yaml` Blueprint is included. I have not deployed it myself, so treat these as expected behaviour:

1. Push this folder to a GitHub repo (the `.gitignore` keeps `.env` out).
2. On https://render.com choose **New → Blueprint**, select the repo.
3. When asked, set `GEMINI_API_KEY` in the dashboard (never in the repo).

Things to know about Render's free web services (from Render's docs): they **spin down after 15 minutes without traffic** (a cold start takes about a minute), the **filesystem is wiped** on restart or redeploy, and monthly free instance hours are limited. Free instances are also commonly reported to have only 512 MB of RAM, which is why this project uses light ONNX models (fastembed) instead of PyTorch. If it runs out of memory, leave "Rerank" unticked.

- Because the disk is wiped, cached transcripts and the usage counter reset. For a portfolio demo, **commit the `data/transcripts/*.json` files** for your demo videos so visitors cost zero Gemini requests.
- Models are downloaded at **build time** (`scripts/download_models.py`) so cold starts don't re-download them.
- A public demo that uses *your* key lets strangers spend *your* quota. Either leave `GEMINI_API_KEY` unset (visitors paste their own), or keep the budget low.
- Alternatives: Hugging Face Spaces or Streamlit Community Cloud also have free tiers.

## Measure accuracy (gives you resume numbers)

1. Pick 1-3 videos you indexed in the app (cached) or have subtitle files for.
2. `cp eval/eval_set.example.json eval/eval_set.json`, then write **20-50 questions** and the `mm:ss` where each answer is spoken.
3. Run:
   ```bash
   python eval/evaluate.py --eval-file eval/eval_set.json --rerank --out eval/results.md
   ```
   This uses **zero Gemini requests** for cached videos or subtitle files. You get Hit@1/3/5 and MRR for Keyword vs Semantic vs Hybrid vs Hybrid + rerank.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```
Tests run offline with a fake embedder and fake Gemini client, so they use no quota.

## Optional: transcribe your own audio/video

```bash
pip install -r requirements-optional.txt     # faster-whisper, runs locally on CPU
```
Then upload an `.mp3/.wav/.m4a/.mp4` in the **My own files** tab. Slow, but free and private.

## Project structure

```
app.py                  Streamlit UI
ytsearch/
  gemini.py             official Gemini SDK: YouTube-URL transcription + answers + error mapping
  usage.py              daily request budget (Pacific-time reset)
  transcript.py         subtitle/txt/JSON parsing, cache, optional local Whisper
  chunking.py           timestamp-preserving overlapping chunks
  index.py              FAISS + BM25 + RRF + reranker + de-duplication (local, fastembed)
eval/evaluate.py        Hit@k / MRR evaluation
scripts/download_models.py
tests/test_core.py
render.yaml             free Render Blueprint
```

## Open-source components (all free for commercial use; confirm on each project's page)

| Package / model | License |
|---|---|
| streamlit, google-genai, fastembed, rank-bm25 | Apache-2.0 |
| faiss-cpu, faster-whisper | MIT |
| numpy, python-dotenv | BSD |
| BAAI/bge-small-en-v1.5 embedding model | MIT |
| paraphrase-multilingual-MiniLM-L12-v2, ms-marco MiniLM reranker | Apache-2.0 |

This project: MIT (see `LICENSE`; put your name in it).

## Troubleshooting

- **"Model not found"**: click *Load available models* and choose another.
- **"rate limit / quota reached"**: wait a minute, or until midnight Pacific time for daily limits. Searching still works.
- **"could not process this request"**: the video must be public (not private/unlisted), and not age- or region-restricted.
- **Result timestamps are a bit off**: expected with Gemini transcripts; use a `.srt`/`.vtt` for exact times.
- **Hindi videos**: choose the *Multilingual* embedding model in the sidebar (Indexing), then **Rebuild index**.

## Resume bullet (fill in your numbers)

> Built a video transcript search engine (RAG) using the official Gemini API for transcription and cited answers, with local hybrid retrieval (FAISS embeddings + BM25 fused with Reciprocal Rank Fusion) and cross-encoder reranking; added a quota-aware request budget and transcript caching to stay within the free tier. Evaluated on N hand-labelled questions: Hit@3 improved from X% (keyword) to Y% (hybrid + rerank). Deployed on Render with a Streamlit UI and timestamp deep links.
