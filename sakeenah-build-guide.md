# Sakeenah — "Find the Verse for Your Heart"

*A semantic Quran-verse recommender with word-synced audio, built on FastAPI, a local vector DB, and open-source embedding + evaluation models.*

**Name rationale:** *Sakeenah* (سكينة) is the Quranic word for tranquility/inner calm that descends upon the heart — exactly the emotional payoff the app delivers. Short, memorable, on-theme, and not already used by an existing Quran app of this kind.

---

## 1. Concept Recap

User types a feeling or situation in plain language → app semantically matches the closest Quranic verse (by meaning, not keyword) → an LLM evaluator picks and justifies the single best match from candidates → app streams that verse's audio from a reciter with word-level highlighting synced to playback.

---

## 2. Tech Stack (fully open-source / free-tier friendly)

| Layer | Choice | Why |
|---|---|---|
| Backend | FastAPI | You already use this daily at TMC |
| Embeddings | Sentence-Transformers (Hugging Face) | Free, local, no API cost, good semantic quality |
| Vector DB | **Qdrant** (self-hosted via Docker, or Qdrant Cloud free tier) | Faster ANN search than pgvector at this record count, purpose-built API, easy filtering by chapter/theme, free local Docker image |
| Evaluator / re-ranker | Free HF model — **Qwen2.5-7B-Instruct** or **Mistral-7B-Instruct-v0.3** via HF Inference API (free tier) or local Ollama | Picks best candidate verse + writes a one-line explanation |
| Audio + timestamps | Quran.com API (word timing) | Only API with word-level timing data |
| Full-surah fallback audio | MP3Quran.net | Simple direct MP3 links |
| Frontend | Next.js | Matches your existing stack |

**Why Qdrant over pgvector here:** you don't need relational joins for this dataset (6,236 flat records), Qdrant's HNSW index is purpose-built for pure similarity search and is noticeably simpler to tune (no need to hand-pick `ivfflat` lists), it has a clean Python client, built-in payload filtering (e.g. "only Meccan surahs"), and a free Docker image means zero infra cost during development.

---

## 3. Requirements → Solutions Map

| # | Requirement | Solution |
|---|---|---|
| 1 | Full Quran text + translation, stored locally | One-time ingestion script pulling all 114 chapters from Quran.com `/verses/by_chapter/{n}` endpoint, cached to a local JSON/SQLite before embedding |
| 2 | Convert verse meaning into a searchable vector | Sentence-Transformers model run locally on the **translation text** (see §4) |
| 3 | Store & search vectors fast | Qdrant collection with cosine similarity, one point per verse, payload = verse_key, arabic_text, translation, chapter |
| 4 | Understand free-text emotional/situational queries | Embed user query with the *same* Sentence-Transformers model, top-k search against Qdrant |
| 5 | Avoid returning topically-close-but-wrong verses (vector search's known weak point) | LLM evaluator step: pass top-5 candidates + original query to a free HF instruct model, ask it to pick the single best match and explain why (see §6) |
| 6 | Play the correct reciter's audio for the winning verse | Quran.com `/verses/by_chapter/{n}` with `audio_url` field, or per-verse audio endpoint filtered by `reciter_id` |
| 7 | Highlight words as they're spoken | Quran.com word-timing/segments data → array of `{word_index, start_ms, end_ms}` → frontend `timeupdate` listener maps `currentTime` to active word |
| 8 | Graceful fallback if timing data is missing for a reciter/verse | Fall back to MP3Quran full-surah MP3, play without highlighting |
| 9 | Keep it cheap / free to run | Local embedding model (no per-call cost), Qdrant free self-host, HF free-tier inference for the evaluator, Quran.com/MP3Quran APIs are free and unauthenticated for basic use |

---

## 4. Embedding Creation Procedure (Sentence-Transformers)

**Model choice:** `sentence-transformers/multi-qa-mpnet-base-dot-v1` (strong for semantic query↔passage matching — exactly your "feeling → verse" use case) or `all-MiniLM-L6-v2` if you want faster/lighter (384-dim vs 768-dim, small quality tradeoff). Start with MiniLM for speed while building, upgrade to mpnet once the pipeline works.

**Step-by-step:**

1. **Install:**
   ```bash
   pip install sentence-transformers qdrant-client
   ```

2. **Load model once, reuse for everything:**
   ```python
   from sentence_transformers import SentenceTransformer
   model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
   ```

3. **Generate a short title/theme tag per ayah first (one-time script).** Raw translations are often long and legalistic — embedding them as-is makes emotional queries ("I feel anxious about money") match poorly. Run every verse through a free HF instruct model once to produce a short title + theme tags, cache the result, and use *that* enriched text for embedding instead of the bare translation.

   **Script: `generate_ayah_titles.py`**
   ```python
   import json
   import time
   from huggingface_hub import InferenceClient

   HF_TOKEN = "YOUR_HF_TOKEN"          # free HF account token
   MODEL = "Qwen/Qwen2.5-7B-Instruct"   # or "mistralai/Mistral-7B-Instruct-v0.3"

   client = InferenceClient(model=MODEL, token=HF_TOKEN)

   PROMPT_TEMPLATE = """You are labeling a Quran verse for a semantic search index.

Verse ({verse_key}): "{translation}"

Respond ONLY in this JSON format, nothing else:
{{"title": "3-6 word short title capturing the verse's core message", "themes": ["theme1", "theme2", "theme3"]}}

Themes should be everyday emotional/situational words (e.g. "patience", "grief", "gratitude", "forgiveness", "anxiety", "hardship"), not theological jargon."""

   def generate_title(verse_key: str, translation: str, retries: int = 3) -> dict:
       prompt = PROMPT_TEMPLATE.format(verse_key=verse_key, translation=translation)
       for attempt in range(retries):
           try:
               response = client.text_generation(
                   prompt, max_new_tokens=100, temperature=0.3
               )
               cleaned = response.strip().strip("```json").strip("```").strip()
               return json.loads(cleaned)
           except (json.JSONDecodeError, Exception) as e:
               if attempt == retries - 1:
                   # fallback: no title, empty themes — verse still embeds fine on translation alone
                   return {"title": "", "themes": []}
               time.sleep(2)

   def run(all_verses: list[dict], out_path: str = "ayah_titles.json"):
       results = {}
       for i, v in enumerate(all_verses):
           tag = generate_title(v["verse_key"], v["translation_en"])
           results[v["verse_key"]] = tag
           if i % 100 == 0:
               print(f"{i}/{len(all_verses)} done — last: {v['verse_key']} -> {tag}")
               # checkpoint every 100 verses in case of rate limits / crashes
               with open(out_path, "w", encoding="utf-8") as f:
                   json.dump(results, f, ensure_ascii=False, indent=2)
       with open(out_path, "w", encoding="utf-8") as f:
           json.dump(results, f, ensure_ascii=False, indent=2)
       return results

   if __name__ == "__main__":
       with open("all_verses.json", encoding="utf-8") as f:
           all_verses = json.load(f)
       run(all_verses)
   ```

   **Notes on running this:**
   - This is a **one-time batch job**, not something that runs per user request — run it once against all 6,236 verses, save `ayah_titles.json`, and reuse forever.
   - HF's free Inference API is rate-limited, so the script checkpoints every 100 verses to `ayah_titles.json` — if it gets rate-limited or crashes partway, you can resume from where it stopped instead of starting over.
   - `temperature=0.3` keeps titles consistent/deterministic rather than creative.
   - If a verse fails to parse after 3 retries, it falls back to an empty title/themes rather than blocking the whole run — that verse just embeds on its raw translation alone, which is still fine.
   - Swap `Qwen/Qwen2.5-7B-Instruct` for a local Ollama call (`ollama.chat(model="qwen2.5:7b-instruct", ...)`) if you hit HF rate limits too often — same prompt, no network limits.

4. **Merge titles into the embedding text:**
   ```python
   with open("ayah_titles.json", encoding="utf-8") as f:
       titles = json.load(f)

   for v in all_verses:
       tag = titles.get(v["verse_key"], {"title": "", "themes": []})
       theme_str = ", ".join(tag["themes"])
       v["embed_text"] = f"{tag['title']}. {v['translation_en']} Themes: {theme_str}".strip()
   ```
   This is the text that actually gets embedded — short title + full translation + theme words gives Sentence-Transformers much richer signal for matching free-text emotional queries than the translation alone.

5. **Batch-embed all 6,236 verses:**
   ```python
   texts = [v["embed_text"] for v in all_verses]
   embeddings = model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
   ```
   `normalize_embeddings=True` is important — it lets you use cosine similarity cleanly in Qdrant.

6. **Upsert into Qdrant:**
   ```python
   from qdrant_client import QdrantClient
   from qdrant_client.models import PointStruct, VectorParams, Distance

   client = QdrantClient(url="http://localhost:6333")

   client.recreate_collection(
       collection_name="quran_verses",
       vectors_config=VectorParams(size=384, distance=Distance.COSINE),
   )

   points = [
       PointStruct(
           id=i,
           vector=embeddings[i].tolist(),
           payload={
               "verse_key": v["verse_key"],
               "chapter": v["chapter_number"],
               "arabic": v["arabic_text"],
               "translation": v["translation_en"],
           },
       )
       for i, v in enumerate(all_verses)
   ]
   client.upsert(collection_name="quran_verses", points=points)
   ```

7. **Query-time embedding** (same model, same normalization) for the user's free-text input, then `client.search(collection_name="quran_verses", query_vector=query_embedding, limit=5)`.

This whole ingestion step runs **once** — cache the Qdrant collection to disk (Qdrant persists automatically with a volume) so you never re-embed on every app restart.

---

## 5. Authentication (App-Level Only — No User Accounts in MVP)

Quran Foundation's API has **two separate auth flows** — your MVP only needs one of them.

| Flow | Used for | Needed for MVP? |
|---|---|---|
| OAuth2 **Client Credentials** | App-level access to Content APIs (verses, translations, audio, word timing) | **Yes** — required for every content call |
| OAuth2 **Authorization Code + PKCE** | Signed-in Quran.com user features (bookmarks, notes, reading progress) | **No** — MVP has no user accounts, skip entirely |

Client Credentials auth is a server-to-server handshake, not a login — your backend proves it's a registered app, no end-user is involved at any point.

**Rules to follow:**
- **Pick one environment and don't mix them.** Prelive and production use separate credentials and base URLs — a token issued in prelive will not work against production, and vice versa. Confirm which environment your issued client_id/secret belong to before writing the ingestion script.
  - Prelive token endpoint: `https://prelive-oauth2.quran.foundation/oauth2/token`
  - Prelive content base: `https://apis-prelive.quran.foundation/content/api/v4/...`
  - Production token endpoint: `https://oauth2.quran.foundation/oauth2/token`
  - Production content base: `https://apis.quran.foundation/content/api/v4/...`
- **Only request `scope=content`.** Don't request `user`, `bookmark`, `note`, or `offline_access` — those belong to the user-account flow you're deliberately skipping.
- **Keep `client_secret` server-side only** — never expose it to the frontend.
- **Cache and refresh tokens, don't fetch one per request.** Tokens are valid for 1 hour; store the token in Redis with a ~55-minute TTL and re-request just before expiry.
- **Every content call needs both headers:** `x-auth-token` (access token) and `x-client-id`.

**Token fetch + cache (FastAPI + Redis):**
```python
import time
import requests

QF_CLIENT_ID = "..."
QF_CLIENT_SECRET = "..."
QF_ENV = "prelive"  # or "production"

TOKEN_URL = (
    "https://prelive-oauth2.quran.foundation/oauth2/token"
    if QF_ENV == "prelive"
    else "https://oauth2.quran.foundation/oauth2/token"
)
CONTENT_BASE = (
    "https://apis-prelive.quran.foundation/content/api/v4"
    if QF_ENV == "prelive"
    else "https://apis.quran.foundation/content/api/v4"
)

def get_access_token(redis_client):
    cached = redis_client.get("qf_access_token")
    if cached:
        return cached.decode()

    resp = requests.post(
        TOKEN_URL,
        auth=(QF_CLIENT_ID, QF_CLIENT_SECRET),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        data={"grant_type": "client_credentials", "scope": "content"},
    )
    resp.raise_for_status()
    token = resp.json()["access_token"]  # valid 3600s

    redis_client.setex("qf_access_token", 55 * 60, token)  # refresh 5 min early
    return token

def call_content_api(redis_client, path: str, params: dict | None = None):
    token = get_access_token(redis_client)
    resp = requests.get(
        f"{CONTENT_BASE}{path}",
        headers={"x-auth-token": token, "x-client-id": QF_CLIENT_ID},
        params=params or {},
    )
    resp.raise_for_status()
    return resp.json()
```

This is the only auth code the whole app needs — the ingestion script (§4) and the live audio/timestamp lookups (§6) both route through `call_content_api()`, and the token refresh is invisible to end users since no one ever logs in.

---

## 6. Evaluator / Re-ranker (Free Hugging Face Model)

**Model choice:** `Qwen2.5-7B-Instruct` (strong instruction-following, good free-tier availability) or `Mistral-7B-Instruct-v0.3` as an alternative. Access via:
- **Hugging Face Inference API** (free tier, rate-limited — fine for a personal/demo project), or
- **Local Ollama** (`ollama pull qwen2.5:7b-instruct`) if you want zero rate limits and have decent local hardware

**Prompt pattern for the evaluator:**
```python
prompt = f"""You are helping match a person's feeling to the most relevant Quranic verse.

User's situation: "{user_query}"

Candidate verses:
1. ({c[0]['verse_key']}) {c[0]['translation']}
2. ({c[1]['verse_key']}) {c[1]['translation']}
3. ({c[2]['verse_key']}) {c[2]['translation']}
4. ({c[3]['verse_key']}) {c[3]['translation']}
5. ({c[4]['verse_key']}) {c[4]['translation']}

Pick the single best matching verse. Respond ONLY in this JSON format:
{{"verse_key": "...", "reason": "one sentence, max 25 words"}}
"""
```
Parse the JSON response, use `verse_key` to fetch audio. This re-ranking step is what fixes vector search's tendency to surface verses that are topically adjacent but emotionally off — e.g. a query about "grief" might vector-match a verse about death in a legal/inheritance context; the LLM catches that mismatch.

---

## 7. Step-by-Step Build Plan

**Phase 1 — Data & Embeddings (½–1 day)**
1. Write ingestion script → pull all chapters/verses from Quran.com API → save to local JSON/SQLite
2. Load Sentence-Transformers model, batch-embed all verses
3. Spin up Qdrant via Docker (`docker run -p 6333:6333 qdrant/qdrant`), upsert all vectors
4. Sanity-check: manually query 5-10 emotional phrases, eyeball whether top-5 results make sense

**Phase 2 — Backend API (½–1 day)**
5. `POST /find-verse {query}` → embed query → Qdrant top-5 search → pass to HF evaluator → return `{verse_key, translation, arabic, reason}`
6. `GET /verse-audio/{verse_key}?reciter_id=` → call Quran.com verse/audio endpoint, return audio URL + word-timing array (fallback to MP3Quran full-surah MP3 if timing missing)
7. Add simple in-memory or Redis cache for repeated verse_key audio lookups (you already know Redis — reuse it)

**Phase 3 — Frontend (1 day)**
8. Textarea input → call `/find-verse` → display verse card (Arabic + translation + reasoning) with reciter dropdown
9. Audio player with `timeupdate` listener mapping playback position → active word index → highlight
10. Loading states, graceful error handling if evaluator or audio API times out

**Phase 4 — Polish (optional, v2)**
11. Add the theme-tagging enrichment step from §4 to improve embedding quality
12. Cache popular queries/results
13. Add a "surprise me" mode using random verse + mood-based filtering via Qdrant payload filters
14. Deploy: FastAPI on your existing EC2 setup, Qdrant as a sidecar container, Next.js frontend same as your other projects

---

## 8. Cost Summary

Everything in this stack is free at MVP scale: Sentence-Transformers runs locally (no API cost), Qdrant self-hosted via Docker (no cost), HF Inference API free tier covers light evaluator traffic, and both Quran audio APIs are free/unauthenticated for standard use. The only cost that could appear later is if you outgrow the HF free tier and need paid inference — easily deferred until you have real usage data.
