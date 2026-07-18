# Sakeenah Backend

Semantic Quran verse search API using FastAPI, Qdrant, Redis, Sentence-Transformers, and Hugging Face.

## 1) Python Version

Use Python 3.12 for this pinned dependency set.

## 2) Environment Setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
Copy-Item .env.example .env
```

Fill `.env` with your Quran Foundation and Hugging Face credentials.

## 3) Start Local Infra

```powershell
docker compose up -d
```

## 4) One-Time Data/Index Build

```powershell
python -m scripts.fetch_all_verses
python -m scripts.generate_ayah_titles
python -m scripts.build_embeddings
```

## 5) Run API

```powershell
uvicorn app.main:app --reload
```

## Endpoints

- GET /health
- POST /find-verse
- GET /verse-audio/{verse_key}
