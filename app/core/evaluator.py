import json
from typing import Any

from huggingface_hub import InferenceClient

from app.config import settings

PROMPT = """You are ranking Quran verse candidates for a user query.

User query:
{query}

Candidates:
{candidates}

Return only valid JSON in this exact format:
{{"best_verse_key": "2:286", "explanation": "One sentence."}}
"""


client = InferenceClient(model=settings.hf_evaluator_model, token=settings.hf_token or None)


def pick_best_candidate(query: str, candidates: list[dict[str, Any]]) -> dict[str, str]:
    if not candidates:
        return {"best_verse_key": "", "explanation": "No candidates found."}

    if not settings.hf_token:
        first = candidates[0]
        return {
            "best_verse_key": str(first.get("verse_key", "")),
            "explanation": "Fallback used because HF_TOKEN is not configured.",
        }

    prompt = PROMPT.format(query=query, candidates=json.dumps(candidates, ensure_ascii=True))
    response = client.text_generation(prompt, max_new_tokens=120, temperature=0.2)
    cleaned = response.strip().strip("`").replace("json", "", 1).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        first = candidates[0]
        parsed = {
            "best_verse_key": str(first.get("verse_key", "")),
            "explanation": "Evaluator parse fallback applied.",
        }
    return {
        "best_verse_key": str(parsed.get("best_verse_key", "")),
        "explanation": str(parsed.get("explanation", "")),
    }
