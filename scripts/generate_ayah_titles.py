import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
IN_PATH = BASE_DIR / "data" / "all_verses.json"
OUT_PATH = BASE_DIR / "data" / "ayah_titles.json"

MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
MISTRAL_MODEL = os.getenv("MISTRAL_MODEL", "mistral-small-latest")
BATCH_SIZE = 10
REQUEST_DELAY = 2
MAX_RETRIES = 4
PROMPT_TEMPLATE = """You are labeling Quran verses for semantic search.
For EACH verse generate:
- a short descriptive title (3-8 words)
- exactly 3 semantic themes

Return ONLY valid JSON.

Verses:

{verses}

Output format:

{{
  "2:255": {{
    "title": "The Throne Verse",
    "themes": ["Allah", "Knowledge", "Power"]
  }},
  "2:256": {{
    "title": "No Compulsion in Religion",
    "themes": ["Faith", "Freedom", "Guidance"]
  }}
}}
"""
def build_chat_model() -> ChatMistralAI:
    return ChatMistralAI(
        model=MISTRAL_MODEL,
        api_key=MISTRAL_API_KEY,
        temperature=0.3,
        max_tokens=1200,
    )


def generate_titles(
    chat_model: ChatMistralAI,
    verses_batch: list[dict],
) -> dict:

    verses_text = "\n".join(
        f'{v["verse_key"]}: "{v["translation_en"]}"'
        for v in verses_batch
    )

    prompt = PROMPT_TEMPLATE.format(
        verses=verses_text
    )

    for attempt in range(MAX_RETRIES):

        try:

            response = chat_model.invoke(prompt)

            raw = (
                response.content
                .replace("```json", "")
                .replace("```", "")
                .strip()
            )

            return json.loads(raw)

        except json.JSONDecodeError as e:

            print(f"JSON parse failed: {e}")

            time.sleep(5)

        except Exception as e:

            wait = 10 * (2 ** attempt)

            print(f"Request failed: {e}")
            print(f"Retrying in {wait} seconds...")

            time.sleep(wait)

    return {}

def main() -> None:
    if not IN_PATH.exists():
        raise FileNotFoundError(f"Missing input file: {IN_PATH}")

    if not MISTRAL_API_KEY:
        raise RuntimeError("MISTRAL_API_KEY is required.")

verses = json.loads(IN_PATH.read_text(encoding="utf-8"))

chat_model = build_chat_model()

results: dict[str, dict] = {}

if OUT_PATH.exists() and OUT_PATH.stat().st_size > 0:
        try:
            results = json.loads(
                OUT_PATH.read_text(encoding="utf-8")
            )
            print(f"Resuming — {len(results)} verses already titled")
        except json.JSONDecodeError:
            print("Existing checkpoint file was corrupt/empty — starting fresh")
            results = {}


remaining = [
        verse
        for verse in verses
        if verse["verse_key"] not in results
]
    

total = len(remaining)

for batch_start in range(0, total, BATCH_SIZE):

    batch = remaining[
        batch_start: batch_start + BATCH_SIZE
    ]

    generated = generate_titles(
        chat_model,
        batch,
    )

    for verse in batch:

        verse_key = verse["verse_key"]

        results[verse_key] = generated.get(
            verse_key,
            {
                "title": "",
                "themes": [],
            },
        )

    OUT_PATH.write_text(
        json.dumps(
            results,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    completed = min(
        batch_start + BATCH_SIZE,
        total,
    )

    print(
        f"Checkpoint saved: {completed}/{total}"
    )

    time.sleep(REQUEST_DELAY)
    verse_key = verse.get("verse_key", "")

    if verse_key in results:
            continue
    translation = verse.get("translation_en", "")

    results[verse_key] = generate_title(
            chat_model,
            verse_key,
            translation,
        )

    if index % 50 == 0:
            OUT_PATH.write_text(
                json.dumps(results, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"Checkpoint saved: {index}/{len(verses)}")

    OUT_PATH.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\nSaved titles for {len(results)} verses to {OUT_PATH}")


if __name__ == "__main__":
    main()