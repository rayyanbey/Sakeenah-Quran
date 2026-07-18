import json
import time
from pathlib import Path

import requests

OUT_PATH = Path("data/all_verses.json")
CHECKPOINT_PATH = Path("data/all_verses_checkpoint.json")
BASE_URL = "https://api.alquran.cloud/v1"

ARABIC_EDITION = "quran-uthmani"
TRANSLATION_EDITION = "en.sahih"


def fetch_surah(chapter_number: int, retries: int = 3) -> list[dict]:
    for attempt in range(retries):
        try:
            response = requests.get(
                f"{BASE_URL}/surah/{chapter_number}/editions/{ARABIC_EDITION},{TRANSLATION_EDITION}",
                timeout=30,
            )
            response.raise_for_status()
            payload = response.json()
            break
        except requests.HTTPError as e:
            wait = 3 * (attempt + 1)
            print(f"  Chapter {chapter_number} attempt {attempt + 1} failed ({e}), retrying in {wait}s...")
            time.sleep(wait)
    else:
        raise RuntimeError(f"Failed to fetch chapter {chapter_number} after {retries} attempts")

    editions = payload["data"]
    arabic_surah = next(e for e in editions if e["edition"]["identifier"] == ARABIC_EDITION)
    translation_surah = next(e for e in editions if e["edition"]["identifier"] == TRANSLATION_EDITION)

    verses = []
    for arabic_ayah, translation_ayah in zip(arabic_surah["ayahs"], translation_surah["ayahs"]):
        verse_number = arabic_ayah["numberInSurah"]
        verses.append(
            {
                "verse_key": f"{chapter_number}:{verse_number}",
                "chapter_number": chapter_number,
                "verse_number": verse_number,
                "arabic_text": arabic_ayah["text"],
                "translation_en": translation_ayah["text"],
            }
        )
    return verses


def fetch_all_verses() -> list[dict]:
    all_items: list[dict] = []

    for chapter in range(1, 115):
        chapter_verses = fetch_surah(chapter)
        all_items.extend(chapter_verses)
        print(f"Fetched chapter {chapter} ({len(chapter_verses)} verses) — total so far: {len(all_items)}")

        CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
        CHECKPOINT_PATH.write_text(json.dumps(all_items, ensure_ascii=False, indent=2), encoding="utf-8")

        time.sleep(0.3)  # light politeness delay, not strictly required

    return all_items


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    verses = fetch_all_verses()
    OUT_PATH.write_text(json.dumps(verses, ensure_ascii=False, indent=2), encoding="utf-8")
    if CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()
    print(f"\nSaved {len(verses)} verses to {OUT_PATH}")


if __name__ == "__main__":
    main()