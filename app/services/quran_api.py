from typing import Any

import requests

from app.config import settings
from app.core.auth import auth_headers
from app.data.mp3quran_fallback import fallback_audio_url


def call_content_api(path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    response = requests.get(
        f"{settings.content_base_url}{path}",
        headers=auth_headers(),
        params=params or {},
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def get_verse_audio(verse_key: str, reciter_id: int = 7) -> dict[str, Any] | None:
    chapter_id, verse_id = verse_key.split(":")
    data = call_content_api(
        f"/verses/by_chapter/{chapter_id}",
        params={
            "verse_key": verse_key,
            "audio": reciter_id,
            "words": "true",
            "word_fields": "text_uthmani,audio_url",
            "fields": "verse_key,text_uthmani,audio",
            "per_page": 1,
            "page": verse_id,
        },
    )

    verses = data.get("verses", [])
    if verses:
        verse = verses[0]
        audio = verse.get("audio") or {}
        audio_url = audio.get("url")
        if audio_url:
            if audio_url.startswith("http"):
                full_url = audio_url
            else:
                full_url = f"https://verses.quran.foundation{audio_url}"
            return {
                "verse_key": verse_key,
                "audio_url": full_url,
                "timings": [],
                "source": "quran_api",
            }

    fallback = fallback_audio_url(verse_key)
    if fallback:
        return {
            "verse_key": verse_key,
            "audio_url": fallback,
            "timings": [],
            "source": "mp3quran_fallback",
        }

    return None
