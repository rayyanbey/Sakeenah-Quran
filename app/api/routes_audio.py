from fastapi import APIRouter, HTTPException

from app.models.schemas import VerseAudioResponse
from app.services.quran_api import get_verse_audio

router = APIRouter()


@router.get("/verse-audio/{verse_key}", response_model=VerseAudioResponse)
def get_audio(verse_key: str, reciter_id: int = 7) -> VerseAudioResponse:
    data = get_verse_audio(verse_key=verse_key, reciter_id=reciter_id)
    if data is None:
        raise HTTPException(status_code=404, detail="Audio not found")
    return VerseAudioResponse(**data)
