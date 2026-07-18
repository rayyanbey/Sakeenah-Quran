from pydantic import BaseModel, Field


class FindVerseRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=5, ge=1, le=10)


class FindVerseResponse(BaseModel):
    query: str
    verse_key: str
    arabic_text: str
    translation_en: str
    explanation: str


class VerseAudioResponse(BaseModel):
    verse_key: str
    audio_url: str
    timings: list[dict] = Field(default_factory=list)
    source: str
