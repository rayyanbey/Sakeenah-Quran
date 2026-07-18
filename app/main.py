from fastapi import FastAPI

from app.api.routes_audio import router as audio_router
from app.api.routes_verse import router as verse_router


app = FastAPI(title="Sakeenah API", version="0.1.0")

app.include_router(verse_router, tags=["verse"])
app.include_router(audio_router, tags=["audio"])


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
