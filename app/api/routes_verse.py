from fastapi import APIRouter, HTTPException

from app.models.schemas import FindVerseRequest, FindVerseResponse
from app.services.verse_search import find_best_verse

router = APIRouter()


@router.post("/find-verse", response_model=FindVerseResponse)
def post_find_verse(payload: FindVerseRequest) -> FindVerseResponse:
    result = find_best_verse(payload.query, payload.top_k)
    if result is None:
        raise HTTPException(status_code=404, detail="No matching verse found")
    return result
