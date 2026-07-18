from app.core.embeddings import get_embeddings_model
from app.core.evaluator import pick_best_candidate
from app.core.vectorstore import get_qdrant_client
from app.models.schemas import FindVerseResponse


def find_best_verse(query: str, top_k: int = 5) -> FindVerseResponse | None:
    model = get_embeddings_model()
    qdrant = get_qdrant_client()

    query_vector = model.embed_query(query)
    hits = qdrant.search(
        collection_name="quran_verses",
        query_vector=query_vector,
        limit=max(1, min(top_k, 10)),
    )

    if not hits:
        return None

    candidates = []
    for hit in hits:
        payload = hit.payload or {}
        candidates.append(
            {
                "verse_key": payload.get("verse_key", ""),
                "translation": payload.get("translation", ""),
                "arabic": payload.get("arabic", ""),
                "score": hit.score,
            }
        )

    ranked = pick_best_candidate(query=query, candidates=candidates)
    selected_key = ranked.get("best_verse_key")

    selected = next((c for c in candidates if c.get("verse_key") == selected_key), candidates[0])
    return FindVerseResponse(
        query=query,
        verse_key=str(selected.get("verse_key", "")),
        arabic_text=str(selected.get("arabic", "")),
        translation_en=str(selected.get("translation", "")),
        explanation=ranked.get("explanation", ""),
    )
