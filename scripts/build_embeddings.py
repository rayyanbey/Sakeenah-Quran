import json
from pathlib import Path

from qdrant_client.models import Distance, PointStruct, VectorParams

from app.config import settings
from app.core.embeddings import get_embeddings_model
from app.core.vectorstore import get_qdrant_client

VERSES_PATH = Path("data_cache/all_verses.json")
TITLES_PATH = Path("data_cache/ayah_titles.json")


def main() -> None:
    verses = json.loads(VERSES_PATH.read_text(encoding="utf-8"))
    titles = json.loads(TITLES_PATH.read_text(encoding="utf-8")) if TITLES_PATH.exists() else {}

    embed_texts = []
    for verse in verses:
        key = verse.get("verse_key", "")
        tag = titles.get(key, {"title": "", "themes": []})
        theme_str = ", ".join(tag.get("themes", []))
        text = f"{tag.get('title', '')}. {verse.get('translation_en', '')} Themes: {theme_str}".strip()
        embed_texts.append(text)

    model = get_embeddings_model()
    vectors = model.embed_documents(embed_texts)

    client = get_qdrant_client()
    vector_size = len(vectors[0]) if vectors else 384

    client.recreate_collection(
        collection_name=settings.qdrant_collection,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )

    points = []
    for index, (verse, vector) in enumerate(zip(verses, vectors)):
        points.append(
            PointStruct(
                id=index,
                vector=vector,
                payload={
                    "verse_key": verse.get("verse_key", ""),
                    "chapter": verse.get("chapter_number", 0),
                    "arabic": verse.get("arabic_text", ""),
                    "translation": verse.get("translation_en", ""),
                },
            )
        )

    client.upsert(collection_name=settings.qdrant_collection, points=points)
    print(f"Upserted {len(points)} vectors into {settings.qdrant_collection}")


if __name__ == "__main__":
    main()
