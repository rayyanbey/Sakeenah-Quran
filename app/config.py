import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    qf_client_id: str = os.getenv("QF_CLIENT_ID", "")
    qf_client_secret: str = os.getenv("QF_CLIENT_SECRET", "")
    qf_env: str = os.getenv("QF_ENV", "prelive")
    hf_token: str = os.getenv("HF_TOKEN", "")
    hf_evaluator_model: str = os.getenv("HF_EVALUATOR_MODEL", "Qwen/Qwen2.5-7B-Instruct")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    qdrant_url: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "quran_verses")
    redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")

    @property
    def token_url(self) -> str:
        if self.qf_env == "production":
            return "https://oauth2.quran.foundation/oauth2/token"
        return "https://prelive-oauth2.quran.foundation/oauth2/token"

    @property
    def content_base_url(self) -> str:
        if self.qf_env == "production":
            return "https://apis.quran.foundation/content/api/v4"
        return "https://apis-prelive.quran.foundation/content/api/v4"


settings = Settings()
