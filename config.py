from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- OpenAI ---
    openai_api_key: str = ""
    embedding_model: str = "text-embedding-3-small"  # cheap + accurate
    chat_model: str = "gpt-4o-mini"

    # --- Chroma / storage ---
    chroma_path: str = "./data/chroma"
    collection_name: str = "kb"

    # --- Retrieval ---
    top_k: int = 5
    # cosine score (0..1) below which a chunk is treated as irrelevant.
    # 0.0 disables the filter; raise to ~0.25-0.35 once you have real data.
    min_score: float = 0.0

    # --- Chunking (used by the ingest script) ---
    chunk_size: int = 900
    chunk_overlap: int = 150

    # --- Assistant identity / behaviour ---
    business_name: str = "Drone AI Pro"  # shown to the model in prompts
    contact_hint: str = "you can reach us through the contact page"

    # --- API ---
    # comma-separated list of origins allowed to call the API, or "*"
    allowed_origins: str = "*"


settings = Settings()
