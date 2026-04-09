from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # LLM
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"

    # Memory
    chroma_persist_dir: str = "./data/chroma_db"
    working_memory_size: int = 10

    # Guardrails
    max_input_tokens: int = 2000
    max_output_tokens: int = 1000
    blocked_topics: str = "violence,illegal,adult"

    # Observability
    trace_db_path: str = "./data/traces.db"
    log_level: str = "INFO"

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    @property
    def blocked_topics_list(self) -> list[str]:
        return [t.strip() for t in self.blocked_topics.split(",")]

    class Config:
        env_file = ".env"


@lru_cache
def get_settings() -> Settings:
    return Settings()
