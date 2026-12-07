
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "ResearchPilot"
    environment: str = "development"
    database_url: str = "sqlite:///./researchpilot.db"

    # Groq LLM configuration
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-20b"

    # Web research configuration
    tavily_api_key: str = ""
    web_research_enabled: bool = False
    web_search_max_results: int = 5

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
