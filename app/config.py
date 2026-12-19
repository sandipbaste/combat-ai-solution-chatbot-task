from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    openai_api_key: str
    openai_chat_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    chroma_dir: str = "./data/chroma_db"
    database_path: str = "./data/chatbot.db"
    upload_dir: str = "./data/uploads"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()
