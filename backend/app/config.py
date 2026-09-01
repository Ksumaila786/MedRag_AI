import os
from pathlib import Path
from dotenv import load_dotenv

# Try loading .env from current directory, backend directory, or root workspace
current_dir = Path(__file__).resolve().parent
backend_dir = current_dir.parent
root_dir = backend_dir.parent

for candidate_env in [
    Path.cwd() / ".env",
    backend_dir / ".env",
    root_dir / ".env"
]:
    if candidate_env.exists():
        load_dotenv(dotenv_path=candidate_env)
        break


class Settings:
    PROJECT_NAME: str = "Enterprise MedRAG Clinical Assistant API"
    VERSION: str = "2.0.0"
    
    # API Keys
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "")
    
    # LLM Settings
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    CONDENSE_MODEL: str = os.getenv("CONDENSE_MODEL", "openai/gpt-oss-20b")
    TEMPERATURE: float = float(os.getenv("TEMPERATURE", "0.0"))
    
    # Embeddings & Vector DB
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    CHROMA_PERSIST_DIRECTORY: str = os.getenv("CHROMA_PERSIST_DIRECTORY", str(backend_dir / "chroma_db"))
    CHROMA_COLLECTION_NAME: str = os.getenv("CHROMA_COLLECTION_NAME", "medical_reports")
    
    # Memory Settings
    MEMORY_MAX_TURNS: int = int(os.getenv("MEMORY_MAX_TURNS", "8"))
    MEMORY_TTL_MINUTES: int = int(os.getenv("MEMORY_TTL_MINUTES", "180"))
    
    # Server Settings
    HOST: str = os.getenv("HOST", "127.0.0.1")
    PORT: int = int(os.getenv("PORT", "8000"))
    DEBUG: bool = os.getenv("DEBUG", "True").lower() in ("true", "1", "t")
    
    # OCR Settings
    OCR_USE_GPU: bool = os.getenv("OCR_USE_GPU", "False").lower() in ("true", "1", "t")
    OCR_LANG: str = os.getenv("OCR_LANG", "en")


settings = Settings()
