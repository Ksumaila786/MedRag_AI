import logging
import sys
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Add backend directory to sys.path
backend_dir = Path(__file__).resolve().parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from app.config import settings
from app.core.memory import ConversationStore
from app.core.vector_store import vector_store
from app.core.llm_service import llm_service
from app.core.web_search import web_agent
from app.routes.health import create_health_router
from app.routes.upload import router as upload_router
from app.routes.generate import create_generate_router
from app.routes.sessions import create_sessions_router

# Configure logging
logging.basicConfig(
    level=logging.INFO if settings.DEBUG else logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("medrag.backend")

# Shared Conversation Memory Store
conversations = ConversationStore(
    max_turns=settings.MEMORY_MAX_TURNS,
    ttl_minutes=settings.MEMORY_TTL_MINUTES
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown lifecycle event handler."""
    logger.info("Initializing MedRAG Backend Core Services...")
    try:
        # 1. Initialize Vector Store & Embeddings
        vector_store.initialize()
        
        # 2. Initialize LLM Service (Groq)
        llm_service.initialize()
        
        # 3. Initialize Agentic Web Search (Tavily)
        web_agent.initialize()
        
        logger.info("MedRAG Backend initialized successfully and ready for clinical queries.")
    except Exception as e:
        logger.error(f"Startup initialization encountered an error: {e}", exc_info=True)

    yield

    logger.info("Shutting down MedRAG Backend...")


def create_app() -> FastAPI:
    """FastAPI Application Factory."""
    app = FastAPI(
        title=settings.PROJECT_NAME,
        version=settings.VERSION,
        description="Local Enterprise Clinical Multi-Format RAG & Diagnostic Assistant API",
        lifespan=lifespan
    )

    # Enable CORS for frontend integration
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Root Welcome Endpoint
    @app.get("/", tags=["System & Health"])
    async def root():
        return {
            "name": settings.PROJECT_NAME,
            "version": settings.VERSION,
            "status": "online",
            "docs_url": "/docs",
            "endpoints": {
                "health": "/api/v1/health",
                "upload": "/api/v1/upload/",
                "generate": "/api/v1/generate/",
                "sessions": "/api/v1/sessions/{session_id}"
            }
        }

    # Mount Route Handlers
    app.include_router(create_health_router(conversations))
    app.include_router(upload_router)
    app.include_router(create_generate_router(conversations))
    app.include_router(create_sessions_router(conversations))

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG
    )