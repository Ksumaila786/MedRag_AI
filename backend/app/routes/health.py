from fastapi import APIRouter
from app.config import settings
from app.core.vector_store import vector_store
from app.core.llm_service import llm_service
from app.core.web_search import web_agent
from app.core.document_parser import parser
from app.core.memory import ConversationStore

router = APIRouter(tags=["System & Health"])


def get_health_status(conversations: ConversationStore):
    indexed_chunks = vector_store.count()
    return {
        "status": "ok",
        "version": settings.VERSION,
        "ocr_ready": parser._paddle_ocr is not None or parser._easy_ocr is not None or parser._ocr_initialized,
        "vector_store_ready": vector_store.vector_db is not None,
        "llm_ready": llm_service.is_ready,
        "web_search_ready": web_agent.is_ready,
        "indexed_chunks": indexed_chunks,
        "active_sessions": conversations.count(),
    }


def create_health_router(conversations: ConversationStore) -> APIRouter:
    health_router = APIRouter()

    @health_router.get("/health")
    @health_router.get("/api/v1/health")
    async def health_check():
        return get_health_status(conversations)

    return health_router
