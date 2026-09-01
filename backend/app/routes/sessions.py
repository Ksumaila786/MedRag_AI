from fastapi import APIRouter
from app.core.memory import ConversationStore

router = APIRouter(prefix="/api/v1/sessions", tags=["Session & Memory Management"])


def create_sessions_router(conversations: ConversationStore) -> APIRouter:
    sess_router = APIRouter(prefix="/api/v1/sessions", tags=["Session & Memory Management"])

    @sess_router.get("/{session_id}")
    async def get_session(session_id: str):
        """Retrieves conversational turns stored for a given session."""
        turns = conversations.get(session_id)
        return {
            "session_id": session_id,
            "turn_count": len(turns),
            "turns": [{"role": r, "content": c} for r, c in turns],
        }

    @sess_router.delete("/{session_id}")
    async def clear_session(session_id: str):
        """Clears memory history for a given session."""
        conversations.clear(session_id)
        return {"session_id": session_id, "status": "cleared"}

    return sess_router
