import threading
import uuid
from collections import deque
from datetime import datetime, timedelta, timezone
from typing import List, Tuple, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class ConversationStore:
    """Per-session chat history, capped and time-limited.
    
    Lives in process memory, thread-safe for local and single-worker usage.
    """

    def __init__(self, max_turns: int = 8, ttl_minutes: int = 180):
        self._max_turns = max_turns
        self._ttl = timedelta(minutes=ttl_minutes)
        self._data: Dict[str, deque] = {}
        self._touched: Dict[str, datetime] = {}
        self._lock = threading.Lock()

    @staticmethod
    def new_session_id() -> str:
        return uuid.uuid4().hex[:16]

    def _evict_expired(self):
        cutoff = datetime.now(timezone.utc) - self._ttl
        expired_sessions = [s for s, ts in self._touched.items() if ts < cutoff]
        for sid in expired_sessions:
            self._data.pop(sid, None)
            self._touched.pop(sid, None)

    def get(self, session_id: str) -> List[Tuple[str, str]]:
        if not session_id:
            return []
        with self._lock:
            self._evict_expired()
            return list(self._data.get(session_id, ()))

    def append(self, session_id: str, role: str, content: str):
        if not session_id:
            return
        with self._lock:
            self._evict_expired()
            bucket = self._data.setdefault(session_id, deque(maxlen=self._max_turns * 2))
            bucket.append((role, content))
            self._touched[session_id] = datetime.now(timezone.utc)

    def clear(self, session_id: str):
        if not session_id:
            return
        with self._lock:
            self._data.pop(session_id, None)
            self._touched.pop(session_id, None)

    def count(self) -> int:
        with self._lock:
            self._evict_expired()
            return len(self._data)


def format_history(turns: List[Tuple[str, str]], max_chars: int = 2000) -> str:
    """Render turns as a compact transcript, trimmed from the oldest end."""
    if not turns:
        return ""
    lines = [f"{'User' if r == 'user' else 'Assistant'}: {c.strip()}" for r, c in turns]
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = "...\n" + text[-max_chars:]
    return text


def resolve_history(
    store: ConversationStore,
    session_id: Optional[str] = None,
    explicit_history: Optional[List[Dict[str, str]]] = None
) -> Tuple[List[Tuple[str, str]], str]:
    """Resolves conversation history from either an explicit request payload or the ConversationStore."""
    if explicit_history and len(explicit_history) > 0:
        turns = [(item.get("role", "user"), item.get("content", "")) for item in explicit_history if item.get("content")]
    elif session_id:
        turns = store.get(session_id)
    else:
        turns = []
        
    return turns, format_history(turns)
