import logging
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any, Optional

from app.core.vector_store import vector_store
from app.core.retriever import HybridRetriever
from app.core.web_search import web_agent
from app.core.llm_service import llm_service
from app.core.memory import ConversationStore, resolve_history

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["Inference & Generation"])


class TurnMessage(BaseModel):
    role: str
    content: str


class QueryRequest(BaseModel):
    question: str
    filename: Optional[str] = None
    session_id: Optional[str] = None
    history: Optional[List[TurnMessage]] = None
    k: int = 6
    use_web_search: Optional[bool] = None


class QueryResponse(BaseModel):
    query: str
    filename_scoped: Optional[str] = None
    generated_answer: str
    answer_body: str
    confidence: Optional[str] = None
    session_id: str
    standalone_question: str
    history_length: int
    retrieved_sources: List[Dict[str, Any]]
    web_sources: List[Dict[str, str]]


def create_generate_router(conversations: ConversationStore) -> APIRouter:
    gen_router = APIRouter(prefix="/api/v1", tags=["Inference & Generation"])
    retriever = HybridRetriever(vector_store)

    @gen_router.post("/generate/", response_model=QueryResponse)
    async def generate_answer(request: QueryRequest):
        """Clinical Question-Answering endpoint with Hybrid Retrieval, Agentic Web Search, and Memory."""
        try:
            # 1. Resolve Session ID & Conversation History
            session_id = request.session_id or ConversationStore.new_session_id()
            explicit_history_dicts = (
                [{"role": m.role, "content": m.content} for m in request.history]
                if request.history
                else None
            )
            history_turns, history_text = resolve_history(
                conversations,
                session_id=session_id,
                explicit_history=explicit_history_dicts
            )

            # 2. Condense Follow-Up Question for Standalone Search
            search_question = llm_service.condense_question(request.question, history_text)
            if search_question != request.question:
                logger.info(f"Rewrote follow-up query: {request.question!r} -> {search_question!r}")

            # 3. Hybrid Dense + Sparse BM25 Retrieval
            docs, retrieved_sources, context = retriever.retrieve(
                query=search_question,
                k=request.k,
                filename=request.filename
            )

            # 4. Agentic Web Search Fallback Check
            web_sources: List[Dict[str, str]] = []
            should_search_web = (
                request.use_web_search
                if request.use_web_search is not None
                else web_agent.should_trigger(search_question, context)
            )

            if should_search_web and web_agent.is_ready:
                sources, web_context_block = web_agent.search_clinical_guidelines(search_question)
                if sources:
                    web_sources = sources
                    context += web_context_block

            # 5. Synthesize Clinical Answer using LLM with Safety Guardrails
            raw_answer, answer_body, confidence = llm_service.generate_clinical_answer(
                question=request.question,
                context=context,
                history_text=history_text
            )

            # 6. Record Exchange into Session Memory
            conversations.append(session_id, "user", request.question)
            conversations.append(session_id, "assistant", answer_body)

            return QueryResponse(
                query=request.question,
                filename_scoped=request.filename,
                generated_answer=raw_answer,
                answer_body=answer_body,
                confidence=confidence,
                session_id=session_id,
                standalone_question=search_question,
                history_length=len(conversations.get(session_id)),
                retrieved_sources=retrieved_sources,
                web_sources=web_sources
            )

        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Generation error: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

    return gen_router
