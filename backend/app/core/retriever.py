import logging
from typing import List, Dict, Any, Optional, Tuple
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever

from app.core.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)


class HybridRetriever:
    """Combines Dense Vector Similarity Search with BM25 Lexical Keyword Search."""

    def __init__(self, vector_store: VectorStoreManager):
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        k: int = 6,
        filename: Optional[str] = None
    ) -> Tuple[List[Document], List[Dict[str, Any]], str]:
        """Performs hybrid retrieval, deduplicates results, and returns formatted context and source metadata."""
        search_filter = {"source": filename} if filename else None

        # 1. Dense Semantic Retrieval
        dense_docs = self.vector_store.similarity_search(query, k=k, filter=search_filter)

        # 2. Sparse Lexical BM25 Retrieval
        sparse_docs: List[Document] = []
        try:
            # Retrieve candidates for BM25 indexing
            all_docs = self.vector_store.similarity_search("", k=200, filter=search_filter)
            if all_docs:
                bm25 = BM25Retriever.from_documents(all_docs)
                bm25.k = k
                sparse_docs = bm25.invoke(query)
        except Exception as e:
            logger.warning(f"BM25 sparse retrieval fallback triggered: {e}")
            sparse_docs = []

        # 3. Interleaving Context Fusion & Deduplication
        seen_contents = set()
        combined_docs: List[Document] = []
        
        max_len = max(len(dense_docs), len(sparse_docs))
        padded_dense = dense_docs + [None] * (max_len - len(dense_docs))
        padded_sparse = sparse_docs + [None] * (max_len - len(sparse_docs))

        for d_doc, s_doc in zip(padded_dense, padded_sparse):
            for doc in [d_doc, s_doc]:
                if doc and doc.page_content not in seen_contents:
                    seen_contents.add(doc.page_content)
                    combined_docs.append(doc)

        final_docs = combined_docs[:k] if combined_docs else dense_docs[:k]

        # 4. Format outputs
        context = "\n---\n".join([doc.page_content for doc in final_docs])
        retrieved_sources = [
            {
                "source": doc.metadata.get("source"),
                "chunk_index": doc.metadata.get("chunk_index"),
                "preview": doc.page_content[:180],
            }
            for doc in final_docs
        ]

        return final_docs, retrieved_sources, context
