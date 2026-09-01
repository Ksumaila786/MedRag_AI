import os
import logging
from typing import List, Dict, Any, Optional
from langchain_core.documents import Document

from app.config import settings

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """Manages persistent Chroma vector database and embedding models."""

    def __init__(self):
        self.embeddings = None
        self.vector_db = None
        self._initialized = False

    def initialize(self):
        """Initializes embeddings and persistent Chroma database."""
        if self._initialized:
            return

        logger.info(f"Initializing embeddings with model: {settings.EMBEDDING_MODEL}")
        
        # Try modern langchain_huggingface first, then fallback to langchain_community
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
            self.embeddings = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)
        except Exception:
            try:
                from langchain_community.embeddings import HuggingFaceEmbeddings
                self.embeddings = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)
            except Exception as e:
                logger.error(f"Failed to load HuggingFaceEmbeddings: {e}")
                raise e

        # Ensure persist directory exists
        os.makedirs(settings.CHROMA_PERSIST_DIRECTORY, exist_ok=True)
        
        logger.info(f"Connecting to ChromaDB at: {settings.CHROMA_PERSIST_DIRECTORY}")
        try:
            from langchain_community.vectorstores import Chroma
            self.vector_db = Chroma(
                collection_name=settings.CHROMA_COLLECTION_NAME,
                embedding_function=self.embeddings,
                persist_directory=settings.CHROMA_PERSIST_DIRECTORY
            )
        except Exception:
            try:
                from langchain_chroma import Chroma
                self.vector_db = Chroma(
                    collection_name=settings.CHROMA_COLLECTION_NAME,
                    embedding_function=self.embeddings,
                    persist_directory=settings.CHROMA_PERSIST_DIRECTORY
                )
            except Exception as e:
                logger.error(f"Failed to initialize Chroma vector store: {e}")
                raise e

        self._initialized = True
        logger.info("VectorStoreManager initialized successfully.")

    def add_texts(self, texts: List[str], metadatas: List[Dict[str, Any]]) -> List[str]:
        """Adds texts and corresponding metadata to the vector store."""
        if not self.vector_db:
            self.initialize()
        return self.vector_db.add_texts(texts=texts, metadatas=metadatas)

    def similarity_search(self, query: str, k: int = 6, filter: Optional[Dict[str, Any]] = None) -> List[Document]:
        """Performs dense vector similarity search."""
        if not self.vector_db:
            self.initialize()
        return self.vector_db.similarity_search(query, k=k, filter=filter)

    def count(self) -> int:
        """Returns total number of chunks stored in the collection."""
        if not self.vector_db:
            return 0
        try:
            return self.vector_db._collection.count()
        except Exception:
            return 0

    def delete_by_source(self, filename: str):
        """Deletes all chunks associated with a specific document source."""
        if not self.vector_db:
            return
        try:
            self.vector_db._collection.delete(where={"source": filename})
            logger.info(f"Deleted vector chunks for source: {filename}")
        except Exception as e:
            logger.error(f"Failed to delete chunks for {filename}: {e}")
            raise e


# Global vector store manager instance
vector_store = VectorStoreManager()
