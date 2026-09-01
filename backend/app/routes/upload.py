import logging
from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel
from typing import List, Optional

from app.core.document_parser import parser
from app.core.vector_store import vector_store

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["Document Ingestion"])


class UploadResponse(BaseModel):
    filename: str
    status: str
    total_chunks_stored: int
    sample_chunk: Optional[str] = ""


@router.post("/upload/", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """Uploads, extracts, chunks, and indexes a medical report (PDF, PNG, JPG, JPEG)."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided in upload.")

    try:
        file_bytes = await file.read()
        if not file_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        # 1. Extract Text
        logger.info(f"Processing uploaded document: {file.filename} ({len(file_bytes)} bytes)")
        extracted_text = parser.extract_text(file_bytes, file.filename)

        if not extracted_text or not extracted_text.strip():
            raise HTTPException(
                status_code=400,
                detail="No readable text could be extracted from the document. For scanned images, ensure OCR is configured."
            )

        # 2. Chunk Text
        chunks = parser.chunk_text(extracted_text)
        if not chunks:
            raise HTTPException(status_code=400, detail="Document produced zero chunks after text splitting.")

        # 3. Store in Vector Store with Metadata
        metadatas = [{"source": file.filename, "chunk_index": i} for i in range(len(chunks))]
        vector_store.add_texts(texts=chunks, metadatas=metadatas)

        logger.info(f"Successfully indexed {len(chunks)} chunks for {file.filename}")

        return UploadResponse(
            filename=file.filename,
            status="success",
            total_chunks_stored=len(chunks),
            sample_chunk=chunks[0] if chunks else ""
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to process document {file.filename}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")


@router.delete("/documents/{filename}")
async def delete_document(filename: str):
    """Deletes all indexed vector chunks for a specific document."""
    try:
        vector_store.delete_by_source(filename)
        return {"filename": filename, "status": "deleted"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete document: {str(e)}")
