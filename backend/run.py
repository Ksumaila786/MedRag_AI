#!/usr/bin/env python
"""
Runner script for MedRAG AI Local Backend
Usage:
    python run.py
"""
import os
import sys
import uvicorn
from pathlib import Path

# Ensure backend root is in PYTHONPATH
backend_dir = Path(__file__).resolve().parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from app.config import settings

if __name__ == "__main__":
    print("=" * 60)
    print("🏥 Starting Enterprise MedRAG AI Local Backend")
    print("=" * 60)
    print(f"📍 Host:        http://{settings.HOST}:{settings.PORT}")
    print(f"📖 Swagger UI:  http://{settings.HOST}:{settings.PORT}/docs")
    print(f"🩺 Health:      http://{settings.HOST}:{settings.PORT}/api/v1/health")
    print(f"🤖 Groq Model:  {settings.GROQ_MODEL}")
    print(f"🔍 Vector DB:   {settings.CHROMA_PERSIST_DIRECTORY}")
    print("=" * 60)
    print()

    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        app_dir=str(backend_dir)
    )
