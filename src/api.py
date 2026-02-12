"""
FastAPI REST API for the RAG Document Analyzer.
Provides endpoints for document upload, ingestion, and querying.
"""

import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.ingest import ingest_file, ingest_directory
from src.rag_chain import query
from src.vector_store import get_stats, clear, delete_document

app = FastAPI(
    title="RAG Document Analyzer API",
    description="Upload documents and query them using natural language",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path(__file__).parent.parent / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


class QueryRequest(BaseModel):
    question: str
    n_results: int = 5


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    chunks_used: int


@app.get("/")
def root():
    return {"message": "RAG Document Analyzer API", "docs": "/docs"}


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload and ingest a document (PDF, TXT, DOCX)."""
    allowed = {".pdf", ".txt", ".docx", ".md", ".csv", ".json"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed:
        raise HTTPException(400, f"Unsupported file type: {ext}. Allowed: {allowed}")

    # Save uploaded file
    dest = UPLOAD_DIR / file.filename
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Ingest into vector store
    result = ingest_file(dest)

    if not result["success"]:
        raise HTTPException(500, result.get("error", "Ingestion failed"))

    return {
        "message": f"Successfully ingested {file.filename}",
        "chunks_added": result["chunks_added"],
        "content_length": result["content_length"],
    }


@app.post("/query", response_model=QueryResponse)
def query_documents(request: QueryRequest):
    """Query the document store using natural language."""
    result = query(request.question, n_results=request.n_results)
    return QueryResponse(
        answer=result["answer"],
        sources=result["sources"],
        chunks_used=len(result["chunks"]),
    )


@app.get("/stats")
def store_stats():
    """Get vector store statistics."""
    return get_stats()


@app.delete("/documents/{filename}")
def remove_document(filename: str):
    """Delete a document and its chunks from the store."""
    n_deleted = delete_document(filename)
    # Also remove uploaded file
    upload_path = UPLOAD_DIR / filename
    if upload_path.exists():
        upload_path.unlink()
    return {"message": f"Deleted {n_deleted} chunks for {filename}"}


@app.delete("/clear")
def clear_store():
    """Clear all documents from the vector store."""
    clear()
    return {"message": "Vector store cleared"}


@app.post("/ingest-samples")
def ingest_samples():
    """Ingest the sample documents."""
    sample_dir = Path(__file__).parent.parent / "data" / "sample_docs"
    if not sample_dir.exists():
        raise HTTPException(404, "Sample docs directory not found")
    result = ingest_directory(sample_dir)
    return result
