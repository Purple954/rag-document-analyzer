"""
Vector store: ChromaDB-based storage for document embeddings.
Uses sentence-transformers for local embedding generation.
"""

from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from src.chunker import Chunk

CHROMA_DIR = Path(__file__).parent.parent / "data" / "chroma_db"
COLLECTION_NAME = "documents"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def get_embedding_function():
    """Get the sentence-transformer embedding function."""
    return SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)


def get_client():
    """Get a persistent ChromaDB client."""
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def get_collection():
    """Get or create the documents collection."""
    client = get_client()
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=get_embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )


def add_chunks(chunks: list[Chunk]) -> int:
    """Add document chunks to the vector store.

    Args:
        chunks: List of Chunk objects to add

    Returns:
        Number of chunks added
    """
    if not chunks:
        return 0

    collection = get_collection()

    ids = []
    documents = []
    metadatas = []

    for chunk in chunks:
        # Create unique ID from source file + chunk index
        chunk_id = f"{chunk.metadata['filename']}::chunk_{chunk.chunk_index}"
        ids.append(chunk_id)
        documents.append(chunk.text)
        metadatas.append({
            "source": chunk.metadata.get("source", ""),
            "filename": chunk.metadata.get("filename", ""),
            "file_type": chunk.metadata.get("file_type", ""),
            "chunk_index": chunk.chunk_index,
            "total_chunks": chunk.metadata.get("total_chunks", 0),
        })

    collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
    return len(ids)


def search(query: str, n_results: int = 5, filter_metadata: dict | None = None) -> list[dict]:
    """Search the vector store for relevant chunks.

    Args:
        query: The search query
        n_results: Number of results to return
        filter_metadata: Optional metadata filter

    Returns:
        List of result dicts with text, metadata, and distance
    """
    collection = get_collection()

    kwargs = {"query_texts": [query], "n_results": n_results}
    if filter_metadata:
        kwargs["where"] = filter_metadata

    results = collection.query(**kwargs)

    search_results = []
    if results["documents"] and results["documents"][0]:
        for i, doc in enumerate(results["documents"][0]):
            search_results.append({
                "text": doc,
                "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                "distance": results["distances"][0][i] if results["distances"] else 0,
                "id": results["ids"][0][i] if results["ids"] else "",
            })

    return search_results


def get_stats() -> dict:
    """Get vector store statistics."""
    collection = get_collection()
    count = collection.count()

    # Get unique sources
    if count > 0:
        all_data = collection.get(include=["metadatas"])
        sources = set()
        for meta in all_data["metadatas"]:
            sources.add(meta.get("filename", "unknown"))
        return {
            "total_chunks": count,
            "unique_documents": len(sources),
            "document_names": sorted(sources),
        }

    return {"total_chunks": 0, "unique_documents": 0, "document_names": []}


def clear():
    """Delete all data from the vector store."""
    client = get_client()
    try:
        client.delete_collection(COLLECTION_NAME)
    except ValueError:
        pass


def delete_document(filename: str) -> int:
    """Delete all chunks for a specific document.

    Args:
        filename: The filename to delete chunks for

    Returns:
        Number of chunks deleted
    """
    collection = get_collection()
    # Get IDs matching this filename
    results = collection.get(where={"filename": filename})
    if results["ids"]:
        collection.delete(ids=results["ids"])
        return len(results["ids"])
    return 0
