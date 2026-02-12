"""
Ingestion pipeline: loads documents, chunks them, and adds to vector store.
"""

from pathlib import Path

from src.document_loader import load_document, load_directory
from src.chunker import chunk_document
from src.vector_store import add_chunks, get_stats


def ingest_file(filepath: str | Path, chunk_size: int = 500, chunk_overlap: int = 100) -> dict:
    """Ingest a single file into the vector store.

    Args:
        filepath: Path to the file
        chunk_size: Size of text chunks
        chunk_overlap: Overlap between chunks

    Returns:
        Dict with ingestion results
    """
    filepath = Path(filepath)
    doc = load_document(filepath)
    if not doc:
        return {"success": False, "error": f"Could not load {filepath}", "chunks_added": 0}

    chunks = chunk_document(doc, chunk_size, chunk_overlap)
    n_added = add_chunks(chunks)

    return {
        "success": True,
        "filename": filepath.name,
        "chunks_added": n_added,
        "content_length": len(doc.content),
    }


def ingest_directory(
    directory: str | Path,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    recursive: bool = True,
) -> dict:
    """Ingest all documents in a directory.

    Args:
        directory: Path to the directory
        chunk_size: Size of text chunks
        chunk_overlap: Overlap between chunks
        recursive: Whether to search subdirectories

    Returns:
        Dict with ingestion results
    """
    directory = Path(directory)
    documents = load_directory(directory, recursive=recursive)

    results = []
    total_chunks = 0

    for doc in documents:
        chunks = chunk_document(doc, chunk_size, chunk_overlap)
        n_added = add_chunks(chunks)
        total_chunks += n_added
        results.append({
            "filename": doc.metadata["filename"],
            "chunks": n_added,
            "content_length": len(doc.content),
        })

    return {
        "success": True,
        "documents_processed": len(documents),
        "total_chunks_added": total_chunks,
        "files": results,
    }


def main():
    """CLI: ingest sample documents."""
    sample_dir = Path(__file__).parent.parent / "data" / "sample_docs"

    print("=" * 60)
    print("  RAG Document Analyzer — Ingestion Pipeline")
    print("=" * 60)

    if not sample_dir.exists():
        print(f"\nSample docs directory not found: {sample_dir}")
        return

    print(f"\nIngesting documents from: {sample_dir}")
    result = ingest_directory(sample_dir)

    print(f"\nProcessed {result['documents_processed']} documents:")
    for f in result["files"]:
        print(f"  {f['filename']}: {f['chunks']} chunks ({f['content_length']:,} chars)")

    print(f"\nTotal chunks in vector store: {result['total_chunks_added']}")

    stats = get_stats()
    print(f"\nVector store stats:")
    print(f"  Total chunks: {stats['total_chunks']}")
    print(f"  Unique documents: {stats['unique_documents']}")
    for name in stats["document_names"]:
        print(f"    - {name}")

    print("\nDone! Ready for querying.\n")


if __name__ == "__main__":
    main()
