"""
Text chunker: splits documents into overlapping chunks for embedding.
Uses recursive character splitting with configurable chunk size.
"""

from dataclasses import dataclass


@dataclass
class Chunk:
    """A text chunk with metadata and position info."""
    text: str
    metadata: dict
    chunk_index: int


def chunk_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    separators: list[str] | None = None,
) -> list[str]:
    """Split text into overlapping chunks using recursive character splitting.

    Args:
        text: The text to split
        chunk_size: Target chunk size in characters
        chunk_overlap: Number of overlapping characters between chunks
        separators: Priority list of separators to split on

    Returns:
        List of text chunks
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", " "]

    if len(text) <= chunk_size:
        return [text.strip()] if text.strip() else []

    # Find the best separator
    best_sep = None
    for sep in separators:
        if sep in text:
            best_sep = sep
            break

    if best_sep is None:
        # No separator found, split by character
        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunks.append(text[start:end].strip())
            start = end - chunk_overlap
        return [c for c in chunks if c]

    # Split on best separator
    parts = text.split(best_sep)

    chunks = []
    current_chunk = ""

    for part in parts:
        candidate = (current_chunk + best_sep + part).strip() if current_chunk else part.strip()

        if len(candidate) <= chunk_size:
            current_chunk = candidate
        else:
            if current_chunk:
                chunks.append(current_chunk)
            # If part itself is too long, recursively chunk it
            if len(part) > chunk_size:
                remaining_seps = separators[separators.index(best_sep) + 1:]
                sub_chunks = chunk_text(part, chunk_size, chunk_overlap, remaining_seps)
                chunks.extend(sub_chunks)
                current_chunk = ""
            else:
                current_chunk = part.strip()

    if current_chunk:
        chunks.append(current_chunk)

    # Add overlap between chunks
    if chunk_overlap > 0 and len(chunks) > 1:
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            prev = chunks[i - 1]
            overlap_text = prev[-chunk_overlap:] if len(prev) > chunk_overlap else prev
            overlapped.append(overlap_text + " " + chunks[i])
        chunks = overlapped

    return [c.strip() for c in chunks if c.strip()]


def chunk_document(doc, chunk_size: int = 500, chunk_overlap: int = 100) -> list[Chunk]:
    """Chunk a Document into a list of Chunks with metadata.

    Args:
        doc: A Document object with content and metadata
        chunk_size: Target chunk size
        chunk_overlap: Overlap between chunks

    Returns:
        List of Chunk objects
    """
    texts = chunk_text(doc.content, chunk_size, chunk_overlap)
    chunks = []
    for i, text in enumerate(texts):
        chunk_metadata = {
            **doc.metadata,
            "chunk_index": i,
            "total_chunks": len(texts),
        }
        chunks.append(Chunk(text=text, metadata=chunk_metadata, chunk_index=i))
    return chunks
