"""
RAG Chain: retrieves relevant chunks and generates answers using Claude.
"""

import os
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from src.vector_store import search

load_dotenv(Path(__file__).parent.parent / ".env")

SYSTEM_PROMPT = """You are a document analysis assistant. You answer questions based on
the provided document excerpts. Follow these rules:

1. ONLY answer based on the provided context. If the context doesn't contain
   enough information, say so clearly.
2. Cite the source document for each piece of information using [Source: filename].
3. If multiple documents are relevant, synthesise information across them.
4. Be precise and specific — quote exact figures, dates, and terms from the documents.
5. If asked about something not in the documents, say "This information is not found
   in the uploaded documents."
6. Format your answers clearly with bullet points or numbered lists where appropriate.
"""


def format_context(results: list[dict]) -> str:
    """Format search results into a context string for the LLM."""
    context_parts = []
    for i, result in enumerate(results, 1):
        source = result["metadata"].get("filename", "unknown")
        text = result["text"]
        distance = result.get("distance", 0)
        context_parts.append(
            f"[Document {i}: {source}] (relevance: {1 - distance:.2f})\n{text}"
        )
    return "\n\n---\n\n".join(context_parts)


def query(
    question: str,
    n_results: int = 5,
    model: str = "claude-sonnet-4-20250514",
) -> dict:
    """Run a RAG query: retrieve relevant chunks, then generate an answer.

    Args:
        question: The user's question
        n_results: Number of chunks to retrieve
        model: Claude model to use

    Returns:
        Dict with answer, sources, and retrieved chunks
    """
    # Step 1: Retrieve relevant chunks
    results = search(question, n_results=n_results)

    if not results:
        return {
            "answer": "No documents have been uploaded yet. Please upload documents first.",
            "sources": [],
            "chunks": [],
        }

    # Step 2: Build context
    context = format_context(results)

    # Step 3: Generate answer with Claude
    client = anthropic.Anthropic()

    user_message = f"""Based on the following document excerpts, answer the question.

DOCUMENT EXCERPTS:
{context}

QUESTION: {question}

Provide a thorough answer citing the source documents."""

    response = client.messages.create(
        model=model,
        max_tokens=2048,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )

    answer = "".join(
        block.text for block in response.content if hasattr(block, "text")
    )

    # Extract unique sources
    sources = list({r["metadata"].get("filename", "") for r in results})

    return {
        "answer": answer,
        "sources": sources,
        "chunks": results,
    }
