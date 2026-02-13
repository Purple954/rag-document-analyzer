"""Ask Questions page: chat interface for querying documents."""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.rag_chain import query
from src.vector_store import get_stats

EXAMPLE_QUERIES = [
    "What is the total excess payable on the motor insurance policy?",
    "What are the red flags for fraud detection?",
    "How long does a vehicle assessment take?",
    "What is the claims procedure?",
    "Who is the Health and Safety Officer?",
    "What does the policy NOT cover?",
    "What is the fraud risk scoring model?",
    "How much is the annual premium?",
    "What are the SLA timelines for claim settlement?",
    "Describe the vehicle damage from the assessment report.",
]


def render():
    st.title("Ask Questions")

    stats = get_stats()
    if stats["total_chunks"] == 0:
        st.warning(
            "No documents loaded yet. Go to **Upload & Manage** to add documents first."
        )
        return

    st.caption(
        f"Querying across {stats['unique_documents']} documents "
        f"({stats['total_chunks']} chunks)"
    )

    # Example queries
    with st.expander("Example questions", expanded=False):
        for i, q in enumerate(EXAMPLE_QUERIES):
            if st.button(q, key=f"example_{i}", use_container_width=True):
                st.session_state["pending_query"] = q

    # Chat history
    if "rag_messages" not in st.session_state:
        st.session_state.rag_messages = []

    for msg in st.session_state.rag_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Sources"):
                    for source in msg["sources"]:
                        st.caption(f"  {source}")
            if msg.get("chunks"):
                with st.expander("Retrieved Chunks"):
                    for j, chunk in enumerate(msg["chunks"]):
                        relevance = 1 - chunk.get("distance", 0)
                        st.caption(
                            f"**Chunk {j+1}** from `{chunk['metadata'].get('filename', '?')}` "
                            f"(relevance: {relevance:.2f})"
                        )
                        st.text(chunk["text"][:300] + "..." if len(chunk["text"]) > 300 else chunk["text"])
                        st.markdown("---")

    # Handle pending query from example buttons
    pending = st.session_state.pop("pending_query", None)
    user_input = st.chat_input("Ask a question about your documents...")
    active_query = user_input or pending

    if active_query:
        st.session_state.rag_messages.append({"role": "user", "content": active_query})
        with st.chat_message("user"):
            st.markdown(active_query)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating answer..."):
                try:
                    result = query(active_query, n_results=5)
                except Exception as e:
                    result = {
                        "answer": f"Error: {str(e)}\n\nMake sure ANTHROPIC_API_KEY is set in .env",
                        "sources": [],
                        "chunks": [],
                    }

            st.markdown(result["answer"])

            if result["sources"]:
                with st.expander("Sources"):
                    for source in result["sources"]:
                        st.caption(f"  {source}")

            if result["chunks"]:
                with st.expander("Retrieved Chunks"):
                    for j, chunk in enumerate(result["chunks"]):
                        relevance = 1 - chunk.get("distance", 0)
                        st.caption(
                            f"**Chunk {j+1}** from `{chunk['metadata'].get('filename', '?')}` "
                            f"(relevance: {relevance:.2f})"
                        )
                        st.text(chunk["text"][:300] + "..." if len(chunk["text"]) > 300 else chunk["text"])
                        st.markdown("---")

        st.session_state.rag_messages.append({
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
            "chunks": result["chunks"],
        })

    # Clear chat
    if st.session_state.rag_messages:
        if st.sidebar.button("Clear Chat"):
            st.session_state.rag_messages = []
            st.rerun()
