"""Store Overview page: vector store statistics and visualization."""

import sys
from pathlib import Path

import streamlit as st
import plotly.express as px
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.vector_store import get_collection, get_stats


def render():
    st.title("Store Overview")
    st.caption("Vector store statistics and document analysis")

    stats = get_stats()

    if stats["total_chunks"] == 0:
        st.info("No documents loaded. Go to **Upload & Manage** to add documents.")
        return

    # KPI row
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Chunks", stats["total_chunks"])
    with col2:
        st.metric("Documents Indexed", stats["unique_documents"])

    st.markdown("---")

    # Document breakdown
    st.subheader("Documents in Store")

    collection = get_collection()
    all_data = collection.get(include=["metadatas"])

    # Count chunks per document
    doc_chunks = {}
    for meta in all_data["metadatas"]:
        fname = meta.get("filename", "unknown")
        doc_chunks[fname] = doc_chunks.get(fname, 0) + 1

    df = pd.DataFrame([
        {"Document": k, "Chunks": v}
        for k, v in sorted(doc_chunks.items(), key=lambda x: -x[1])
    ])

    col1, col2 = st.columns(2)

    with col1:
        st.dataframe(df, use_container_width=True, height=300)

    with col2:
        fig = px.bar(
            df, x="Chunks", y="Document",
            orientation="h",
            title="Chunks per Document",
            color="Chunks",
            color_continuous_scale="Blues",
        )
        fig.update_layout(
            margin=dict(t=40, b=0, l=0, r=0),
            height=300,
            showlegend=False,
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig, use_container_width=True)

    # File types
    st.markdown("---")
    st.subheader("File Types")

    type_counts = {}
    for meta in all_data["metadatas"]:
        ft = meta.get("file_type", "unknown")
        type_counts[ft] = type_counts.get(ft, 0) + 1

    type_df = pd.DataFrame([
        {"Type": k, "Chunks": v} for k, v in type_counts.items()
    ])

    fig = px.pie(
        type_df, values="Chunks", names="Type",
        title="Chunks by File Type",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_layout(margin=dict(t=40, b=0, l=0, r=0), height=300)
    st.plotly_chart(fig, use_container_width=True)

    # Search test
    st.markdown("---")
    st.subheader("Quick Search Test")
    test_query = st.text_input("Enter a search term to test vector similarity:")
    if test_query:
        from src.vector_store import search
        results = search(test_query, n_results=3)
        for i, r in enumerate(results):
            relevance = 1 - r.get("distance", 0)
            st.markdown(f"**Result {i+1}** — `{r['metadata'].get('filename', '?')}` (relevance: {relevance:.2f})")
            st.text(r["text"][:200] + "..." if len(r["text"]) > 200 else r["text"])
            st.markdown("---")
