"""Upload & Manage page: upload documents and manage the vector store."""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.ingest import ingest_file, ingest_directory
from src.vector_store import get_stats, delete_document, clear

UPLOAD_DIR = Path(__file__).parent.parent.parent / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
SAMPLE_DIR = Path(__file__).parent.parent.parent / "data" / "sample_docs"


def render():
    st.title("Upload & Manage Documents")

    # Upload section
    st.subheader("Upload Documents")
    uploaded_files = st.file_uploader(
        "Drop files here (PDF, TXT, DOCX, MD, CSV)",
        type=["pdf", "txt", "docx", "md", "csv", "json"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        if st.button("Ingest Uploaded Files", type="primary"):
            progress = st.progress(0)
            for i, file in enumerate(uploaded_files):
                dest = UPLOAD_DIR / file.name
                dest.write_bytes(file.getvalue())

                result = ingest_file(dest)
                if result["success"]:
                    st.success(f"{file.name}: {result['chunks_added']} chunks added")
                else:
                    st.error(f"{file.name}: {result.get('error', 'Failed')}")

                progress.progress((i + 1) / len(uploaded_files))
            st.rerun()

    # Sample documents
    st.markdown("---")
    st.subheader("Sample Documents")
    st.caption("Pre-loaded insurance documents for demonstration")

    if SAMPLE_DIR.exists():
        sample_files = sorted(SAMPLE_DIR.glob("*.*"))
        if sample_files:
            cols = st.columns(2)
            for i, f in enumerate(sample_files):
                with cols[i % 2]:
                    st.text(f"  {f.name} ({f.stat().st_size / 1024:.1f} KB)")

            if st.button("Ingest All Sample Documents"):
                with st.spinner("Processing sample documents..."):
                    result = ingest_directory(SAMPLE_DIR)
                st.success(
                    f"Ingested {result['documents_processed']} documents, "
                    f"{result['total_chunks_added']} chunks total"
                )
                st.rerun()

    # Current store contents
    st.markdown("---")
    st.subheader("Current Store Contents")

    stats = get_stats()
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Chunks", stats["total_chunks"])
    with col2:
        st.metric("Documents", stats["unique_documents"])

    if stats["document_names"]:
        for name in stats["document_names"]:
            col1, col2 = st.columns([4, 1])
            with col1:
                st.text(f"  {name}")
            with col2:
                if st.button("Delete", key=f"del_{name}"):
                    n = delete_document(name)
                    st.info(f"Deleted {n} chunks from {name}")
                    st.rerun()

    # Clear all
    st.markdown("---")
    if stats["total_chunks"] > 0:
        if st.button("Clear All Documents", type="secondary"):
            clear()
            st.warning("Vector store cleared")
            st.rerun()
