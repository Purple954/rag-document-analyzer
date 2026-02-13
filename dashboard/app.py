"""
RAG Document Analyzer — Streamlit Dashboard
Run: streamlit run dashboard/app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st

st.set_page_config(
    page_title="RAG Document Analyzer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.sidebar.title("RAG Document Analyzer")
st.sidebar.caption("Upload documents. Ask questions. Get answers.")

page = st.sidebar.radio(
    "Navigate",
    ["Upload & Manage", "Ask Questions", "Store Overview"],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Tech Stack**\n"
    "- ChromaDB (vector store)\n"
    "- Sentence-Transformers\n"
    "- Claude API (Anthropic)\n"
    "- FastAPI + Streamlit"
)

if page == "Upload & Manage":
    from dashboard.views import upload_page
    upload_page.render()
elif page == "Ask Questions":
    from dashboard.views import query_page
    query_page.render()
elif page == "Store Overview":
    from dashboard.views import overview_page
    overview_page.render()
