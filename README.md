# RAG Document Analyzer

A Retrieval-Augmented Generation (RAG) system that lets you upload documents and query them using natural language. Built with **ChromaDB**, **Sentence-Transformers**, **Claude API**, and **Streamlit**.

## Architecture

```
Upload Document → Text Extraction → Chunking → Embedding → ChromaDB
                     (PDF/DOCX/TXT)    (500 chars)  (all-MiniLM-L6-v2)

User Question → Embedding → Vector Search → Top-K Chunks → Claude API → Answer
                                                              (with sources)
```

## Features

- **Multi-format document upload** — PDF, TXT, DOCX, MD, CSV, JSON
- **Intelligent chunking** — recursive character splitting with overlap
- **Vector similarity search** — ChromaDB with cosine similarity
- **Source-cited answers** — Claude generates answers with document references
- **FastAPI REST API** — programmatic access for upload and query
- **Streamlit dashboard** — interactive UI with upload, chat, and analytics
- **Document management** — add, delete, and clear documents from the store

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Vector Store | ChromaDB |
| Embeddings | Sentence-Transformers (all-MiniLM-L6-v2) |
| LLM | Claude API (Anthropic) |
| API | FastAPI |
| Frontend | Streamlit, Plotly |
| Document Processing | PyPDF, python-docx |

## Quick Start

### 1. Setup

```bash
git clone https://github.com/Purple954/rag-document-analyzer.git
cd rag-document-analyzer
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env: ANTHROPIC_API_KEY=sk-ant-api03-...
```

### 3. Ingest Sample Documents

```bash
python -m src.ingest
```

This loads 5 sample insurance documents into the vector store.

### 4. Run Dashboard

```bash
streamlit run dashboard/app.py
```

### 5. Run API Server (optional)

```bash
uvicorn src.api:app --reload
```

API docs available at `http://localhost:8000/docs`

## Sample Documents

The project includes 5 sample documents for demonstration:

| Document | Description |
|----------|-------------|
| `motor_insurance_policy.txt` | Full motor insurance policy with cover details, exclusions, and claims procedure |
| `claims_handling_procedure.txt` | Internal claims operations manual with SLAs and fraud referral process |
| `fraud_detection_guide.txt` | Fraud risk scoring model, investigation techniques, and case studies |
| `vehicle_assessment_report.txt` | Independent vehicle damage assessment with itemised repair costs |
| `company_health_safety_policy.txt` | H&S policy covering DSE, fire safety, first aid, and homeworking |

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/upload` | Upload and ingest a document |
| POST | `/query` | Query documents with natural language |
| GET | `/stats` | Get vector store statistics |
| DELETE | `/documents/{filename}` | Remove a document |
| DELETE | `/clear` | Clear all documents |
| POST | `/ingest-samples` | Ingest sample documents |

## RAG Pipeline

1. **Document Loading** — Reads PDF (PyPDF), DOCX (python-docx), or plain text
2. **Chunking** — Recursive character splitting (500 chars, 100 overlap)
3. **Embedding** — Sentence-Transformers `all-MiniLM-L6-v2` (384 dimensions)
4. **Storage** — ChromaDB persistent vector store with cosine similarity
5. **Retrieval** — Top-K chunks matching the query embedding
6. **Generation** — Claude synthesises an answer from retrieved chunks with source citations

## Project Structure

```
rag-document-analyzer/
├── src/
│   ├── document_loader.py     # PDF, DOCX, TXT file readers
│   ├── chunker.py             # Text chunking with overlap
│   ├── vector_store.py        # ChromaDB operations
│   ├── rag_chain.py           # Retrieval + Claude generation
│   ├── ingest.py              # Ingestion pipeline
│   └── api.py                 # FastAPI REST API
├── dashboard/
│   ├── app.py                 # Streamlit entry point
│   └── pages/
│       ├── upload_page.py     # Document upload & management
│       ├── query_page.py      # Chat interface
│       └── overview_page.py   # Vector store analytics
├── data/
│   ├── sample_docs/           # 5 sample insurance documents
│   └── chroma_db/             # Vector store (generated)
└── tests/
```

## License

MIT
