"""
Document loader: reads PDF, DOCX, and TXT files into text chunks.
Supports recursive directory loading with metadata extraction.
"""

from pathlib import Path
from dataclasses import dataclass


@dataclass
class Document:
    """A loaded document with content and metadata."""
    content: str
    metadata: dict


def load_text_file(filepath: Path) -> str:
    return filepath.read_text(encoding="utf-8", errors="ignore")


def load_pdf_file(filepath: Path) -> str:
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(filepath))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages)
    except Exception as e:
        print(f"Error reading PDF {filepath}: {e}")
        return ""


def load_docx_file(filepath: Path) -> str:
    try:
        from docx import Document as DocxDocument
        doc = DocxDocument(str(filepath))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n\n".join(paragraphs)
    except Exception as e:
        print(f"Error reading DOCX {filepath}: {e}")
        return ""


LOADERS = {
    ".txt": load_text_file,
    ".pdf": load_pdf_file,
    ".docx": load_docx_file,
    ".md": load_text_file,
    ".csv": load_text_file,
    ".json": load_text_file,
}


def load_document(filepath: Path) -> Document | None:
    """Load a single document from a file path."""
    filepath = Path(filepath)
    if not filepath.exists():
        return None

    ext = filepath.suffix.lower()
    loader = LOADERS.get(ext)
    if not loader:
        print(f"Unsupported file type: {ext}")
        return None

    content = loader(filepath)
    if not content.strip():
        return None

    metadata = {
        "source": str(filepath),
        "filename": filepath.name,
        "file_type": ext,
        "file_size_bytes": filepath.stat().st_size,
    }

    return Document(content=content, metadata=metadata)


def load_directory(directory: Path, recursive: bool = True) -> list[Document]:
    """Load all supported documents from a directory."""
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f"Not a directory: {directory}")

    documents = []
    pattern = "**/*" if recursive else "*"

    for filepath in sorted(directory.glob(pattern)):
        if filepath.is_file() and filepath.suffix.lower() in LOADERS:
            doc = load_document(filepath)
            if doc:
                documents.append(doc)

    return documents
