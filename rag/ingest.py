"""Load, clean, and split documents into chunks ready for embedding."""
import io
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_bytes(name: str, data: bytes) -> list[Document]:
    """Turn an uploaded file into Documents. Supports .txt, .md and .pdf."""
    if name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return [Document(page_content=clean_text(p.extract_text() or ""), metadata={"source": name, "page": i + 1})
                for i, p in enumerate(reader.pages)]
    return [Document(page_content=clean_text(data.decode("utf-8", errors="ignore")), metadata={"source": name})]


def load_folder(folder: str | Path) -> list[Document]:
    docs = []
    for p in sorted(Path(folder).iterdir()):
        if p.suffix.lower() in {".txt", ".md", ".pdf"}:
            docs.extend(load_bytes(p.name, p.read_bytes()))
    return docs


def split_documents(docs: list[Document], chunk_size: int = 500, chunk_overlap: int = 80) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents([d for d in docs if d.page_content])
    for i, c in enumerate(chunks):
        c.metadata["chunk"] = i
    return chunks
