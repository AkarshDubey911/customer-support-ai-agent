"""Index policy PDFs and Markdown files into a local Chroma collection."""
from pathlib import Path
import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def ingest() -> int:
    data_dir = ROOT / "data"
    docs = []
    for path in sorted(data_dir.glob("**/*")):
        if path.suffix.lower() == ".pdf":
            docs.extend(PyPDFLoader(str(path)).load())
        elif path.suffix.lower() in {".md", ".txt"}:
            docs.extend(TextLoader(str(path), encoding="utf-8").load())
    if not docs:
        raise RuntimeError(f"No PDF, Markdown, or text policy files found in {data_dir}")
    chunks = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100).split_documents(docs)
    embeddings = OllamaEmbeddings(
        model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )
    db = Chroma(
        collection_name="support_policies",
        persist_directory=str(ROOT / os.getenv("CHROMA_DIR", "chroma_db")),
        embedding_function=embeddings,
    )
    db.reset_collection()
    db.add_documents(chunks)
    print(f"Indexed {len(chunks)} chunks from {len(docs)} source documents.")
    return len(chunks)


if __name__ == "__main__":
    ingest()

