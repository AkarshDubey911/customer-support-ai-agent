"""Grounded FAQ answers with source metadata and a conservative abstention rule."""
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def _store() -> Chroma:
    return Chroma(
        collection_name="support_policies",
        persist_directory=str(ROOT / os.getenv("CHROMA_DIR", "chroma_db")),
        embedding_function=OllamaEmbeddings(
            model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        ),
    )


def answer_policy(question: str) -> dict:
    matches = _store().similarity_search_with_relevance_scores(question, k=4)
    grounded = [(doc, score) for doc, score in matches if score >= 0.35]
    if not grounded:
        return {"answer": "I don't know based on the available support documents.", "sources": []}
    context = "\n\n".join(f"[Source: {Path(d.metadata.get('source', 'policy')).name}]\n{d.page_content}" for d, _ in grounded)
    llm = ChatOllama(
        model=os.getenv("OLLAMA_CHAT_MODEL", "llama3.2"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0,
    )
    response = llm.invoke(
        "Answer the customer using only the supplied policy excerpts. If they do not answer the question, say exactly: I don't know based on the available support documents. Keep it concise.\n\n"
        f"Question: {question}\n\nPolicy excerpts:\n{context}"
    )
    sources = []
    for doc, _ in grounded:
        source = {"file": Path(doc.metadata.get("source", "policy")).name}
        if "page" in doc.metadata:
            source["page"] = doc.metadata["page"] + 1
        if source not in sources:
            sources.append(source)
    return {"answer": response.content, "sources": sources}

