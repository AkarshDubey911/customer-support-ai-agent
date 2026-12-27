"""Grounded FAQ answers with source metadata and a conservative abstention rule."""
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def _store() -> Chroma:
    provider = os.getenv("EMBEDDING_PROVIDER", "ollama").lower()
    if provider == "fastembed":
        embeddings = FastEmbedEmbeddings(model_name=os.getenv("FASTEMBED_MODEL", "BAAI/bge-small-en-v1.5"))
    elif provider == "ollama":
        embeddings = OllamaEmbeddings(
            model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
    else:
        raise ValueError("EMBEDDING_PROVIDER must be 'ollama' or 'fastembed'.")
    return Chroma(
        collection_name="support_policies",
        persist_directory=str(ROOT / os.getenv("CHROMA_DIR", "chroma_db")),
        embedding_function=embeddings,
    )


def answer_policy(question: str) -> dict:
    db = _store()
    if db._collection.count() == 0:
        from .ingest import load_policy_chunks
        db.add_documents(load_policy_chunks())
    matches = db.similarity_search_with_relevance_scores(question, k=4)
    grounded = [(doc, score) for doc, score in matches if score >= 0.35]
    if not grounded:
        return {"answer": "I don't know based on the available support documents.", "sources": []}
    context = "\n\n".join(f"[Source: {Path(d.metadata.get('source', 'policy')).name}]\n{d.page_content}" for d, _ in grounded)
    provider = os.getenv("LLM_PROVIDER", "ollama").lower()
    if provider == "openrouter":
        from langchain_openai import ChatOpenAI
        if not os.getenv("OPENROUTER_API_KEY"):
            raise RuntimeError("Set OPENROUTER_API_KEY in Streamlit secrets or the environment to use OpenRouter.")
        llm = ChatOpenAI(
            model=os.getenv("OPENROUTER_MODEL", "openrouter/free"),
            base_url="https://openrouter.ai/api/v1",
            api_key=os.environ["OPENROUTER_API_KEY"],
            temperature=0,
            default_headers={"HTTP-Referer": "https://github.com/AkarshDubey911/customer-support-ai-agent", "X-Title": "Student Support Agent"},
        )
    elif provider == "ollama":
        llm = ChatOllama(
            model=os.getenv("OLLAMA_CHAT_MODEL", "llama3.2"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=0,
        )
    else:
        raise ValueError("LLM_PROVIDER must be 'ollama' or 'openrouter'.")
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


