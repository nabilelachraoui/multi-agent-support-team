"""The search tool the research agent uses.

Same data as my RAG project: 6 support tickets and 4 knowledge
base articles, stored in a local Chroma database. The team only
ever answers from what this returns.
"""

import sys
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain_ollama import OllamaEmbeddings

DB_DIR = Path(__file__).parent / "chroma_db"


_store = None


def get_store():
    # Loaded on first use, not at import, so importing this file
    # never fails just because the index is not built yet.
    global _store
    if _store is None:
        if not DB_DIR.exists():
            print("Run python build_index.py first")
            sys.exit(1)
        embeddings = OllamaEmbeddings(model="nomic-embed-text")
        _store = Chroma(
            persist_directory=str(DB_DIR),
            embedding_function=embeddings,
            collection_name="support",
        )
    return _store


def search_support(query: str) -> str:
    """Search past support tickets and knowledge base articles."""
    store = get_store()
    results = store.similarity_search(query, k=4)
    if not results:
        return "No matching tickets or articles found."
    parts = []
    for doc in results:
        source = doc.metadata.get("source", "unknown")
        kind = doc.metadata.get("type", "document")
        parts.append(f"[{kind}: {source}]\n{doc.page_content}")
    return "\n\n".join(parts)


@tool
def search_support_tool(query: str) -> str:
    """Search past support tickets and knowledge base articles."""
    return search_support(query)
