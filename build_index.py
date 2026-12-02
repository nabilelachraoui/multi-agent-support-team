"""Build the vector store for the support agent.

Reads the tickets and the knowledge base articles, embeds them with
Ollama, and saves them in a local Chroma database (./chroma_db).
Run this again whenever the tickets or articles change.
"""

import csv
import shutil
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "knowledge_base"
DB_DIR = BASE_DIR / "chroma_db"


def load_tickets():
    docs = []
    with open(BASE_DIR / "tickets.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            text = (
                f"Ticket {row['id']}: {row['title']}\n"
                f"Status: {row['status']}, Priority: {row['priority']}\n"
                f"{row['summary']}"
            )
            docs.append(
                Document(
                    page_content=text,
                    metadata={"source": row["id"], "type": "ticket"},
                )
            )
    return docs


def load_articles():
    docs = []
    for path in sorted(DATA_DIR.glob("*.md")):
        docs.append(
            Document(
                page_content=path.read_text(encoding="utf-8"),
                metadata={"source": path.stem, "type": "article"},
            )
        )
    return docs


def main():
    docs = load_tickets() + load_articles()
    print(f"Loaded {len(docs)} documents.")

    # Start fresh so old documents never linger in the store.
    if DB_DIR.exists():
        shutil.rmtree(DB_DIR)

    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    try:
        Chroma.from_documents(
            docs,
            embeddings,
            persist_directory=str(DB_DIR),
            collection_name="support",
        )
    except Exception:
        # A failed build leaves a half-empty store behind, so remove it.
        shutil.rmtree(DB_DIR, ignore_errors=True)
        raise
    print(f"Done. {len(docs)} documents saved in {DB_DIR}.")


if __name__ == "__main__":
    main()
