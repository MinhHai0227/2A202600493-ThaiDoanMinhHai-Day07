from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from src.agent import KnowledgeBaseAgent
from src.embeddings import OPENAI_EMBEDDING_MODEL, OpenAIEmbedder
from src.models import Document
from src.store import EmbeddingStore

SAMPLE_FILES = [
    "data/ba-melania-bac-bo-co-lien-he-voi-ty-phu-au-dam-epstein.md",
    "data/FBI-bat-nguoi.md",
    "data/hunterBiden.md",
    "data/Iran.md",
    "data/khoanh-khac-mai-vom-nha-thi-dau-olympic-boc-chay.md",
    "data/netanyahu.txt",
    "data/Quan-chuc-Iran-Bac-bo-uranium.md",
    "data/thach-thuc-mo-lai-eo-bien-hormuz.md",
    "data/tinh-nang-uav-hon-200-trieu-usd-cua-my-mat-tich-gan-iran.md",
    "data/ukraine.txt",
]

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError(
        "Missing OPENAI_API_KEY. Put it in your .env file."
    )

client = OpenAI(api_key=api_key)


def load_documents_from_files(file_paths: list[str]) -> list[Document]:
    documents: list[Document] = []
    allowed_extensions = {".md", ".txt"}

    for raw_path in file_paths:
        path = Path(raw_path)

        if not path.exists():
            print(f"Skipping missing file: {path}")
            continue

        if path.suffix.lower() not in allowed_extensions:
            print(f"Skipping unsupported file type: {path}")
            continue

        content = path.read_text(encoding="utf-8")

        documents.append(
            Document(
                id=path.stem,
                content=content,
                metadata={
                    "source": str(path),
                    "extension": path.suffix.lower(),
                },
            )
        )

    return documents


def llm_answer(prompt: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant. "
                    "Only answer using the provided context. "
                    "If the answer is not in the context, say you do not know."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        temperature=0.2,
        max_tokens=500,
    )

    return response.choices[0].message.content or ""


def run_manual_demo(question: str | None = None) -> int:
    query = question or "Summarize the key information from the loaded files."

    print("=== Loading Documents ===")
    docs = load_documents_from_files(SAMPLE_FILES)

    if not docs:
        print("No valid files found.")
        return 1

    print(f"Loaded {len(docs)} documents")
    for doc in docs:
        print(f" - {doc.id}: {doc.metadata['source']}")

    embedding_model = os.getenv(
        "OPENAI_EMBEDDING_MODEL",
        OPENAI_EMBEDDING_MODEL,
    )

    print(f"\nUsing embedding model: {embedding_model}")

    embedder = OpenAIEmbedder(model_name=embedding_model)

    store = EmbeddingStore(
        collection_name="manual_test_store",
        embedding_fn=embedder,
    )

    store.add_documents(docs)

    print(f"Stored {store.get_collection_size()} documents")

    print("\n=== Search Results ===")
    print(f"Query: {query}")

    results = store.search(query, top_k=3)

    for i, result in enumerate(results, start=1):
        source = result["metadata"].get("source", "unknown")
        preview = result["content"][:150].replace("\n", " ")

        print(f"{i}. score={result['score']:.3f}")
        print(f"   source: {source}")
        print(f"   preview: {preview}...")
        print()

    print("=== Agent Answer ===")

    agent = KnowledgeBaseAgent(
        store=store,
        llm_fn=llm_answer,
    )

    answer = agent.answer(query, top_k=3)
    print(answer)

    return 0


def main() -> int:
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        question = None

    return run_manual_demo(question)


if __name__ == "__main__":
    raise SystemExit(main())