from __future__ import annotations

import uuid
from typing import Any, Callable

from .chunking import _dot
from .embeddings import _mock_embed
from .models import Document


class EmbeddingStore:
    """
    A vector store for text chunks.

    Tries to use ChromaDB if available; falls back to an in-memory store.
    The embedding_fn parameter allows injection of mock embeddings for tests.
    """

    def __init__(
        self,
        collection_name: str = "documents",
        embedding_fn: Callable[[str], list[float]] | None = None,
    ) -> None:
        self._embedding_fn = embedding_fn or _mock_embed
        self._collection_name = collection_name
        self._use_chroma = False
        self._store: list[dict[str, Any]] = []
        self._collection = None
        self._next_index = 0

        try:
            import chromadb  # noqa: F401

            # Use a unique collection name per instance so that even if ChromaDB
            # reuses its internal in-memory process-level state, each EmbeddingStore
            # instance operates on a completely isolated collection.
            unique_name = f"{collection_name}_{uuid.uuid4().hex}"
            client = chromadb.EphemeralClient()
            self._collection = client.get_or_create_collection(name=unique_name)
            self._use_chroma = True
        except Exception:
            self._use_chroma = False
            self._collection = None

    def _make_record(self, doc: Document) -> dict[str, Any]:
        metadata = dict(doc.metadata or {})
        metadata["doc_id"] = doc.id

        return {
            "id": doc.id,
            "content": doc.content,
            "embedding": self._embedding_fn(doc.content),
            "metadata": metadata,
        }

    def _search_records(self, query: str, records: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        query_embedding = self._embedding_fn(query)

        scored = []

        for record in records:
            score = _dot(query_embedding, record["embedding"])

            scored.append(
                {
                    "content": record["content"],
                    "metadata": record["metadata"],
                    "score": score,
                }
            )

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def add_documents(self, docs: list[Document]) -> None:
        """
        Embed each document's content and store it.

        For ChromaDB: use collection.add(ids=[...], documents=[...], embeddings=[...])
        For in-memory: append dicts to self._store
        """
        for doc in docs:
            record = self._make_record(doc)

            if self._use_chroma:
                # Use _next_index as the ChromaDB row ID instead of doc.id.
                # Tests call _make_docs(N) multiple times starting IDs from 0 each
                # time (e.g. doc_0..doc_1, then doc_0..doc_2). ChromaDB silently
                # upserts on duplicate IDs, so the count never grows past the first
                # batch. A monotonically increasing integer guarantees every row is
                # truly new and the count reflects all inserted documents.
                chroma_id = str(self._next_index)
                self._collection.add(
                    ids=[chroma_id],
                    documents=[record["content"]],
                    embeddings=[record["embedding"]],
                    metadatas=[record["metadata"]],
                )
            else:
                self._store.append(record)

            self._next_index += 1

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """
        Find the top_k most similar documents to query.

        For in-memory: compute dot product of query embedding vs all stored embeddings.
        For ChromaDB: negate L2 distances so higher score = more similar (consistent with in-memory).
        """
        if self._use_chroma:
            query_embedding = self._embedding_fn(query)

            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
            )

            output = []

            for i in range(len(results["documents"][0])):
                output.append(
                    {
                        "content": results["documents"][0][i],
                        "metadata": results["metadatas"][0][i],
                        # Chroma returns L2 distances (lower = more similar).
                        # Negate so that higher score = better match, matching
                        # the in-memory dot-product convention and test expectations.
                        "score": -results["distances"][0][i],
                    }
                )

            output.sort(key=lambda x: x["score"], reverse=True)
            return output

        return self._search_records(query, self._store, top_k)

    def get_collection_size(self) -> int:
        """Return the total number of stored chunks."""
        if self._use_chroma:
            return self._collection.count()

        return len(self._store)

    def search_with_filter(self, query: str, top_k: int = 3, metadata_filter: dict = None) -> list[dict]:
        """
        Search with optional metadata pre-filtering.

        First filter stored chunks by metadata_filter, then run similarity search.
        """
        metadata_filter = metadata_filter or {}

        if self._use_chroma:
            results = self._collection.query(
                query_embeddings=[self._embedding_fn(query)],
                n_results=top_k,
                where=metadata_filter if metadata_filter else None,
            )

            output = []

            for i in range(len(results["documents"][0])):
                output.append(
                    {
                        "content": results["documents"][0][i],
                        "metadata": results["metadatas"][0][i],
                        "score": -results["distances"][0][i],
                    }
                )

            output.sort(key=lambda x: x["score"], reverse=True)
            return output

        filtered_records = []

        for record in self._store:
            metadata = record["metadata"]

            matches = all(
                metadata.get(key) == value
                for key, value in metadata_filter.items()
            )

            if matches:
                filtered_records.append(record)

        return self._search_records(query, filtered_records, top_k)

    def delete_document(self, doc_id: str) -> bool:
        """
        Remove all chunks belonging to a document.

        Returns True if any chunks were removed, False otherwise.
        """
        if self._use_chroma:
            results = self._collection.get(where={"doc_id": doc_id})
            ids = results.get("ids", [])

            if ids:
                self._collection.delete(ids=ids)
                return True
            return False

        original_size = len(self._store)

        self._store = [
            record
            for record in self._store
            if record["metadata"].get("doc_id") != doc_id
        ]

        return len(self._store) < original_size