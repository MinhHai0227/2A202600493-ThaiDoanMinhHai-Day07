from typing import Callable

from .store import EmbeddingStore


class KnowledgeBaseAgent:
    """
    An agent that answers questions using a vector knowledge base.

    Retrieval-augmented generation (RAG) pattern:
        1. Retrieve top-k relevant chunks from the store.
        2. Build a prompt with the chunks as context.
        3. Call the LLM to generate an answer.
    """

    def __init__(self, store: EmbeddingStore, llm_fn: Callable[[str], str]) -> None:
        self._store = store
        self._llm_fn = llm_fn

    def answer(self, question: str, top_k: int = 3) -> str:
        chunks = self._store.search(question, top_k=top_k)

        if not chunks:
            return "I could not find relevant information in the knowledge base."

        context_parts = []
        for i, chunk in enumerate(chunks, start=1):
            context_parts.append(f"[Chunk {i}]\n{chunk['content']}")

        context = "\n\n".join(context_parts)

        prompt = f"""You are a helpful assistant.

Use ONLY the information in the context below to answer the question.
If the answer is not contained in the context, say that you do not know.

Context:
{context}

Question:
{question}

Answer:""".strip()

        return self._llm_fn(prompt)