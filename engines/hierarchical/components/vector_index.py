import numpy as np


EMBEDDING_MODEL = "gte-multilingual-base"
BATCH_SIZE = 32


class VectorIndex:
    """Handles embedding generation, storage, and similarity search."""

    def __init__(self, client, model: str):
        self._client = client
        self._model = model
        self._items: list[tuple[str, np.ndarray]] = []

    def _embed(self, texts: list[str]) -> np.ndarray:
        response = self._client.embeddings.create(
            model=self._model, input=texts, encoding_format="float",
        )
        rows = sorted(response.data, key=lambda row: row.index)
        if [row.index for row in rows] != list(range(len(texts))):
            raise ValueError("embedding response indices do not match the request")
        matrix = np.asarray([row.embedding for row in rows], dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(texts) or matrix.shape[1] == 0:
            raise ValueError("embedding response has an unexpected shape")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if not np.all(np.isfinite(norms) & (norms > 0)):
            raise ValueError("embeddings must be finite and have nonzero norm")
        return matrix / norms

    def add(self, key: str, texts: list[str]):
        """Encodes texts and stores them associated with the key."""
        embeddings = []
        for start in range(0, len(texts), BATCH_SIZE):
            embeddings.extend(self._embed(texts[start:start + BATCH_SIZE]))
        self._items.extend((key, embedding) for embedding in embeddings)

    def remove(self, key: str):
        """Removes all vectors associated with the specific key."""
        self._items = [item for item in self._items if item[0] != key]

    def search(self, query: str, n: int) -> list[tuple[float, str]]:
        """
        Embeds query and compares against stored vectors.
        Returns unique keys with their highest found similarity score.
        """
        if not self._items:
            return []

        query_emb = self._embed([query])[0]
        doc_vecs = np.stack([item[1] for item in self._items])
        if query_emb.shape != doc_vecs.shape[1:]:
            raise ValueError("query embedding dimension does not match the index")
        scores = doc_vecs @ query_emb
        results = sorted(
            zip(scores.tolist(), (item[0] for item in self._items)),
            key=lambda item: item[0],
            reverse=True,
        )

        final_results: list[tuple[float, str]] = []
        seen: set[str] = set()

        for score, key in results:
            if key not in seen:
                final_results.append((score, key))
                seen.add(key)
                if len(final_results) >= n:
                    break

        return final_results
