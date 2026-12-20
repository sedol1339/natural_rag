"""On-disk BM25 passage index using SQLite FTS5."""

from contextlib import closing
import sqlite3

from natural_rag_evals.rest_api_rag.bm25 import index_passages, search_passages

DEFAULT_CHUNK_SIZE = 512
DEFAULT_CHUNK_OVERLAP = 64


def build_index(path, documents, chunk_size, chunk_overlap):
    from natural_rag_evals.rest_api_rag.passages import TOKENIZER, split_documents

    chunks = split_documents(documents, chunk_size, chunk_overlap)
    with closing(sqlite3.connect(path)) as db:
        index_passages(db, chunks)
    return dict(tokenizer=TOKENIZER, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def search(path, question, top_k):
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
        rows = search_passages(db, question, top_k)
        return [
            {"doc_id": doc_id, "title": title, "text": text, "score": score}
            for _, doc_id, title, text, score in rows
        ]
