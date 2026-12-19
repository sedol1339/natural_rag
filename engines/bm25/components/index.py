"""On-disk BM25 passage index using SQLite FTS5."""

from contextlib import closing
import re
import sqlite3
import sys

from natural_rag_evals.rest_api_rag.passages import split_documents


TERMS = re.compile(r"[^\W_]+")


def build_index(path, documents, chunk_size, chunk_overlap):
    chunks = split_documents(documents, chunk_size, chunk_overlap)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "CREATE VIRTUAL TABLE passages USING fts5(doc_id UNINDEXED, title, text)"
        )
        db.executemany(
            "INSERT INTO passages (doc_id, title, text) VALUES (:doc_id, :title, :text)",
            chunks,
        )


def search(path, question, top_k):
    terms = dict.fromkeys(TERMS.findall(question.lower()))
    if not terms:
        return []
    query = " OR ".join(f'"{term}"' for term in terms)
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(
            """
            SELECT doc_id, title, text, -rank AS score
            FROM passages
            WHERE passages MATCH ?
            ORDER BY rank, rowid
            LIMIT ?
            """,
            (query, min(top_k, sys.maxsize)),
        )
        return [dict(row) for row in rows]
