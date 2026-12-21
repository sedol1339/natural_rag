"""SQLite FTS5 indexing and BM25 search over passages."""

import re
import sys


TERMS = re.compile(r"[^\W_]+")


def index_passages(db, chunks):
    with db:
        db.execute(
            "CREATE VIRTUAL TABLE passages USING fts5(doc_id UNINDEXED, title, text)"
        )
        db.executemany(
            "INSERT INTO passages (doc_id, title, text) VALUES (:doc_id, :title, :text)",
            chunks,
        )


def search_passages(db, question, top_k):
    terms = dict.fromkeys(TERMS.findall(question.lower()))
    if not terms:
        return []
    query = " OR ".join(f'"{term}"' for term in terms)
    return db.execute(
        """
        SELECT rowid - 1 AS chunk_index, doc_id, title, text, -rank AS score
        FROM passages
        WHERE passages MATCH ?
        ORDER BY rank, rowid
        LIMIT ?
        """,
        (query, min(top_k, sys.maxsize)),
    ).fetchall()
