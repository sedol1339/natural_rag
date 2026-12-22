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


SEARCH = {"type": "function", "function": {
    "name": "search",
    "description": "Search the full corpus by keywords using BM25. Returns ranked passages with file paths "
                   "for follow-up Bash commands. Use plain words, not regex.",
    "parameters": {
        "type": "object", "additionalProperties": False, "required": ["query"],
        "properties": {
            "query": {"type": "string"},
            "top_k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
        },
    },
}}


def search_chunks(db, chunks, args):
    if not isinstance(args, dict) or args.keys() - {"query", "top_k"}:
        return {"error": "expected query and optional top_k"}
    query, top_k = args.get("query"), args.get("top_k", 5)
    if not isinstance(query, str) or not query.strip():
        return {"error": "query must be a non-empty string"}
    if type(top_k) is not int or not 1 <= top_k <= 10:
        return {"error": "top_k must be an integer from 1 to 10"}
    return {"passages": [
        {**chunks[i], "bm25_score": score}
        for i, _, _, _, score in search_passages(db, query, top_k)
    ]}
