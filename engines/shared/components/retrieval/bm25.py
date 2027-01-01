"""SQLite FTS5 indexing and BM25 search over passages."""

from contextlib import closing
import re
import sqlite3
import sys


TERMS = re.compile(r"[^\W_]+")


def save_passages(path, chunks):
    with closing(sqlite3.connect(path)) as db:
        index_passages(db, chunks)


def open_bm25(root, dense):
    from components.retrieval.sources import compatible_manifest

    manifest = compatible_manifest(root, dense)
    for key in ("chunk_size", "chunk_overlap", "tokenizer"):
        if manifest["build_settings"][key] != dense["build_settings"][key]:
            raise ValueError(f"Incompatible BM25 and dense indexes: {key}")
    return open_bm25_database(root / "passages.sqlite3")


def open_bm25_database(path):
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False)


def build_index(path, documents, chunk_size, chunk_overlap):
    from components.retrieval.passages import TOKENIZER, split_documents

    chunks = split_documents(documents, chunk_size, chunk_overlap)
    save_passages(path, chunks)
    return dict(tokenizer=TOKENIZER, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def search(path, question, top_k, *, include_chunk_index=False):
    with closing(open_bm25_database(path)) as db:
        rows = search_passages(db, question, top_k)
    matches = [
        {"doc_id": doc_id, "title": title, "text": text, "score": score}
        for _, doc_id, title, text, score in rows
    ]
    if include_chunk_index:
        for (row, *_), match in zip(rows, matches, strict=True):
            match["chunk_index"] = row
    return matches


def ordered_passages(path):
    with closing(open_bm25_database(path)) as db:
        for expected, (row, doc_id, title, text) in enumerate(db.execute(
            "SELECT rowid - 1, doc_id, title, text FROM passages ORDER BY rowid"
        )):
            if row != expected:
                raise ValueError(f"BM25 chunk rows are not contiguous at row {expected}")
            yield {"doc_id": doc_id, "title": title, "text": text}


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
