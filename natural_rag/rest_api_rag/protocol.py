"""Document serialization and validation and canonical JSON for the Natural RAG API."""

from __future__ import annotations

from hashlib import sha256
import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from natural_rag.datasets.data import Document


DOCUMENT_FIELDS = {"id", "title", "text", "metadata"}
DOCUMENT_FIELDS_ERROR = "each document requires id, title, text and metadata"


def canonical_json(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def json_bytes(value: Any) -> bytes:
    return canonical_json(value).encode("utf-8")


def fingerprint(value: Any) -> str:
    return sha256(json_bytes(value)).hexdigest()


def serialize_corpus(documents: dict[str, Document], *, limit: int | None = None,
                     include_text_paths: bool = False) -> list[dict[str, Any]]:
    corpus = [doc.model_dump(mode="json", include=DOCUMENT_FIELDS)
              for doc in list(documents.values())[:limit]]
    if not corpus:
        raise ValueError("The corpus contains no documents")
    for doc in corpus:
        if not doc["text"] or not doc["text"].strip():
            raise ValueError(f"Document {doc['id']!r} has no text")
    if include_text_paths:
        for doc in corpus:
            path = documents[doc["id"]].text_path
            if path is not None:
                if "text_path" in doc["metadata"] and doc["metadata"]["text_path"] != path:
                    raise ValueError(f"Conflicting metadata.text_path for {doc['id']}")
                doc["metadata"]["text_path"] = path
    return corpus


def validate_agent_description(value: object) -> str | None:
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ValueError("agent_description must be a non-empty string or null")
    return value


def validate_documents(
    documents: object, *, check_fields_first: bool = True
) -> list[dict[str, Any]]:
    """Validate API documents and return the original list for hashing or conversion."""
    if not isinstance(documents, list) or not documents:
        raise ValueError("documents must be a non-empty array")
    seen = set()
    for document in documents:
        if not isinstance(document, dict):
            raise ValueError(
                DOCUMENT_FIELDS_ERROR if check_fields_first else "each document must be an object"
            )
        fields_match = document.keys() == DOCUMENT_FIELDS
        if check_fields_first and not fields_match:
            raise ValueError(DOCUMENT_FIELDS_ERROR)
        doc_id = document.get("id")
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError("document id must be a non-empty string")
        if doc_id in seen:
            raise ValueError(f"duplicate document id: {doc_id}")
        text = document.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"document {doc_id} has no text")
        if not fields_match:
            raise ValueError(DOCUMENT_FIELDS_ERROR)
        if document["title"] is not None and not isinstance(document["title"], str):
            raise ValueError(f"document {doc_id} title must be a string or null")
        if not isinstance(document["metadata"], dict):
            raise ValueError(f"document {doc_id} metadata must be an object")
        seen.add(doc_id)
    return documents


def validate_answer_input(request: dict, expected: str | None) -> None:
    fields = request.keys() & {"context", "reference_answer"}
    if fields != ({expected} if expected else set()):
        raise ValueError(f"expected answer input: {expected or 'question only'}")
    if expected == "reference_answer":
        answer = request[expected]
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("reference_answer must be a non-empty string")
    if expected == "context":
        context = request[expected]
        if not isinstance(context, list) or any(
            not isinstance(item, dict) or item.keys() != {"doc_id", "text"}
            or any(not isinstance(value, str) or not value.strip() for value in item.values())
            for item in context
        ):
            raise ValueError("context must be an array of non-empty doc_id and text pairs")
