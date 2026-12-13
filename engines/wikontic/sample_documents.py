"""Select and describe the document set for each Wikontic sample."""

import random


def sample_id_for(question, index: int) -> str:
    return str(question.metadata.get("id") or index)


def select_sample_documents(dataset, per_sample_docs):
    """Keep the gold documents and fill the remaining slots with seeded distractors."""
    for index, question in enumerate(dataset.questions):
        sample_id = sample_id_for(question, index)
        selected = list(dict.fromkeys(source.doc_id for source in question.relevant or ()))
        if per_sample_docs > len(selected):
            gold = set(selected)
            pool = [doc_id for doc_id in dataset.documents if doc_id not in gold]
            count = min(per_sample_docs - len(selected), len(pool))
            selected.extend(random.Random(sample_id).sample(pool, count))
        yield sample_id, selected


def validate_samples(samples, document_ids):
    if not isinstance(samples, list) or not samples:
        raise ValueError("samples must be a non-empty array")
    known_docs = set(document_ids)
    sample_ids = set()
    for sample in samples:
        if not isinstance(sample, dict) or sample.keys() != {"sample_id", "document_ids"}:
            raise ValueError("each sample requires sample_id and document_ids")
        sample_id, ids = sample["sample_id"], sample["document_ids"]
        if not isinstance(sample_id, str) or not sample_id.strip() or sample_id in sample_ids:
            raise ValueError("sample_id must be a unique non-empty string")
        if (not isinstance(ids, list) or not ids
                or any(not isinstance(doc_id, str) or doc_id not in known_docs for doc_id in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError(f"sample {sample_id!r} requires unique known document IDs")
        sample_ids.add(sample_id)
    return sample_ids
