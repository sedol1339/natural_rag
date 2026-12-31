"""Split documents into token windows and format passages for embedding."""

TOKENIZER = "cl100k_base"


def split_documents(documents, chunk_size, chunk_overlap):
    return [chunk for chunk, _, _ in iter_document_passages(documents, chunk_size, chunk_overlap)]


def iter_document_passages(documents, chunk_size, chunk_overlap):
    """Yield each legacy chunk and its half-open character interval in the source."""
    import tiktoken

    tokenizer = tiktoken.get_encoding(TOKENIZER)
    for doc in documents:
        source = doc["text"]
        text = source.lstrip()
        leading = len(source) - len(text)
        text = text.rstrip()
        tokens = tokenizer.encode_ordinary(text)
        _, offsets = tokenizer.decode_with_offsets(tokens)
        offsets.append(len(text))
        for start in range(0, len(tokens), chunk_size - chunk_overlap):
            end = min(start + chunk_size, len(tokens))
            window = text[offsets[start]:offsets[end]]
            fragment = window.lstrip()
            left = leading + offsets[start] + len(window) - len(fragment)
            fragment = fragment.rstrip()
            if fragment:
                yield {"doc_id": doc["id"], "title": doc["title"], "text": fragment}, left, left + len(fragment)
            if end == len(tokens):
                break


def passage_text(chunk):
    title = chunk["title"]
    return f"{title}\n\n{chunk['text']}" if title else chunk["text"]
