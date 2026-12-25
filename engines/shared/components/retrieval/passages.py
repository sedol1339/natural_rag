"""Split documents into token windows and format passages for embedding."""

TOKENIZER = "cl100k_base"


def split_documents(documents, chunk_size, chunk_overlap):
    import tiktoken

    tokenizer = tiktoken.get_encoding(TOKENIZER)
    chunks = []
    for doc in documents:
        text = doc["text"].strip()
        tokens = tokenizer.encode_ordinary(text)
        _, offsets = tokenizer.decode_with_offsets(tokens)
        offsets.append(len(text))
        for start in range(0, len(tokens), chunk_size - chunk_overlap):
            end = min(start + chunk_size, len(tokens))
            fragment = text[offsets[start]:offsets[end]].strip()
            if fragment:
                chunks.append({"doc_id": doc["id"], "title": doc["title"], "text": fragment})
            if end == len(tokens):
                break
    return chunks


def passage_text(chunk):
    title = chunk["title"]
    return f"{title}\n\n{chunk['text']}" if title else chunk["text"]
