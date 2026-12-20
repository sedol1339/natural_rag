"""Prepare upstream HippoRAG 2.0.0a3 for the online HTTP server."""

from importlib.metadata import distribution


def main() -> None:
    engine = distribution("hipporag")
    if engine.version != "2.0.0a3":
        raise ValueError(f"unsupported HippoRAG version: {engine.version}")

    offline_class = "from .information_extraction.openie_vllm_offline import VLLMOfflineOpenIE"
    offline_branch = "        elif self.global_config.openie_mode == 'offline':\n"
    gritlm_class = "from .GritLM import GritLMEmbeddingModel"
    gritlm_branch = '    if "GritLM" in embedding_model_name:\n'
    ner_result = 'return ast.literal_eval(match.group())["named_entities"]'
    ner_array_fallback = '''if match is None:
        # Some models return the entity array directly, optionally fenced.
        response = real_response.strip()
        fenced = re.fullmatch(r"```(?:json)?\\s*(.*?)\\s*```", response, re.DOTALL)
        entities = json.loads(fenced.group(1) if fenced else response)
        if not isinstance(entities, list) or not all(isinstance(item, str) for item in entities):
            raise ValueError("expected a JSON array of named entities")
        return entities
    ''' + ner_result

    # Load optional vLLM and GritLM only in their respective execution paths.
    # OpenIE responses and stored facts are data, so parse literals without eval.
    edits = {
        "HippoRAG.py": [
            (offline_class + "\n", ""),
            (offline_branch, offline_branch + f"            {offline_class}\n"),
            ("import json\n", "import ast\nimport json\n"),
            ("[eval(fact_row_dict", "[ast.literal_eval(fact_row_dict"),
        ],
        "embedding_model/__init__.py": [
            (gritlm_class + "\n", ""),
            (gritlm_branch, gritlm_branch + f"        {gritlm_class}\n"),
        ],
        "utils/config_utils.py": [
            ("    embedding_batch_size: int = field(\n",
             "    embedding_extra_body: Optional[dict] = None\n"
             "    embedding_batch_size: int = field(\n"),
        ],
        "embedding_model/OpenAI.py": [
            ("self.client.embeddings.create(input=texts, model=self.embedding_model_name)",
             "self.client.embeddings.create(\n"
             "            input=texts, model=self.embedding_model_name,\n"
             "            extra_body=self.global_config.embedding_extra_body,\n"
             "        )"),
            ("                except:\n                    import ipdb; ipdb.set_trace()\n",
             "                except Exception:\n                    pbar.close()\n                    raise\n"),
        ],
        "information_extraction/openie_openai.py": [
            ("import json\n", "import ast\nimport json\n"),
            ('return eval(match.group())["named_entities"]', ner_result),
            (ner_result, ner_array_fallback),
            ('return eval(match.group())["triples"]',
             'return ast.literal_eval(match.group())["triples"]'),
        ],
        # Route every LLM request through the shared proxy cache and recorder.
        # Preserve the three-value result expected by HippoRAG's callers.
        "llm/openai_gpt.py": [
            ("    @cache_response\n", ""),
            ("    ) -> Tuple[List[TextChatMessage], dict]:\n", "    ) -> Tuple[str, dict, bool]:\n"),
            ("        return response_message, metadata\n", "        return response_message, metadata, False\n"),
        ],
        "rerank.py": [(".index(eval(closest_matched_fact))", ".index(ast.literal_eval(closest_matched_fact))")],
    }
    for relative_path, replacements in edits.items():
        path = engine.locate_file(f"hipporag/{relative_path}")
        original = path.read_text(encoding="utf-8")
        source = original
        for old, new in replacements:
            if new and new in source:
                continue
            if not new and old not in source.splitlines(keepends=True):
                continue
            if source.count(old) != 1:
                raise ValueError(f"unexpected upstream source in {relative_path}: {old!r}")
            source = source.replace(old, new, 1)
        if source != original:
            # uv can hard-link installed files to its shared wheel cache.
            replacement = path.with_suffix(".py.tmp")
            replacement.write_text(source, encoding="utf-8")
            replacement.replace(path)


if __name__ == "__main__":
    main()
