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
        "information_extraction/openie_openai.py": [
            ("import json\n", "import ast\nimport json\n"),
            ('return eval(match.group())["named_entities"]',
             'return ast.literal_eval(match.group())["named_entities"]'),
            ('return eval(match.group())["triples"]',
             'return ast.literal_eval(match.group())["triples"]'),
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
