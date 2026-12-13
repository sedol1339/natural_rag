"""Index a dataset, run inference, or evaluate saved Natural RAG answers."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
from typing import Any

from natural_rag_evals.engine_api import EngineAPIError, EngineClient
from natural_rag_evals.evaluation.judge_answers import add_evaluation_arguments, evaluate
from natural_rag_evals.run_layout import resolve_run_dirs, sanitize_model_name


def canonical_json(value: Any) -> str:
    # The corpus digest uses the same canonical JSON as the engine manifest.
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value: Any) -> str:
    return sha256(canonical_json(value).encode("utf-8")).hexdigest()


def validate_public_params(value: Any) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            name = re.sub(r"[^a-z0-9]", "", key.casefold())
            if name in {"key", "token", "authorization", "credential"} or name.endswith((
                "apikey", "apitoken", "privatekey", "accesstoken", "refreshtoken",
                "authtoken", "password", "secret", "credentials",
            )):
                raise ValueError(f"Configure credential {key!r} when starting the engine")
            validate_public_params(child)
    elif isinstance(value, list):
        for child in value:
            validate_public_params(child)


def parse_params(raw: str) -> dict[str, Any]:
    try:
        params = json.loads(raw)
        if not isinstance(params, dict):
            raise ValueError("--params must be a JSON object")
        canonical_json(params)
        validate_public_params(params)
    except (ValueError, RecursionError) as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return params


def parse_limit(raw: str) -> int | None:
    limit = int(raw)
    if limit < 0:
        raise argparse.ArgumentTypeError("limit must be zero or positive")
    return limit or None


def atomic_write(path: Path, text: str) -> None:
    with NamedTemporaryFile(dir=path.parent, encoding="utf-8", mode="w", delete=False) as file:
        staging = Path(file.name)
        try:
            file.write(text)
            file.close()
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)


@contextmanager
def lock_run(base_dir: Path):
    base_dir.mkdir(parents=True, exist_ok=True)
    with (base_dir / ".infer.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(f"Cannot lock run directory {base_dir}: {exc}") from exc
        yield


def prepare_run(answers_dir: Path, manifest_path: Path, manifest: dict[str, Any]) -> None:
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(existing, dict):
            raise ValueError(f"Invalid run manifest at {manifest_path}")
        changed = [
            key for key in manifest
            if key not in existing or canonical_json(existing[key]) != canonical_json(manifest[key])
        ]
        if changed:
            raise ValueError(f"Run settings changed ({', '.join(changed)}). Use a new --output-dir.")
    else:
        if answers_dir.exists() and any(answers_dir.iterdir()):
            raise ValueError(f"Answers exist without a run manifest at {manifest_path}. Use a new --output-dir.")
        atomic_write(manifest_path, json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    answers_dir.mkdir(exist_ok=True)


def save_answer(answers_dir: Path, index: int, result: dict[str, Any]) -> None:
    context = result.get("context")
    if isinstance(context, list):
        context = {"context": context}
    context_path = answers_dir / f"{index}.context.json"
    debug = result.get("debug")
    if "debug" in result and not isinstance(debug, dict):
        raise EngineAPIError("invalid answer debug: expected an object")
    debug_json = canonical_json(debug) + "\n" if debug is not None else None
    if context is not None:
        if not isinstance(context, dict) or not isinstance(context.get("context"), list):
            raise EngineAPIError("invalid answer context: expected a list of context fragments")
        atomic_write(context_path, json.dumps(context, ensure_ascii=False, allow_nan=False) + "\n")
    else:
        context_path.unlink(missing_ok=True)
    debug_path = answers_dir / f"{index}.debug.json"
    if debug_json is None:
        debug_path.unlink(missing_ok=True)
    else:
        atomic_write(debug_path, debug_json)
    # Publish the answer last so it also marks completed sidecar writes.
    atomic_write(answers_dir / f"{index}.txt", result["answer"])


def run_http_command(args: argparse.Namespace) -> None:
    from natural_rag.dataset import RAGDataset

    dataset = RAGDataset.load_from_dir(args.dataset_path)
    documents = [
        doc.model_dump(mode="json", include={"id", "title", "text", "metadata"})
        for doc in list(dataset.documents.values())[:args.limit_docs]
    ]
    if not documents:
        raise ValueError("The corpus contains no documents")
    for doc in documents:
        if not doc["text"] or not doc["text"].strip():
            raise ValueError(f"Document {doc['id']!r} has no text")

    client = EngineClient(args.url, index_timeout=args.index_timeout)
    health = client.wait_for_health(startup_timeout=args.startup_timeout)
    if args.command == "index":
        print(json.dumps(client.build(documents, args.params)))
        return

    if health["state"] != "ready":
        raise ValueError("The engine index is empty. Run index first.")
    corpus_fingerprint = fingerprint(documents)
    if health["corpus_fingerprint"] != corpus_fingerprint:
        raise ValueError("The engine corpus fingerprint differs from the selected dataset documents")

    index_id = health["index_id"]
    validate_public_params(health["params"])
    manifest = {
        "engine": health["engine"],
        "engine_version": health["engine_version"],
        "index_id": index_id,
        "index_params": health["params"],
        "params": args.params,
        "corpus_fingerprint": corpus_fingerprint,
        "dataset_fingerprint": fingerprint({
            "corpus_fingerprint": corpus_fingerprint,
            "questions": [question.model_dump(mode="json") for question in dataset.questions],
        }),
        "limit_questions": args.limit_questions,
    }

    document_ids = {doc["id"] for doc in documents}
    # Keep the original question index so offline evaluation can use the full dataset.
    questions = [
        (i, question) for i, question in enumerate(dataset.questions)
        if all(source.doc_id in document_ids for source in question.relevant or ())
    ][:args.limit_questions]
    if not questions:
        raise ValueError("No questions match the selected documents")

    question_params = {}
    if args.question_params is not None:
        question_params = json.loads(args.question_params.read_text(encoding="utf-8"))
        if (not isinstance(question_params, dict)
                or any(not isinstance(value, dict) for value in question_params.values())
                or question_params.keys() - {str(i) for i in range(len(dataset.questions))}):
            raise ValueError("--question-params must map original question indices to parameter objects")
        validate_public_params(question_params)
    manifest["question_params_fingerprint"] = fingerprint(question_params)

    _, answers_dir, base_dir = resolve_run_dirs(args.output_dir, args.dataset_path, args.index_model)
    generated = 0
    with lock_run(base_dir):
        prepare_run(answers_dir, base_dir / "run.json", manifest)
        for i, question in questions:
            if (answers_dir / f"{i}.txt").is_file():
                continue
            try:
                params = args.params | question_params.get(str(i), {})
                save_answer(answers_dir, i, client.answer(index_id, question.text, params))
            except (EngineAPIError, OSError, ValueError) as exc:
                raise ValueError(f"Question {i}: {exc}") from exc
            generated += 1
    print(f"{generated} new answers, {len(questions) - generated} existing")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m natural_rag_evals", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, help_text in (
        ("index", "Build an index on the engine server"),
        ("infer", "Generate or resume answers for a dataset"),
    ):
        subcommand = commands.add_parser(command, help=help_text)
        subcommand.add_argument("--dataset-path", type=Path, required=True)
        subcommand.add_argument("--output-dir", type=Path, required=command == "infer",
                                help="Local output directory for answers")
        subcommand.add_argument("--index-model", help="Builder model label in the local output path")
        subcommand.add_argument("--url", required=True)
        subcommand.add_argument("--limit-docs", type=parse_limit, help="Use the first N documents")
        params = subcommand.add_mutually_exclusive_group()
        params.add_argument("--params", type=parse_params, default="{}",
                            help="Operation parameters as a JSON object")
        params.add_argument("--params-file", type=Path, help="Read operation parameters from a JSON file")
        subcommand.add_argument("--startup-timeout", type=float, default=30)
        if command == "infer":
            subcommand.add_argument("--limit-questions", type=parse_limit)
            subcommand.add_argument("--question-params", type=Path,
                                    help="JSON object of parameter overrides by original question index")
            subcommand.set_defaults(index_timeout=600)
        else:
            subcommand.add_argument("--index-timeout", type=float, default=600)
    evaluation = commands.add_parser("evaluate", help="Score local answers against a dataset")
    add_evaluation_arguments(evaluation, judge_default=False)
    args = parser.parse_args(argv)
    if args.index_model and sanitize_model_name(args.index_model) in {"", ".", ".."}:
        parser.error("--index-model must form a valid directory label")
    try:
        if args.command == "evaluate":
            return evaluate(args)
        if args.params_file is not None:
            args.params = parse_params(args.params_file.read_text(encoding="utf-8"))
        run_http_command(args)
    except (argparse.ArgumentTypeError, EngineAPIError, ImportError, OSError, ValueError) as exc:
        print(f"{args.command}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
