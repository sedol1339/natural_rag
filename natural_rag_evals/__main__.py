"""Index a dataset, run inference, or evaluate saved Natural RAG answers."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

from natural_rag_evals.cli_arguments import add_answers_argument, add_dataset_arguments
from natural_rag_evals.rest_api_rag.client import EngineAPIError, EngineClient
from natural_rag_evals.rest_api_rag.protocol import canonical_json, fingerprint
from natural_rag_evals.judge_answers import add_evaluation_arguments, evaluate
from natural_rag_evals.utils import atomic_write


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


@contextmanager
def lock_run(answers_dir: Path):
    answers_dir.mkdir(parents=True, exist_ok=True)
    with (answers_dir / ".infer.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(f"Cannot lock run directory {answers_dir}: {exc}") from exc
        yield


def prepare_run(answers_dir: Path, manifest: dict[str, Any]) -> None:
    manifest_path = answers_dir / "run.json"
    existing_path = manifest_path
    has_artifacts = any(path.name != ".infer.lock" for path in answers_dir.iterdir())
    if not manifest_path.exists() and has_artifacts and answers_dir.name == "answers":
        # Old runs stored their manifest one level above the answers.
        existing_path = answers_dir.parent / "run.json"

    if existing_path.exists():
        existing = json.loads(existing_path.read_text(encoding="utf-8"))
        if not isinstance(existing, dict):
            raise ValueError(f"Invalid run manifest at {existing_path}")
        changed = [
            key for key in manifest
            if key not in existing or canonical_json(existing[key]) != canonical_json(manifest[key])
        ]
        if changed:
            raise ValueError(f"Run settings changed ({', '.join(changed)}). Use a new --answers-dir.")
    elif has_artifacts:
        raise ValueError(f"Answers exist without a run manifest at {manifest_path}. Use a new --answers-dir.")

    if not manifest_path.exists():
        atomic_write(manifest_path, json.dumps(manifest, indent=2, allow_nan=False) + "\n")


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

    client = EngineClient(args.url, index_timeout=args.index_timeout, answer_timeout=args.answer_timeout)
    health = client.wait_for_health(startup_timeout=args.startup_timeout)
    if args.command == "index":
        print(json.dumps(client.build(
            documents, args.params, agent_description=dataset.agent_description,
        )))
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

    answers_dir = args.answers_dir
    generated = 0
    with lock_run(answers_dir):
        prepare_run(answers_dir, manifest)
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
        add_dataset_arguments(subcommand)
        subcommand.add_argument("--url", default="http://127.0.0.1:8080",
                                help="Engine base URL (default: %(default)s)")
        subcommand.add_argument("--limit-docs", type=parse_limit, help="Use the first N documents")
        params = subcommand.add_mutually_exclusive_group()
        params.add_argument("--params", type=parse_params, default="{}",
                            help="Operation parameters as a JSON object")
        params.add_argument("--params-file", type=Path, help="Read operation parameters from a JSON file")
        subcommand.add_argument("--startup-timeout", type=float, default=30)
        if command == "infer":
            add_answers_argument(subcommand)
            subcommand.add_argument("--answer-timeout", type=float, help="HTTP timeout per answer in seconds")
            subcommand.add_argument("--limit-questions", type=parse_limit)
            subcommand.add_argument("--question-params", type=Path,
                                    help="JSON object of parameter overrides by original question index")
            subcommand.set_defaults(index_timeout=600)
        else:
            subcommand.add_argument("--index-timeout", type=float, default=600)
            subcommand.set_defaults(answer_timeout=None)
    evaluation = commands.add_parser("evaluate", help="Score local answers against a dataset")
    add_evaluation_arguments(evaluation)
    args = parser.parse_args(argv)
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
