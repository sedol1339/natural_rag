"""Index a dataset, run inference, or evaluate saved Natural RAG answers."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

from natural_rag.cli_arguments import add_answers_argument, add_dataset_arguments
from natural_rag.serve_models.client import logged_first_token, recording, set_directory
from natural_rag.rest_api_rag.client import EngineAPIError, EngineClient, EngineHTTPError
from natural_rag.index_sources import owners, owner_path, manifest_path
from natural_rag.rest_api_rag.protocol import canonical_json, fingerprint
from natural_rag.judge_answers import add_evaluation_arguments, evaluate
from natural_rag.utils import atomic_write, lock_output


def valid_first_token(stamp: Any, timing: dict, ready: str | None) -> bool:
    if not isinstance(stamp, str) or not stamp.endswith("+00:00"):
        return False
    try:
        first = datetime.fromisoformat(stamp)
        return (datetime.fromisoformat(timing["started_at"]) <= first
                <= datetime.fromisoformat(timing["finished_at"])
                and (ready is None or first <= datetime.fromisoformat(ready)))
    except (ValueError, TypeError):
        return False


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


def invalidate_changed_references(answers_dir: Path, inputs: dict[int, dict]) -> None:
    """Preserve judge results on identical reruns of the reference baseline."""
    if answers_dir.name != "answers":
        return
    evals = answers_dir.parent / "evals"
    if evals.is_symlink() or not evals.is_dir():
        return
    for i, fields in inputs.items():
        path = answers_dir / f"{i}.json"
        if path.is_file() and json.loads(path.read_bytes()).get("answer") == fields["reference_answer"]:
            continue
        (evals / ".done").unlink(missing_ok=True)
        for folder in evals.iterdir():
            if not folder.is_symlink() and folder.is_dir():
                (folder / ".done").unlink(missing_ok=True)
        break


def prepare_run(answers_dir: Path, manifest: dict[str, Any]) -> None:
    (answers_dir / ".done").unlink(missing_ok=True)
    atomic_write(answers_dir / "run.json", json.dumps(manifest, indent=2, allow_nan=False) + "\n")


@contextmanager
def record_request(log_path: Path, operation: str, *, timing_path: Path | None = None):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    server_log = os.environ.get("NATURAL_RAG_SERVER_LOG")
    # Keep the open file and its byte offset for this request only.
    with open(server_log, "rb") if server_log else nullcontext() as source:
        offset = source.seek(0, os.SEEK_END) if source else 0
        timing = {"started_at": datetime.now(timezone.utc).isoformat()}
        outcome = "ok"
        detail = ""
        try:
            yield timing
        except BaseException as exc:
            outcome = "error"
            detail = f" ({type(exc).__name__}: {exc})"
            raise
        finally:
            timing["finished_at"] = datetime.now(timezone.utc).isoformat()
            if source:
                end = source.seek(0, os.SEEK_END)
                source.seek(offset)
                output = source.read(end - offset).decode("utf-8", errors="replace")
            else:
                output = ""
            log = f"{timing['started_at']} {operation} started\n"
            if output:
                log += output if output.endswith("\n") else output + "\n"
            log += f"{timing['finished_at']} {operation} {outcome}{detail}\n"
            atomic_write(log_path, log)
            if timing_path is not None:
                metadata = {**timing, "status": outcome}
                atomic_write(timing_path, json.dumps(metadata, indent=2) + "\n")


def run_http_command(args: argparse.Namespace) -> None:
    from natural_rag.datasets.dataset import RAGDataset

    client = EngineClient(args.url, index_timeout=args.index_timeout, answer_timeout=args.answer_timeout)
    health = client.wait_for_health(startup_timeout=args.startup_timeout)
    dataset = RAGDataset.load_from_dir(
        args.dataset_path, preserve_newlines=health.get("accepts_text_path", False),
        include_agent_description=args.include_agent_description,
    )
    documents = [
        doc.model_dump(mode="json", include={"id", "title", "text", "metadata"})
        for doc in list(dataset.documents.values())[:args.limit_docs]
    ]
    if not documents:
        raise ValueError("The corpus contains no documents")
    for doc in documents:
        if not doc["text"] or not doc["text"].strip():
            raise ValueError(f"Document {doc['id']!r} has no text")

    if health.get("accepts_text_path"):
        for doc in documents:
            path = dataset.documents[doc["id"]].text_path
            if path is not None:
                if "text_path" in doc["metadata"] and doc["metadata"]["text_path"] != path:
                    raise ValueError(f"Conflicting metadata.text_path for {doc['id']}")
                doc["metadata"]["text_path"] = path
    if args.command == "index":
        if args.run_dir is not None and ((args.run_dir / "index").is_symlink() or owners(args.run_dir)):
            raise ValueError("Cannot rebuild a shared index. Run infer directly.")
        with recording("index"):
            set_directory("index/raw")
            run_dir = args.run_dir
            artifacts = record_request(
                run_dir / "index.log", "index", timing_path=run_dir / "index_timing.json",
            ) if run_dir is not None else nullcontext()
            with artifacts:
                result = client.build(documents, args.params, agent_description=dataset.agent_description)
            print(json.dumps(result))
        return

    if health["state"] != "ready":
        raise ValueError("The engine index is empty. Run index first.")
    answer_field = "context" if args.answer_input == "documents" else args.answer_input
    if answer_field != health.get("answer_input"):
        raise ValueError("--answer-input must match the engine answer_input")
    corpus_fingerprint = fingerprint(documents)

    index_id = health["index_id"]
    run = args.answers_dir.parent
    names = owners(run)
    sources = [owner_path(run, name) for name in names]
    if not sources and (run / "index").is_symlink():
        sources = [run]
        names = [run.name]
    if sources:
        ids = {}
        manifests = {source: json.loads(manifest_path(source).read_bytes()) for source in sources}
        primary = next((data for data in manifests.values() if data["index_id"] == index_id), None)
        if (not primary or primary["corpus_fingerprint"] != corpus_fingerprint
                or health["corpus_fingerprint"] != corpus_fingerprint):
            raise ValueError("Shared index does not match the engine or dataset")
        retrieval = primary.get("retrieval_fingerprint", corpus_fingerprint)
        for name, source in zip(names, sources, strict=True):
            data = manifests[source]
            if data.get("retrieval_fingerprint", data["corpus_fingerprint"]) != retrieval:
                raise ValueError(f"Shared index {source} does not match the dataset")
            ids[name] = data["index_id"]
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
    selected = getattr(args, "question_indices", None)
    if selected is not None:
        if len(set(selected)) != len(selected) or any(i < 0 or i >= len(dataset.questions) for i in selected):
            raise ValueError("Invalid or duplicate question indices")
    # Keep the original question index so offline evaluation can use the full dataset.
    questions = [
        (i, question) for i, question in enumerate(dataset.questions)
        if (selected is None or i in selected)
        and all(source.doc_id in document_ids for source in question.relevant or ())
    ][:args.limit_questions]
    if selected is not None and {i for i, _ in questions} != set(selected):
        raise ValueError("Some selected questions do not match the selected documents")
    if not questions:
        raise ValueError("No questions match the selected documents")

    inputs = {}
    if args.answer_input:
        from natural_rag.datasets.context import relevant_context

        manifest["answer_input"] = args.answer_input
        for i, question in questions:
            if answer_field == "context":
                try:
                    inputs[i] = {"context": relevant_context(
                        question, dataset.documents, full_documents=args.answer_input == "documents",
                    )}
                except ValueError as exc:
                    raise ValueError(f"Question {i}: {exc}") from exc
            else:
                answer = next((ref for ref in question.reference_answers if ref.strip()), None)
                if answer is not None:
                    inputs[i] = {"reference_answer": answer}
                elif question.eval_rules and question.eval_rules.rubrics:
                    raise ValueError(f"Question {i} has rubrics but no reference answer")
        questions = [(i, q) for i, q in questions if i in inputs]

    question_params = {}
    if args.question_params is not None:
        question_params = json.loads(args.question_params.read_text(encoding="utf-8"))
        if (not isinstance(question_params, dict)
                or any(not isinstance(value, dict) for value in question_params.values())
                or question_params.keys() - {str(i) for i in range(len(dataset.questions))}):
            raise ValueError("--question-params must map original question indices to parameter objects")
        validate_public_params(question_params)
    if sources:
        manifest["index_sources"] = ids
    if selected is not None:
        manifest["question_indices"] = selected
    manifest["question_params_fingerprint"] = fingerprint(question_params)
    if args.continue_on_answer_error:
        manifest["continue_on_answer_error"] = True

    answers_dir = args.answers_dir
    target = answers_dir.resolve()
    dataset_path = args.dataset_path.resolve()
    if (answers_dir.is_symlink() or Path.cwd().is_relative_to(target)
            or dataset_path.is_relative_to(target) or target.is_relative_to(dataset_path)):
        raise ValueError("--answers-dir must be a dedicated output directory")
    answers_dir.mkdir(parents=True, exist_ok=True)
    failed_questions = 0
    with lock_output(answers_dir / ".infer.lock"):
        with recording("infer"):
            if args.answer_input == "reference_answer":
                invalidate_changed_references(answers_dir, inputs)
            prepare_run(answers_dir, manifest)
            for i, question in questions:
                try:
                    params = args.params | question_params.get(str(i), {})
                    set_directory(f"infer/{i}/raw")
                    try:
                        with record_request(answers_dir / str(i) / "infer.log", f"infer question {i}") as timing:
                            result = client.answer(index_id, question.text, params, **inputs.get(i, {}))
                    except EngineHTTPError as exc:
                        if not args.continue_on_answer_error or not 500 <= exc.status < 600:
                            raise
                        print(f"infer: Question {i}: {exc}; continuing with an empty answer", file=sys.stderr, flush=True)
                        result = {"answer": "", "extra": {"answer_error": {"status": exc.status, "message": str(exc)}}}
                        failed_questions += 1
                    ready = result.get("answer_ready_at")
                    first = logged_first_token(i, result["answer"])
                    if not valid_first_token(first, timing, ready):
                        first = None
                    record = {
                        "answer": result["answer"],
                        "extra": result.get("extra"),
                        **timing,
                        "answer_ready_at": ready,
                        "first_token_at": first,
                    }
                    atomic_write(
                        answers_dir / f"{i}.json",
                        json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n",
                    )
                except (EngineAPIError, OSError, ValueError) as exc:
                    raise ValueError(f"Question {i}: {exc}") from exc
        (answers_dir / ".done").touch(exist_ok=False)
    print(f"{len(questions)} answers")
    if failed_questions:
        print(f"{failed_questions} questions failed with an engine error")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m natural_rag", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, help_text in (
        ("index", "Build an index on the engine server"),
        ("infer", "Write answers for selected questions in a dataset"),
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
            subcommand.add_argument("--answer-input", choices=("context", "documents", "reference_answer"),
                                    help="Send relevant spans, full relevant documents or the first non-empty reference answer")
            subcommand.add_argument("--answer-timeout", type=float, help="HTTP timeout per answer in seconds")
            subcommand.add_argument("--continue-on-answer-error", action="store_true",
                                    help="Save an empty answer on per-question HTTP 5xx errors and continue")
            selection = subcommand.add_mutually_exclusive_group()
            selection.add_argument("--limit-questions", type=parse_limit)
            selection.add_argument("--question-indices", nargs="+", type=int,
                                   help="Original zero-based question indices (use a separate output directory)")
            subcommand.add_argument("--question-params", type=Path,
                                    help="JSON object of parameter overrides by original question index")
            subcommand.set_defaults(index_timeout=600)
        else:
            subcommand.add_argument("--run-dir", type=Path, help="Write index.log and index_timing.json here")
            subcommand.add_argument(
                "--index-timeout", type=float, default=600,
                help="HTTP index timeout in seconds; 0 disables it (default: %(default)s)",
            )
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
