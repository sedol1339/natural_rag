"""Prepare the fixed MuSiQue-Ans transfer slice and score numbered answer artifacts."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean
import string

from natural_rag.datasets.benchmarks import get_benchmark
from natural_rag.datasets.data import Document, Question, SourceLoc
from natural_rag.datasets.dataset import RAGDataset
from natural_rag.load_results import load_answer
from natural_rag.rest_api_rag.protocol import fingerprint, serialize_corpus


NAME = "musique_ans"
HOPS = (2, 3, 4)
PER_HOP = 30
AGENT_DESCRIPTION = (
    "Answer the question using the English Wikipedia paragraphs in the corpus. "
    "Return the shortest answer that fully answers the question."
)
PUNCTUATION = str.maketrans("", "", string.punctuation)
ARTICLES = re.compile(r"\b(a|an|the)\b")


def paragraph_id(title: str, text: str) -> str:
    identity = json.dumps([title, text], ensure_ascii=False).encode()
    return "p-" + sha256(identity).hexdigest()


def prepare(source: Path, destination: Path) -> None:
    rows_by_hop = {hop: {} for hop in HOPS}
    documents = {}
    with source.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            qid = row["id"]
            match = re.fullmatch(r"([234])hop[1-4]?__\S+", qid)
            if not match or row["answerable"] is not True:
                raise ValueError(f"Expected an answerable 2–4 hop MuSiQue-Ans row, got {qid!r}")
            group = rows_by_hop[int(match[1])]
            if qid in group:
                raise ValueError(f"Duplicate question ID {qid}")
            group[qid] = row
            for paragraph in row["paragraphs"]:
                title, text = paragraph["title"], paragraph["paragraph_text"]
                doc_id = paragraph_id(title, text)
                documents.setdefault(doc_id, Document(id=doc_id, title=title, text=text))

    questions = []
    for hop, group in rows_by_hop.items():
        if len(group) < PER_HOP:
            raise ValueError(f"Need {PER_HOP} distinct {hop}-hop questions")
        for qid in sorted(group, key=lambda qid: sha256(qid.encode()).digest())[:PER_HOP]:
            row = group[qid]
            supporting = {}
            for paragraph in row["paragraphs"]:
                if paragraph["is_supporting"]:
                    doc_id = paragraph_id(paragraph["title"], paragraph["paragraph_text"])
                    supporting[doc_id] = SourceLoc(doc_id=doc_id)
            if not supporting:
                raise ValueError(f"Missing supporting paragraphs for {qid}")
            questions.append(Question(
                text=row["question"], reference_answers=[row["answer"], *row["answer_aliases"]],
                relevant=list(supporting.values()), metadata={"musique_id": qid, "hops": hop},
            ))

    dataset = RAGDataset(
        documents=dict(sorted(documents.items())), questions=questions, agent_description=AGENT_DESCRIPTION,
    )
    destination.mkdir(parents=True, exist_ok=False)
    dataset.dump_to_dir(destination)
    print(f"Prepared {len(questions)} questions and {len(documents)} paragraphs in {destination}")


def normalize_answer(text: str) -> list[str]:
    # Match the MuSiQue v1.0 answer metric (SQuAD normalization).
    return ARTICLES.sub(" ", text.lower().translate(PUNCTUATION)).split()


def answer_scores(answer: str, references: list[str]) -> tuple[float, float]:
    predicted = normalize_answer(answer)
    predicted_counts = Counter(predicted)
    gold = [normalize_answer(reference) for reference in references]
    exact = float(any(predicted == reference for reference in gold))
    f1 = max(
        2 * sum((predicted_counts & Counter(reference)).values()) / (len(predicted) + len(reference))
        if predicted and reference else float(predicted == reference)
        for reference in gold
    )
    return exact, f1


def require_matching_answers(dataset_path: Path, *archives: Path) -> RAGDataset:
    manifests = {}
    for answers in archives:
        if not (answers / ".done").is_file():
            raise ValueError(f"Incomplete answer directory {answers}")
        manifests[answers] = json.loads((answers / "run.json").read_bytes())

    # CLI engines can include relative text paths and preserve newlines in the API corpus.
    dataset = RAGDataset.load_from_dir(dataset_path)
    corpora = {fingerprint(serialize_corpus(dataset.documents))}
    if any(manifest["corpus_fingerprint"] not in corpora for manifest in manifests.values()):
        with_paths = RAGDataset.load_from_dir(dataset_path, preserve_newlines=True)
        corpora.add(fingerprint(serialize_corpus(with_paths.documents, include_text_paths=True)))

    questions = [question.model_dump(mode="json") for question in dataset.questions]
    indices = set(range(len(questions)))
    for answers, manifest in manifests.items():
        if manifest["corpus_fingerprint"] not in corpora:
            raise ValueError(f"Answers in {answers} do not match the dataset corpus")
        expected = fingerprint({"corpus_fingerprint": manifest["corpus_fingerprint"], "questions": questions})
        if manifest["dataset_fingerprint"] != expected:
            raise ValueError(f"Answers in {answers} do not match the dataset question order and annotations")
        selected = manifest.get("question_indices")
        if ((selected is not None and (len(selected) != len(indices) or set(selected) != indices))
                or (manifest.get("limit_questions") is not None and manifest["limit_questions"] < len(indices))):
            raise ValueError(f"Answers in {answers} do not cover the full slice")
    return dataset


def score(dataset_path: Path, answers_dir: Path, retrieved_docs_path: Path | None) -> dict:
    dataset = require_matching_answers(dataset_path, answers_dir)
    em, f1, recall, complete = [], [], [], []
    retrieved = None
    if retrieved_docs_path is not None:
        retrieved = json.loads(retrieved_docs_path.read_text(encoding="utf-8"))
        expected = {question.metadata["musique_id"] for question in dataset.questions}
        if not isinstance(retrieved, dict) or retrieved.keys() != expected:
            raise ValueError("Retrieved document artifact must contain exactly the slice's source question IDs")
    for index, question in enumerate(dataset.questions):
        answer = load_answer(answers_dir, index)
        if answer is None:
            raise ValueError(f"Missing answer {index} for {question.metadata['musique_id']}")
        exact, token_f1 = answer_scores(answer.answer, question.reference_answers)
        em.append(exact)
        f1.append(token_f1)
        if retrieved is not None:
            qid = question.metadata["musique_id"]
            seen = retrieved[qid]
            if not isinstance(seen, list) or any(not isinstance(doc_id, str) or doc_id not in dataset.documents
                                                for doc_id in seen):
                raise ValueError(f"Unknown or invalid retrieved document IDs for {qid}")
            gold = {source.doc_id for source in question.relevant or []}
            recall.append(len(gold.intersection(seen)) / len(gold))
            complete.append(gold.issubset(seen))
    result = {"questions": len(em), "answer_em": mean(em), "answer_f1": mean(f1)}
    if retrieved is not None:
        result.update(support_recall=mean(recall), all_support_covered=mean(complete))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("source", type=Path, help="Official musique_ans_v1.0_dev.jsonl")
    prepare_parser.add_argument("--dataset-dir", type=Path, default=Path(get_benchmark(NAME).path))
    score_parser = commands.add_parser("score")
    score_parser.add_argument("answers_dir", type=Path)
    score_parser.add_argument("--dataset-dir", type=Path, default=Path(get_benchmark(NAME).path))
    score_parser.add_argument("--retrieved-docs", type=Path, help="JSON mapping source question IDs to supplied document IDs")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.source, args.dataset_dir)
    else:
        print(json.dumps(score(args.dataset_dir, args.answers_dir, args.retrieved_docs), indent=2))


if __name__ == "__main__":
    main()
