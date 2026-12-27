"""Review Astra suggestions locally with python -m prepare_dataset.bl_editor."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from textwrap import indent

from flask import Flask, abort, jsonify, request
import yaml

from natural_rag.dashboard.api import _matches, document_card
from natural_rag.datasets.data import Question
from natural_rag.utils import atomic_write, lock_output

DATA = Path("datasets/bl")
RESULTS = Path("generated/bl_analysis/relevant")
Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


class CheckedLoader(Loader):
    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep)
        if len(mapping) != len(node.value):
            raise ValueError(f"Повтор ключа в блоке со строки {node.start_mark.line + 1}")
        return mapping


def blocks(source):
    prefix, *samples = re.split(r"(?m)^(?=-\s)", source)
    if prefix or not samples:
        raise ValueError("Ожидается список вопросов с первого символа файла.")
    return samples


def revision(text):
    return sha256(text.encode()).hexdigest()


def suggest(block, suggestions):
    """Insert only missing lines, retaining the original YAML and its comments."""
    if not suggestions:
        return block
    root = yaml.compose(block, Loader=Loader).value[0]
    fields = {key.value: value for key, value in root.value}
    sources = yaml.load(block, Loader=Loader)[0].get("relevant") or []
    lines = block.splitlines()
    additions = {}
    new_sources = []
    for entry in suggestions:
        doc_id = entry["file"].removesuffix(".md")
        positions = [i for i, old in enumerate(sources) if old["doc_id"] == doc_id]
        existing = [loc for i in positions for loc in sources[i].get("loc", [])]
        missing = [loc for loc in entry["loc"] if loc not in existing]
        if not positions:
            new_sources.append({"doc_id": doc_id, "loc": missing})
        elif missing:
            pos = positions[-1]
            node = fields["relevant"].value[pos]
            line = min(node.end_mark.line, len(lines))
            part = indent(dump_list(missing), "    ")
            if not sources[pos].get("loc"):
                part = "    loc:\n" + part
            additions[line] = part
    if new_sources:
        if sources:
            line = fields["relevant"].end_mark.line
            prefix = ""
        else:
            line = next((key.start_mark.line for key, _ in root.value
                         if key.value == "text" and key.start_mark.line > 0), len(lines))
            prefix = "  relevant:\n"
        additions[line] = additions.get(line, "") + prefix + indent(dump_list(new_sources), "  ")
    for line in sorted(additions, reverse=True):
        lines[line:line] = additions[line].splitlines()
    return "\n".join(lines) + "\n"


def dump_list(items):
    return yaml.safe_dump(items, sort_keys=False, allow_unicode=True, width=88)


def validate(text, documents, single_line=False):
    parsed = yaml.load(text, Loader=CheckedLoader)
    if not isinstance(parsed, list) or len(parsed) != 1 or not text.startswith("- "):
        raise ValueError("Ожидается один вопрос в виде YAML-списка с префиксом «- ».")
    question = Question.model_validate(parsed[0])
    if single_line:
        root = yaml.compose(text, Loader=Loader).value[0]
        for key, sources in root.value:
            if key.value != "relevant" or not isinstance(sources, yaml.SequenceNode):
                continue
            for source in sources.value:
                for field, locations in source.value:
                    if field.value == "loc" and isinstance(locations, yaml.SequenceNode):
                        for node in locations.value:
                            # Double-quoted YAML folds physical wraps to spaces.
                            if node.start_mark.line != node.end_mark.line and getattr(node, "style", None) != '"':
                                raise ValueError(f"Запишите loc в одну строку (строка {node.start_mark.line + 1}).")
    if not question.text.strip():
        raise ValueError("Поле text не может быть пустым.")
    for source in question.relevant or []:
        if source.doc_id not in documents:
            raise ValueError(f"Неизвестный doc_id: {source.doc_id}")
    return question


def missing_locations(question, data):
    errors = []
    for doc_id in dict.fromkeys(source.doc_id for source in question.relevant or []):
        path = data / "docs" / f"{doc_id}.md"
        if not path.is_file():
            errors.append(f"Нет файла {path.name}")
            continue
        card = document_card(doc_id, path.read_text(), question)
        for loc in card["missing"]:
            errors.append(f"{path.name} — фрагмент не найден: {loc!r}")
    return errors


def replace_yaml(path, raw, updated):
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        staging = Path(tmp.name)
        try:
            tmp.write(updated.encode())
            tmp.close()
            staging.chmod(path.stat().st_mode)
            if path.read_bytes() != raw:
                abort(409, "Файл изменился. Повторите сохранение.")
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)


def resolved_locations(question, data, strict=False):
    """Use the same offsets as the results dashboard, including across paragraphs."""
    rows = []
    for source in question.relevant or []:
        text = (data / "docs" / (source.doc_id + ".md")).read_text()
        for loc in source.loc or []:
            if strict and (not isinstance(loc, str) or re.search(r"[\r\n]|\\[rn]", loc)
                           or ("<...>" not in loc and loc not in text)):
                raise ValueError(f"{source.doc_id}.md — нужна точная цитата или начало <...> конец в одну строку: {loc!r}")
            matches = list(_matches(text, loc))
            if not matches:
                raise ValueError(f"{source.doc_id}.md — фрагмент не найден: {loc!r}")
            rows.append(dict(doc=source.doc_id, loc=loc, matches=[
                dict(line=text.count("\n", 0, a) + 1, text=text[a:b]) for a, b in matches
            ]))
    return rows


def create_app(data=DATA, results=RESULTS, spans=None):
    app = Flask(__name__, static_folder="editor")
    app.config.update(MAX_CONTENT_LENGTH=1024 * 1024, TRUSTED_HOSTS=["localhost", "127.0.0.1"])
    path = (spans or data) / "questions.yaml"
    if spans:
        originals = blocks((spans / "original.yaml").read_text())
        proposals = blocks((spans / "astra.yaml").read_text())
        if len(originals) != len(proposals) or len(proposals) != len(blocks(path.read_text())):
            raise ValueError("Разное число вопросов в файлах редактора.")
    documents = {doc["id"] for doc in yaml.load((data / "corpus_info.yaml").read_text(), Loader=Loader)}
    reviews = (spans or results) / "reviews"

    def read_json(file):
        return json.loads(file.read_bytes()) if file.is_file() else None

    def version(block):
        return revision("spans:" + block if spans else block)

    def review_path(index, block):
        return reviews / f"{index}-{revision(block)}.json"

    @app.errorhandler(409)
    def conflict(exc):
        return jsonify(error=exc.description), 409

    @app.get("/")
    def home():
        return app.send_static_file("index.html")

    @app.get("/api/questions")
    def questions():
        source = path.read_text()
        review = read_json(spans / "review.json") if spans else None
        ambiguous = {row["question"] for row in (review or {}).get("astra", [])}
        items = []
        for i, (sample, block) in enumerate(zip(yaml.load(source, Loader=Loader), blocks(source), strict=True)):
            report = read_json(results / "answers" / f"{i}.json")
            items.append(dict(id=i, text=sample["text"], ready=bool(report), ambiguous=i in ambiguous,
                              problem=bool(report and report["problem"]), saved=review_path(i, block).exists()))
        return jsonify(items)

    @app.get("/api/questions/<int:index>")
    def question(index):
        samples = blocks(path.read_text())
        if index >= len(samples):
            abort(404)
        block = samples[index]
        report = read_json(results / "answers" / f"{index}.json") or {}
        saved = read_json(review_path(index, block))
        original = saved["original"] if saved else block
        if spans:
            original, proposed = originals[index], proposals[index]
        else:
            proposed = suggest(original, report.get("edited_relevant"))
        draft = block if saved or spans else proposed
        missing = missing_locations(validate(draft, documents), data)
        return jsonify(original=original, current=block, proposed=proposed, saved=bool(saved),
                       path=str(path), converted=bool(spans),
                       problem=report.get("problem"), ready=bool(report), revision=version(block),
                       missing=missing)

    @app.post("/api/preview")
    def preview():
        payload = request.get_json()
        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
            abort(400)
        try:
            return jsonify(resolved_locations(validate(payload["text"], documents, bool(spans)), data, bool(spans)))
        except (ValueError, yaml.YAMLError, FileNotFoundError) as exc:
            return jsonify(error=str(exc)), 400

    @app.post("/api/questions/<int:index>")
    def save(index):
        if request.headers.get("Origin", request.host_url.rstrip("/")) != request.host_url.rstrip("/"):
            abort(403)
        payload = request.get_json()
        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
            abort(400)
        text = payload["text"].replace("\r\n", "\n").rstrip("\n") + "\n"
        try:
            sample = validate(text, documents, bool(spans))
            if spans:
                resolved_locations(sample, data, strict=True)
            elif missing := missing_locations(sample, data):
                return jsonify(error="\n".join(missing)), 400
            reviews.mkdir(parents=True, exist_ok=True)
            with lock_output(reviews / ".lock"):
                raw = path.read_bytes()
                parts = blocks(raw.decode())
                if index >= len(parts):
                    abort(404)
                current = parts[index].replace("\r\n", "\n")
                if payload.get("revision") != version(current):
                    return jsonify(error="Вопрос изменён в другом окне. Обновите страницу."), 409
                record = read_json(review_path(index, current))
                original = record["original"] if record else current
                newline = "\r\n" if "\r\n" in parts[index] else "\n"
                parts[index] = text.replace("\n", newline)
                updated = "".join(parts)
                if len(yaml.load(updated, Loader=Loader)) != len(parts):
                    raise ValueError("Нарушена структура questions.yaml.")
                # The review only becomes visible once the matching YAML is on disk.
                atomic_write(review_path(index, text), json.dumps(dict(original=original), ensure_ascii=False))
                if text != current:
                    replace_yaml(path, raw, updated)
        except (ValueError, yaml.YAMLError, FileNotFoundError) as exc:
            return jsonify(error=str(exc)), 400
        return jsonify(revision=version(text), text=sample.text, current=text)

    return app


if __name__ == "__main__":
    from waitress import serve

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8053)
    parser.add_argument("--spans", type=Path, help="Directory created by prepare_dataset.bl_spans")
    args = parser.parse_args()
    print(f"BL editor: http://127.0.0.1:{args.port}/", flush=True)
    serve(create_app(spans=args.spans), host="127.0.0.1", port=args.port)
