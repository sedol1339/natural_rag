"""Print a BL example as HTML or refresh it in README.md.

    python -m prepare_dataset.render_bl_example --question 45
    python -m prepare_dataset.render_bl_example --update-readme
"""

import argparse
import re
from html import escape
from pathlib import Path
from urllib.parse import quote

import yaml

from natural_rag.dashboard.api import _matches


ROOT = Path(__file__).resolve().parents[1]
START = "<!-- BL example: start -->"
END = "<!-- BL example: end -->"


def html(text: str) -> str:
    return escape(text, quote=False).replace("\n", "<br>")


def comment(item: dict) -> str:
    text = item.get("metadata", {}).get("comment") or item.get("comment")
    return f"<br><em>Comment: {html(text)}</em>" if text else ""


def excerpt(text: str, loc: str, keywords: dict[str, int]) -> str:
    match = next(_matches(text, loc), None)
    if not match:
        return ""
    start, end = match
    if loc.startswith(("<", "[")) and loc.endswith((">", "]")):
        # A section may cover dozens of upgrades or recipes. Pick the line
        # sharing the most words with the question and reference answer.
        section = text[end:].split("\n", 1)[-1]
        section = re.sub(r"^[-=]+\n", "", section)
        section = re.split(r"(?m)^(?:#{1,6} |[^\n]+\n[-=]+$)", section, maxsplit=1)[0]
        lines = [line for line in section.splitlines() if re.search(r"\w", line)]
        def relevance(line: str) -> int:
            words = set(re.findall(r"\w+", line.lower()))
            return sum(keywords.get(word, 0) for word in words)

        line = max(lines, key=relevance, default="")
        if line.startswith("|"):
            return " · ".join(cell.strip() for cell in line.strip("|").split("|"))
        return line.strip()
    stop = re.search(r"[.!?](?=\s|$)|\n", text[end:])
    return text[start:end + stop.end() if stop else None].strip()


def document_rows(question: dict) -> list[str]:
    documents = {}
    for source in question.get("relevant", []):
        documents.setdefault(source["doc_id"], []).extend(source.get("loc") or [])
    if not documents:
        return []

    # Weight matches in the question above matches in the reference answer.
    answers = " ".join(question.get("reference_answers", []))
    keywords = dict.fromkeys(re.findall(r"\w{4,}", answers.lower()), 1)
    keywords.update(dict.fromkeys(re.findall(r"\w{4,}", question["text"].lower()), 3))
    rows = ['<tr><th align="left">Relevant document</th><th colspan="2" align="left">Excerpts</th></tr>']
    for name, locations in documents.items():
        path = Path("datasets/bl/docs") / f"{name}.md"
        text = (ROOT / path).read_text(encoding="utf-8")
        snippets = dict.fromkeys(excerpt(text, loc, keywords) for loc in dict.fromkeys(locations))
        body = "<br>".join(html(" ".join(s.split())) for s in snippets if s)
        rows.append(
            f'<tr><td valign="top"><a href="{quote(path.as_posix())}">{html(name)}</a></td>'
            f'<td colspan="2">{body or "—"}</td></tr>'
        )
    return rows


def render_example(question: dict) -> str:
    left = [f"<p><strong>{html(question['text'])}</strong>{comment(question)}</p>"]
    if reasoning := question.get("metadata", {}).get("reasoning_type"):
        left.append(f"<p>Reasoning type: <code>{html(reasoning)}</code></p>")
    if answers := question.get("reference_answers"):
        left.append("<strong>Reference answer</strong>")
        left.extend(f"<p>{html(answer)}</p>" for answer in answers)

    rules = question.get("eval_rules", {}).get("rubrics", {})
    # Nested tables can force the question column down to its minimum width on GitHub.
    lines = [
        "<table>",
        '<tr><th align="left" width="40%">Question</th><th>Score</th>'
        '<th align="left">Evaluation criteria</th></tr>',
        "<tr>",
        f'<td valign="top" rowspan="{max(1, len(rules))}">',
        *left,
        "</td>",
    ]
    for index, rule in enumerate(rules.values()):
        if index:
            lines.append("<tr>")
        score = rule["score"]
        label = f"+{score}" if score > 0 else str(score)
        lines.extend([
            f'<td valign="top" align="center"><strong>{label}</strong></td>',
            f"<td>{html(rule['rubric'])}{comment(rule)}</td>",
            "</tr>",
        ])
    if not rules:
        lines.append('<td colspan="2"><em>No evaluation criteria</em></td></tr>')
    lines.extend(document_rows(question))
    lines.append("</table>")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", type=int, default=45, help="Zero-based question index")
    parser.add_argument("--update-readme", action="store_true")
    args = parser.parse_args()
    questions = yaml.safe_load((ROOT / "datasets/bl/questions.yaml").read_text(encoding="utf-8"))
    if not 0 <= args.question < len(questions):
        parser.error(f"Choose a question from 0 to {len(questions) - 1}")
    example = render_example(questions[args.question])
    if not args.update_readme:
        print(example)
        return

    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    if text.count(START) != 1 or text.count(END) != 1 or text.index(START) > text.index(END):
        parser.error("Expected one pair of BL example markers in README.md")
    before, _, rest = text.partition(START)
    after = rest.partition(END)[2]
    path.write_text(f"{before}{START}\n{example}\n{END}{after}", encoding="utf-8")


if __name__ == "__main__":
    main()
