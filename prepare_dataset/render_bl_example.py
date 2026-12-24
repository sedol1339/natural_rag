"""Print a BL example as HTML or refresh it in README.md.

    python -m prepare_dataset.render_bl_example --question 45
    python -m prepare_dataset.render_bl_example --update-readme
"""

import argparse
from html import escape
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
START = "<!-- BL example: start -->"
END = "<!-- BL example: end -->"


def html(text: str) -> str:
    return escape(text, quote=False).replace("\n", "<br>")


def comment(item: dict) -> str:
    text = item.get("metadata", {}).get("comment") or item.get("comment")
    return f"<br><em>Comment: {html(text)}</em>" if text else ""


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
