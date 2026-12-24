"""Print a BL example as HTML or refresh it in README.md.

    python -m prepare_dataset.render_bl_example --question 45
    uv run --with weasyprint --with pypdfium2 --with pillow python -m prepare_dataset.render_bl_example --update-readme
"""

import argparse
from html import escape
from pathlib import Path
from urllib.parse import quote

import yaml


ROOT = Path(__file__).resolve().parents[1]
START = "<!-- BL example: start -->"
END = "<!-- BL example: end -->"


def html(text: str) -> str:
    return escape(text, quote=False).replace("\n", "<br>")


def comment(item: dict) -> str:
    text = item.get("metadata", {}).get("comment") or item.get("comment")
    return f"<br><em>Comment: {html(text)}</em>" if text else ""


def document_rows(question: dict) -> list[str]:
    documents = {}
    for source in question.get("relevant", []):
        documents.setdefault(source["doc_id"], []).extend(source.get("loc") or [])
    if not documents:
        return []

    rows = ['<tr><th align="left">Relevant document</th><th colspan="2" align="left">Excerpts</th></tr>']
    for name, locations in documents.items():
        path = Path("datasets/bl/docs") / f"{name}.md"
        body = "<br>".join(f"{html(loc)}…" for loc in dict.fromkeys(locations))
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


def render_png(markup: str, path: Path) -> None:
    import pypdfium2
    from weasyprint import HTML

    # Measure the end of the table so the image fits questions of different lengths.
    page_style = "<style>@page { size: 1000px 30000px; margin: 0 } body { margin: 0 }</style>"
    document = HTML(string=page_style + markup + '<div id="end"></div>').render()
    if len(document.pages) != 1:
        raise ValueError("Example exceeds the image page height")
    height = document.pages[0].anchors["end"][1]
    with pypdfium2.PdfDocument(document.write_pdf()) as pdf:
        page = pdf[0]
        crop = (0, max(0, page.get_height() - height * 0.75), 0, 0)
        bitmap = page.render(scale=2 / 0.75, crop=crop, fill_color=(0, 0, 0, 0))
        bitmap.to_pil().save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", type=int, default=45, help="Zero-based question index")
    parser.add_argument("--update-readme", action="store_true")
    args = parser.parse_args()
    questions = yaml.safe_load((ROOT / "datasets/bl/questions.yaml").read_text(encoding="utf-8"))
    if not 0 <= args.question < len(questions):
        parser.error(f"Choose a question from 0 to {len(questions) - 1}")
    example = render_example(questions[args.question])
    css = Path(__file__).with_name("bl_example.css").read_text(encoding="utf-8")
    styled = f"<style>\n{css}</style>\n" + example.replace("<table>", '<table class="bl-example">')
    if not args.update_readme:
        print(styled)
        return

    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    if text.count(START) != 1 or text.count(END) != 1 or text.index(START) > text.index(END):
        parser.error("Expected one pair of BL example markers in README.md")
    image = Path("prepare_dataset/bl_example.png")
    render_png(styled, ROOT / image)
    example = (
        '<p align="center">\n'
        f'  <img src="{image.as_posix()}" width="90%" '
        'alt="Benchmark example with reference answer and evaluation criteria">\n'
        '</p>\n\n'
        "<details>\n<summary>View as text and open source documents</summary>\n\n"
        f"{example}\n\n</details>"
    )
    before, _, rest = text.partition(START)
    after = rest.partition(END)[2]
    path.write_text(f"{before}{START}\n{example}\n{END}{after}", encoding="utf-8")


if __name__ == "__main__":
    main()
