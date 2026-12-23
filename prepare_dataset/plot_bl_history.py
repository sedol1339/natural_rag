"""Plot daily BL corpus history with `python -m prepare_dataset.plot_bl_history`.

Requires Matplotlib and tiktoken.
"""

from collections import Counter
from datetime import date, timedelta
from itertools import accumulate
from pathlib import Path

import yaml
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.dates import DateFormatter, YearLocator
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator
from tiktoken import Encoding, get_encoding

from natural_rag.datasets.dataset import _REVISION_NAME


SCRIPT_DIR = Path(__file__).resolve().parent
DATASETS_DIR = SCRIPT_DIR.parent / "datasets"
DOCS_DIR = DATASETS_DIR / "bl_history" / "docs"
PNG_PATH = SCRIPT_DIR / "bl_history.png"
TOKEN_ENCODING = "o200k_base"
VERSIONS = ("bl", "bl_medium", "bl_tiny")


def count_tokens(path: Path, encoding: Encoding) -> int:
    return len(encoding.encode_ordinary(path.read_text(encoding="utf-8")))


def markdown_stats(docs_dir: Path, encoding: Encoding) -> tuple[int, int]:
    paths = [path for path in docs_dir.rglob("*.md") if path.is_file()]
    return len(paths), sum(count_tokens(path, encoding) for path in paths)


def count_questions_with_checks(questions_path: Path) -> int:
    questions = yaml.safe_load(questions_path.read_text(encoding="utf-8"))
    return sum(bool((question.get("eval_rules") or {}).get("rubrics")) for question in questions)


def daily_history(docs_dir: Path, encoding: Encoding) -> tuple[list[date], list[int], int]:
    """Return end-of-day snapshot sizes in UTC and the number of revisions."""
    revisions: list[tuple[str, int, str, Path]] = []
    for path in docs_dir.iterdir():
        if path.suffix not in {".md", ".txt"} or not path.is_file():
            continue
        match = _REVISION_NAME.fullmatch(path.name)
        if match is None:
            continue
        # Prefer Markdown when the same revision has both formats.
        if path.suffix == ".txt" and path.with_suffix(".md").is_file():
            continue
        revisions.append((match["timestamp"], int(match["number"]), match["name"], path))

    if not revisions:
        raise ValueError(f"No document revisions found in {docs_dir}")

    latest_tokens: dict[str, int] = {}
    token_changes: Counter[date] = Counter()
    for timestamp, _, doc_id, path in sorted(revisions):
        day = date.fromisoformat(timestamp[:10])
        tokens = count_tokens(path, encoding)
        token_changes[day] += tokens - latest_tokens.get(doc_id, 0)
        latest_tokens[doc_id] = tokens

    start = min(token_changes)
    days = [
        start + timedelta(days=offset)
        for offset in range((max(token_changes) - start).days + 1)
    ]
    sizes = list(accumulate(token_changes[day] for day in days))
    return days, sizes, len(revisions)


def format_count(value: float) -> str:
    return f"{value:,.0f}".replace(",", " ")


def draw_stats(
    axis: Axes, stats: list[tuple[str, int, int, int]], edits: int,
) -> None:
    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.set_axis_off()
    axis.set_title("Corpus statistics", loc="left", fontsize=12, fontweight="bold")
    docs_x, tokens_x, questions_x = 0.40, 0.64, 0.98
    axis.text(docs_x, 0.84, "MD files", ha="right", color="#455a69")
    axis.text(tokens_x, 0.84, "Tokens", ha="right", color="#455a69")
    axis.text(questions_x, 0.84, "Questions\nwith rubrics", ha="right", color="#455a69")

    axis.hlines([0.79, 0.35], xmin=0, xmax=questions_x, color="#dce3e8")
    for y, (name, documents, tokens, questions) in zip((0.69, 0.56, 0.43), stats, strict=True):
        axis.text(0, y, name, va="center")
        axis.text(docs_x, y, format_count(documents), ha="right", va="center")
        axis.text(tokens_x, y, format_count(tokens), ha="right", va="center")
        axis.text(questions_x, y, format_count(questions), ha="right", va="center")

    axis.text(0, 0.24, "Full corpus revisions", va="center")
    axis.text(questions_x, 0.24, format_count(edits), ha="right", va="center")
    axis.text(0, 0.07, f"Tokenization · {TOKEN_ENCODING}", fontsize=9, color="#455a69")


def plot_bl_history(
    docs_dir: Path = DOCS_DIR, output_path: Path = PNG_PATH,
    *, datasets_dir: Path = DATASETS_DIR,
) -> Path:
    """Save version statistics and the daily token history of the full corpus."""
    encoding = get_encoding(TOKEN_ENCODING)
    stats = [
        (
            dataset.replace("bl", "BL", 1),
            *markdown_stats(datasets_dir / dataset / "docs", encoding),
            count_questions_with_checks(datasets_dir / dataset / "questions.yaml"),
        )
        for dataset in VERSIONS
    ]
    days, sizes, edits = daily_history(docs_dir, encoding)
    fig = Figure(figsize=(8.25, 4.3), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.23, h_pad=0.20)
    FigureCanvasAgg(fig)
    stats_axis, axis = fig.subplots(1, 2)
    fig.suptitle("The Betweenlands Corpus", fontsize=17, fontweight="bold")
    draw_stats(stats_axis, stats, edits)

    color = "#1d5e91"
    axis.step(days, sizes, where="post", linewidth=1.8, color=color)
    axis.set_title(
        "Corpus size over time",
        loc="left", fontsize=12, fontweight="bold",
    )
    axis.margins(y=0.10)
    axis.set_ylim(bottom=0)
    axis.set_ylabel("Tokens")
    axis.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: format_count(value)))
    axis.grid(axis="y", color="#dce3e8")
    axis.set_axisbelow(True)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#c5cfd7")
    axis.tick_params(axis="both", length=0, pad=6)

    axis.xaxis.set_major_locator(YearLocator(2))
    axis.xaxis.set_major_formatter(DateFormatter("%Y"))
    axis.set_xlim(min(days[0], days[-1] - timedelta(days=1)), days[-1])
    axis.set_xlabel(f"Date (UTC) · last revision {days[-1]:%d.%m.%Y}")
    fig.savefig(output_path, dpi=160)
    return output_path


if __name__ == "__main__":
    print(plot_bl_history())
