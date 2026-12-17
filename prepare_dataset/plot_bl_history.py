"""Plot daily BL corpus history with `python -m prepare_dataset.plot_bl_history`.

Requires Matplotlib.
"""

from collections import Counter
from datetime import date, timedelta
from itertools import accumulate
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.dates import DateFormatter, YearLocator
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator

from natural_rag.dataset import _REVISION_NAME


SCRIPT_DIR = Path(__file__).resolve().parent
DOCS_DIR = SCRIPT_DIR.parent / "datasets" / "bl_history" / "docs"
PNG_PATH = SCRIPT_DIR / "bl_history.png"


def daily_history(docs_dir: Path) -> tuple[list[date], list[int], list[int]]:
    """Return end-of-day document counts and cumulative revisions in UTC."""
    first_revision: dict[str, date] = {}
    edits_by_day: Counter[date] = Counter()
    for path in docs_dir.iterdir():
        if path.suffix not in {".md", ".txt"} or not path.is_file():
            continue
        match = _REVISION_NAME.fullmatch(path.name)
        if match is None:
            continue
        day = date.fromisoformat(match["timestamp"][:10])
        doc_id = match["name"]
        first_revision[doc_id] = min(day, first_revision.get(doc_id, day))
        # A revision can have both a Markdown and a plain-text file.
        if path.suffix == ".md" or not path.with_suffix(".md").is_file():
            edits_by_day[day] += 1

    if not edits_by_day:
        raise ValueError(f"No document revisions found in {docs_dir}")

    new_docs_by_day = Counter(first_revision.values())
    start = min(edits_by_day)
    days = [
        start + timedelta(days=offset)
        for offset in range((max(edits_by_day) - start).days + 1)
    ]
    documents = list(accumulate(new_docs_by_day[day] for day in days))
    edits = list(accumulate(edits_by_day[day] for day in days))
    return days, documents, edits


def plot_bl_history(docs_dir: Path = DOCS_DIR, output_path: Path = PNG_PATH) -> Path:
    """Save a PNG with daily corpus size and the total revision count."""
    days, documents, edits = daily_history(docs_dir)
    fig = Figure(figsize=(10.5, 4), layout="constrained")
    FigureCanvasAgg(fig)
    axis = fig.subplots()
    fig.suptitle("История корпуса The Betweenlands", fontsize=17, fontweight="bold")

    color = "#1d5e91"
    axis.step(days, documents, where="post", linewidth=1.8, color=color)
    axis.set_title(
        f"Документы в корпусе · {documents[-1]:,}".replace(",", " "),
        loc="left", color=color, fontsize=11, fontweight="bold",
    )
    axis.set_title(f"Всего правок · {edits[-1]:,}".replace(",", " "), loc="right", fontsize=11)
    axis.set_ylim(bottom=0)
    axis.margins(y=0.10)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    axis.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: f"{value:,.0f}".replace(",", " "))
    )
    axis.grid(axis="y", color="#dce3e8")
    axis.set_axisbelow(True)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#c5cfd7")
    axis.tick_params(axis="both", length=0, pad=6)

    axis.xaxis.set_major_locator(YearLocator())
    axis.xaxis.set_major_formatter(DateFormatter("%Y"))
    axis.set_xlim(min(days[0], days[-1] - timedelta(days=1)), days[-1])
    axis.set_xlabel(f"Дата (UTC) · последняя правка {days[-1]:%d.%m.%Y}")
    fig.savefig(output_path, dpi=160)
    return output_path


if __name__ == "__main__":
    print(plot_bl_history())
