from __future__ import annotations

import logging
from pathlib import Path

from dash import Dash, html, dcc, callback, Output, Input, State, ctx, dash_table
import dash_bootstrap_components as dbc

from natural_rag.benchmarks import DATASET_ROOT
from natural_rag.data import RAGAnswerAndEvals, RAGAnswerAndEvalsWithTrimmedAnswer
from natural_rag.dataset import RAGDataset
from natural_rag_evals.load_results import load_answer, load_eval_results


DashboardRuns = dict[str, tuple[RAGDataset, dict[str, dict[int, RAGAnswerAndEvals]]]]
logger = logging.getLogger(__name__)


def _score_color(actual: float, maximum: int) -> str | None:
    if maximum <= 0:
        return None
    ratio = min(1.0, max(0.0, actual / maximum))
    if ratio <= 0.5:
        start, end = (244, 67, 54), (255, 193, 7)
        weight = ratio * 2
    else:
        start, end = (255, 193, 7), (76, 175, 80)
        weight = (ratio - 0.5) * 2
    red, green, blue = (
        round(low + (high - low) * weight) for low, high in zip(start, end)
    )
    return f"rgb({red}, {green}, {blue})"


def _render_answer(answer: str, eval_class: type[RAGAnswerAndEvals]):
    if issubclass(eval_class, RAGAnswerAndEvalsWithTrimmedAnswer):
        limit = eval_class.TRIM_ANSWER_SYMBOLS
        if len(answer) > limit and not answer.endswith(eval_class.TRIM_ANSWER_NOTE):
            return html.Div([
                answer[:limit],
                html.Span(answer[limit:], className="text-danger"),
            ], style={"whiteSpace": "pre-wrap", "overflowWrap": "anywhere"})
    return dcc.Markdown(answer)


def _dashboard_layout(
    dataset: RAGDataset,
    evals: dict[str, dict[int, RAGAnswerAndEvals]],
    id_prefix: str = "",
):
    pipeline_names = sorted(evals.keys())

    # collect question indices that have evals in at least one pipeline
    q_indices_with_evals = sorted({
        q_idx
        for pipe_evals in evals.values()
        for q_idx in pipe_evals
    })

    # pre-calculate scores: {(pipeline, q_idx): (actual, max_possible)}
    scores: dict[tuple[str, int], tuple[int, int]] = {}
    for pipe_name, pipe_evals in evals.items():
        for q_idx, entry in pipe_evals.items():
            checklist = dataset.questions[q_idx].eval_rules
            if entry.rubric_evals and entry.rubric_evals.rubrics and checklist:
                total = sum(checklist.rubrics[cid].score for cid, result in entry.rubric_evals.rubrics.items()
                            if cid in checklist.rubrics and result.decision)
                max_possible = sum(rule.score for rule in checklist.rubrics.values() if rule.score > 0)
                scores[(pipe_name, q_idx)] = (total, max_possible)

    quality_rows = []
    quality_styles = []
    for row_idx, pipeline in enumerate(pipeline_names):
        ratios = [
            actual / maximum
            for (pipe_name, _), (actual, maximum) in scores.items()
            if pipe_name == pipeline and maximum > 0
        ]
        mean_score = sum(ratios) / len(ratios) if ratios else None
        row = {
            "pipeline": pipeline,
            "mean": f"{mean_score:.3f}" if mean_score is not None else "",
        }
        if mean_score is not None:
            quality_styles.append({
                "if": {"column_id": "mean", "row_index": row_idx},
                "backgroundColor": _score_color(mean_score, 1),
                "color": "#212529",
            })
        for q_idx in q_indices_with_evals:
            column_id = str(q_idx)
            score = scores.get((pipeline, q_idx))
            row[column_id] = ""
            if score is not None:
                actual, maximum = score
                row[column_id] = f"{actual}/{maximum}"
                color = _score_color(actual, maximum)
                if color is not None:
                    quality_styles.append({
                        "if": {"column_id": column_id, "row_index": row_idx},
                        "backgroundColor": color,
                        "color": "#212529",
                    })
        quality_rows.append(row)

    quality_table = dash_table.DataTable(
        id=f"{id_prefix}quality-table",
        columns=[
            {"name": "Pipeline", "id": "pipeline"},
            {"name": "Mean", "id": "mean"},
            *({"name": str(q_idx), "id": str(q_idx)} for q_idx in q_indices_with_evals),
        ],
        data=quality_rows,
        active_cell=None,
        fixed_columns={"headers": True, "data": 2},
        style_table={
            "maxHeight": "50vh",
            "overflowY": "auto",
            "overflowX": "auto",
            "minWidth": "100%",
        },
        style_cell={
            "textAlign": "center",
            "minWidth": "44px",
            "width": "44px",
            "maxWidth": "44px",
            "padding": "4px",
        },
        style_cell_conditional=[
            {
                "if": {"column_id": "pipeline"},
                "textAlign": "left",
                "minWidth": "350px",
                "width": "350px",
                "maxWidth": "350px",
                "fontWeight": "600",
            },
            {
                "if": {"column_id": "mean"},
                "minWidth": "64px",
                "width": "64px",
                "maxWidth": "64px",
            },
        ],
        style_header={"fontWeight": "bold", "backgroundColor": "#f8f9fa"},
        style_data={"border": "1px solid #dee2e6"},
        style_data_conditional=quality_styles,
    )

    layout = dbc.Container([
        dbc.Row([
            dbc.Col([
                dbc.Label("Pipeline"),
                dcc.Dropdown(
                    id=f"{id_prefix}pipeline-select",
                    options=[{"label": p, "value": p} for p in pipeline_names],
                    value=pipeline_names[0] if pipeline_names else None,
                ),
            ], md=6),
            dbc.Col([
                dbc.Label("Question index"),
                dcc.Dropdown(
                    id=f"{id_prefix}question-select",
                ),
            ], md=4),
        ], className="mb-4"),
        html.H5("Quality by question"),
        quality_table,
        html.Hr(),
        html.Div(id=f"{id_prefix}content"),
    ], fluid=True)

    @callback(
        Output(f"{id_prefix}pipeline-select", "value"),
        Output(f"{id_prefix}question-select", "options"),
        Output(f"{id_prefix}question-select", "value"),
        Input(f"{id_prefix}pipeline-select", "value"),
        Input(f"{id_prefix}quality-table", "active_cell"),
        State(f"{id_prefix}question-select", "value"),
    )
    def update_question_options(
        pipeline: str | None,
        active_cell: dict | None,
        q_idx: int | None,
    ):
        if ctx.triggered_id == f"{id_prefix}quality-table" and active_cell:
            column_id = active_cell.get("column_id")
            row_idx = active_cell.get("row")
            if column_id not in {"pipeline", "mean", None} and row_idx is not None:
                pipeline = pipeline_names[row_idx]
                q_idx = int(column_id)

        options = []
        for i in q_indices_with_evals:
            label = str(i)
            if pipeline and (pipeline, i) in scores:
                actual, maximum = scores[(pipeline, i)]
                label = f"{i} (score {actual}/{maximum})"
            options.append({"label": label, "value": i})
        first = q_indices_with_evals[0] if q_indices_with_evals else None
        selected = q_idx if q_idx in q_indices_with_evals else first
        return pipeline, options, selected

    @callback(
        Output(f"{id_prefix}content", "children"),
        Input(f"{id_prefix}pipeline-select", "value"),
        Input(f"{id_prefix}question-select", "value"),
    )
    def update(pipeline: str | None, q_idx: int | None):
        if pipeline is None or q_idx is None:
            return html.P("Select a pipeline and question.")

        q_idx = int(q_idx)
        question = dataset.questions[q_idx]

        # --- left column: question card ---
        q_parts: list = [
            html.H5("Question"),
            html.P(question.text),
        ]
        if comment := question.metadata.pop("comment", None):
            q_parts.append(html.P(
                comment,
                className="text-muted fst-italic",
            ))
        if question.reference_answers:
            q_parts.append(html.H6("Reference answers"))
            q_parts.extend(
                dcc.Markdown(f"- {a}") for a in question.reference_answers
            )
        if question.relevant:
            q_parts.append(html.H6("Relevant sources"))
            for src in question.relevant:
                loc_str = ""
                # if src.loc:
                #     loc_str = f"  locs: {src.loc}"
                q_parts.append(html.P(f"doc: {src.doc_id}{loc_str}"))
        if question.metadata:
            q_parts.append(html.H6("Metadata"))
            q_parts.append(html.Pre(str(question.metadata)))

        question_card = dbc.Card(dbc.CardBody(q_parts), className="mb-3")

        # --- right column: answer + evals ---
        entry = evals.get(pipeline, {}).get(q_idx)
        if entry is None:
            right_content = dbc.Alert(
                f"No evaluation found for pipeline={pipeline!r}, question={q_idx}",
                color="warning",
            )
            return dbc.Row([
                dbc.Col(question_card, md=4),
                dbc.Col(right_content, md=8),
            ])

        a_parts: list = [html.H5("Answer")]
        if entry.prompt:
            a_parts.append(html.H6("Prompt"))
            a_parts.append(html.Pre(
                entry.prompt,
                style={"maxHeight": "300px", "overflow": "auto",
                       "whiteSpace": "pre-wrap"},
            ))
        a_parts.append(html.H6(
            "Generated answer" if issubclass(dataset.eval_class, RAGAnswerAndEvalsWithTrimmedAnswer)
            else "Evaluated answer"
        ))
        a_parts.append(_render_answer(entry.answer, dataset.eval_class))
        answer_card = dbc.Card(dbc.CardBody(a_parts), className="mb-3")

        # --- evals card ---
        if entry.rubric_evals and entry.rubric_evals.rubrics:
            checklist = question.eval_rules
            rows = []
            for check_id, result in entry.rubric_evals.rubrics.items():
                rule_text = ""
                score = ""
                if checklist and check_id in checklist.rubrics:
                    rule = checklist.rubrics[check_id]
                    rule_text = rule.rubric
                    score = str(rule.score)
                rule_cell_parts: list = [html.Span(rule_text)]
                if (checklist and check_id in checklist.rubrics
                        and checklist.rubrics[check_id].metadata.get("comment")):
                    rule_cell_parts.append(html.Br())
                    rule_cell_parts.append(html.Small(
                        checklist.rubrics[check_id].metadata["comment"],
                        className="text-muted fst-italic",
                    ))
                badge_color = "success" if result.decision else "danger"
                rows.append(html.Tr([
                    html.Td(check_id),
                    html.Td(rule_cell_parts),
                    html.Td(score),
                    html.Td(dbc.Badge(
                        "PASS" if result.decision else "FAIL",
                        color=badge_color,
                    )),
                    html.Td(result.confidence),
                    html.Td(result.reasoning,
                            style={"fontSize": "0.85em"}),
                ]))
            evals_table = dbc.Table([
                html.Thead(html.Tr([
                    html.Th("ID"), html.Th("Rule"), html.Th("Score"),
                    html.Th("Result"), html.Th("Confidence"),
                    html.Th("Reasoning"),
                ])),
                html.Tbody(rows),
            ], bordered=True, hover=True, size="sm")

            # use pre-calculated scores
            if (pipeline, q_idx) in scores:
                actual, maximum = scores[(pipeline, q_idx)]
                score_text = f"Score: {actual} / {maximum}"
            else:
                score_text = ""

            evals_card = dbc.Card(dbc.CardBody([
                html.H5("Evaluation rubrics"),
                html.P(score_text, className="fw-bold") if score_text else None,
                evals_table,
            ]), className="mb-3")
        else:
            evals_card = dbc.Alert("No evaluation rubrics for this question.", color="info")

        return dbc.Row([
            dbc.Col(question_card, md=4),
            dbc.Col([answer_card, evals_card], md=8),
        ])

    return layout


def _create_dashboard(runs: DashboardRuns) -> Dash:
    app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
    if len(runs) == 1:
        app.layout = _dashboard_layout(*next(iter(runs.values())))
    else:
        app.layout = dbc.Tabs([
            dbc.Tab(_dashboard_layout(dataset, evals, f"dataset-{index}-"), label=name)
            for index, (name, (dataset, evals)) in enumerate(sorted(runs.items()))
        ])
    return app


def run_dashboard(
    dataset: RAGDataset,
    evals: dict[str, dict[int, RAGAnswerAndEvals]],
) -> None:
    _create_dashboard({"": (dataset, evals)}).run(host="0.0.0.0", port=8051, debug=True)


def _discover_runs(generated: Path, dataset_root: Path) -> DashboardRuns:
    datasets = {
        path.name: RAGDataset.load_from_dir(path, load_texts=False)
        for path in sorted(dataset_root.iterdir())
        if (path / "questions.yaml").is_file() and (path / "corpus_info.yaml").is_file()
    }
    runs: DashboardRuns = {}
    for flag in sorted(generated.glob("*/**/evals/.done")):
        evals_dir = flag.parent
        run_dir = evals_dir.parent
        relative = run_dir.relative_to(generated)
        name = relative.parts[0]
        dataset = datasets.get(name)
        if dataset is None:
            continue
        answers_dir = run_dir / "answers"
        try:
            results = load_eval_results(evals_dir, answers_dir, dataset)
            if not results:
                raise ValueError("empty evaluation")
            if issubclass(dataset.eval_class, RAGAnswerAndEvalsWithTrimmedAnswer):
                note = dataset.eval_class.TRIM_ANSWER_NOTE
                for index, entry in results.items():
                    if entry.answer.endswith(note):
                        saved = load_answer(answers_dir, index)
                        if saved and saved.answer.startswith(entry.answer.removesuffix(note)):
                            entry.answer = saved.answer
        except (OSError, ValueError) as exc:
            logger.warning("Skipping %s: %s", evals_dir, exc)
            continue

        _, evals = runs.setdefault(name, (dataset, {}))
        evals[relative.as_posix()] = results
    return runs


def main() -> None:
    generated = DATASET_ROOT.parent / "generated"
    runs = _discover_runs(generated, DATASET_ROOT)
    if not runs:
        raise SystemExit(f"No usable evaluations found in {generated}")
    _create_dashboard(runs).run(host="0.0.0.0", port=8051, debug=True)


if __name__ == "__main__":
    main()
