from __future__ import annotations
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Self
import re

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from natural_rag.datasets.data import Document, Question, RAGAnswerAndEvals, RAGAnswerAndEvalsWithTrimmedAnswer


AGENT_DESCRIPTION_FILE = 'agent_description.txt'
EVAL_CLASS_FILE = 'eval_class.txt'
EVAL_CLASSES: dict[str, type[RAGAnswerAndEvals]] = {
    cls.__name__: cls for cls in (RAGAnswerAndEvals, RAGAnswerAndEvalsWithTrimmedAnswer)
}
_REVISION_NAME = re.compile(
    r'(?P<name>.+)(?P<suffix> # (?P<timestamp>[0-9]{4}-[0-9]{2}-[0-9]{2}'
    r'T[0-9]{2}-[0-9]{2}-[0-9]{2}Z)_(?P<number>[0-9]+))(?P<ext>\..*)?'
)


def _find_revisions(
    docs: list[Document],
    texts_path: Path,
    sources_path: Path,
    snapshot_date: date | None,
) -> dict[str, tuple[str, int, str] | None]:
    # Scan each parent once and look up complete extensions, including .tar.gz.
    files_by_parent: dict[Path, dict[tuple[str, str], str]] = defaultdict(dict)
    for doc in docs:
        for root, extensions in (
            (texts_path, ('.md', '.txt')),
            (sources_path, (doc.source_ext,)),
        ):
            base = root / doc.id
            for ext in extensions:
                files_by_parent[base.parent][base.name, ext] = doc.id

    latest: dict[str, tuple[str, int, str] | None] = {}
    cutoff = snapshot_date.isoformat() if snapshot_date is not None else None
    for parent, files in files_by_parent.items():
        if not parent.is_dir():
            continue
        for path in parent.iterdir():
            match = _REVISION_NAME.fullmatch(path.name)
            if match is None:
                continue
            doc_id = files.get((match['name'], match['ext'] or ''))
            if doc_id is None or not path.is_file():
                continue
            previous = latest.setdefault(doc_id, None)
            timestamp = match['timestamp']
            if cutoff is not None and timestamp[:10] > cutoff:
                continue
            revision = (timestamp, int(match['number']), match['suffix'])
            if previous is None or revision > previous:
                latest[doc_id] = revision
    return latest


def load_agent_description(directory: Path) -> str | None:
    try:
        return (directory / AGENT_DESCRIPTION_FILE).read_text(encoding='utf-8').strip() or None
    except FileNotFoundError:
        return None


class RAGDataset(BaseModel):
    """A RAG corpus plus a set of questions.
    
    Can be saved to disk or loaded. On a disk, docs are represented as
    .md or .txt files, and questions are represented as .yaml files,
    to enable easy viewing and editing on disk.
    """

    agent_description: str | None = None
    eval_class_name: str = RAGAnswerAndEvals.__name__

    @field_validator('eval_class_name')
    @classmethod
    def check_eval_class_name(cls, name: str) -> str:
        if name not in EVAL_CLASSES:
            raise ValueError(f'Unknown evaluation class {name!r} in {EVAL_CLASS_FILE}')
        return name

    @property
    def eval_class(self) -> type[RAGAnswerAndEvals]:
        return EVAL_CLASSES[self.eval_class_name]
    
    documents: dict[str, Document] = Field(
        default_factory=dict,
        description=(
            'A mapping from document ID to a document.'
        )
    )
    
    questions: list[Question] = Field(
        default_factory=list[Question],
        description=(
            'A list of questions.'
        )
    )
    
    @model_validator(mode='after')
    def check_ids_exist(self) -> Self:
        for q in self.questions:
            if q.relevant is not None:
                for source in q.relevant:
                    assert source.doc_id in self.documents, (
                        f'doc ID {source.doc_id} mentioned as relevant'
                        ' for a question, but not in the documents'
                    )
        return self
    
    def __str__(self) -> str:
        report = [
            f'{len(self.documents)} documents',
            f'{len(self.questions)} questions',
        ]
        q_with_a = [q for q in self.questions if q.reference_answers]
        if len(q_with_a) < len(self.questions):
            report.append(f'{len(q_with_a)} questions with answer_20')
        return f'{self.__class__.__name__}({", ".join(report)})'
    
    __repr__ = __str__
    
    @classmethod
    def load_from_dir(
        cls,
        dir: str | Path,
        *,
        load_texts: bool = True,
        preserve_newlines: bool = False,
        load_sources: bool = False,
        include_agent_description: bool = True,
        qa_path: str = 'questions.yaml',
        corpus_info_path: str = 'corpus_info.yaml',
        texts_dir: str = 'docs',
        sources_dir: str = 'sources',
        snapshot_date: date | str | None = None,
    ) -> Self:
        """Load a dataset from a directory organized as follows.

        - {dir}/corpus_info.yaml contains info about documents.
        - {dir}/questions.yaml contains questions.
        - {dir}/agent_description.txt optionally contains instructions
          for the agent answering questions about the corpus.
        - {dir}/eval_class.txt optionally names a registered answer and evaluation class.
        - {dir}/docs/{id}.md or .txt contains text, with .md preferred.
        - {dir}/sources/{id}{source_ext} optionally contains original files.

        For revisions, append ` # YYYY-MM-DDTHH-MM-SSZ_<revision_id>` to
        the document ID in both filenames, before the extensions. Use the
        bare ID in the YAML files. Select the latest UTC revision through
        the end of snapshot_date (a date or YYYY-MM-DD string), or the
        latest available revision if snapshot_date is None. A larger
        numeric revision ID breaks timestamp ties. Both files use the
        selected revision. Omit documents whose first revision is later
        than snapshot_date. Undated documents are included at any date.
        Question references must resolve within the selected snapshot.

        Read text files by default and source files with load_sources=True.
        """
        
        ROOT_DIR = Path(dir)
        try:
            eval_class_name = (ROOT_DIR / EVAL_CLASS_FILE).read_text(encoding='utf-8').strip()
        except FileNotFoundError:
            eval_class_name = RAGAnswerAndEvals.__name__
        
        qa_yaml_data = yaml.safe_load(
            (ROOT_DIR / qa_path).read_text()
        )
        assert isinstance(qa_yaml_data, list)
        qa = [
            Question.model_validate(entry)
            for entry in qa_yaml_data # pyright: ignore[reportUnknownVariableType]
        ]
        
        corpus_yaml_data = yaml.safe_load(
            (ROOT_DIR / corpus_info_path).read_text()
        )
        assert isinstance(corpus_yaml_data, list)
        docs = [
            Document.model_validate(entry)
            for entry in corpus_yaml_data # pyright: ignore[reportUnknownVariableType]
        ]
        
        if isinstance(snapshot_date, str):
            snapshot_date = date.fromisoformat(snapshot_date)
        texts_path = ROOT_DIR / texts_dir
        sources_path = ROOT_DIR / sources_dir
        revisions = _find_revisions(docs, texts_path, sources_path, snapshot_date)

        selected_docs: dict[str, Document] = {}
        for doc in docs:
            stem = doc.id
            if doc.id in revisions:
                revision = revisions[doc.id]
                if revision is None:
                    continue
                stem += revision[2]
            doc.text_path = None
            for suffix in (".md", ".txt"):
                path = texts_path / f"{stem}{suffix}"
                if path.is_file():
                    doc.text_path = path.relative_to(texts_path).as_posix()
                    if load_texts:
                        with path.open(encoding="utf-8", newline="" if preserve_newlines else None) as file:
                            doc.text = file.read()
                    break
            if load_sources:
                path = sources_path / f'{stem}{doc.source_ext}'
                if path.exists():
                    doc.source = path.read_bytes()
            selected_docs[doc.id] = doc

        return cls(
            documents=selected_docs,
            questions=qa,
            agent_description=load_agent_description(ROOT_DIR) if include_agent_description else None,
            eval_class_name=eval_class_name,
        )

    def report_stats(self) -> str:
        report_lines: list[str] = []
        
        doc_sizes_ascending = sorted([
            (doc.id, len(doc.text))
            for doc in self.documents.values()
            if doc.text is not None
        ], key=lambda x: x[1])
        
        joint_text = '\n'.join([
            doc.text
            for doc in self.documents.values()
            if doc.text is not None
        ])
        
        report_lines.append(f'Total documents: {len(self.documents)}')
        report_lines.append(
            'Shortest documents in symbols:'
            f' {[size for _id, size in doc_sizes_ascending[:5]]}'
        )
        report_lines.append(
            'Longest documents in symbols:'
            f' {[size for _id, size in doc_sizes_ascending[::-1][:5]]}'
        )

        report_lines.append(f'Symbols: {len(joint_text)}')
        word_count = len(re.findall(r"\w+", joint_text))
        report_lines.append(f"Words: {word_count}")
        report_lines.append(
            f'Pages (assuming 1800 chars/page): {len(joint_text) // 1800}'
        )
        
        report_lines.append(f'Total questions: {len(self.questions)}')
        report_lines.append(
            f'Total questions with answer_20:'
            f' {len([q for q in self.questions if q.reference_answers])}'
        )
        
        if len(self.questions):
            n_relevant_per_question = [
                len(q.relevant or []) for q in self.questions
            ]
            all_relevant_doc_ids: list[str] = sum([
                ([r.doc_id for r in (q.relevant or [])])
                for q in self.questions
            ], []) # type: ignore
            docs_without_questions = (
                {doc.id for doc in self.documents.values()}
                - set(all_relevant_doc_ids)
            )
            report_lines.append(
                'Min relevant docs per question:'
                f' {min(n_relevant_per_question)}'
            )
            report_lines.append(
                'Max relevant docs per question:'
                f' {max(n_relevant_per_question)}'
            )
            report_lines.append(
                'N docs without questions:'
                f' {len(docs_without_questions)}'
            )
        
        return '\n'.join(report_lines)
    
    def dump_to_dir(
        self,
        dir: str | Path,
        qa_path: str = 'questions.yaml',
        corpus_info_path: str = 'corpus_info.yaml',
        texts_dir: str = 'docs',
        sources_dir: str = 'sources',
    ):
        """Saves the dataset to the directory in the format described in
        `.load_from_dir()`.
        """
        
        ROOT_DIR = Path(dir)
        ROOT_DIR.mkdir(exist_ok=True, parents=True)

        description_path = ROOT_DIR / AGENT_DESCRIPTION_FILE
        if self.agent_description and self.agent_description.strip():
            description_path.write_text(self.agent_description.strip() + '\n', encoding='utf-8')
        else:
            description_path.unlink(missing_ok=True)

        eval_class_path = ROOT_DIR / EVAL_CLASS_FILE
        if self.eval_class is RAGAnswerAndEvals:
            eval_class_path.unlink(missing_ok=True)
        else:
            eval_class_path.write_text(self.eval_class_name + '\n', encoding='utf-8')
        
        documents_to_save: list[Document] = []
        for doc in self.documents.values():
            doc = doc.model_copy()
            if doc.text is not None:
                (ROOT_DIR / texts_dir).mkdir(exist_ok=True, parents=True)
                (ROOT_DIR / texts_dir / f'{doc.id}.md').write_text(doc.text)
                doc.text = None
            if doc.source is not None:
                rel_path = f'{doc.id}{doc.source_ext}'
                (ROOT_DIR / sources_dir).mkdir(exist_ok=True, parents=True)
                (ROOT_DIR / sources_dir / rel_path).write_bytes(doc.source)
                doc.text = None
            documents_to_save.append(doc)
        
        docs_as_dicts = [
            doc.model_dump(mode='json', exclude_defaults=True)
            for doc in documents_to_save
        ]
        (ROOT_DIR / corpus_info_path).write_text(
            yaml.dump(docs_as_dicts, sort_keys=False)
        )
        
        qa_as_dicts = [
            qa.model_dump(mode='json', exclude_defaults=True)
            for qa in self.questions
        ]
        (ROOT_DIR / qa_path).write_text(
            yaml.dump(qa_as_dicts, sort_keys=False)
        )
