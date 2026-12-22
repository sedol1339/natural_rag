"""Dynamic Wikontic refinement with concurrent LLM calls and ordered alias writes."""

from concurrent.futures import ThreadPoolExecutor
from copy import copy
from itertools import batched

from wikontic.utils.inference_with_db import InferenceWithDB


class _Candidates:
    """Give one upstream refine_* call its candidates and defer its alias write."""

    def __init__(self, names):
        self.names = names
        self.write = None

    def retrieve_similar_entity_names(self, entity_name, sample_id):
        return self.names

    def retrieve_similar_properties(self, target_relation, sample_id):
        return self.names

    def add_entity(self, **kwargs):
        self.write = kwargs

    def add_property(self, **kwargs):
        self.write = kwargs


class BatchedInferenceWithDB(InferenceWithDB):
    def __init__(self, *, batch_size, **kwargs):
        super().__init__(**kwargs)
        self.batch_size = batch_size

    def _submit(self, pool, names, field, text, row, sample_id):
        # Share only the HTTP client and read-only prompts. Wikontic
        # tracks retry state, message history and usage on the extractor.
        worker = copy(self)
        worker.aligner = _Candidates(names)
        worker.extractor = copy(self.extractor)
        worker.extractor.reset_messages()
        worker.extractor.reset_tokens()
        worker.extractor.current_cost = 0
        if field == "relation":
            future = pool.submit(worker.refine_relation_name, text, row.copy(), sample_id)
        else:
            future = pool.submit(worker.refine_entity_name, text, row.copy(), sample_id,
                                 is_object=field == "object")
        return worker, future

    def _stage(self, pool, text, sample_id, rows, fields, usage, errors):
        """Read candidates on the caller thread, then commit results in input order."""
        pending = []
        for i, row in enumerate(rows):
            if i in errors:
                continue
            for field in fields:
                try:
                    name = self.sanitize_string(row[field])
                    if field == "relation":
                        names = self.aligner.retrieve_similar_properties(name, sample_id=sample_id)
                    else:
                        names = self.aligner.retrieve_similar_entity_names(name, sample_id=sample_id)

                    worker, future = self._submit(pool, names, field, text, row, sample_id)
                    pending.append((i, field, worker, future))
                except Exception as exc:
                    errors[i] = exc
                    break

        for i, field, worker, future in pending:
            try:
                value = future.result()
                if i not in errors:
                    add = self.aligner.add_property if field == "relation" else self.aligner.add_entity
                    add(**worker.aligner.write)
                    rows[i][field] = value
            except Exception as exc:
                errors.setdefault(i, exc)
            finally:
                self.extractor.current_cost += worker.extractor.current_cost
                prompt, completion = worker.extractor.calculate_used_tokens()
                usage[i][0] += prompt
                usage[i][1] += completion

    def extract_triplets(self, text, sample_id, source_text_id=None):
        """Extract triplets and refine entities before relations in each batch."""
        self.extractor.reset_tokens()
        self.extractor.reset_messages()
        self.extractor.reset_error_state()
        raw = self.extractor.extract_triplets_from_text(text)
        rows = self._parse_extracted_triplets(raw, text) or []
        initial, final, filtered = [], [], []
        for row in rows:
            row["prompt_token_num"], row["completion_token_num"] = self.extractor.calculate_used_tokens()
            row.update(sample_id=sample_id, source_text_id=source_text_id)
            initial.append(row.copy())

        with ThreadPoolExecutor(max_workers=self.batch_size) as pool:
            for batch in batched(rows, self.batch_size):
                errors = {}
                usage = [[0, 0] for _ in batch]
                for fields in (("subject", "object"), ("relation",)):
                    self._stage(pool, text, sample_id, batch, fields, usage, errors)
                for i, row in enumerate(batch):
                    if i in errors:
                        row["exception_text"] = str(errors[i])
                        row["prompt_token_num"], row["completion_token_num"] = usage[i]
                        filtered.append(row)
                    else:
                        final.append(row)
        return initial, final, filtered
