# natural_rag

A research framework for comparing Retrieval-Augmented Generation (RAG) pipelines,
primarily GraphRAG engines, on question-answering benchmarks.

Run all commands from the repository root. Each engine has one canonical runner;
datasets and models are selected with CLI flags and environment variables.

## Project structure

```text
natural_rag/
├── natural_rag/              # Engine-independent Python package
│   ├── data.py               # Data models
│   ├── dataset.py            # YAML dataset loading
│   ├── benchmarks.py         # Benchmark registry
│   └── dashboard.py          # Dash result viewer
├── natural_rag_evals/        # Shared pipeline, evaluation and cluster tools
│   ├── engine_api.py         # HTTP client for the engine API
│   ├── run_layout.py         # Output path resolution
│   ├── engine_timing.py      # Index timing and LLM-call accounting
│   ├── endpoint_guard.py     # HTTP endpoint validation
│   ├── evaluation/           # Answer conversion and judging
│   └── cluster/              # Shared SLURM orchestration
├── engines/                  # Engine adapters, runners and utilities
│   ├── ragu/
│   ├── baseline/
│   ├── lightrag/
│   ├── nano_graphrag/
│   ├── fast_graphrag/
│   ├── hipporag/
│   └── wikontic/
├── scripts/                  # Repository self-checks
├── datasets/                 # Benchmark datasets
├── notebooks/                # BL corpus preparation
├── legacy/                   # Original BL questions
└── generated/                # Run outputs (gitignored)
```

`engines/` is an organizational directory, not a Python package. Run its scripts
by path. Engine-local modules are imported as sibling modules by those scripts;
shared infrastructure uses absolute imports:

```python
from natural_rag_evals.engine_api import EngineClient
from natural_rag_evals.run_layout import resolve_run_dirs
```

## Canonical runners

| Engine or task | Command |
|---|---|
| RAGU | `python engines/ragu/ragu_run.py` |
| Baseline | `python engines/baseline/baseline_run.py` |
| LightRAG | `python engines/lightrag/lightrag_run.py` |
| NanoGraphRAG | `python engines/nano_graphrag/nano_graphrag_run.py` |
| FastGraphRAG | `python engines/fast_graphrag/fast_graphrag_run.py` |
| HippoRAG | `python engines/hipporag/run_hippo.py` |
| Wikontic | `python engines/wikontic/wikontic_run.py` |
| Convert text answers to JSON | `python natural_rag_evals/evaluation/convert_answers.py` |
| LLM judge | `python natural_rag_evals/evaluation/jsonl_llm_judge_evaluate.py` |
| EM/F1 and LLM judge | `python natural_rag_evals/evaluation/judge_answers.py` |
| BL checklist evaluation | `python engines/ragu/evaluate_bl.py` |

All runners support argparse configuration with environment fallbacks such as
`DATASET_PATH`, `OUTPUT_DIR`, `OPENAI_BASE_URL`, `LLM_MODEL`, `EMBED_MODEL` and
`EMBEDDING_DIM`. Use `--limit-docs N --limit-questions N` for a small smoke run.
Do not create runner copies for individual datasets or models.

### Output layout

`natural_rag_evals.run_layout` resolves artifacts as:

```text
generated/<run>/<dataset>/[<index-model>]/index
                                             answers
# Example:
generated/ragu_bioasq/bioasq/gpt-oss-20b/{index,answers}
```

The optional `<index-model>` segment comes from `--index-model` and allows graphs
built by different models to coexist. Answers are numbered by question position.

Run artifacts normally live under gitignored `local/generated`. On a fresh
checkout, create the convenience link once:

```bash
ln -s local/generated generated
```

## Setup

The HTTP client, YAML datasets and offline EM/F1 evaluation use Python 3.12+.
Install them from the root lockfile.

```bash
uv sync --locked
uv run --locked python -m natural_rag_evals --help
```

Use `uv sync --locked --extra NAME` for optional tools.

| Extra | Use |
|---|---|
| `judge` | LLM judging, including the JSONL judge |
| `dashboard` | Dash results dashboard |
| `notebooks` | Jupyter kernels and widgets |
| `benchmarks` | GraphRAG-Bench downloads and Parquet corpus counts |

Each HTTP server has its own Python version, lockfile and Dockerfile in
`engines/<name>/`. Follow the engine guides below for server and legacy CLI
installation. Use a separate environment for each engine. FastGraphRAG,
HippoRAG and RAGU require different OpenAI SDK or tiktoken versions.

Some native dependencies require a C++ compiler and Python headers:

| Engine | Native packages | Ubuntu/Debian prerequisites |
|---|---|---|
| FastGraphRAG | `hnswlib` | `sudo apt install python3-dev build-essential` |
| HippoRAG | `torch`, often CUDA-enabled | `sudo apt install build-essential`; CUDA toolkit as needed |
| Wikontic | `torch`, `transformers` tokenizers | `sudo apt install python3-dev build-essential`; CUDA toolkit for GPU builds |

## Datasets

The committed BL benchmarks (`bl_tiny`, `bl_medium`, `bl`) use YAML directories
containing `corpus_info.yaml`, `questions.yaml` and `docs/`.

```python
from natural_rag.dataset import RAGDataset

dataset = RAGDataset.load_from_dir("datasets/bl_tiny")
```

The benchmark registry is [natural_rag/benchmarks.py](natural_rag/benchmarks.py).
To print the table, run:

```bash
python -m natural_rag.benchmarks
```

## Quick start: RAGU

Install the CLI in its own environment using the
[RAGU guide](engines/ragu/README.md#installing-ragu).

```bash
export OPENAI_BASE_URL="https://api.vsellm.ru/v1"
export EMBED_BASE_URL="http://127.0.0.1:8080/v1"
export OPENAI_API_KEY="your-key"
export LLM_MODEL="qwen/qwen3-vl-8b-instruct"
export EMBED_MODEL="/data"
export EMBEDDING_DIM="768"

uv run python engines/ragu/ragu_run.py \
  --dataset-path datasets/bl_tiny \
  --output-dir generated/ragu_bl_tiny \
  --no-build-index \
  --answer \
  --query-engine query_plan \
  --embed-batch-size 32
```

RAGU supports `local`, `query_plan`, `naive`, `decision` and
`query_plan_decision` retrieval. For short-answer benchmarks, pass
`--short-answers`; `--always-answer` disables the terse prompt's refusal escape,
and `--reason-first` requests a short rationale before the saved final answer.
See [engines/ragu/README.md](engines/ragu/README.md) for all flags, index checks,
decision-model experiments and cluster jobs.

Other engine-specific examples:

- [Baseline](engines/baseline/README.md)
- [LightRAG](engines/lightrag/README.md)
- [NanoGraphRAG](engines/nano_graphrag/README.md)
- [FastGraphRAG](engines/fast_graphrag/README.md)
- [HippoRAG](engines/hipporag/README.md)
- [Wikontic](engines/wikontic/README.md)

## Evaluation

```bash
# BL checklist evaluation
python engines/ragu/evaluate_bl.py \
  --dataset-name bl_tiny \
  --answers-dir generated/ragu_bl_tiny/bl_tiny/answers

# Consolidate answers and run an LLM judge
uv run python natural_rag_evals/evaluation/convert_answers.py \
  --dataset-name bl_medium \
  --answers-dir generated/ragu_bl_medium/bl_medium/answers
uv run --locked --extra judge python natural_rag_evals/evaluation/jsonl_llm_judge_evaluate.py \
  --dataset-name bl_medium \
  --answers-dir generated/ragu_bl_medium/bl_medium/answers \
  --judge-model Qwen2.5-14B-Instruct

# EM/F1 only, without API calls
python natural_rag_evals/evaluation/judge_answers.py \
  --dataset-path datasets/bl_tiny \
  --output-dir generated/ragu_bl_tiny \
  --no-judge
```

For GraphRAG-Benchmark generation evaluation:

```bash
python natural_rag_evals/evaluation/build_graphrag_bench_input.py \
  --dataset-path datasets/bioasq \
  --output-dir generated/ragu_bioasq \
  --index-model gpt-oss-20b
```

See [natural_rag_evals/README.md](natural_rag_evals/README.md) for input schemas,
judge configuration, indexing-cost reports and shared cluster evaluation.

## Cluster and local workflows

Heavy indexing runs on the NSU SLURM cluster. Before a long run, estimate its GPU
cost and risk, then smoke-test on `bl_tiny` (about 20 minutes on one GPU). Cluster
compute nodes have no internet access; model weights and caches must be local.
Do not use Docker there, and allow for slow networked filesystems
(`--qdrant-timeout 120` where applicable).

- Shared LightRAG/FastGraphRAG orchestration and judging:
  [natural_rag_evals/cluster/README.md](natural_rag_evals/cluster/README.md)
- RAGU cluster jobs: [engines/ragu/README.md](engines/ragu/README.md#cluster-runs)
- Wikontic cluster setup, presets, export and troubleshooting:
  [engines/wikontic/cluster/README.md](engines/wikontic/cluster/README.md)
- Local answering from exported Wikontic bundles:
  [engines/wikontic/local/README.md](engines/wikontic/local/README.md)
- RAGU decision-model experiments:
  [engines/ragu/local/README.md](engines/ragu/local/README.md)

## Self-check without GPU or LLM calls

```bash
python scripts/validate_repo.py --skip-loaders
python examples/legacy_smoke.py --dry-run
```

The first command parses Python and shell files across the migrated layout and
can also validate dataset loaders. The second prints the canonical commands.

## Dashboard

```bash
uv run --locked --extra dashboard python natural_rag/dashboard.py
```

The Dash UI browses run results.
