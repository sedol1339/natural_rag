# The Betweenlands RAG benchmark

How much does retrieval help an LLM answer questions that come up during play?
This benchmark uses the wiki for **The Betweenlands**, a Minecraft mod, and
questions a player recorded while playing. Many answers require combining
facts from several wiki pages.

[Explore the results](http://46.8.218.150:8052/dashboards/bl/) ·
[Browse the dataset](datasets/bl/) ·
[Run an experiment](AGENTS.md#running-engines-on-datasets)

The [corpus](datasets/bl/docs/) contains **752 documents** of roughly 600,000
tokens in total, equivalent to about 1,150 pages of text. Of the 138 questions
in [questions.yaml](datasets/bl/questions.yaml), **124 have scoring rubrics**.
People wrote the questions and rubrics by hand, then reviewed them with LLM
assistance. A further review with Astra helped refine the rubrics for 42 of
the 124 questions and clarify the wording of five questions.

The setting tests how well a system can use specialized knowledge. Without
access to the wiki, GPT-6 Luna scored 26.7% and GPT-6.3 Astra scored 52.9%.
With access to the corpus, an Astra agent reached 90.2%. The benchmark leaves
more room to distinguish between systems that run on a single GPU.

## What counts as a good answer?

> Is there anything for night vision without nausea?

The [reference answer for question 45](datasets/bl/questions.yaml#L1126-L1165)
lists three options. Brew of the Cat's Eye grants Night Vision for 2 minutes
to 8 minutes 40 seconds. Shaman's Brew lasts 20 seconds. Amphibious Armor
with the Anadia Eye upgrade grants Night Vision **only underwater**.

An LLM judge checks each criterion independently. The longer-lasting brew
earns half the available points, and the armor only earns credit if the
answer explains its limitation.

| Rubric ID | Criterion | Points | Reviewer comment |
|---|---|---:|---|
| 0 | Mention Brew of the Cat's Eye. | +2 | It lasts longer than Shaman's Brew, so it matters more here. |
| 1 | Mention Shaman's Brew. | +1 | |
| 2 | Mention Amphibious Armor with the Anadia Eye upgrade and specify that it works only underwater. | +1 | |
| 3 | Optionally mention Bulb-Capped Mushrooms. | 0 | They cause the nausea the player wants to avoid. |
| 4 | Incorrectly list another source of Night Vision. | −1 | |

<details>
<summary>Question metadata and source locations</summary>

The question's `metadata.reasoning_type` is `factual`. The three entries in
`relevant` include a repeated location in the original YAML.

| Document (`doc_id`) | Text or section marker (`loc`) |
|---|---|
| Bulb-Capped Mushroom | `They also grant the` |
| Bulb-Capped Mushroom | `They also grant the` |
| Amphibious Armor | `<Upgrades>` |

</details>

For each question, we add the points for all matching criteria, floor the
sum at zero, and divide by the maximum positive score. An answer that names
both brews and gives no other options earns 3 out of 4 points, or 75%.
**Mean quality** is the average of these percentages across the 124 scored
questions. Each question carries equal weight.

## Results

The [interactive dashboard](http://46.8.218.150:8052/dashboards/bl/) shows
configuration details, answers, judge verdicts, model requests and timing
waterfalls. The table highlights selected runs on one 80 GB NVIDIA A100.

| Model | Pipeline | Mean quality | Median TTFT |
|---|---|---:|---:|
| Qwen3.6-35B-A3B | [Dense + BM25, reranked](engines/shared/configs/dense_512_bm25_rerank.sh) | 58.1% | 0.59 s |
| Qwen3.6-35B-A3B | [Same retrieval with a Bash and BM25 agent](engines/shared/configs/agent_comb_bash_thinking_bm25.sh) | 74.5% | 0.71 s |
| Qwen3.6-35B-A3B | [Agent prompted to search again and verify](engines/shared/configs/agent_comb_bash_thinking_plus2_bm25.sh) | **75.2%** | 1.08 s |
| Qwen4-35B-A3B | [Full corpus before the question, thinking enabled](engines/shared/configs/longcontext_qwen4_post_thinking.sh) | 81.3% | 0.43 s |
| Qwen4-35B-A3B | [Dense + BM25 with a Bash and BM25 agent](engines/shared/configs/agent_qwen4_comb_bash_thinking_bm25.sh) | **84.4%** | 2.32 s |

End-to-end **time to first token (TTFT)** starts when the client sends the
question and ends at the first token of the final model call. It includes
retrieval, queueing and earlier tool calls. The first token can be a reasoning
or control token. Medians use available timings across all 138 questions.

![Mean quality versus median TTFT for 46 of 53 Qwen3.6 pipelines. Agents with dense and BM25 retrieval lead the high-quality end of the Pareto frontier.](pareto.png)

### What worked on Qwen3.6?

**Give the agent a useful starting point.** The best Qwen3.6 pipeline retrieves
30 chunks each with vector search and BM25, merges the rankings with reciprocal
rank fusion, then reranks the top 30. The agent sees the best 10 chunks in
its initial prompt and can use Bash or BM25 to investigate gaps. The indexes
are quick to build and reusable across agent variants.

The standard agent scored 16.4 percentage points above the standalone
reranked pipeline at an additional 0.12 seconds of median TTFT. These runs
also differ in prompting and generation settings. The agent often answered
immediately or after one tool call. Bash-only agents and retrieval-only
pipelines overlapped in quality and latency. Tool calls take time, as does
processing a long prompt of retrieved passages.

**A short wiki guide often helped.** In one Bash session, Kimi K3 wrote an
[`llms.txt` guide](engines/shared/configs/llms.sh) for inclusion in every
prompt. Adding it to the reranked dense and BM25 pipeline raised quality
from 58.1% to 62.5%. Gains varied by pipeline. More elaborate indexing with
multiple Kimi sessions and Qwen subagents writing extra documents for vector
search showed no consistent advantage.

**GraphRAG results varied widely.** Building graphs took substantial time
even with parallel model calls. Several engines needed fixes for context
overflows or malformed JSON during indexing. In these runs, graph pipelines
generally took longer to return a first token than the leading hybrid agents
and scored lower.

### How much does prompt order matter on Qwen4?

With the full wiki in context and thinking disabled, median TTFT was
[40.94 seconds](engines/shared/configs/longcontext_qwen4_pre.sh) when the
question appeared before the corpus and again at the end. Placing the
[question only at the end](engines/shared/configs/longcontext_qwen4_post.sh)
brought it down to **0.42 seconds**. The fixed prefix lets vLLM reuse the
cached keys and values for roughly 600,000 tokens across questions. This
median reflects repeated queries against the same corpus. We tested only
a subset of pipelines on Qwen4.

## Experimental framework

[Engines](engines/) run in Docker and expose a common
[REST API](AGENTS.md#rest-api-contract) for indexing and answering questions.
The repository includes dozens of configurations for dense retrieval, BM25,
reranking, graph search, agents, long context and combinations of these
methods. A [model proxy](AGENTS.md#http-model-proxy-and-logs) records requests
and responses for debugging.

The main comparison uses Qwen3.6-35B-A3B for generation during indexing and
inference, `gte-multilingual-base` for embeddings and `Qwen3-Reranker-0.6B`
for reranking where applicable. Some pipelines use Kimi K3 for a fixed number
of corpus-wide indexing sessions. Separate runs explore other models. The
default judge is Claude Haiku 5.5. The [evaluation code](AGENTS.md#answer-evaluation)
limits answers to 1,200 characters for judging.

To get started, follow the [installation instructions](AGENTS.md#installation)
and [engine setup](engines/shared/README.md). Use [`bl_tiny`](datasets/bl_tiny/)
for a smoke test and `bl` for the full benchmark. The
[results dashboard guide](AGENTS.md#results-dashboard) explains how to inspect
your own runs.

## Scope and limitations

The [revision history](datasets/bl_history/) contains 17,636 document
revisions. You can [load dated snapshots](AGENTS.md#dataset-format) to test
incremental index updates, which can be particularly challenging for graph
indexes. All questions target the latest snapshot. The rubrics do not assess
whether an answer was correct at an earlier date.

The wiki is relatively easy to search and fits within a million-token context
window. Results may differ on larger collections, especially those with PDF
extraction errors, image-dependent answers, extensive numerical tables, many
near-duplicate documents or conflicting information from different dates.
