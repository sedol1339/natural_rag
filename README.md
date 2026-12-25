# The Betweenlands RAG benchmark

![Mean quality vs. median inference TTFT](pareto.png)

This repo provides a RAG benchmark with the following stats:

- 752 documents (~1,150 pages of text, or ~600K tokens)
- 138 questions, 124 with evaluation criteria
- Fully manual collection
- Thorough verification with LLM assistance

The benchmark covers the computer games domain (The Betweenlands mod for Minecraft) and was compiled according to the following criteria:

1. **Little-known corpus.** Without access to the corpus, Luna 6 scores 26.7% and Astra 6.3 scores 52.9%.
2. **Real-world use case.** A player collected the questions during a playthrough, so their distribution approximates real-world usage. Many questions require multiple documents to answer.
3. **Rubric-based evaluation.** The LLM judge's assessment is broken down into criteria that are easy to verify.
4. **Expert verification.** All questions and criteria were written by humans and thoroughly checked by hand with LLM assistance.
5. **Corpus revision history** (17,636 edits) makes it possible to test incremental updates to the knowledge base, which can be challenging for GraphRAG approaches. However, all questions refer to the latest version of the corpus.

**Limitations.** The corpus is limited in size (<1M tokens), and its characteristics may or may not match your actual use case. The corpus is a project wiki where the information you need is relatively easy to find. Compared with real-world corpora, it lacks PDF parsing errors, images, large numbers of numerical tables, large amounts of homogeneous information, and information that contradicts itself over time.

**Example sample**

<!-- BL example: start -->
<table align="center" width="90%">
<tr><th align="left" width="40%">Question</th><th>Score</th><th align="left">Evaluation criteria</th></tr>
<tr>
<td valign="top" rowspan="5">
<p><strong>Is there anything for night vision without nausea?</strong></p>
<p>Reasoning type: <code>factual</code></p>
<strong>Reference answer</strong>
<p>First, Brew of the Cat's Eye provide Night Vision for 2:00-8:40. Second, Shaman's Brew provides Night Vision for 20 seconds. Third, Amphibious Armor with the Anadia Eye upgrade provides Night Vision underwater.</p>
</td>
<td valign="top" align="center"><strong>+2</strong></td>
<td>Mention Brew of the Cat's Eye.<br><em>Comment: A long-lasting source, comparing to the Shaman's Brew that gives nigh vision briefly, so is more important to mention.</em></td>
</tr>
<tr>
<td valign="top" align="center"><strong>+1</strong></td>
<td>Mention Shaman's Brew.</td>
</tr>
<tr>
<td valign="top" align="center"><strong>+1</strong></td>
<td>Mention Amphibious Armor with the Anadia Eye upgrade, making sure to clarify that it gives nigh vision only underwater.</td>
</tr>
<tr>
<td valign="top" align="center"><strong>0</strong></td>
<td>Optionally mention Bulb-Capped Mushrooms.<br><em>Comment: They give nausea the player is talking about.</em></td>
</tr>
<tr>
<td valign="top" align="center"><strong>-1</strong></td>
<td>Wrongly mention other sources not listed above.</td>
</tr>
<tr><th align="left">Relevant document</th><th colspan="2" align="left">Excerpts</th></tr>
<tr><td valign="top"><a href="datasets/bl/docs/Bulb-Capped%20Mushroom.md">Bulb-Capped Mushroom</a></td><td colspan="2">They also grant the…</td></tr>
<tr><td valign="top"><a href="datasets/bl/docs/Amphibious%20Armor.md">Amphibious Armor</a></td><td colspan="2">&lt;Upgrades&gt;…</td></tr>
</table>
<!-- BL example: end -->

# Experimental framework

RAG engines run in Docker and use a standardized REST API. Dozens of ready-to-use configs are provided (dense, BM25, GraphRAG, agentic, hybrid). An LLM proxy logs LLM requests for diagnostics. Your coding agent will figure out [how to run them](AGENTS.md).

The following methods were compared:

- Classical retrieval (vector search, BM25, reranker)
- GraphRAG engines
- Agentic approaches (Bash over the raw corpus)
- Long context (full corpus of 600K tokens)
- LLM summarization to enrich the corpus
- Hybrid approaches

Most experiments use `Qwen 3.6 35B`. Each pipeline uses the roles it needs.

- Qwen 3.6 35B A3B (fits on an A100) as the LLM for indexing and inference
- Kimi K3 (a large open model) for indexing in pipelines that use a fixed number of Bash sessions regardless of corpus size, e.g., generating `llms.txt` for the corpus in a single Bash session
- `gte-multilingual-base` as the embedding model
- `Qwen3-Reranker-0.6B` as the reranker

## Running a config with different models

Choose a config such as [`dense 512`](engines/shared/configs/dense%20512.sh)
and a [model preset](engines/model_presets.yaml) in the
[experiment runner](runs/runner/README.md). For manual runs, follow the
[setup instructions](AGENTS.md) and pass both names to
[`runs/all_experiments.sh`](runs/all_experiments.sh) before the optional dataset.

```bash
runs/all_experiments.sh 'dense 512' 'Qwen 3.6 35B' bl_tiny
runs/all_experiments.sh 'dense 512' 'Astra 6.3' bl_tiny
```

The second run uses Astra 6.3 via OpenRouter for inference and can reuse the
first run's vector index. OpenRouter requests incur charges. Both runs keep
their own answers in `generated/bl_tiny/<model_preset>/dense 512/answers/`.
`Qwen 4 35B` switches both standard indexing and inference to Qwen 4.
The cloud inference presets retain Qwen 3.6 for standard indexing and Kimi K3
for heavy indexing. The [dashboard](natural_rag/dashboard/README.md) groups
results by preset and pipeline type.

# Results

[All run results are available here](http://46.8.218.150:8052/dashboards/bl/):

- Configuration descriptions
- Answers for all questions and judge scores for the 124 questions with rubrics
- LLM request logs
- TTFT and request waterfall charts

## Main findings on the methods

**Best solution.** For Qwen 3.6 35B A3B, the best solution is an agent with Bash and BM25 search tools over the corpus, with classical retrieval results (vector search + BM25, RRF, reranker) included in the initial prompt. The [`agent comb bash thinking plus2 bm25`](engines/shared/configs/agent%20comb%20bash%20thinking%20plus2%20bm25.sh) config achieves 75.2% quality with a median end-to-end TTFT of 1.08 seconds (mean 4.37 seconds) and fast indexing.

**Agents vs. classical retrieval.** With Qwen 3.6, the Bash and BM25 agent ([`agent comb bash thinking bm25`](engines/shared/configs/agent%20comb%20bash%20thinking%20bm25.sh)) scored 74.5% vs. 58.1% for classical retrieval alone ([`dense 512 bm25 rerank`](engines/shared/configs/dense%20512%20bm25%20rerank.sh)), a difference of 16.4 percentage points at a similar median TTFT (0.71 vs. 0.59 seconds). Agents often make just 0 or 1 tool calls. Bash-only agents and classical retrieval alone are comparable in quality and TTFT. For classical retrieval, TTFT is driven by the long context, and for Bash agents, by command execution.

**Long context.** Including the entire corpus in the context (600K tokens) also worked very well with Qwen 4 35B A3B. Thanks to attention optimizations and KV caching, this fits on an A100 and yields a median end-to-end TTFT of just 0.43 seconds with the question after the corpus and thinking enabled ([`longcontext post thinking`](engines/shared/configs/longcontext%20post%20thinking.sh)). However, we did not conduct a full comparison with other approaches on Qwen 4.

**GraphRAG.** Indexing takes a long time in GraphRAG engines even with parallel requests, and the results for answer quality and TTFT are mediocre for the best performing engines. Quality also varies greatly from engine to engine. In almost every engine, we had to fix cases where a request exceeded the context window during indexing or Qwen 3.6 35B A3B returned malformed JSON.

**Corpus summarization.** Using a single Kimi K3 Bash session to generate a corpus summary file that is always included in the context at inference time usually improves quality. However, running multiple Kimi K3 sessions with Qwen subagents to generate additional files that might be useful for vector search has shown no noticeable benefit so far.

## Main findings on the benchmark

**Saturation and applicability.** The frontier agent Astra 6.3 scores 90.2%, which is close to saturation but falls short of it. However, the benchmark was designed for user scenarios with local LLMs rather than frontier models. For example, on a single A100, a Qwen 4 35B A3B agent scores 84.4%, and we managed to achieve 75.2% with Qwen 3.6 35B A3B.

**Lessons from data collection.** Even after careful data collection and expert review, an additional review by an LLM is extremely useful. Working with the Astra agent that analyzed the benchmark helped us refine the evaluation criteria for 42 of the 124 questions and make the question itself more specific in 5 cases.
