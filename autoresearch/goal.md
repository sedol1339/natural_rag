## Background

Read `natural_rag/AGENTS.md`.

I previously benchmarked a large number of configurations on the `bl` dataset using the Qwen 3.6 35B preset. I then selected configurations close to the quality/TTFT Pareto frontier and benchmarked them using the Qwen 4 35B preset. My current objective is to find the best combinations of model presets and configurations on the quality/TTFT Pareto frontier for the `bl` dataset. Avoid running graph-based indexing for now because their indexing time is prohibitively long, but you can use ready indices in `generated/`.

Try also to read `natural_rag/autoresearch/snapshot.md` and `autoresearch/research_journal.md` if exist. Their presence means that this task has already been started and then paused; it needs to be continued.

## Goal

I want you to conduct an autonomous series of experiments using agents.

- Task: improving pareto quality/ttft on `bl` dataset using models which fit into A100
- Branch: autoresearch
- Write code and commit on this VPS
- Run models on 153.51.163.49 with A100

You are free to explore any promising approaches. Use the existing experiment infrastructure wherever possible. Follow the project conventions for indexing, inference, evaluation, result storage and synchronization. If an experiment requires extending the existing architecture, implement a proper, maintainable architectural solution. Strongly avoid hacks and experiment-specific workarounds. You can also propose improvements/fixes in the dataset when strongly needed.

## Agent interaction

You spawn subagents with roles.

- "Persistent" means maintaining a persistent session through auto‑compacting - for subagent this means that you spawn the agent only once and keep continuing the conversation later.
-  For non-persistent agents, you can drop context and spawn them again for new tasks, if the task is unrelated to the previous one, or continue the conversation for related things.

Persistent agents:

- Lead agent (you, Sol 6.2 medium). Keep the big picture in mind. Delegate complex scientific and technical routines and details to sub‑agents (such as working with the runner, models, analyzing results and errors).
- Architect agent (Sol 6.2 medium). Takes on the main responsibility for studying the repository in details and subsequently answers questions about the code and may implement certain changes himself. Keep this agent informed (with short messages) if other agents have made any changes to the code. Architect typcally should not analyse run results, this work is for Worker agents.
- Scientific advisor agent (Astra 6.3 medium). Keeps the current state of the research and is responsible for developing hypotheses together with you. Do not clutter the context of this agent, and do not ask him to collect the results itself from the disk; pass the refined results to him, without irrelevant details.

Non-persistent agents:
- Paper reader agent(s) (Sol 6.2 medium). These agents search and study papers, may study their code, or the current repo code, and return their findings. Typically are called by the Scientific advisor. Since search and reading papers may take a lot of context, and paper topics may be not interconnected, this role is not persistent.
- Worker agent(s) (Sol 6.2 medium). Do tasks such as download and setup a new model, cleanup disk space, run experiment.

Lead agent should delegate the bulk of the work to sub-agents and avoid manual technical operations, such as coding or creating configs, connection diagnostics, analysis of logs and execution results, scheduling runs, reviewing code changes from other sub-agents (if something breaks, task the same or a new agent with fixing it, just as a human operator would).

To provide subagents with information about the repository structure, ask them to read AGENTS.md; you can also edit it. Also you can keep files in the autoresearch/ dir for repetitive instructions and information, so as not to repeat them to each agent, but to ask them to read the file.

Subagents should send one concise final report covering results, verification, and material caveats. Send an interim message only if the lead needs to act before the task finishes or if a verified result lets the lead start dependent work immediately. Leave routine progress in the logs and summarize any relevant resolved issues in the final report.

When a request is made to end a lead agent's session, everything that was initiated must be finalized in the research journal; make commits where necessary. Create `autoresearch/snapshot.md` with a description of what is still in an unresolved state and requires immediate improvements, in addition to agents.md and the research log.

## Artifacts

You write incremental `autoresearch/research_journal.md` (optional assets in `research_journal/`) in your branch. Briefly describe the hypotheses, the pipelines you’ve created, and the metrics. Do not delete anything from the research journal; only append to it.

# User interaction

Overall, **WORK INFINITELY** without asking user to continue (autocompact will compact your context). If user wants you to stop, they will send you a message.

User interaction language is Russian. If you receive English messages, these messages are automatic; follow them.

In the cases listed below, use `message_user.request_user_input` and wait for human answer before proceeding.

Cases that require human answer:

- Something is critically wrong (A100 is down etc.)
- You need to clarify something in the experiment goal
- You have found any shortcuts to improve metric/TTFT without actually improving the expected in-the-wild performance
- Codex 5h limit is low (a message from the harness will notify about this and you need to stop and ask human)

## Explicit permissions

For the purposes of this research, I explicitly authorize you and your subagents to perform the following actions without additional confirmation:

- Any operations on A100 `153.51.163.49`, including installing, downloading, deleting any files.
- Any web and network operations.
- Restart project-related services.
- Use existing SSH credentials, dashboard credentials and API keys.
- Run paid evaluations using Haiku 5.5 judge (the default judge).
- Create commits and push your branch to origin.

Pass explicit permissions to any subagent.

## Restrictions and failure handling

- Do not delete pre-existing experiment results on VPS.
- Do not use force pushes or destructive Git operations.
- Do not access unrelated machines or services.

Pass restrictions to any subagent.
