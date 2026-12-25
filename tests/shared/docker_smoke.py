"""Offline integration test with Docker and a fake Chat Completions server."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading


class Model(BaseHTTPRequestHandler):
    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/embeddings":
            data = [{"index": i, "embedding": [1.0, float(text.startswith(("ROC test", "rocsubneedle")))]}
                    for i, text in enumerate(request["input"])]
            if len(data) == 1:
                data[0]["embedding"] = [1.0, 1.0]
            self.respond({"data": data})
            return
        if self.path == "/v1/rerank":
            self.respond({"results": [
                {"index": i, "relevance_score": 1.0 if "rocsubneedle" in text else 1 / (2 + i)}
                for i, text in enumerate(request["documents"])
            ]})
            return
        assert self.path == "/v1/chat/completions"
        messages = request["messages"]
        if any(t["function"]["name"] == "run_subagents" for t in request.get("tools", [])):
            assert request["model"] == "moonshotai/kimi-k3"
            if messages[-1]["role"] == "tool":
                results = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
                assert results[0]["exit_code"] == 0 and results[-1]["completed_this_session"] == 20
                msg = {"role": "assistant", "content": "done"}
            else:
                command = ("test ! -e /workspace/llms.txt && ! touch docs/test && "
                           "echo entry > /workspace/README.md && echo guide > /workspace/llms.txt && "
                           "echo helperword > /workspace/helper && "
                           "echo rocsubneedle tough enemies early realm exploration > /workspace/final/topic.md")
                calls = [("bash", {"command": command})] + [
                    ("run_subagents", {"tasks": [f"check helper {i}" for i in range(start, start + 10)]})
                    for start in (0, 10)
                ]
                msg = {"role": "assistant", "content": None, "tool_calls": [
                    {"id": str(i), "type": "function",
                     "function": {"name": name, "arguments": json.dumps(args)}}
                    for i, (name, args) in enumerate(calls)
                ]}
        elif messages[0]["content"].startswith("Solve one focused research task"):
            assert request["model"] == "Qwen3.6-35B-A3B"
            assert {t["function"]["name"] for t in request["tools"]} == {"bash", "search"}
            if messages[-1]["role"] == "tool":
                assert json.loads(messages[-2]["content"])["exit_code"] == 0
                assert json.loads(messages[-1]["content"])["passages"][0]["file"] == "/workspace/helper"
                msg = {"role": "assistant", "content": "found"}
            else:
                command = ("grep -Fx helperword /workspace/helper && cat 'docs/Basic Guide to Survival.md' >/dev/null && "
                           "! touch /workspace/helper && ! touch docs/test")
                msg = {"role": "assistant", "content": None, "tool_calls": [
                    {"id": name, "type": "function",
                     "function": {"name": name, "arguments": json.dumps(args)}}
                    for name, args in [("bash", {"command": command}), ("search", {"query": "helperword"})]
                ]}
        elif "tools" not in request:
            prompt = json.loads(messages[-1]["content"])
            assert prompt["passages"]
            if "llms.txt" in prompt:
                assert prompt["llms.txt"] == "Проверено"
            elif any(p["doc_id"].startswith("rocsub:") for p in prompt["passages"]):
                assert "rocsubneedle" in prompt["passages"][0]["text"]
            else:
                assert prompt["passages"][0]["text"] == "ROC test 20"
            msg = {"role": "assistant", "content": "Проверено"}
        elif messages[-1]["role"] == "tool":
            results = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
            for result in results:
                if "passages" in result:
                    assert 0 < len(result["passages"]) <= 5
                    assert all(p["file"].startswith("docs/") and "bm25_score" in p for p in result["passages"])
                else:
                    assert result["exit_code"] == 0 and result["output"], result
            msg = {"role": "assistant", "content": "Проверено"}
        else:
            tools = {tool["function"]["name"] for tool in request["tools"]}
            args = {
                "bash": {"command": "test ! -e /tmp/old && touch /tmp/old && "
                         "test -z \"$OPENAI_API_KEY\" && ! touch /ipc/test && ! touch /corpus/test && "
                         "rg --files docs | head -100"},
                "search": {"query": "swamp mummy rare drops", "top_k": 5},
                "grep": {"pattern": "docs/Basic Guide"},
                "read_file": {"path": "docs/Basic Guide to Survival.md", "start": 1, "end": 5},
                "list_files": {},
                "python": {"code": "print(2+2)"},
            }
            if messages[1]["content"].startswith("llms.txt") and "guide" in messages[1]["content"]:
                assert messages[2]["content"].startswith("Retrieved passages")
                assert "docs/autosummary_topic.md" in messages[2]["content"]
                assert request["tool_choice"] == "auto" and request["max_completion_tokens"] == 4096
                assert tools == {"bash", "search"}
                args["bash"]["command"] += " && grep -F rocsubneedle docs/autosummary_topic.md"
                args["search"] = {"query": "rocsubneedle"}
            if match := re.match(r"Reason over the corpus, session (\d+) of 20", messages[-1]["content"]):
                i = int(match[1])
                assert request["model"] == "moonshotai/kimi-k3"
                assert len(messages) == 2 and tools == {"bash"}
                assert "sed -i" in request["tools"][0]["function"]["description"]
                args["bash"]["command"] = f"""set -e
cd docs
grep -Fx Проверено _llms.txt
if [ {i} = 1 ]; then
    test ! -e autosummary_todo.txt
    cat > autosummary_topic.txt <<'EOF'
ROC test 0
EOF
else
    grep -Fx {i - 1} autosummary_todo.txt
fi
grep -Fx 'ROC test {i - 1}' autosummary_topic.txt
sed -i 's/test {i - 1}/test {i}/' autosummary_topic.txt
echo {i} | tee autosummary_todo.txt
"""
            elif "autosummary_*.txt" in messages[0]["content"]:
                assert "Проверено" in messages[1]["content"]
                assert "ROC test 20" not in messages[2]["content"]
                args["bash"]["command"] += (" && grep -Fx 'ROC test 20' roc/autosummary_topic.txt"
                                           " && ! touch roc/autosummary_topic.txt")
            msg = {"role": "assistant", "content": None, "tool_calls": [
                {"id": name, "type": "function",
                 "function": {"name": name, "arguments": json.dumps(args[name])}}
                for name in sorted(tools)
            ]}
        self.respond({"choices": [{"message": msg}]})

    def respond(self, payload):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode())


SCRIPT = """
set -euo pipefail
source runs/common.sh
ENGINE_PORT=$(python -c 'import socket; print(socket.create_server(("127.0.0.1", 0)).getsockname()[1])')
url=http://127.0.0.1:$ENGINE_PORT
DATASET_NAME=bl_tiny
source engines/shared/configs/$1.sh
load_model_preset Qwen3.6_35B_preset engines/shared/configs/$1.sh
if [[ $1 == rocsub ]]; then AGENT_ROC_ITERATIONS=1; fi
# Substitute the test HTTP server for the local model launcher.
configure_llm_proxy() { :; }
serve_models() { LLM_PROXY_URL=http://127.0.0.1:$LLM_PORT; }
stop_models() { :; }
repo=$PWD
cd "$TEST_DIR"
source "$repo/runs/set_paths.sh"
run_rest_api
unset LLM_PROXY_URL
name=$engine_container
mode=$INDEX_MODE
if [[ $mode != shared ]]; then
  python -m natural_rag index --url "$url" --dataset "$DATASET_NAME" --index-timeout 0 --run-dir "$OUTPUT_DIR"
  test -f "$INDEX_DIR/.done"
fi
if [[ $mode == replace ]]; then
  stop_rest_api
  test -z "$(docker ps -aq --filter name="$name")"
  test ! -e "$OUTPUT_DIR/use_index.txt"
  use_own_index
  run_rest_api
  unset LLM_PROXY_URL
  name=$engine_container
  mounts=$(docker inspect -f '{{range .Mounts}}{{println .Source}}{{end}}' "$name")
  [[ $mounts == *"/$CONFIG_NAME/index"* && $mounts != *"/plain/index"* && $mounts != *"/roc/index"* ]]
fi
if [[ $mode == shared ]]; then test ! -e "$OUTPUT_DIR/index"; fi
if [[ $mode != own ]]; then
  python -m natural_rag infer --url "$url" --dataset "$DATASET_NAME" --limit-questions 2 --answers "$ANSWERS_DIR"
fi
if [[ $1 == rocsub ]]; then
  grep -Fx guide "$INDEX_DIR/llms.txt"
  grep -F rocsubneedle "$INDEX_DIR/docs/topic.md"
  test ! -e "$INDEX_DIR/docs/helper"
  test -f "$WORK_DIR/rocsub/01/task-020.json"
  grep -E 'ROCsub session 1/1 finished .*opened_docs=(1/12|unavailable\\(inotify watch limit\\)).*subagents=20 completed=20 .*bm25_queries=20' "$server_log"
fi
if [[ $1 == roc ]]; then
  test ! -e "$INDEX_DIR/docs/_llms.txt"
  test ! -e "$INDEX_DIR/docs/autosummary_todo.txt"
  test ! -e "$runtime_dir/workspace/docs"
  test -f "$WORK_DIR/roc/20.json"
  grep -q 'docs/autosummary_topic.txt' "$INDEX_DIR/catalog.jsonl"
fi
test ! -f "$INDEX_DIR/test"
stop_rest_api
test -z "$(docker ps -aq --filter name="$name")"
"""

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, HTTPServer(("127.0.0.1", 0), Model) as model:
        threading.Thread(target=model.serve_forever, daemon=True).start()
        root = Path(tmp) / "generated/bl_tiny/Qwen3.6_35B_preset"
        (Path(tmp) / "engines").symlink_to(Path("engines").resolve())
        (Path(tmp) / "datasets").symlink_to(Path("datasets").resolve())
        owners = ("plain", "dense_512", "bm25", "llms", "roc", "rocsub")
        for mode in (*owners, "dense_512_bm25_rerank_llms", "dense_512_roc_rerank", "agent_bash_thinking", "agent_grep_thinking",
                     "agent_python_thinking", "agent_comb_bash_tools", "agent_comb_bash_tools_bm25",
                     "agent_comb_rocsub_bash_thinking_bm25", "dense_512_bm25_rocsub_rerank_llms",
                     "bm25_rocsub", "dense_512_rocsub",
                     "agent_dense_bash_tools", "agent_dense_bash_tools_roc"):
            env = dict(os.environ, LLM_PORT=str(model.server_port), MODELS_DIR=tmp,
                       OPENAI_API_KEY="dummy", TEST_DIR=tmp, PYTHONPATH=str(Path.cwd()))
            subprocess.run(["bash", "-c", SCRIPT, "test", mode], env=env, check=True)
            if mode in owners:
                assert not (root / mode / "answers").exists()
                continue
            answers = root / mode / "answers"
            assert (answers / ".done").exists()
            traces = [json.loads(p.read_bytes())["extra"] for p in answers.glob("[0-9]*.json")]
            assert len(traces) == 2
            if mode.startswith("agent"):
                assert all(t["steps"][0]["tools"] for t in traces)
            elif mode in ("bm25_rocsub", "dense_512_rocsub"):
                assert all("rerank_score" not in c for t in traces for c in t["context"])
            else:
                assert all("rerank_score" in t["context"][0] for t in traces)
            if mode == "dense_512_roc_rerank":
                assert all(t["context"][0]["doc_id"] == "roc:autosummary_topic.txt" for t in traces)
                assert all(any(not c["doc_id"].startswith("roc:") for c in t["context"]) for t in traces)
                manifest = json.loads((root / mode / "index/index/manifest.json").read_bytes())
                assert manifest["index_sources"] == {
                    owner: json.loads((root / owner / "index/manifest.json").read_bytes())["index_id"]
                    for owner in ("plain", "roc")
                }
            if mode in ("dense_512_bm25_rocsub_rerank_llms", "bm25_rocsub", "dense_512_rocsub"):
                assert all(t["context"][0]["doc_id"] == "rocsub:topic.md" for t in traces)
                assert all(any(not c["doc_id"].startswith("rocsub:") for c in t["context"]) for t in traces)
            if mode == "agent_comb_rocsub_bash_thinking_bm25":
                for trace in traces:
                    hits = trace["steps"][0]["tools"][1]["result"]["passages"]
                    assert [p["file"] for p in hits] == ["docs/autosummary_topic.md"]
                    assert any(p["file"] == "docs/autosummary_topic.md" and "rerank_score" in p
                               for p in trace["context"])
            if mode.startswith("agent_comb"):
                expected = ["bash", "search"] if mode.endswith("_bm25") else ["bash"]
                assert all(t["tools"] == expected for t in traces)
                assert all("rerank_score" in c for t in traces for c in t["context"])
            if mode.startswith(("agent_dense", "agent_comb")):
                assert all(len(t["context"]) == 10 for t in traces)
                assert all(c["file"].startswith("docs/") for t in traces for c in t["context"])
        assert not (root / "bm25/index/docs").exists()
        assert not (root / "llms/index/docs").exists()
        model.shutdown()
