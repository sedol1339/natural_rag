"""Offline integration test with Docker and a fake Chat Completions server."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading


class Model(BaseHTTPRequestHandler):
    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/embeddings":
            data = [{"index": i, "embedding": [1.0, 0.0]} for i in range(len(request["input"]))]
            self.respond({"data": data})
            return
        assert self.path == "/v1/chat/completions"
        messages = request["messages"]
        if messages[-1]["role"] == "tool":
            results = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
            assert all(r["exit_code"] == 0 and r["output"] for r in results), results
            msg = {"role": "assistant", "content": "Проверено"}
        else:
            tools = {tool["function"]["name"] for tool in request["tools"]}
            args = {
                "bash": {"command": "test ! -e /tmp/old && touch /tmp/old && "
                         "test -z \"$OPENAI_API_KEY\" && ! touch /ipc/test && ! touch /corpus/test && "
                         "rg --files docs | head -100"},
                "grep": {"pattern": "docs/Basic Guide"},
                "read_file": {"path": "docs/Basic Guide to Survival.md", "start": 1, "end": 5},
                "list_files": {},
                "python": {"code": "print(2+2)"},
            }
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
source engines/agent/configs/$1.sh
# Substitute the test HTTP server for the local model launcher.
configure_llm_proxy() { :; }
serve_models() { LLM_PROXY_URL=http://127.0.0.1:$LLM_PORT; }
stop_models() { :; }
source runs/set_paths.sh
INDEX_DIR=$TEST_DIR/index
WORK_DIR=$TEST_DIR/work
run_rest_api
unset LLM_PROXY_URL
name=$engine_container
if [[ $1 == agent_bash_thinking || $1 == dense_agent_bash_tools ]]; then
  python -m natural_rag_evals index --url "$url" --dataset "$DATASET_NAME" --index-timeout 0
fi
python -m natural_rag_evals infer --url "$url" --dataset "$DATASET_NAME" --limit-questions 2 --answers "$TEST_DIR/$1"
test ! -f "$INDEX_DIR/test"
stop_rest_api
test -z "$(docker ps -aq --filter name="$name")"
"""

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, HTTPServer(("127.0.0.1", 0), Model) as model:
        threading.Thread(target=model.serve_forever, daemon=True).start()
        for mode in ("agent_bash_thinking", "agent_grep", "agent_python", "dense_agent_bash_tools"):
            env = dict(os.environ, LLM_PORT=str(model.server_port), MODELS_DIR=tmp,
                       OPENAI_API_KEY="dummy", TEST_DIR=tmp)
            subprocess.run(["bash", "-c", SCRIPT, "test", mode], env=env, check=True)
            assert (Path(tmp) / mode / ".done").exists()
            traces = list((Path(tmp) / mode).glob("[0-9]*.json"))
            assert len(traces) == 2
            assert all(json.loads(p.read_bytes())["extra"]["steps"][0]["tools"] for p in traces)
            if mode == "dense_agent_bash_tools":
                assert all(len(json.loads(p.read_bytes())["extra"]["context"]) == 10 for p in traces)
        model.shutdown()
