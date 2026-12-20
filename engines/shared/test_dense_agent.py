from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from components.dense import DenseServer
from components.agent import AgentServer


class DenseAgentTest(unittest.TestCase):
    @patch("natural_rag_evals.agent_sandbox.agent.Sandbox")
    @patch("natural_rag_evals.agent_sandbox.agent.complete")
    @patch("natural_rag_evals.rest_api_rag.dense.DenseRetriever.embed")
    def test_dense_context_before_bash_after_restart(self, embed, complete, sandbox):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            opts = Namespace(guide_model=None, guide_dir=None, mode="plain", roc=False, no_description=False, index_dir=root / "plain", sandbox_socket="", host="127.0.0.1",
                             port=0, tools=["bash"], max_steps=2, max_calls=1, llm_model="test",
                             dense_top_k=None, dense_dir=root / "dense", bm25_dir=None,
                             openai_api_key="test", openai_base_url="http://localhost/v1", require_first_tool=True, embed_model="embed",
                             embed_base_url="http://localhost/v1", embed_api_key="test",
                             embed_query_prefix="", chunk_size=512, chunk_overlap=64)
            docs = [dict(id=str(i), title=None, metadata={"text_path": f"sub/{i}.md"},
                         text=f"  Document {i}  ") for i in range(12)]
            embed.side_effect = [np.array([[0, 1]] * 11 + [[1, 0]]), np.array([[1, 0]])]
            with AgentServer(opts) as server:
                index = server.build(dict(documents=docs, params={}))
            with DenseServer(("127.0.0.1", 0), opts.dense_dir, opts) as server:
                server.build(dict(documents=[dict(doc, metadata={}) for doc in docs], params={}))
            opts.dense_top_k = 10
            opts.mode = "agent"
            self.assertEqual((opts.index_dir / "docs/sub/11.md").read_text(), docs[11]["text"])
            call = {"id": "1", "function": {"name": "bash", "arguments": '{"command":"cat docs/sub/11.md"}'}}
            sandbox.return_value.side_effect = [{"ok": True}, {"output": docs[11]["text"]}]
            complete.side_effect = [{"choices": [{"message": msg}]} for msg in
                                    ({"tool_calls": [call]}, {"content": "done"})]
            with AgentServer(opts) as server:
                result = server.answer(dict(index_id=index["index_id"], question="which?", params={}))
                self.assertEqual(embed.call_count, 2)
                embed.assert_called_with(["which?"])
                context = result["extra"]["context"]
                self.assertEqual([x["doc_id"] for x in context], ["11", *map(str, range(9))])
                self.assertEqual(context[0]["file"], "docs/sub/11.md")
                first = complete.call_args_list[0]
                self.assertEqual(first.kwargs["tool_choice"], "required")
                self.assertEqual(json.loads(first.args[1][1]["content"].split("\n", 1)[1]), context)
                self.assertEqual(first.args[1][2]["content"], "which?")
                self.assertEqual(sandbox.return_value.call_count, 2)
            manifest = opts.dense_dir / "index/manifest.json"
            data = json.loads(manifest.read_text())
            data["corpus_fingerprint"] = "other"
            manifest.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Different corpus"):
                AgentServer(opts)
