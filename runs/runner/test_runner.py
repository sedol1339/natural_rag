"""Run with .venv/bin/python -m unittest runs.runner.test_runner."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import os
import shlex
from pathlib import Path
from subprocess import run as run_command
from tempfile import TemporaryDirectory
import sys
from threading import Thread
import unittest
from unittest.mock import patch

from natural_rag.dashboard.server import STATIC, create_unix_server

from .__main__ import create_app
from .dashboards import Dashboards
from .queue import Conflict, JobInactive, Queue, catalog, flags, fingerprint, source_revision
from .transport import LAUNCH, POLL, STOP, Offline, Remote, clear_previous, publish, run_process
from .worker import Workers, evaluate, run


PRESET = "Qwen 3.6 35B"


def key(name):
    return f"{PRESET}/{name}"


def complete(path):
    for sub in ("index", "answers", "evals/haiku_5_5"):
        (path / sub).mkdir(parents=True, exist_ok=True)
        (path / sub / ".done").touch()
    (path / "index/manifest.json").write_text("{}")


class EngineLogTest(unittest.TestCase):
    def test_engine_output_reaches_runner_during_indexing(self):
        with TemporaryDirectory() as tmp:
            state = Path(tmp)
            result = run_command(["bash", "-euo", "pipefail", "-c", r'''
                export RUNNER_STATE=$1
                exec >>"$RUNNER_STATE/log" 2>&1
                source runs/common.sh
                init_engine_runtime 40
                engine_container=test-engine
                engine_image=test-image
                engine_docker_args=() docker_user_args=() aux_containers=()
                INDEX_DIR=$RUNNER_STATE/index index_dir=$RUNNER_STATE/index
                work_dir=$RUNNER_STATE/work
                docker() {
                    case $1 in
                        start)
                            echo 'Docker startup'
                            echo 'Docker stderr' >&2
                            echo 'Engine indexing' >>"$server_log"
                            until [[ -f $RUNNER_STATE/stop ]]; do sleep 0.05; done
                            echo 'Engine shutdown' >>"$server_log"
                            ;;
                        stop)
                            touch "$RUNNER_STATE/stop"
                            wait "$server_pid"
                            ;;
                    esac
                }
                curl() { return 0; }
                stop_models() { return 0; }
                start_engine
                for attempt in {1..100}; do
                    if grep -q 'Engine indexing' "$RUNNER_STATE/log"; then break; fi
                    sleep 0.05
                done
                grep -q 'Engine indexing' "$RUNNER_STATE/log"
                stop_rest_api
                test ! -e "$server_log"
            ''', "test", tmp], capture_output=True, timeout=15)
            log = (state / "log").read_text()
            self.assertEqual(result.returncode, 0, log)
            for line in ("Docker startup", "Docker stderr", "Engine indexing", "Engine shutdown"):
                self.assertEqual(log.splitlines().count(line), 1, log)


class LogApiTest(unittest.TestCase):
    def test_tail_and_incremental_reads(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        queue = Queue(root / "state", root / "generated")
        client = create_app(queue, None, "test-secret").test_client()

        def read(query):
            return client.get(f"/api/jobs/333/log?{query}", headers={
                "Authorization": "Bearer test-secret",
            }).get_json()

        self.assertEqual(read("tail=1"), {"text": "", "offset": 0})
        path = queue.state / "333.log"
        head = b"old\n" * 32768
        tail = b"new\n" * 32768
        path.write_bytes(head + tail)
        self.assertEqual(read("offset=0"), {"text": head.decode(), "offset": len(head)})
        latest = read("tail=1")
        self.assertEqual(latest, {"text": tail.decode(), "offset": len(head + tail)})
        line = "Готово\n"
        with path.open("ab") as log:
            log.write(line.encode())
        self.assertEqual(read(f"offset={latest['offset']}"), {
            "text": line, "offset": path.stat().st_size,
        })


class BuildInputsTest(unittest.TestCase):
    settings = "USE_INDEX=(plain:/index roc:/roc)\nREPLACE_INDEX=1\n"

    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("runs.runner.queue.ROOT", root))
        self.configs = root / "engines/shared/configs"
        self.configs.mkdir(parents=True)
        self.queue = Queue(root / "state", root / "generated")
        self.dataset = self.queue.generated / "bl_tiny" / PRESET
        self.dest = self.dataset / "combined"
        self.remote = Remote("gpu", {"SSH_USER": "oleg", "SSH_KEY": "key"})
        self.ready = {}
        for owner in ("plain", "roc"):
            (self.configs / f"{owner}.sh").write_text("INDEX_ONLY=1\n")
            directory = self.dataset / owner
            index = directory / "index"
            index.mkdir(parents=True)
            (index / ".done").touch()
            (index / "manifest.json").write_text(owner)
            self.ready[f"bl_tiny/{PRESET}/{owner}"] = fingerprint(directory)
        (self.configs / "combined.sh").write_text(self.settings)
        (self.configs / "consumer.sh").write_text("USE_INDEX=(combined:/index)\n")

    def test_dashboard_inputs_and_resume(self):
        workers = Workers(self.queue, lambda: (set(), {}))
        client = create_app(self.queue, workers, "test-secret").test_client()

        def state():
            return client.get("/api/state?dataset=bl_tiny", headers={"Authorization": "Bearer test-secret"}).json

        manifest = self.dataset / "roc/index/manifest.json"
        manifest.unlink()
        config = state()["configs"]["combined"]
        self.assertEqual(config["missing_inputs"], [key("roc")])
        self.assertFalse(config["flags"][0])
        manifest.write_text("roc")
        self.queue.submit("bl_tiny", key("combined"))
        snapshot = state()
        self.assertEqual(snapshot["configs"]["combined"]["missing_inputs"], [])
        self.assertEqual(snapshot["jobs"][0]["inputs"], key("plain") + "," + key("roc"))
        job = self.queue.claim("gpu")
        self.queue.update(job, stage="copy_index")
        self.assertIsNone(state()["jobs"][0]["inputs"])
        self.queue.update(job, status="done")
        complete(self.dest)
        self.queue.delete("bl_tiny", key("roc"), "all")
        self.queue.delete("bl_tiny", key("combined"), "infer")
        configs = state()["configs"]
        self.assertEqual(configs["combined"]["flags"], [True, False, False])
        self.assertEqual(configs["combined"]["resume"], "infer")
        self.assertEqual(configs["combined"]["missing_inputs"], [key("roc")])
        self.assertEqual(configs["consumer"]["missing_inputs"], [])
        self.queue.delete("bl_tiny", key("combined"), "all")
        self.assertEqual(state()["configs"]["combined"]["resume"], "index")

    def test_old_shared_index_does_not_count_as_own(self):
        self.dest.mkdir()
        (self.dest / "use_index.txt").write_text("plain\n")
        with self.assertRaises(Conflict):
            self.queue.submit("bl_tiny", key("combined"), resume=True)
        (self.dest / "use_index.txt").unlink()
        (self.dest / "index").symlink_to("../plain/index")
        with self.assertRaises(Conflict):
            self.queue.submit("bl_tiny", key("combined"), resume=True)

    def test_catalog_distinguishes_owners_and_rejects_bad_dependencies(self):
        info = catalog()
        self.assertIsNone(info["combined"]["base"])
        self.assertEqual(info["combined"]["build_base"], "plain,roc")
        self.assertEqual(info["consumer"]["base"], "combined")
        for invalid in ("REPLACE_INDEX=1", self.settings.replace("=1", "=2"),
                        self.settings.replace("/roc", "/output"), self.settings.replace("roc:", "consumer:")):
            with self.subTest(script=invalid), self.assertRaises(ValueError):
                (self.configs / "combined.sh").write_text(invalid)
                catalog()
        (self.configs / "combined.sh").write_text(self.settings + "INDEX_ONLY=1\n")
        self.assertTrue(catalog()["combined"]["index_only"])
        (self.configs / "combined.sh").write_text(self.settings + "INFER_ONLY=1\n")
        self.assertTrue(catalog()["combined"]["infer_only"])
        (self.configs / "combined.sh").write_text(self.settings + "INFER_ONLY=true\n")
        with self.assertRaisesRegex(ValueError, "INFER_ONLY"):
            catalog()
        (self.configs / "combined.sh").write_text(self.settings + "INDEX_ONLY=1\n")
        (self.configs / "roc.sh").write_text("USE_INDEX=(combined:/index)\nREPLACE_INDEX=1\n")
        with self.assertRaises(ValueError):
            catalog()

    def test_inputs_required_and_locked_only_during_build(self):
        marker = self.dataset / "roc/index/.done"
        marker.unlink()
        with self.assertRaisesRegex(Conflict, "roc"):
            self.queue.submit("bl_tiny", key("combined"))
        marker.touch()
        self.queue.submit("bl_tiny", key("combined"))
        with self.assertRaises(Conflict):
            self.queue.delete("bl_tiny", key("plain"), "all")
        job = self.queue.claim("gpu")
        self.queue.update(job, revision="test")
        with self.assertRaises(Conflict):
            self.queue.submit("bl_tiny", key("roc"), confirmed=True)
        with (patch.object(self.remote, "inventory", return_value=self.ready),
              patch.object(self.remote, "command", side_effect=[b"missing\n", b"", b"0 index 42\n"]) as ssh,
              patch.object(self.remote, "transfer", side_effect=RuntimeError("disk full")),
              self.assertRaisesRegex(RuntimeError, "disk full")):
            run(self.queue, self.remote, job)
        launch = ssh.call_args_list[1].args
        self.assertEqual(launch[-5:], ("-", key("plain") + "," + key("roc"), ",".join(self.ready.values()), "index", job["token"]))
        self.queue.update(job, status="failed")
        self.queue.delete("bl_tiny", key("roc"), "all")
        self.queue.retry_copy(job["id"])
        self.assertIsNone(self.queue.claim("other"))
        self.assertEqual(self.queue.claim("gpu")["stage"], "copy_index")

    def test_completed_result_survives_rebuild_and_deletion_of_inputs(self):
        complete(self.dest)
        self.queue.submit("bl_tiny", key("roc"), confirmed=True)
        with self.assertRaises(Conflict):
            self.queue.submit("bl_tiny", key("combined"), confirmed=True)
        job = self.queue.claim("gpu")
        clear_previous(self.queue, job)
        self.queue.delete("bl_tiny", key("plain"), "all")
        self.assertTrue(all(flags(self.dest)))
        self.queue.delete("bl_tiny", key("combined"), "evaluate")
        self.queue.submit("bl_tiny", key("combined"), resume=True)
        self.assertEqual(self.queue.claim("VPS")["stage"], "evaluate")

    def test_publish_restart_and_resume_without_sources(self):
        self.queue.submit("bl_tiny", key("combined"))
        job = self.queue.claim("gpu")
        self.queue.update(job, revision="test", stage="copy_index")
        incoming = self.queue.state / "staging"
        incoming.mkdir()
        (incoming / ".runner-id").write_text(job["token"])
        (incoming / "use_index.txt").write_text("plain\nroc\n")
        with self.assertRaises(RuntimeError):
            publish(incoming, self.dest, job, index_only=True)
        (incoming / "use_index.txt").unlink()
        (incoming / "index/index").mkdir(parents=True)
        (incoming / "index/index/manifest.json").write_text("combined")
        (incoming / "index/.done").touch()
        publish(incoming, self.dest, job, index_only=True)
        self.queue.update(job, stage="infer")
        queue = Queue(self.queue.state, self.queue.generated)
        for owner in ("plain", "roc"):
            queue.delete("bl_tiny", key(owner), "all")
        job = queue.current("gpu")
        with patch.object(self.remote, "command", side_effect=[b"missing\n", b"", b"1 infer 0\n"]) as ssh:
            with self.assertRaisesRegex(RuntimeError, "infer"):
                run(queue, self.remote, job)
        self.assertEqual(ssh.call_args_list[1].args[-5:], ("-", "-", "-", "continue", job["token"]))
        queue.update(job, status="failed")
        self.assertEqual(flags(self.dest), [True, False, False])
        queue.submit("bl_tiny", key("combined"), resume=True)
        resumed = queue.claim("other")
        self.assertEqual(resumed["start_at"], "infer")
        with patch.object(self.remote, "command"), patch("runs.runner.transport.run_process", return_value=0) as copy:
            self.remote.upload_index(queue, resumed)
        self.assertIn(str(self.dest) + "/", copy.call_args.args[2])
        queue.update(resumed, status="done")
        with self.assertRaisesRegex(Conflict, "plain"):
            queue.submit("bl_tiny", key("combined"), confirmed=True)
        queue.submit("bl_tiny", key("consumer"))
        self.assertIsNotNone(queue.claim("gpu"))


class RunnerTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.queue = Queue(root / "state", root / "generated")
        self.base = root / "generated/bl_tiny" / key("bm25")
        self.key = {"Authorization": "Bearer test-secret"}
        self.workers = Workers(self.queue, lambda: (set(), {}))
        self.client = create_app(self.queue, self.workers, "test-secret").test_client()

    def submit(self, name="bm25", confirmed=False):
        return self.queue.submit("bl_tiny", key(name), confirmed)

    def test_auth_validation_and_repeat_confirmation(self):
        complete(self.base)
        payload = dict(dataset="bl_tiny", preset=PRESET, config="bm25")
        self.assertEqual(self.client.get("/api/state").status_code, 401)
        self.assertEqual(self.client.get("/api/jobs/1/log").status_code, 401)
        self.assertEqual(self.client.post("/api/jobs", json=payload).status_code, 401)
        post = lambda **kw: self.client.post("/api/jobs", headers=self.key, json={**payload, **kw})
        self.assertEqual(post(config="../../foo").status_code, 400)
        self.assertEqual(post(dataset="../foo").status_code, 400)
        self.assertEqual(post(confirmed="false").status_code, 409)
        self.assertEqual(post(confirmed=True).status_code, 201)
        self.assertEqual(post(confirmed=True).status_code, 409)
        self.assertEqual(self.client.post("/api/jobs/1/cancel", headers=self.key).status_code, 200)
        self.assertTrue(all(flags(self.base)))

    def test_infer_only_submission_validation(self):
        payload = dict(dataset="bl_tiny", preset=PRESET, config="bm25")

        def post(**overrides):
            return self.client.post("/api/jobs", headers=self.key, json={**payload, **overrides})

        for value in ("true", 1, None):
            with self.subTest(value=value):
                self.assertEqual(post(infer_only=value).status_code, 400)
        self.assertEqual(post(infer_only=True, judge="haiku_5_5").status_code, 400)
        self.assertEqual(post(dataset="musique_ans").status_code, 400)
        self.assertEqual(post(dataset="unregistered", infer_only=True).status_code, 400)

        def state(dataset):
            return self.client.get("/api/state", headers=self.key, query_string={"dataset": dataset, "preset": PRESET})

        self.assertEqual(state("unregistered").status_code, 400)
        offline = state("musique_ans")
        self.assertEqual(offline.status_code, 200)
        self.assertIn("plain", offline.json["configs"])
        self.assertNotIn("musique_ans", offline.json["datasets"])
        self.assertEqual(post(dataset="musique_ans", config="plain", infer_only=True).status_code, 201)
        self.assertEqual(post(dataset="musique_ans", infer_only=True).status_code, 201)

        saved = self.queue.generated / "musique_ans" / key("bm25")
        complete(saved)
        (saved / "evals/haiku_5_5/.done").unlink()
        self.assertIsNone(state("musique_ans").json["configs"]["bm25"]["resume"])

        configs = catalog()
        configs["bm25"]["infer_only"] = True
        with patch("runs.runner.queue.catalog", return_value=configs):
            self.assertEqual(post().status_code, 400)
            self.assertEqual(post(infer_only=True).status_code, 201)

    def test_infer_only_resume_publishes_without_a_judge(self):
        complete(self.base)
        for path in ("answers/.done", "evals/haiku_5_5/.done"):
            (self.base / path).unlink()
        number = self.queue.submit("bl_tiny", key("bm25"), resume=True, infer_only=True)
        reopened = Queue(self.queue.state, self.queue.generated)
        self.assertIsNone(reopened.claim("VPS"))
        job = reopened.claim("gpu")
        self.assertEqual(job["start_at"], "infer")
        self.assertEqual(job["infer_only"], 1)
        reopened.update(job, revision="test")

        def copy_answers(queue, remote, claimed, *, index_only):
            self.assertFalse(index_only)
            queue.update(claimed, stage="copy")
            (self.base / "answers/.done").touch()

        with patch("runs.runner.worker.copy_stage", side_effect=copy_answers):
            run(reopened, None, job)
        completed = reopened.history()[0]
        self.assertEqual((completed["id"], completed["status"], completed["stage"]), (number, "done", "copy"))
        self.assertEqual(flags(self.base), [True, True, False])
        self.assertIsNone(reopened.claim("VPS"))
        with self.assertRaises(Conflict):
            reopened.submit("bl_tiny", key("bm25"), resume=True, infer_only=True)
        with self.assertRaises(Conflict):
            reopened.submit("bl_tiny", key("bm25"), infer_only=True)

        normal = reopened.submit("bl_tiny", key("bm25"), resume=True)
        self.assertEqual(reopened.claim("VPS")["id"], normal)

    def test_submit_pins_source_and_host_across_queue_restart(self):
        target, other = "192.0.2.10", "192.0.2.11"
        self.workers.settings = lambda: ({target, other}, {})
        self.workers.hosts[other] = {"ready": {f"bl_tiny/{key('bm25')}": ""}}
        payload = dict(dataset="bl_tiny", preset=PRESET, config="bm25", branch="autoresearch")
        for invalid_host in (None, "192.0.2.12", []):
            with self.subTest(host=invalid_host):
                result = self.client.post("/api/jobs", headers=self.key, json=dict(payload, host=invalid_host))
                self.assertEqual(result.status_code, 400)
        with patch("runs.runner.queue.source_revision", return_value="a" * 40) as revision:
            result = self.client.post("/api/jobs", headers=self.key, json=dict(payload, host=target))
        self.assertEqual(result.status_code, 201)
        revision.assert_called_once_with("autoresearch")
        restarted = Queue(self.queue.state, self.queue.generated)
        default = restarted.submit("bl_tiny", key("plain"))
        self.assertEqual(restarted.claim(other)["id"], default)
        self.assertIsNone(restarted.claim("VPS"))
        job = restarted.claim(target)
        self.assertEqual(job["id"], result.json["id"])
        self.assertEqual(job["source_branch"], "autoresearch")
        self.assertEqual(job["source_revision"], "a" * 40)

        with (patch("runs.runner.worker.run_process", return_value=0) as push,
              patch("runs.runner.worker.copy_stage"), patch("runs.runner.worker.check_tracked_checkout") as clean,
              patch("runs.runner.worker.sp.check_output") as checkout):
            run(restarted, None, job)
        self.assertEqual(push.call_args.args[2], ["git", "push", "origin", "a" * 40 + ":refs/heads/autoresearch"])
        clean.assert_called_once_with()
        checkout.assert_not_called()
        evaluation = restarted.claim("VPS")
        self.assertEqual(evaluation["gpu_host"], target)
        self.assertEqual(evaluation["revision"], "a" * 40)

    def test_pinned_deploy_accepts_origin_descendant_after_push_rejection(self):
        self.check_pinned_deploy_after_origin_advances(descendant=True)

    def test_pinned_deploy_rejects_diverged_origin_after_push_rejection(self):
        self.check_pinned_deploy_after_origin_advances(descendant=False)

    def check_pinned_deploy_after_origin_advances(self, *, descendant):
        with TemporaryDirectory() as repo:
            root = Path(repo)
            origin, vps, other = (root / name for name in ("origin", "vps", "other"))

            def git(cwd, *args):
                return run_command(["git", "-c", "user.name=Runner Test",
                                    "-c", "user.email=runner@example.test", *args],
                                   cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()

            git(root, "init", "--bare", "--initial-branch=autoresearch", str(origin))
            git(root, "clone", str(origin), str(vps))
            git(vps, "commit", "--allow-empty", "-m", "Shared base")
            git(vps, "push", "origin", "autoresearch")
            git(vps, "fetch", "origin", "autoresearch")
            fetch_head = vps / ".git/FETCH_HEAD"
            previous_fetch = fetch_head.read_bytes()
            git(vps, "commit", "--allow-empty", "-m", "Pinned job")
            sha = git(vps, "rev-parse", "HEAD")
            with patch("runs.runner.queue.source_revision", return_value=sha):
                self.queue.submit("bl_tiny", key("plain"), host="gpu", branch="autoresearch")
            job = self.queue.claim("gpu")

            git(root, "clone", str(vps if descendant else origin), str(other))
            git(other, "commit", "--allow-empty", "-m", "Competing deployment")
            tip = git(other, "rev-parse", "HEAD")
            git(other, "push", str(origin), "autoresearch")

            with (patch("runs.runner.worker.ROOT", vps),
                  patch("runs.runner.worker.check_tracked_checkout"),
                  patch("runs.runner.worker.copy_stage") as copy):
                if descendant:
                    run(self.queue, None, job)
                    copy.assert_called()
                    self.assertEqual(job["revision"], sha)
                else:
                    with self.assertRaisesRegex(RuntimeError, "git push exited with code"):
                        run(self.queue, None, job)
                    copy.assert_not_called()
                    self.assertIsNone(self.queue.current("gpu")["revision"])

            log = self.queue.log(job).read_text()
            self.assertIn("[rejected]", log)
            self.assertEqual("is already on origin/autoresearch" in log, descendant)
            self.assertEqual(git(origin, "rev-parse", "autoresearch"), tip)
            self.assertEqual(git(vps, "rev-parse", "HEAD"), sha)
            self.assertEqual(fetch_head.read_bytes(), previous_fetch)
            self.assertEqual(git(vps, "for-each-ref", "refs/runner/deploy"), "")

    def test_source_revision_ignores_untracked_files_but_requires_committed_changes(self):
        with TemporaryDirectory() as repo, patch("runs.runner.queue.ROOT", repo):
            def git(*args):
                return run_command(["git", "-c", "user.name=Runner Test",
                                    "-c", "user.email=runner@example.test", *args],
                                   cwd=repo, check=True, capture_output=True, text=True).stdout.strip()

            git("init", "--initial-branch=research")
            tracked = Path(repo, "config")
            tracked.write_text("original")
            git("add", "config")
            git("commit", "-m", "Test config")
            (Path(repo) / "notes").write_text("untracked")
            self.assertEqual(source_revision("research"), git("rev-parse", "HEAD"))
            with self.assertRaisesRegex(ValueError, "must be checked out"):
                source_revision("another")
            tracked.write_text("updated")
            with self.assertRaises(Conflict):
                source_revision("research")
            git("add", "config")
            with self.assertRaises(Conflict):
                source_revision("research")

    def test_default_dataset(self):
        complete(self.queue.generated / "bl" / key("bm25"))
        state = self.client.get("/api/state", headers=self.key).json
        self.assertEqual(state["configs"]["bm25"]["flags"], [True] * 3)

    def test_cancel_gpu_after_restart(self):
        for stage in ("index", "infer"):
            number = self.submit()
            job = self.queue.claim("gpu")
            self.queue.update(job, revision="test", stage=stage)
            if stage == "infer":
                (self.base / "index").mkdir(parents=True)
                (self.base / "index/.done").touch()
            url = f"/api/jobs/{number}/cancel"
            self.assertEqual(self.client.post(url).status_code, 401)
            self.assertEqual(self.client.post(url, headers=self.key).status_code, 200)
            restarted = Queue(self.queue.state, self.queue.generated)
            self.assertTrue(restarted.current("gpu")["cancel_requested"])
            with self.assertRaises(Conflict):
                self.submit()
            with self.assertRaises(JobInactive):
                restarted.enqueue_evaluation(job)
            remote = Remote("gpu", {"SSH_USER": "oleg", "SSH_KEY": "key"})
            with (patch("runs.runner.worker.Remote", return_value=remote),
                  patch.object(remote, "command") as command):
                Workers(restarted, lambda: (set(), {})).loop("gpu")
            command.assert_called_once_with(STOP, job["token"] + ("-index" if stage == "index" else ""))
            self.assertEqual(restarted.history()[0]["status"], "cancelled")
            self.assertIsNone(restarted.claim("VPS"))
            self.assertEqual(self.client.post(url, headers=self.key).status_code, 409)
        self.assertEqual(flags(self.base), [True, False, False])
        self.queue.submit("bl_tiny", key("bm25"), resume=True)
        self.assertEqual(self.queue.claim("gpu")["start_at"], "infer")

    def test_cancel_copy_blocks_publication(self):
        number = self.submit()
        job = self.queue.claim("gpu")
        self.queue.update(job, stage="copy")
        (self.base / "index").mkdir(parents=True)
        (self.base / "index/.done").touch()
        remote = Remote("gpu", {"SSH_USER": "oleg", "SSH_KEY": "key"})
        def cancel(queue, job, cmd, **kwargs):
            incoming = Path(cmd[-1])
            complete(incoming)
            (incoming / ".runner-id").write_text(job["token"])
            queue.cancel(number)
            return 0
        with patch("runs.runner.transport.run_process", side_effect=cancel), self.assertRaises(JobInactive):
            remote.transfer(self.queue, job, 10)
        self.queue.finish_cancel(job)
        self.assertFalse((self.queue.generated / ".runner-incoming" / job["token"]).exists())
        self.assertEqual(flags(self.base), [True, False, False])

    def test_cancel_after_publishing_answers_preserves_copy(self):
        number = self.submit()
        job = self.queue.claim("gpu")
        self.queue.update(job, stage="copy")
        complete(self.base)
        (self.base / "evals/haiku_5_5/.done").unlink()
        (self.base / ".runner-id").write_text(job["token"])
        self.queue.cancel(number)
        self.queue.finish_cancel(job)
        self.assertEqual(self.queue.history()[0]["stage"], "evaluate")
        self.assertEqual(flags(self.base), [True, True, False])
        self.assertIsNone(self.queue.claim("VPS"))

    def test_cancel_silent_process_and_resume_judge(self):
        complete(self.base)
        (self.base / "evals/haiku_5_5/.done").unlink()
        number = self.queue.submit("bl_tiny", key("bm25"), resume=True)
        job = self.queue.claim("VPS")
        def consume(stream):
            self.assertEqual(stream.readline(), b"ready\n")
            self.queue.cancel(number)
        with self.assertRaises(JobInactive):
            run_process(self.queue, job, ["bash", "-c", "echo ready; sleep 30 & wait"],
                        stdout=-1, consume=consume, timeout=5)
        evaluate(self.queue, self.queue.current("VPS"))
        self.assertEqual(self.queue.history()[0]["status"], "cancelled")
        self.assertEqual(flags(self.base), [True, True, False])
        self.queue.submit("bl_tiny", key("bm25"), resume=True)
        self.assertEqual(self.queue.claim("VPS")["start_at"], "evaluate")

    def test_job_judge_override(self):
        judge = "haiku_5_5_no_trim"
        with self.assertRaisesRegex(ValueError, "Unknown judge"):
            self.queue.submit("bl_tiny", key("bm25"), judge="invalid")
        self.queue.submit("bl_tiny", key("bm25"), judge=judge)
        gpu = self.queue.claim("gpu")
        complete(self.base)
        self.queue.enqueue_evaluation(gpu)
        job = self.queue.claim("VPS")
        self.assertEqual(job["judge"], judge)
        self.assertFalse(flags(self.base, judge=judge)[2])

        def run_judge(queue, job, cmd, **kwargs):
            self.assertEqual(cmd[-1], judge)
            target = self.base / "evals" / judge
            target.mkdir()
            (target / ".done").touch()
            return 0

        with patch("runs.runner.worker.dotenv_values", return_value={"OPENROUTER_KEY": "mock"}), \
                patch("runs.runner.worker.run_process", side_effect=run_judge):
            evaluate(self.queue, job)
        self.assertEqual(self.queue.history()[0]["status"], "done")

    def test_only_default_judge_finishes_evaluation(self):
        complete(self.base)
        root = self.base / "evals"
        (root / "haiku_5_5/.done").unlink()
        (root / "astra_6_3").mkdir()
        (root / "astra_6_3/.done").touch()
        self.assertEqual(flags(self.base), [True, True, False])
        (root / "haiku_5_5/.done").touch()
        self.assertTrue(all(flags(self.base)))

    def test_cancel_does_not_undo_completed_evaluation(self):
        complete(self.base)
        done = self.base / "evals/haiku_5_5/.done"
        done.unlink()
        number = self.queue.submit("bl_tiny", key("bm25"), resume=True)
        self.queue.claim("VPS")
        done.touch()
        self.queue.cancel(number)
        evaluate(self.queue, self.queue.current("VPS"))
        self.assertEqual(self.queue.history()[0]["status"], "done")
        self.assertTrue(all(flags(self.base)))

    def test_stop_failure_keeps_slot_reserved(self):
        number = self.submit()
        job = self.queue.claim("gpu")
        self.queue.update(job, revision="test", stage="infer")
        self.queue.cancel(number)
        remote = Remote("gpu", {"SSH_USER": "oleg", "SSH_KEY": "key"})
        with patch.object(remote, "command", side_effect=RuntimeError("stop failed")), self.assertRaises(Offline):
            remote.stop(job)
        self.assertTrue(self.queue.current("gpu")["cancel_requested"])
        self.assertIsNone(self.queue.claim("gpu"))

    def test_dashboard_management_requires_runner_key(self):
        with patch.object(Dashboards, "start") as start:
            self.assertEqual(self.client.get("/api/dashboards").status_code, 401)
            self.assertEqual(self.client.post("/api/dashboards/bl_tiny").status_code, 401)
            self.assertEqual(self.client.post("/api/dashboards/unknown", headers=self.key).status_code, 404)
            start.assert_not_called()
            self.assertEqual(self.client.post("/api/dashboards/bl_tiny", headers=self.key).status_code, 200)
            start.assert_called_once_with("bl_tiny")

    def test_public_dashboard_proxy_keeps_datasets_separate(self):
        with patch.dict("os.environ", {"XDG_RUNTIME_DIR": str(self.queue.state.parent)}):
            dashboards = Dashboards()
            client = create_app(self.queue, self.workers, "test-secret").test_client(use_cookies=False)

        self.assertEqual(client.get("/dashboards/bl_tiny/").status_code, 503)
        self.assertEqual(client.get("/dashboards/unknown/").status_code, 404)
        for dataset in ("bl_tiny", "bl_medium"):
            path = dashboards.socket_path(dataset)
            path.parent.mkdir()
            server = create_unix_server(dataset, path, generated=self.queue.generated)
            self.addCleanup(server.server_close)
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
            thread.start()
            self.addCleanup(thread.join)
            self.addCleanup(server.shutdown)

        for dataset in ("bl_tiny", "bl_medium"):
            self.assertEqual(client.get(f"/dashboards/{dataset}/").status_code, 200)
            summary = client.get(f"/dashboards/{dataset}/api/summary.json")
            self.assertEqual(summary.json["dataset"], dataset)
        self.assertEqual(client.get("/dashboards/bl/").status_code, 503)
        asset = next((STATIC / "assets").glob("index-*.js"))
        response = client.get(f"/dashboards/bl_tiny/assets/{asset.name}", headers={"Accept-Encoding": "gzip"})
        self.assertEqual(response.headers["Content-Encoding"], "gzip")
        self.assertEqual(gzip.decompress(response.data), asset.read_bytes())
        self.assertEqual(client.get("/api/state").status_code, 401)
        status = client.get("/api/dashboards", headers=self.key)
        self.assertEqual(status.json, {"dashboards": {"bl_tiny": True, "bl_medium": True, "bl": False}})
        self.assertNotIn("Set-Cookie", status.headers)

    def test_host_race_restart_failure_and_next(self):
        self.submit()
        with ThreadPoolExecutor(2) as pool:
            jobs = list(pool.map(lambda h: self.queue.claim(h), ("a", "b")))
        self.assertEqual(jobs.count(None), 1)
        first = next(filter(None, jobs))
        self.submit("dense")
        restarted = Queue(self.queue.state, self.queue.generated)
        self.assertEqual(restarted.current(first["host"]), first)
        restarted.update(first, status="failed", stage="copy")
        self.assertEqual(restarted.claim(first["host"])["config"], key("dense"))
        restarted.retry_copy(first["id"])
        self.assertEqual(restarted.history()[1]["stage"], "copy")

    def force(self, number, confirmed=True):
        return self.client.post(f"/api/jobs/{number}/force-fail", headers=self.key,
                                json={"confirmed": confirmed})

    def can_force(self, number):
        jobs = self.client.get("/api/state?dataset=bl_tiny", headers=self.key).json["jobs"]
        return next(j["can_force"] for j in jobs if j["id"] == number)

    def test_force_only_disconnected_gpu_and_requires_confirmation(self):
        self.workers.settings = lambda: ({"gpu"}, {})
        number = self.submit()
        self.assertEqual(self.force(number).status_code, 409)
        job = self.queue.claim("gpu")
        self.assertFalse(self.can_force(number))
        self.workers.hosts["gpu"] = dict(state="offline")
        self.assertTrue(self.can_force(number))
        self.assertEqual(self.client.post(f"/api/jobs/{number}/force-fail").status_code, 401)
        self.assertEqual(self.force(number, "true").status_code, 409)
        self.workers.hosts["gpu"] = dict(state="busy")  # reconnected during confirmation
        self.assertEqual(self.force(number).status_code, 409)
        self.queue.enqueue_evaluation(job)
        self.queue.claim("VPS")
        self.assertFalse(self.can_force(number))
        self.assertEqual(self.force(number).status_code, 409)
        self.assertEqual(self.queue.current("VPS")["id"], number)

    def test_force_orphaned_job_preserves_index_and_prevents_late_publication(self):
        number = self.submit()
        job = self.queue.claim("removed")
        self.queue.update(job, stage="copy")
        (self.base / "index").mkdir(parents=True)
        (self.base / "index/.done").touch()
        (self.base / ".runner-id").write_text(job["token"])
        self.assertTrue(self.can_force(number))
        self.assertEqual(self.force(number).status_code, 200)
        self.assertEqual(self.force(number).status_code, 409)
        restarted = Queue(self.queue.state, self.queue.generated)
        self.assertIsNone(restarted.current("removed"))
        failed = restarted.history()[0]
        self.assertEqual(failed["status"], "failed")
        self.assertTrue(failed["finished"])
        self.assertTrue(failed["copy_invalidated"])
        self.assertIn("Marked as failed", failed["error"])
        with self.assertRaises(Conflict):
            restarted.retry_copy(number)
        with self.assertRaises(JobInactive):
            restarted.enqueue_evaluation(job)
        with self.assertRaises(JobInactive):
            restarted.update(job, stage="infer")
        remote = Remote("removed", {"SSH_USER": "oleg", "SSH_KEY": "key"})
        def late_copy(queue, job, cmd, **kwargs):
            incoming = Path(cmd[-1])
            complete(incoming)
            (incoming / ".runner-id").write_text(job["token"])
            return 0
        with patch("runs.runner.transport.run_process", side_effect=late_copy):
            with self.assertRaises(JobInactive):
                remote.transfer(restarted, job, 10)
        self.assertEqual(flags(self.base), [True, False, False])
        self.assertIsNone(restarted.claim("VPS"))
        restarted.submit("bl_tiny", key("bm25"), resume=True)
        self.assertEqual(restarted.claim("other")["start_at"], "infer")

    def test_force_wins_during_reconnect(self):
        number = self.submit()
        self.queue.claim("gpu")
        def reconnect(script):
            self.assertEqual(script, "true")
            self.assertTrue(self.can_force(number))
            self.assertEqual(self.force(number).status_code, 200)
        with (patch("runs.runner.worker.Remote") as remote,
              patch("runs.runner.worker.time.sleep") as sleep,
              patch("runs.runner.worker.run", side_effect=Offline("no SSH")) as run_job):
            remote.return_value.command.side_effect = reconnect
            self.workers.loop("gpu")
            run_job.assert_called_once()
            remote.return_value.command.assert_called_once()
            sleep.assert_called_once_with(15)
        self.assertIsNone(self.queue.current("gpu"))
        self.assertEqual(self.queue.history()[0]["status"], "failed")
        self.assertTrue(self.submit())

    def test_delete_actions_and_continue(self):
        for scope, remaining, start in [
            ("evaluate", [True, True, False], "evaluate"),
            ("infer", [True, False, False], "infer"),
            ("all", [False, False, False], "index"),
        ]:
            with self.subTest(scope=scope):
                complete(self.base)
                for stage in ("index", "infer", "evaluate"):
                    (self.base / "requests" / stage).mkdir(parents=True, exist_ok=True)
                payload = dict(dataset="bl_tiny", preset=PRESET, config="bm25")
                def delete(**kw):
                    return self.client.post("/api/results/delete", headers=self.key,
                                            json={**payload, "scope": scope, **kw})
                self.assertEqual(delete().status_code, 409)
                self.assertEqual(delete(config="../bm25", confirmed=True).status_code, 400)
                self.assertEqual(delete(confirmed=True).status_code, 200)
                self.assertEqual(flags(self.base), remaining)
                self.assertEqual([(self.base/"requests"/part).exists() for part in
                                  ("index", "infer", "evaluate")], remaining)
                state = self.client.get("/api/state?dataset=bl_tiny", headers=self.key).json
                self.assertEqual(state["configs"]["bm25"]["resume"], start)
                response = self.client.post("/api/jobs", headers=self.key, json={**payload, "resume": True})
                self.assertEqual(response.status_code, 201)
                self.assertEqual(self.queue.history()[0]["start_at"], start)
                self.assertEqual(delete(confirmed=True).status_code, 409)
                self.queue.cancel(response.json["id"])

    def test_judge_runs_independently_and_can_retry(self):
        self.submit()
        self.submit("dense")
        first = self.queue.claim("gpu")
        complete(self.base)
        (self.base / "evals/haiku_5_5/.done").unlink()
        self.queue.enqueue_evaluation(first)
        self.assertIsNone(self.queue.current("gpu"))
        self.assertEqual(self.queue.claim("gpu")["config"], key("dense"))
        judge = self.queue.claim("VPS")
        self.assertEqual(judge["gpu_host"], "gpu")
        self.assertEqual(judge["id"], first["id"])
        self.assertEqual(Queue(self.queue.state, self.queue.generated).current("VPS"), judge)
        self.queue.update(judge, status="failed", error="402")
        self.queue.submit("bl_tiny", key("bm25"), resume=True, remote_ready=True)
        self.assertIsNone(self.queue.claim("gpu2"))
        self.assertEqual(self.queue.claim("VPS")["start_at"], "evaluate")
        self.assertEqual(flags(self.base), [True, True, False])

    def test_inference_resume_preserves_index_until_verified_copy(self):
        complete(self.base)
        self.queue.delete("bl_tiny", key("bm25"), "infer")
        self.queue.submit("bl_tiny", key("bm25"), resume=True, remote_ready=True)
        job = self.queue.claim("gpu")
        self.assertEqual(job["start_at"], "infer")
        incoming = self.queue.state / "staging"
        complete(incoming)
        (incoming / ".runner-id").write_text(job["token"])
        (incoming / "evals/haiku_5_5/.done").unlink()
        (incoming / "answers/.done").unlink()
        with self.assertRaises(RuntimeError):
            publish(incoming, self.base, job)
        self.assertEqual(flags(self.base), [True, False, False])
        (incoming / "answers/.done").touch()
        publish(incoming, self.base, job)
        self.assertEqual(flags(self.base), [True, True, False])

    def test_shared_delete_never_follows_links(self):
        complete(self.base)
        linked = self.base.parent / "bm25 rerank"
        linked.mkdir()
        (linked / "index").symlink_to("../bm25/index")
        (linked / "requests").symlink_to("../bm25")
        with self.assertRaises(Conflict):
            self.queue.delete("bl_tiny", key(linked.name), "infer")
        self.queue.delete("bl_tiny", key(linked.name), "all")
        self.assertTrue(all(flags(self.base)))
        self.assertFalse(linked.exists())

    def shared_run(self, name="bm25 rerank", base="bm25", dataset="bl_tiny"):
        directory = self.queue.generated / dataset / key(name)
        directory.mkdir(parents=True)
        (directory / "index").symlink_to(f"../{base}/index")
        for stage in ("answers", "evals/haiku_5_5"):
            (directory / stage).mkdir(parents=True)
            (directory / stage / ".done").touch()
        for stage in ("infer", "evaluate"):
            (directory / "requests" / stage).mkdir(parents=True)
        (directory / "requests/index").symlink_to(f"../../{base}/requests/index")
        (directory / "infer_ttft.json").touch()
        (directory / "dashboard_summary.json").touch()
        return directory

    def test_cascade_discovery_confirmation_and_rebuild(self):
        complete(self.base)
        shared = self.shared_run()
        old = self.shared_run("old_config")
        chained = self.shared_run("chained", base="old_config")
        other = self.shared_run(dataset="bl_medium")
        unrelated = self.base.parent / "dense"
        complete(unrelated)
        def state():
            return self.client.get("/api/state?dataset=bl_tiny", headers=self.key).json["configs"]
        def delete(**kw):
            payload = dict(dataset="bl_tiny", preset=PRESET, config="bm25", confirmed=True, scope="all", **kw)
            return self.client.post("/api/results/delete", headers=self.key, json=payload)
        names = state()["bm25"]["dependents"]
        self.assertEqual(names, list(map(key, ["bm25 rerank", "chained", "old_config"])))
        self.assertEqual(delete().status_code, 409)
        self.assertEqual(delete(dependents=names[:-1]).status_code, 409)
        self.assertTrue(all(flags(shared)))
        self.assertEqual(delete(dependents=names).status_code, 200)
        self.assertFalse(self.base.exists())
        for path in (shared, old, chained):
            self.assertTrue((path / "index").is_symlink())
            self.assertTrue((path / "requests/index").is_symlink())
            for name in ("answers", "evals", "requests/infer", "requests/evaluate", "infer_ttft.json", "dashboard_summary.json"):
                self.assertFalse((path / name).exists())
        self.assertTrue(all(flags(unrelated)))
        self.assertTrue((other / "answers/.done").is_file())
        complete(self.base)
        self.assertEqual(flags(shared), [True, False, False])
        self.assertEqual(state()[shared.name]["resume"], "infer")
        self.assertEqual(state()["bm25"]["dependents"], [])

    def test_cascade_uses_config_if_link_missing_and_ignores_partial_delete(self):
        complete(self.base)
        linked = self.shared_run()
        (linked / "index").unlink()
        for scope in ("evaluate", "infer"):
            self.queue.delete("bl_tiny", key("bm25"), scope)
            self.assertTrue(all(flags(linked)[1:]))
        self.queue.delete("bl_tiny", key("bm25"), "all", dependents=[key(linked.name)])
        self.assertFalse(any(flags(linked)))

    def test_busy_actual_link_blocks_delete_and_repeat_in_both_directions(self):
        complete(self.base)
        linked = self.shared_run("dense")  # no USE_INDEX in the current config
        self.submit(linked.name, confirmed=True)
        for status in ("queued", "running"):
            if status == "running":
                self.queue.claim("gpu")
            with self.assertRaises(Conflict):
                self.queue.delete("bl_tiny", key("bm25"), "all", dependents=[key(linked.name)])
            with self.assertRaises(Conflict):
                self.queue.submit("bl_tiny", key("bm25"), True, dependents=[key(linked.name)])
        self.queue.update(self.queue.current("gpu"), status="failed", stage="copy")
        self.queue.submit("bl_tiny", key("bm25"), True, dependents=[key(linked.name)])
        with self.assertRaises(Conflict):
            self.submit(linked.name, confirmed=True)
        with self.assertRaises(Conflict):
            self.queue.delete("bl_tiny", key(linked.name), "infer")
        self.assertTrue(all(flags(linked)))

    def test_repeat_rechecks_approved_list_after_restart(self):
        complete(self.base)
        linked = self.shared_run()
        def repeat(names):
            payload = dict(dataset="bl_tiny", preset=PRESET, config="bm25", confirmed=True, dependents=names)
            return self.client.post("/api/jobs", headers=self.key, json=payload)
        self.assertEqual(repeat([]).status_code, 409)
        self.assertEqual(repeat([key(linked.name)]).status_code, 201)
        self.assertTrue(all(flags(linked)))
        restarted = Queue(self.queue.state, self.queue.generated)
        job = restarted.claim("gpu")
        extra = self.shared_run("old_config")
        with self.assertRaises(Conflict):
            clear_previous(restarted, job)
        self.assertTrue(all(flags(extra)))
        self.assertTrue(all(flags(linked)))
        (extra / "index").unlink()
        clear_previous(restarted, job)
        self.assertFalse(self.base.exists())
        self.assertFalse(any(flags(linked)))
        self.assertTrue(all(flags(extra)[1:]))

    def test_cascade_failure_keeps_base(self):
        complete(self.base)
        linked = self.shared_run()
        with patch("runs.runner.results.shutil.rmtree", side_effect=OSError("disk error")) as remove:
            with self.assertRaises(OSError):
                self.queue.delete("bl_tiny", key("bm25"), "all", dependents=[key(linked.name)])
        remove.assert_called_once_with(linked / "evals")
        self.assertTrue(all(flags(self.base)))

    def test_cascade_invalidates_copy_retry(self):
        complete(self.base)
        self.submit("bm25 rerank")
        job = self.queue.claim("gpu")
        linked = self.shared_run()
        self.queue.update(job, status="failed", stage="copy")
        self.queue.delete("bl_tiny", key("bm25"), "all", dependents=[key(linked.name)])
        with self.assertRaises(Conflict):
            self.queue.retry_copy(job["id"])

    def test_cascade_invalidates_remote_only_copy(self):
        complete(self.base)
        self.submit("bm25 rerank")
        job = self.queue.claim("gpu")
        self.queue.update(job, status="failed", stage="copy_index")
        self.queue.delete("bl_tiny", key("bm25"), "all")
        with self.assertRaises(Conflict):
            self.queue.retry_copy(job["id"])

    def test_worker_continues_after_failure(self):
        self.submit("dense")
        self.submit("bm25")
        calls = []

        def run(queue, remote, job):
            calls.append(job["config"])
            if len(calls) == 1:
                raise RuntimeError("index failed")
            queue.update(job, status="done")

        workers = Workers(self.queue, lambda: ({"a"} if len(calls) < 2 else set(), {}))
        with patch("runs.runner.worker.Remote") as remote, patch("runs.runner.worker.run", run), self.assertLogs():
            remote.return_value.inventory.return_value = {}
            workers.loop("a")
        self.assertEqual(calls, [key("dense"), key("bm25")])
        self.assertEqual([j["status"] for j in self.queue.history()], ["done", "failed"])

    def test_multi_index_requires_all_owners_but_no_answers(self):
        name = "dense bm25 rerank llms"
        ready = {}
        for owner in ("dense", "bm25", "llms"):
            with self.assertRaises(Conflict):
                self.submit(name)
            directory = self.base.parent / owner
            index = directory / "index"
            manifest = index / "index" if owner == "dense" else index
            manifest.mkdir(parents=True)
            (index / ".done").touch()
            (manifest / "manifest.json").write_text(owner)
            ready["bl_tiny/" + key(owner)] = fingerprint(directory)
        self.submit(name)
        job = self.queue.claim("gpu")
        remote = Remote("gpu", {"SSH_USER": "oleg", "SSH_KEY": "key"})
        inventory = {"bl_tiny/" + key("dense"): ready["bl_tiny/" + key("dense")], "bl_tiny/" + key("bm25"): "old"}
        staging = self.queue.state / "inputs"
        staging.mkdir()

        def local_transfer(queue, job, cmd, **options):
            return run_process(queue, job, [*cmd[:-1], str(staging)], **options)

        with (patch.object(remote, "inventory", return_value=inventory),
              patch.object(remote, "command"),
              patch("runs.runner.transport.run_process", side_effect=local_transfer) as transfer):
            remote.upload_inputs(self.queue, job)
            self.assertEqual({path.name for path in (staging / PRESET).iterdir()}, {"bm25", "llms"})
            for owner in ("bm25", "llms"):
                self.assertEqual(fingerprint(staging / key(owner)), ready["bl_tiny/" + key(owner)])
                self.assertTrue((staging / key(owner) / "index/.done").is_file())
            (self.base / "index/manifest.json").write_text("changed")
            with self.assertRaisesRegex(RuntimeError, "bm25"):
                remote.upload_inputs(self.queue, job)
            transfer.assert_called_once()
            (self.base / "index/manifest.json").write_text("bm25")
        self.assertEqual(job["config"], key(name))
        for owner in ("dense", "bm25", "llms"):
            with self.assertRaises(Conflict):
                self.submit(owner, confirmed=True)
        incoming = self.queue.state / "staging"
        incoming.mkdir()
        (incoming / ".runner-id").write_text(job["token"])
        (incoming / "use_index.txt").write_text("".join(key(n) + "\n" for n in ("dense", "bm25", "llms")))
        dest = self.base.parent / name
        publish(incoming, dest, job, index_only=True)
        self.assertEqual(flags(dest), [True, False, False])
        (dest / "answers").mkdir()
        self.queue.update(job, status="done")
        with self.assertRaises(Conflict):
            self.queue.delete("bl_tiny", key("llms"), "all")
        self.queue.delete("bl_tiny", key("llms"), "all", dependents=[key(name)])
        self.assertFalse(flags(dest)[0])
        self.assertFalse((dest / "answers").exists())

    def test_index_only_job_finishes_after_checkpoint(self):
        self.submit("plain")
        job = self.queue.claim("gpu")
        self.queue.update(job, revision="test")
        with patch("runs.runner.worker.copy_stage") as copy:
            run(self.queue, None, job)
        copy.assert_called_once_with(self.queue, None, job, index_only=True)
        self.assertEqual(self.queue.history()[0]["status"], "done")
        self.assertIsNone(self.queue.claim("VPS"))
        directory = self.base.parent / "plain/index"
        directory.mkdir(parents=True)
        (directory / ".done").touch()
        with self.assertRaises(Conflict):
            self.queue.submit("bl_tiny", key("plain"), resume=True)

    def test_shared_index_and_fifo(self):
        self.assertEqual(catalog()["bm25 rerank"]["base"], "bm25")
        with self.assertRaises(Conflict):
            self.submit("bm25 rerank")
        complete(self.base)
        self.submit("bm25 rerank")
        with self.assertRaises(Conflict):
            self.submit(confirmed=True)
        self.submit("dense")
        job = self.queue.claim("a")
        self.assertEqual(self.queue.claim("b")["config"], key("dense"))
        self.assertEqual(job["config"], key("bm25 rerank"))
        incoming = self.queue.state / "staging"
        complete(incoming)
        (incoming / ".runner-id").write_text(job["token"])
        (incoming / "index").rename(incoming / "unused")
        (incoming / "use_index.txt").write_text(key("bm25") + "\n")
        dest = self.base.parent / "bm25 rerank"
        publish(incoming, dest, job)
        self.assertFalse((dest / "index").exists())
        self.assertTrue(all(flags(dest)))

    def test_incomplete_or_wrong_copy_never_published(self):
        complete(self.base)
        self.submit(confirmed=True)
        job = self.queue.claim("a")
        incoming = self.queue.state / "staging"
        complete(incoming)
        (incoming / ".runner-id").write_text("wrong")
        with self.assertRaises(RuntimeError):
            publish(incoming, self.base, job)
        (incoming / ".runner-id").write_text(job["token"])
        (incoming / "answers/.done").unlink()
        with self.assertRaises(RuntimeError):
            publish(incoming, self.base, job)
        self.assertTrue(all(flags(self.base)))

    def test_clear_requires_confirmation_even_after_enqueue(self):
        self.submit()
        job = self.queue.claim("a")
        complete(self.base)
        with self.assertRaises(RuntimeError):
            clear_previous(self.queue, job)
        self.assertTrue(all(flags(self.base)))
        clear_previous(self.queue, dict(job, confirmed=1))
        self.assertFalse(self.base.exists())

    def test_copy_retry_does_not_launch_or_overwrite(self):
        self.submit()
        job = self.queue.claim("a")
        self.queue.update(job, stage="copy")
        remote = Remote("1.2.3.4", {"SSH_USER": "oleg", "SSH_KEY": "key"})
        with patch.object(remote, "command", return_value=b"missing\n") as cmd:
            with self.assertRaises(RuntimeError):
                remote.follow(self.queue, job)
            cmd.assert_called_once()
        complete(self.base)
        (self.base / ".runner-id").write_text(job["token"])
        with patch("runs.runner.transport.run_process") as rsync:
            remote.transfer(self.queue, job, 10)
            rsync.assert_not_called()

    def test_inference_failure_keeps_published_index_and_allows_resume(self):
        self.submit()
        job = self.queue.claim("gpu")
        self.queue.update(job, revision="test", source_branch="autoresearch")
        remote = Remote("1.2.3.4", {"SSH_USER": "oleg", "SSH_KEY": "key"})
        token = job["token"]
        launched = []
        snapshots = []

        def command(script, unit, *args, **kwargs):
            if script == LAUNCH:
                launched.append((unit, args[-3], args[-1]))
                if unit == token:
                    state = self.client.get("/api/state?dataset=bl_tiny", headers=self.key).json
                    snapshots.append(state["configs"]["bm25"]["flags"])
                return b""
            self.assertEqual(script, POLL)
            if not any(pair[0] == unit for pair in launched):
                return b"missing\n"
            if unit == token + "-index":
                return b"0 index 100\nindex finished\n"
            return b"1 infer 0\ninference failed\n"

        def rsync(queue, job, cmd, **kwargs):
            incoming = Path(cmd[-1])
            (incoming / "index").mkdir()
            (incoming / "index/.done").touch()
            (incoming / "index/manifest.json").write_text("saved")
            (incoming / ".runner-id").write_text(token)
            return 0

        with (patch.object(remote, "command", side_effect=command),
              patch("runs.runner.transport.run_process", side_effect=rsync) as copy,
              patch("runs.runner.worker.Remote", return_value=remote), self.assertLogs()):
            Workers(self.queue, lambda: (set(), {})).loop("gpu")
        self.assertEqual(launched, [(token + "-index", "index", "autoresearch"),
                                   (token, "continue", "autoresearch")])
        self.assertEqual(snapshots, [[True, False, False]])
        copy.assert_called_once()
        job = self.queue.history()[0]
        self.assertEqual((job["status"], job["stage"]), ("failed", "infer"))
        state = self.client.get("/api/state?dataset=bl_tiny", headers=self.key).json
        self.assertEqual(state["configs"]["bm25"]["flags"], [True, False, False])
        self.assertEqual(state["configs"]["bm25"]["resume"], "infer")
        self.assertIsNone(self.queue.claim("VPS"))
        self.queue.submit("bl_tiny", key("bm25"), resume=True)
        self.assertEqual(self.queue.claim("gpu2")["start_at"], "infer")
        self.assertEqual((self.base / "index/manifest.json").read_text(), "saved")

    def test_retry_index_copy_stays_on_original_host_and_skips_rebuild(self):
        self.submit()
        job = self.queue.claim("gpu")
        self.queue.update(job, revision="test", stage="copy_index", status="failed")
        self.queue.retry_copy(job["id"])
        self.assertIsNone(self.queue.claim("other"))
        job = self.queue.claim("gpu")
        remote = Remote("1.2.3.4", {"SSH_USER": "oleg", "SSH_KEY": "key"})
        with (patch.object(remote, "command", return_value=b"0 index 42\n") as ssh,
              patch.object(remote, "transfer", side_effect=RuntimeError("disk full")) as transfer):
            with self.assertRaisesRegex(RuntimeError, "disk full"):
                run(self.queue, remote, job)
        self.assertEqual(self.queue.current("gpu")["stage"], "copy_index")
        ssh.assert_called_once()
        self.assertEqual(ssh.call_args.args[:2], (POLL, job["token"] + "-index"))
        transfer.assert_called_once_with(self.queue, job, 42, index_only=True)
        self.assertFalse(any(flags(self.base)))

    def test_restart_between_copies_does_not_repeat_index(self):
        self.submit()
        job = self.queue.claim("gpu")
        self.queue.update(job, revision="test", stage="infer")
        complete(self.base)
        for stage in ("answers", "evals/haiku_5_5"):
            (self.base / stage / ".done").unlink()
            (self.base / stage).rmdir()
        (self.base / "evals").rmdir()
        (self.base / ".runner-id").write_text(job["token"])
        restarted = Queue(self.queue.state, self.queue.generated)
        remote = Remote("1.2.3.4", {"SSH_USER": "oleg", "SSH_KEY": "key"})
        with patch.object(remote, "command", side_effect=[b"missing\n", b"", b"0 infer 200\n"]) as ssh:
            def rsync(queue, job, cmd, **kwargs):
                incoming = Path(cmd[-1])
                complete(incoming)
                (incoming / "evals/haiku_5_5/.done").unlink()
                (incoming / ".runner-id").write_text(job["token"])
                return 0
            with patch("runs.runner.transport.run_process", side_effect=rsync) as copy:
                run(restarted, remote, restarted.current("gpu"))
            self.assertIn("--link-dest=" + str(self.base), copy.call_args.args[2])
            self.assertEqual(ssh.call_args_list[1].args[-2], "continue")
            self.assertEqual(ssh.call_count, 3)
        self.assertEqual(flags(self.base), [True, True, False])
        self.assertEqual(restarted.claim("VPS")["id"], job["id"])

    def test_checkpoint_shared_index_and_reject_wrong_token(self):
        complete(self.base)
        self.submit("bm25 rerank")
        job = self.queue.claim("gpu")
        incoming = self.queue.state / "staging"
        incoming.mkdir()
        (incoming / "use_index.txt").write_text(key("bm25") + "\n")
        dest = self.base.parent / "bm25 rerank"
        (incoming / ".runner-id").write_text("other")
        with self.assertRaises(RuntimeError):
            publish(incoming, dest, job, index_only=True)
        self.assertFalse(dest.exists())
        (incoming / ".runner-id").write_text(job["token"])
        publish(incoming, dest, job, index_only=True)
        self.assertEqual(flags(dest), [True, False, False])
        self.assertFalse((dest / "index").exists())

    def test_follow_running_unit_without_launch(self):
        self.submit()
        job = self.queue.claim("a")
        remote = Remote("1.2.3.4", {"SSH_USER": "oleg", "SSH_KEY": "key"})
        with patch.object(remote, "command", return_value=b"0 infer 30\nsuccess") as cmd:
            self.assertEqual(remote.follow(self.queue, job), 30)
            cmd.assert_called_once()
        self.assertEqual(job["stage"], "infer")
        self.assertEqual(self.queue.log(job).read_text(), "success")



class WarmSharedLaunchTest(unittest.TestCase):
    def test_fresh_shared_api_run_enters_warm_preflight_after_index_checkpoint(self):
        source = Path(__file__).resolve().parents[2]
        home = Path(self.enterContext(TemporaryDirectory()))
        project = home / "workdir/natural_rag"
        project.mkdir(parents=True)
        for folder in ("engines", "datasets", "natural_rag"):
            (project / folder).symlink_to(source / folder)
        (project / "runs/runner").mkdir(parents=True)
        for script in ("common.sh", "sandbox.sh", "set_paths.sh"):
            (project / "runs" / script).symlink_to(source / "runs" / script)
        (project / "runs/actual.sh").symlink_to(source / "runs/all_experiments.sh")
        (project / "runs/runner/build.sh").write_text("exit 0\n")
        (project / "runs/all_experiments.sh").write_text(
            'set -eu\nif [[ ${RUNNER_INDEX_ONLY:-0} == 1 ]]; then exec bash runs/actual.sh "$@"; fi\n'
            'printf "%s\\n" "${RUNNER_WARM_REVISION:-cold}" "${RUNNER_WARM_TOKEN:--}" "$RUNNER_INPUTS" > "$HOME/preflight"\n'
            'out="generated/$3/$2/$1"\nmkdir -p "$out/answers" && touch "$out/answers/.done"\n'
        )
        (project / ".venv/bin").mkdir(parents=True)
        (project / ".venv/bin/activate").write_text(
            f'export PATH={shlex.quote(str(Path(sys.executable).parent))}:"$PATH"\n'
        )
        bin_dir = home / ".local/bin"
        bin_dir.mkdir(parents=True)
        for name, script in {
            "git": 'case "$*" in "branch --show-current") echo oleg;; "rev-parse HEAD") echo revision;; esac',
            "uv": "exit 0",
            "systemctl": 'printf "%s\\n" "$*" >> "$HOME/restarts"',
        }.items():
            command = bin_dir / name
            command.write_text(f"#!/bin/bash\n{script}\n")
            command.chmod(0o755)
        marker = home / ".config/natural-rag/warm-qwen4-dense"
        marker.parent.mkdir(parents=True)
        marker.touch()
        generated = project / "generated"
        for owner in ("Qwen 4 35B/dense 128", "Qwen 3.6 35B/plain"):
            complete(generated / "bl_tiny" / owner)
        queue = Queue(home / "queue", generated)
        workers = Workers(queue, lambda: (set(), {}))
        client = create_app(queue, workers, "secret").test_client()
        name = "dense 128 thinking top20 merged docs warm smoke c"
        result = client.post("/api/jobs", headers={"Authorization": "Bearer secret"},
                             json=dict(dataset="bl_tiny", preset="Qwen 4 35B", config=name))
        self.assertEqual(result.status_code, 201, result.json)
        job = queue.claim("gpu")
        self.assertEqual(job["start_at"], "index")
        self.assertEqual(job["base"], "Qwen 4 35B/dense 128,Qwen 3.6 35B/plain")
        queue.update(job, revision="revision")
        remote = Remote("unused", {"SSH_USER": "test", "SSH_KEY": "unused"})
        phases = []

        def command(operation, unit, *args, data=b""):
            state = home / "units" / unit
            if operation == POLL:
                return (f"0 {state.joinpath('stage').read_text().strip()} 1\n".encode()
                        if state.exists() else b"missing\n")
            self.assertEqual(operation, LAUNCH)
            phases.append(args[8])
            state.mkdir(parents=True)
            script = state / "run.sh"
            script.write_bytes(data)
            result = run_command(
                ["bash", str(script), *map(str, args)],
                env={**os.environ, "HOME": str(home), "PYTHONPATH": str(source)},
                capture_output=True, timeout=15,
            )
            self.assertEqual(result.returncode, 0, (state / "log").read_text())
            return b""

        with patch.object(remote, "command", side_effect=command), patch.object(remote, "upload_inputs"):
            remote.follow(queue, job, index_only=True)
            self.assertFalse((home / "preflight").exists())
            queue.update(job, stage="infer")
            remote.follow(queue, job)
        self.assertEqual(phases, ["index", "continue"])
        self.assertEqual((home / "preflight").read_text().splitlines(), ["revision", job["token"], job["base"]])
        self.assertFalse((home / "restarts").exists())

        queue.update(job, status="done")
        name_b = "dense 128 thinking top20 merged docs warm smoke b"
        queue.submit("bl_tiny", f"Qwen 4 35B/{name_b}")
        fallback = queue.claim("gpu")
        queue.update(fallback, revision="revision")
        with patch.object(remote, "command", side_effect=command), patch.object(remote, "upload_inputs"):
            remote.follow(queue, fallback, index_only=True)
            marker.unlink()
            queue.update(fallback, stage="infer")
            remote.follow(queue, fallback)
        self.assertEqual((home / "preflight").read_text().splitlines(), ["cold", "-", fallback["base"]])
        self.assertEqual((home / "restarts").read_text().splitlines(),
                         ["--user restart natural-rag-models@8100.service"])

        queue.update(fallback, status="done")
        marker.touch()
        run_a = "Qwen 4 35B/dense 128 thinking top20 merged docs warm smoke a"
        existing = generated / "bl_tiny" / run_a
        existing.mkdir()
        owners = "\n".join(fallback["base"].split(",")) + "\n"
        (existing / "use_index.txt").write_text(owners)
        queue.submit("bl_tiny", run_a, resume=True)
        resume = queue.claim("gpu")
        self.assertEqual(resume["start_at"], "infer")
        queue.update(resume, revision="revision")

        def upload_index(_queue, job):
            incoming = generated / "bl_tiny/.runner-incoming" / job["token"]
            incoming.mkdir(parents=True)
            (incoming / "use_index.txt").write_text(owners)

        with (patch.object(remote, "command", side_effect=command), patch.object(remote, "upload_inputs"),
              patch.object(remote, "upload_index", side_effect=upload_index)):
            remote.follow(queue, resume)
        self.assertEqual(phases[-1], "infer")
        self.assertEqual((home / "preflight").read_text().splitlines(), ["revision", resume["token"], resume["base"]])
        self.assertEqual(len((home / "restarts").read_text().splitlines()), 1)


class PresetQueueTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.queue = Queue(root / "state", root / "generated")
        self.root = self.queue.generated / "bl_tiny"
        workers = Workers(self.queue, lambda: (set(), {}))
        self.client = create_app(self.queue, workers, "secret").test_client()
        self.headers = {"Authorization": "Bearer secret"}

    def test_preset_required_and_independent_jobs(self):
        def post(**extra):
            return self.client.post("/api/jobs", headers=self.headers,
                                    json=dict(dataset="bl_tiny", config="dense", **extra))
        self.assertEqual(post().status_code, 400)
        self.assertEqual(post(preset="../bad").status_code, 400)
        for preset in [PRESET, "Astra 6.3"]:
            self.assertEqual(post(preset=preset).status_code, 201)
            self.assertEqual(post(preset=preset).status_code, 409)
        self.assertEqual(len(self.queue.history()), 2)

    def test_compatible_builds_and_cross_preset_deletion_guard(self):
        complete(self.root / key("lightrag hybrid"))
        target = "Astra 6.3/lightrag hybrid"
        self.queue.submit("bl_tiny", target)
        job = self.queue.claim("gpu")
        self.assertEqual(job["base"], key("lightrag hybrid"))
        with self.assertRaises(Conflict):
            self.queue.delete("bl_tiny", job["base"], "all")
        self.queue.update(job, status="done")
        dest = self.root / target
        (dest / "answers").mkdir(parents=True)
        (dest / "answers/.done").touch()
        (dest / "use_index.txt").write_text(job["base"] + "\n")
        self.assertTrue(flags(dest)[0])
        with self.assertRaises(Conflict):
            self.queue.delete("bl_tiny", job["base"], "all")
        self.queue.submit("bl_tiny", "Qwen 4 35B/lightrag hybrid")
        self.assertIsNone(self.queue.claim("gpu")["base"])
        self.queue.delete("bl_tiny", job["base"], "all", dependents=[target])
        self.assertFalse((dest / "answers").exists())

    def test_mixed_owners_and_reported_missing_inputs(self):
        complete(self.root / key("dense"))
        complete(self.root / "Astra 6.3/bm25")
        url = "/api/state?dataset=bl_tiny&preset=Qwen 4 35B"
        state = self.client.get(url, headers=self.headers).json
        self.assertIn(state["preset"], state["presets"])
        info = state["configs"]["dense bm25 rerank llms"]
        self.assertEqual(info["missing_inputs"], ["Qwen 4 35B/llms"])
        self.assertEqual(info["base"].split(",")[:2], [key("dense"), "Astra 6.3/bm25"])
