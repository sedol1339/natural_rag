"""One Waitress process with a persistent queue and one worker per A100."""
import fcntl
import hmac
from ipaddress import IPv4Address
from os import SEEK_END
import logging
from threading import Thread

from dotenv import dotenv_values
from flask import Flask, abort, jsonify, request
from waitress import serve

from natural_rag.datasets.benchmarks import get_benchmark
from natural_rag.model_presets import RUN_PRESETS
from .indexes import resolve_config
from .dashboards import register_routes
from .queue import BENCHMARKS, HERE, STAGES, Conflict, Queue, catalog, flags
from .results import active_inputs, bases, has_outputs, index_dependents, input_ready, next_stage
from .worker import Workers


def settings():
    env = dotenv_values(HERE / ".env", interpolate=False)
    hosts = {str(IPv4Address(item.strip())) for item in env["A100_IPS"].split(",") if item.strip()}
    if not env.get("DASHBOARD_KEY") or len(env["DASHBOARD_KEY"]) < 24:
        raise ValueError("Set DASHBOARD_KEY to a random value at least 24 characters long")
    return hosts, env


def create_app(queue, workers, key):
    app = Flask(__name__, static_folder="static")
    app.config["MAX_CONTENT_LENGTH"] = 65536

    @app.before_request
    def authorize():
        if request.path.startswith("/api/"):
            token = request.headers.get("Authorization", "")
            if not hmac.compare_digest(token.encode(), ("Bearer " + key).encode()):
                abort(401)

    @app.after_request
    def protect(response):
        response.headers.update({
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; base-uri 'none'",
        })
        return response

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/api/state")
    def state():
        dataset = request.args.get("dataset", "bl")
        try:
            benchmark = get_benchmark(dataset)
        except KeyError:
            abort(400)
        preset = request.args.get("preset", next(iter(RUN_PRESETS)))
        if preset not in RUN_PRESETS:
            abort(400)
        raw = catalog()
        configs = {}
        root = queue.generated / dataset
        resets = queue.resets(dataset)
        dependents = index_dependents(queue.generated, dataset, raw)
        for name in raw:
            key = f"{preset}/{name}"
            directory = root / key
            if directory.parent.is_symlink() or directory.is_symlink():
                continue
            try:
                config = resolve_config(root, raw, preset, name)
            except ValueError:
                continue  # A partial preset may omit required roles.
            configs[name] = config
            config["dependents"] = [child for child in dependents.get(key, [])
                                    if has_outputs(root / child)]
            config["missing_inputs"] = [owner for owner in bases(config["base"] or config["build_base"])
                                        if not input_ready(root / owner)]
            config["flags"] = flags(directory, own=bool(config["build_base"]))
            config["exists"] = directory.is_dir()
            config["resume"] = (next_stage(config["flags"], config["index_only"],
                                           infer_only=benchmark.offline_only or config["infer_only"])
                                if config["flags"][0] or key in resets else None)
            config["reset"] = resets.get(key)
        jobs = queue.history()
        for job in jobs:
            job["inputs"] = active_inputs(job)
            if "/" not in job["config"]:
                job["copy_invalidated"] = True
            job["can_force"] = workers.can_force(job)
        return jsonify(configs=configs, dataset=dataset, preset=preset, presets=list(RUN_PRESETS), datasets=list(BENCHMARKS), dashboards_available=True, jobs=jobs,
                       hosts=workers.hosts.copy(), stages=STAGES)

    @app.errorhandler(Conflict)
    def conflict(exc):
        return jsonify(error=str(exc)), 409

    @app.post("/api/jobs")
    def submit():
        data = request.get_json()
        if not isinstance(data, dict) or not all(isinstance(data.get(k), str) for k in ("dataset", "preset", "config")):
            abort(400)
        dataset, config = data["dataset"], data["preset"] + "/" + data["config"]
        confirmed = data.get("confirmed") is True
        host, branch = data.get("host"), data.get("branch")
        if host is not None and (not isinstance(host, str) or host not in workers.settings()[0]):
            return jsonify(error="Select a configured A100 address"), 400
        if branch is not None and (not isinstance(branch, str) or not branch):
            return jsonify(error="Select a valid VPS branch name"), 400
        remote_ready = any(f"{dataset}/{config}" in info.get("ready", {})
                           for address, info in workers.hosts.copy().items()
                           if host is None or address == host)
        try:
            number = queue.submit(dataset, config, confirmed, resume=data.get("resume") is True,
                                  remote_ready=remote_ready, dependents=data.get("dependents"),
                                  host=host, branch=branch, judge=data.get("judge"),
                                  infer_only=data.get("infer_only", False))
            return jsonify(id=number), 201
        except ValueError as exc:
            return jsonify(error=str(exc)), 400

    @app.post("/api/results/delete")
    def delete():
        data = request.get_json()
        if not isinstance(data, dict) or not all(isinstance(data.get(k), str) for k in ("dataset", "preset", "config", "scope")):
            abort(400)
        if data.get("confirmed") is not True:
            raise Conflict("Confirm deletion of the results")
        try:
            queue.delete(data["dataset"], data["preset"] + "/" + data["config"], data["scope"], dependents=data.get("dependents"))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        return jsonify(ok=True)

    @app.post("/api/jobs/<int:number>/cancel")
    def cancel(number):
        queue.cancel(number)
        return jsonify(ok=True)

    @app.post("/api/jobs/<int:number>/force-fail")
    def force_fail(number):
        data = request.get_json()
        if not isinstance(data, dict) or data.get("confirmed") is not True:
            raise Conflict("Confirm marking the job as failed")
        queue.force_fail(number, workers.can_force)
        return jsonify(ok=True)

    @app.post("/api/jobs/<int:number>/copy")
    def retry(number):
        queue.retry_copy(number)
        return jsonify(ok=True)

    @app.get("/api/jobs/<int:number>/log")
    def log(number):
        path = queue.state / f"{number}.log"
        start = max(0, request.args.get("offset", 0, type=int))
        limit = 131072
        try:
            with path.open("rb") as stream:
                size = stream.seek(0, SEEK_END)
                if request.args.get("tail") == "1":
                    start = max(0, size - limit)
                stream.seek(min(start, size))
                data = stream.read(limit)
                return jsonify(text=data.decode(errors="replace"), offset=stream.tell())
        except FileNotFoundError:
            return jsonify(text="", offset=0)

    register_routes(app)
    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    _, env = settings()
    queue = Queue()
    lock = (queue.state / "lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    workers = Workers(queue, settings)
    Thread(target=workers.supervise, daemon=True).start()
    serve(create_app(queue, workers, env["DASHBOARD_KEY"]), host="0.0.0.0",
          port=int(env.get("PORT", "8052")), max_request_body_size=65536, channel_timeout=30)
