"""One Waitress process with a persistent queue and one worker per A100."""
import fcntl
import hmac
from ipaddress import IPv4Address
import logging
from threading import Thread

from dotenv import dotenv_values
from flask import Flask, abort, jsonify, request
from waitress import serve

from .dashboards import register_routes
from .queue import BENCHMARKS, HERE, STAGES, Conflict, Queue, catalog, flags
from .results import active_inputs, bases, has_outputs, index_dependents, input_ready, next_stage
from .worker import Workers


def settings():
    env = dotenv_values(HERE / ".env", interpolate=False)
    hosts = {str(IPv4Address(item.strip())) for item in env["A100_IPS"].split(",") if item.strip()}
    if not env.get("DASHBOARD_KEY") or len(env["DASHBOARD_KEY"]) < 24:
        raise ValueError("Задайте случайный DASHBOARD_KEY длиной от 24 символов")
    return hosts, env


def create_app(queue, workers, key):
    app = Flask(__name__, static_folder="static")
    app.config["MAX_CONTENT_LENGTH"] = 2048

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
        if dataset not in BENCHMARKS:
            abort(400)
        configs = catalog()
        resets = queue.resets(dataset)
        dependents = index_dependents(queue.generated, dataset, configs)
        inputs = {owner for c in configs.values() for owner in bases(c["base"] or c["build_base"])}
        missing = {owner for owner in inputs if not input_ready(queue.generated / dataset / owner)}
        for name, config in configs.items():
            directory = queue.generated / dataset / name
            config["dependents"] = [child for child in dependents.get(name, [])
                                    if has_outputs(directory.parent / child)]
            config["missing_inputs"] = [owner for owner in bases(config["base"] or config["build_base"])
                                        if owner in missing]
            config["flags"] = flags(directory, own=bool(config["build_base"]))
            config["exists"] = directory.is_dir()
            config["resume"] = next_stage(config["flags"], config["index_only"]) if config["flags"][0] or name in resets else None
            config["reset"] = resets.get(name)
        jobs = queue.history()
        for job in jobs:
            job["inputs"] = active_inputs(job)
            job["can_force"] = workers.can_force(job)
        return jsonify(configs=configs, datasets=list(BENCHMARKS), dashboards_available=True, jobs=jobs,
                       hosts=workers.hosts.copy(), stages=STAGES)

    @app.errorhandler(Conflict)
    def conflict(exc):
        return jsonify(error=str(exc)), 409

    @app.post("/api/jobs")
    def submit():
        data = request.get_json()
        if not isinstance(data, dict) or not all(isinstance(data.get(k), str) for k in ("dataset", "config")):
            abort(400)
        dataset, config = data["dataset"], data["config"]
        confirmed = data.get("confirmed") is True
        remote_ready = any(f"{dataset}/{config}" in host.get("ready", {})
                           for host in workers.hosts.copy().values())
        try:
            number = queue.submit(dataset, config, confirmed, resume=data.get("resume") is True,
                                  remote_ready=remote_ready, dependents=data.get("dependents"))
            return jsonify(id=number), 201
        except ValueError as exc:
            return jsonify(error=str(exc)), 400

    @app.post("/api/results/delete")
    def delete():
        data = request.get_json()
        if not isinstance(data, dict) or not all(isinstance(data.get(k), str) for k in ("dataset", "config", "scope")):
            abort(400)
        if data.get("confirmed") is not True:
            raise Conflict("Подтвердите удаление результатов")
        try:
            queue.delete(data["dataset"], data["config"], data["scope"], dependents=data.get("dependents"))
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
            raise Conflict("Подтвердите принудительное завершение задания")
        queue.force_fail(number, workers.can_force)
        return jsonify(ok=True)

    @app.post("/api/jobs/<int:number>/copy")
    def retry(number):
        queue.retry_copy(number)
        return jsonify(ok=True)

    @app.get("/api/jobs/<int:number>/log")
    def log(number):
        path = queue.state / f"{number}.log"
        if not path.exists():
            return jsonify(text="", offset=0)
        start = max(0, request.args.get("offset", 0, type=int))
        with path.open("rb") as stream:
            stream.seek(min(start, path.stat().st_size))
            data = stream.read(131072)
            return jsonify(text=data.decode(errors="replace"), offset=stream.tell())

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
          port=int(env.get("PORT", "8052")), max_request_body_size=2048, channel_timeout=30)
