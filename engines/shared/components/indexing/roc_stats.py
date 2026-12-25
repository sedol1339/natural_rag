"""Per-session counters for corpus exploration."""

from collections import Counter
from contextlib import contextmanager, ExitStack
import errno
from time import perf_counter


def snapshot(root):
    files = {}
    for path in root.rglob("*"):
        if not path.is_symlink() and path.is_file():
            stat = path.stat()
            files[path] = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
    return files


def changes(before, after):
    created = len(after.keys() - before.keys())
    modified = sum(before[p] != after[p] for p in before.keys() & after.keys())
    deleted = len(before.keys() - after.keys())
    return f"created={created} modified={modified} deleted={deleted}"


class SessionStats:
    def __init__(self):
        self.tokens = {"kimi": Counter(), "qwen": Counter()}
        self.tools = Counter()
        self.hits = set()

    def add_usage(self, model, usage):
        totals = self.tokens[model]
        if not isinstance(usage, dict):
            totals["missing"] += 1
            return
        for key, alt in (("prompt_tokens", "input_tokens"), ("completion_tokens", "output_tokens")):
            value = usage.get(key, usage.get(alt))
            if isinstance(value, int):
                totals[key] += value
            else:
                totals["missing"] += 1
                break

    def add_trace(self, model, trace):
        if not trace:
            self.add_usage(model, None)
            return
        for step in trace["steps"]:
            self.add_usage(model, step.get("usage"))
            for tool in step["tools"]:
                name = tool.get("function", {}).get("name")
                self.tools[name] += 1
                if name == "run_subagents":
                    self.tools["wait"] += tool["duration_seconds"]

    def token_summary(self, model):
        totals = self.tokens[model]
        value = f"{totals['prompt_tokens']}/{totals['completion_tokens']}"
        if totals["missing"]:
            value += f"(missing={totals['missing']})"
        return f"{model}_tokens_in/out={value}"

    def search(self, handler, args):
        result = handler(args)
        self.hits.update(p["file"] for p in result.get("passages", []) if p["file"].startswith("docs/"))
        return result


@contextmanager
def session_stats(label, corpus, sources, workspace, *, delegate=None):
    """Observe opens on the shared bind mount, independently of Bash syntax."""
    started = perf_counter()
    stats = delegate.stats if delegate is not None else SessionStats()
    before = snapshot(workspace)
    with ExitStack() as stack:
        try:
            from inotify_simple import INotify, flags

            watcher = stack.enter_context(INotify())
            folders = {path.parent for path in sources}
            watches = {watcher.add_watch(corpus / folder, flags.OPEN | flags.DONT_FOLLOW): folder
                       for folder in folders}
        except ImportError:
            opened = "unavailable(inotify import)"
            watcher = None
        except OSError as exc:
            reason = "inotify watch limit" if exc.errno == errno.ENOSPC else str(exc)
            opened = f"unavailable({reason})"
            watcher = None
        yield stats
        if watcher is not None:
            try:
                events = list(watcher.read(timeout=0))
                seen = {watches[e.wd] / e.name for e in events if e.wd in watches and e.mask & flags.OPEN}
                opened = f"{len(seen & sources)}/{len(sources)}"
                if any(e.mask & flags.Q_OVERFLOW for e in events):
                    opened += "(partial)"
            except OSError as exc:
                opened = f"unavailable({exc})"
    after = snapshot(workspace)
    fields = [f"{label} finished in {perf_counter() - started:.1f}s", stats.token_summary("kimi"),
              f"bash={stats.tools['bash']}", f"opened_docs={opened}"]
    if delegate is not None:
        total, ok = delegate.attempted, delegate.completed
        rate = f"{ok/total:.1%}" if total else "n/a"
        fields.extend([f"subagents={total} completed={ok} success={rate}",
                       f"subagent_wait={stats.tools['wait']:.1f}s", stats.token_summary("qwen"),
                       f"bm25_queries={stats.tools['search']} bm25_docs={len(stats.hits)}/{len(sources)}"])
        final = workspace / "final"
        fields.append("final " + changes({p: v for p, v in before.items() if p.is_relative_to(final)},
                                         {p: v for p, v in after.items() if p.is_relative_to(final)}))
    fields.append("workspace " + changes(before, after))
    print(" | ".join(fields), flush=True)
