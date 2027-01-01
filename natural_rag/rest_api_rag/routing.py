"""Validate text routing decisions and apply the shared fallback."""

DENSE_DOCS = "DENSE_DOCS"
AGENT_G = "AGENT_G"


def route_decision(answer, finish_reason, *, timed_out=False):
    label = answer.strip() if isinstance(answer, str) else ""
    if timed_out:
        fallback = "timeout"
    elif answer is None or (isinstance(answer, str) and not label):
        fallback = "empty"
    elif finish_reason != "stop" or label not in {DENSE_DOCS, AGENT_G}:
        fallback = "invalid"
    else:
        fallback = None
    return {
        "answer": "",
        "extra": {"route": label if fallback is None else DENSE_DOCS, "route_fallback": fallback},
    }
