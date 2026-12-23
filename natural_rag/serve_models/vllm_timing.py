"""Expose the engine's first output timestamp in non-streaming vLLM chat metrics."""

from datetime import datetime, timezone
from functools import wraps
import time


def with_first_token(builder):
    @wraps(builder)
    def build(metrics, num_generation_tokens, *args, **kwargs):
        result = builder(metrics, num_generation_tokens, *args, **kwargs)
        # EngineCoreOutputs.timestamp uses time.monotonic() on this host.
        # The stock time_to_first_token_ms starts at scheduling, after queueing.
        first = getattr(metrics, "first_token_ts", 0)
        if num_generation_tokens and first and 0 < first <= time.monotonic():
            epoch = time.time() - (time.monotonic() - first)
            result.first_token_at = datetime.fromtimestamp(epoch, timezone.utc).isoformat()
        return result

    return build


class FirstTokenMiddleware:
    """Install once per API process via vLLM's --middleware entry point."""

    def __init__(self, app):
        from vllm.entrypoints.openai.chat_completion import serving

        self.app = app
        serving.build_per_request_timing_metrics = with_first_token(
            serving.build_per_request_timing_metrics
        )

    async def __call__(self, scope, receive, send):
        await self.app(scope, receive, send)
