"""Per-workflow call accounting. Token counts are explicitly local estimates."""
from contextvars import ContextVar

current = ContextVar("workflow_metrics", default=None)


def record(agent, latency, input_tokens, output_tokens, success):
    metrics = current.get()
    if metrics is not None:
        metrics.append(dict(agent=agent, latency_seconds=round(latency, 4), input_tokens_estimated=input_tokens,
                            output_tokens_estimated=output_tokens, success=success))
