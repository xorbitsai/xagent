"""The task a model call is made for, so model-layer logs can name it."""

from contextvars import ContextVar

# The execution id of the agent run the current model call belongs to; ``None``
# outside a run. ``AgentRunner.run`` sets it for the length of a run.
model_call_task_id: ContextVar[str | None] = ContextVar(
    "model_call_task_id", default=None
)
