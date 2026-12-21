from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from ...config import get_tool_max_concurrency, get_tool_parallel_enabled
from ..context_ref import ContextReference
from ..task_runtime import (
    PREFERRED_INPUT_MODALITIES_METADATA_KEY,
    normalize_input_modalities,
)
from .agent import Agent
from .attachments import build_image_context_references
from .budget import BudgetPolicyProvider
from .context.skill_tool import (
    DURABLE_LOADED_SKILLS_INCOMPLETE_METADATA_KEY,
    DURABLE_LOADED_SKILLS_METADATA_KEY,
    LOADED_SKILLS_METADATA_KEY,
    RECOVERED_LOADED_SKILLS_METADATA_KEY,
    RECOVERED_SKILL_CONTEXT_METADATA_KEY,
    normalize_loaded_skill_names,
)
from .deferred_tools import DEFAULT_PRELOAD_TOKEN_BUDGET
from .interruption import (
    INTERRUPTION_REASON_KEY,
    classify_run_result,
    interruption_reason_value,
)
from .live_input import LiveInputAdmission, LiveInputOffer
from .pattern import AutoPattern, DAGPattern, LLMPlanGenerator, ReActPattern
from .registry import ExecutionRegistry
from .result import (
    COMPLETION_OUTCOMES,
    NO_OUTPUT_PLACEHOLDER,
    normalize_tool_failure_code,
)
from .runner import AgentRunner, UserMessageInjectionOutcome
from .tracing import TraceEventCallback

logger = logging.getLogger(__name__)

INTERRUPTED_USER_MESSAGE = (
    "The previous run was stopped. You can send another message to continue."
)


@dataclass
class AgentExecutionConfig:
    name: str
    pattern: str
    llm: Any | None
    compact_llm: Any | None = None
    tools: list[Any] = field(default_factory=list)
    tracer: Any | None = None
    system_prompt: str | None = None
    workspace_base_dir: str = "workspace"
    workspace_enabled: bool = True
    allowed_external_dirs: list[str] | None = None
    scope_segments: tuple[str, ...] = ()
    current_task_id: str | None = None
    service_id: str | None = None
    registry: ExecutionRegistry | None = None
    dag_max_concurrency: int = 4
    react_max_iterations: int = 200
    tool_parallel_enabled: bool = field(default_factory=get_tool_parallel_enabled)
    tool_max_concurrency: int = field(default_factory=get_tool_max_concurrency)
    outbound_message_handler: Any | None = None
    # Polled per step by the pattern loop; returns a reason to interrupt the run
    # (e.g. a mid-run quota gate). None => never interrupt from a checker.
    interrupt_checker: Any | None = None
    conversation_history: list[dict[str, Any]] = field(default_factory=list)
    execution_context_messages: list[dict[str, Any]] = field(default_factory=list)
    recovered_skill_context: str | None = None
    recovered_loaded_skill_names: list[str] = field(default_factory=list)
    recovered_durable_loaded_skill_names: list[str] = field(default_factory=list)
    # A fresh durable read failed: the cached names above are partial, so no
    # new native coverage claim may be published from them.
    recovered_durable_loaded_skills_incomplete: bool = False
    memory_store: Any | None = None
    memory_tools_factory: Any | None = None
    memory_similarity_threshold: float | None = None
    skill_manager: Any | None = None
    skill_scope_context: Any | None = None
    allowed_skills: list[str] | None = None
    # Capability gate: False overrides an explicitly supplied manager/list.
    skills_enabled: bool = True
    user_interaction_enabled: bool = True
    # Host opt-in for ReAct: withhold connector tool schemas until the model
    # loads them with ``load_tools`` (see ``deferred_tools``).
    defer_connector_schemas: bool = False
    # Estimated tokens of connector schemas pre-loaded because a user message
    # names the connector. The allowance applies to each newly scanned user
    # message, not to the whole session: loaded tools are never evicted, so a
    # long conversation can accumulate more than this in total.
    deferred_preload_token_budget: int = DEFAULT_PRELOAD_TOKEN_BUDGET
    # Built-in tool categories (e.g. ``("image", "ppt")``) whose schemas are
    # withheld the same way; empty keeps them all sent.
    defer_builtin_tool_categories: tuple[str, ...] = ()
    preferred_input_modalities: tuple[str, ...] = ()
    execution_metadata: dict[str, Any] = field(default_factory=dict)
    budget_policy_provider: BudgetPolicyProvider | None = None
    # ``agents.tool_choice``: "auto" lets the model answer in plain text,
    # None or "required" keep the forced tool call.
    agent_tool_choice: str | None = None
    # ``agents.reasoning_effort``: "off", "low", "medium", "high" or None.
    agent_reasoning_effort: str | None = None


class AgentExecutionAdapter:
    """Adapter that routes AgentService executions into agent."""

    def __init__(self, config: AgentExecutionConfig) -> None:
        self.config = config
        self.registry = config.registry or ExecutionRegistry()

    async def execute(
        self,
        *,
        task: str,
        context: dict[str, Any] | None = None,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        if self.config.llm is None:
            error_msg = (
                f"Agent '{self.config.name}' has no LLM configured for agent execution."
            )
            logger.error(error_msg)
            return {
                "status": "error",
                "output": error_msg,
                "success": False,
                "error": error_msg,
                "metadata": {
                    "agent_name": self.config.name,
                    "execution_type": "agent_error",
                },
            }

        execution_id = str(
            task_id or self.config.current_task_id or self.config.service_id or ""
        )
        runner, execution_type = self._build_runner()
        handle = self.registry.start(
            runner,
            execution_id=execution_id,
            task=task,
            metadata=self._execution_metadata(
                execution_type=execution_type,
                request_context=context,
                include_request_context=True,
            ),
            workspace_id=self._workspace_id(execution_id),
            allowed_external_dirs=self.config.allowed_external_dirs,
            initial_messages=self._initial_messages(),
            task_context_refs=self._request_context_refs(context),
            interrupt_checker=self.config.interrupt_checker,
        )
        if handle.task is None:
            raise RuntimeError("Execution registry did not create a task.")
        result = await handle.task
        return self._normalize_result(
            result=result,
            execution_type=execution_type,
            execution_id=execution_id,
        )

    def start(
        self,
        *,
        task: str,
        context: dict[str, Any] | None = None,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        if self.config.llm is None:
            raise ValueError(
                f"Agent '{self.config.name}' has no LLM configured for agent execution."
            )
        execution_id = str(
            task_id or self.config.current_task_id or self.config.service_id or ""
        )
        runner, execution_type = self._build_runner()
        handle = self.registry.start(
            runner,
            execution_id=execution_id,
            task=task,
            metadata=self._execution_metadata(
                execution_type=execution_type,
                request_context=context,
                include_request_context=True,
            ),
            workspace_id=self._workspace_id(execution_id),
            allowed_external_dirs=self.config.allowed_external_dirs,
            initial_messages=self._initial_messages(),
            task_context_refs=self._request_context_refs(context),
            interrupt_checker=self.config.interrupt_checker,
        )
        return handle.to_dict()

    def pause(self, execution_id: str, reason: str | None = None) -> bool:
        return self.registry.pause(execution_id, reason=reason)

    async def resume(self, execution_id: str, **kwargs: Any) -> dict[str, Any] | None:
        kwargs.setdefault("workspace_id", self._workspace_id(execution_id))
        # Carry the mid-run quota checker into the resumed run too, so a
        # paused-and-resumed continuation is gated like a fresh run.
        kwargs.setdefault("interrupt_checker", self.config.interrupt_checker)
        # The handle may have been built by post_user_message before the
        # host installed the outbound handler, so re-read it from config
        # for the resumed run (#1328).
        kwargs.setdefault(
            "outbound_message_handler", self.config.outbound_message_handler
        )
        resume_metadata = dict(kwargs.get("metadata") or {})
        # The current service policy is trusted and must dominate both a
        # checkpoint and caller-supplied resume metadata.
        resume_metadata.update(self.config.execution_metadata)
        resume_metadata.update(self._recovered_skill_metadata())
        preferred_modalities = normalize_input_modalities(
            self.config.preferred_input_modalities
        )
        resume_metadata[PREFERRED_INPUT_MODALITIES_METADATA_KEY] = list(
            preferred_modalities
        )
        kwargs["metadata"] = resume_metadata
        handle = self.registry.get(execution_id)
        if handle is None:
            runner, execution_type = self._build_runner()
            self.registry.register(
                execution_id,
                runner,
                metadata=self._execution_metadata(execution_type=execution_type),
            )
        else:
            # AgentService may have rebuilt the tool objects after a connection
            # or policy change. A paused runner still holds the previous list.
            handle.runner.agent.tools = self.config.tools
            handle.runner.agent.memory_store = self.config.memory_store
            handle.runner.agent.memory_tools_factory = self.config.memory_tools_factory
            handle.runner.budget_policy_provider = self.config.budget_policy_provider
            execution_type = str(
                handle.metadata.get("execution_type") or self._execution_type()
            )

        result = await self.registry.resume(execution_id, **kwargs)
        if result is None:
            return None
        return self._normalize_result(
            result=result,
            execution_type=execution_type,
            execution_id=execution_id,
        )

    def offer_live_user_message(
        self,
        execution_id: str,
        *,
        execution_message: str,
        display_message: str,
        turn_id: str,
        admission: LiveInputAdmission,
    ) -> LiveInputOffer:
        return self.registry.offer_live_user_message(
            execution_id,
            execution_message=execution_message,
            display_message=display_message,
            turn_id=turn_id,
            admission=admission,
        )

    async def post_user_message(
        self,
        execution_id: str,
        message: str | None = None,
        *,
        execution_message: str | None = None,
        display_message: str | None = None,
        files: list[dict[str, Any]] | None = None,
        message_metadata: dict[str, Any] | None = None,
        turn_id: str | None = None,
        request_interrupt: bool = True,
        reason: str | None = None,
    ) -> UserMessageInjectionOutcome:
        if self.registry.get(execution_id) is None:
            runner, execution_type = self._build_runner()
            self.registry.register(
                execution_id,
                runner,
                metadata=self._execution_metadata(execution_type=execution_type),
            )
        result = await self.registry.post_user_message(
            execution_id,
            message,
            execution_message=execution_message,
            display_message=display_message,
            files=files,
            message_metadata=message_metadata,
            turn_id=turn_id,
            request_interrupt=request_interrupt,
            reason=reason,
        )
        return result.outcome

    def cancel(self, execution_id: str, reason: str | None = None) -> bool:
        return self.registry.cancel(execution_id, reason=reason)

    def get_status(self, execution_id: str) -> dict[str, Any] | None:
        return self.registry.get_status(execution_id)

    def list_statuses(self) -> list[dict[str, Any]]:
        return self.registry.list_statuses()

    def _workspace_id(self, execution_id: str) -> str:
        return str(
            self.config.service_id or self.config.current_task_id or execution_id
        )

    def _execution_metadata(
        self,
        *,
        execution_type: str,
        request_context: dict[str, Any] | None = None,
        include_request_context: bool = False,
    ) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            **self.config.execution_metadata,
            "execution_type": execution_type,
            "pattern": self.config.pattern,
        }
        recovered_skill_names = normalize_loaded_skill_names(
            self.config.recovered_loaded_skill_names
        )
        metadata.update(self._recovered_skill_metadata())
        if include_request_context:
            metadata["request_context"] = dict(request_context or {})
            metadata["selected_skill_context"] = self.config.recovered_skill_context
            if recovered_skill_names:
                metadata[LOADED_SKILLS_METADATA_KEY] = recovered_skill_names
        preferred_modalities = normalize_input_modalities(
            self.config.preferred_input_modalities
        )
        if preferred_modalities:
            metadata[PREFERRED_INPUT_MODALITIES_METADATA_KEY] = list(
                preferred_modalities
            )
        return metadata

    def _recovered_skill_metadata(self) -> dict[str, Any]:
        metadata: dict[str, Any] = {}
        recovered_names = normalize_loaded_skill_names(
            self.config.recovered_loaded_skill_names
        )
        durable_names = normalize_loaded_skill_names(
            self.config.recovered_durable_loaded_skill_names
        )
        if self.config.recovered_skill_context:
            metadata[RECOVERED_SKILL_CONTEXT_METADATA_KEY] = (
                self.config.recovered_skill_context
            )
        if recovered_names:
            metadata[RECOVERED_LOADED_SKILLS_METADATA_KEY] = recovered_names
        if self.config.recovered_durable_loaded_skills_incomplete:
            metadata[DURABLE_LOADED_SKILLS_INCOMPLETE_METADATA_KEY] = True
        elif durable_names:
            metadata[DURABLE_LOADED_SKILLS_METADATA_KEY] = durable_names
        return metadata

    def _build_runner(self) -> tuple[AgentRunner, str]:
        pattern, execution_type = self._build_pattern()
        skill_manager = (
            self.config.skill_manager if self.config.skills_enabled else None
        )
        if self.config.skills_enabled and skill_manager is None:
            from ...skills.utils import create_skill_manager

            skill_manager = create_skill_manager(
                context=self.config.skill_scope_context
            )
        agent = Agent(
            name=self.config.name,
            patterns=[pattern],
            tools=self.config.tools,
            llm=self.config.llm,
            compact_llm=self.config.compact_llm,
            system_prompt=self.config.system_prompt,
            metadata={
                **self.config.execution_metadata,
                "pattern": self.config.pattern,
            },
            memory_store=self.config.memory_store,
            memory_tools_factory=self.config.memory_tools_factory,
            memory_similarity_threshold=self.config.memory_similarity_threshold,
            skill_manager=skill_manager,
            allowed_skills=(
                self.config.allowed_skills if self.config.skills_enabled else None
            ),
        )
        return (
            AgentRunner(
                budget_policy_provider=self.config.budget_policy_provider,
                agent=agent,
                tracer=self.config.tracer,
                callbacks=[TraceEventCallback()],
                workspace_base_dir=self.config.workspace_base_dir,
                workspace_enabled=self.config.workspace_enabled,
                scope_segments=self.config.scope_segments,
                outbound_message_handler=self.config.outbound_message_handler,
            ),
            execution_type,
        )

    def _build_pattern(self) -> tuple[Any, str]:
        if self.config.pattern == "dag_plan_execute":
            return (
                DAGPattern(
                    LLMPlanGenerator(),
                    max_concurrency=self.config.dag_max_concurrency,
                    user_interaction_enabled=self.config.user_interaction_enabled,
                    react_agent_tool_choice=self.config.agent_tool_choice,
                    react_agent_reasoning_effort=self.config.agent_reasoning_effort,
                ),
                "agent_dag",
            )
        if self.config.pattern == "auto":
            return (
                AutoPattern(
                    react_pattern=ReActPattern(
                        max_iterations=self.config.react_max_iterations,
                        tool_parallel_enabled=self.config.tool_parallel_enabled,
                        tool_max_concurrency=self.config.tool_max_concurrency,
                        user_interaction_enabled=self.config.user_interaction_enabled,
                        defer_connector_schemas=self.config.defer_connector_schemas,
                        deferred_preload_token_budget=(
                            self.config.deferred_preload_token_budget
                        ),
                        defer_builtin_tool_categories=(
                            self.config.defer_builtin_tool_categories
                        ),
                        agent_tool_choice=self.config.agent_tool_choice,
                        agent_reasoning_effort=self.config.agent_reasoning_effort,
                    ),
                    dag_pattern=DAGPattern(
                        LLMPlanGenerator(),
                        max_concurrency=self.config.dag_max_concurrency,
                        user_interaction_enabled=self.config.user_interaction_enabled,
                        react_agent_tool_choice=self.config.agent_tool_choice,
                        react_agent_reasoning_effort=self.config.agent_reasoning_effort,
                    ),
                ),
                "agent_auto",
            )
        if self.config.pattern == "single_call":
            return (
                ReActPattern(
                    # Two counted iterations: the tool call and the answer.
                    # Each stored-result read on the forced answer turn, and
                    # each read refused there because its path is not a
                    # stored result, adds one more on top
                    # (forced_answer_extra_iterations), so a read does not use
                    # up the answer's iteration.
                    max_iterations=2,
                    finalize_after_tool_result=True,
                    tool_parallel_enabled=self.config.tool_parallel_enabled,
                    tool_max_concurrency=self.config.tool_max_concurrency,
                    user_interaction_enabled=self.config.user_interaction_enabled,
                    agent_tool_choice=self.config.agent_tool_choice,
                    agent_reasoning_effort=self.config.agent_reasoning_effort,
                ),
                "agent_single_call",
            )
        return (
            ReActPattern(
                max_iterations=self.config.react_max_iterations,
                tool_parallel_enabled=self.config.tool_parallel_enabled,
                tool_max_concurrency=self.config.tool_max_concurrency,
                user_interaction_enabled=self.config.user_interaction_enabled,
                defer_connector_schemas=self.config.defer_connector_schemas,
                deferred_preload_token_budget=(
                    self.config.deferred_preload_token_budget
                ),
                defer_builtin_tool_categories=(
                    self.config.defer_builtin_tool_categories
                ),
                agent_tool_choice=self.config.agent_tool_choice,
                agent_reasoning_effort=self.config.agent_reasoning_effort,
            ),
            "agent_react",
        )

    def _initial_messages(self) -> list[dict[str, Any]]:
        return [
            *self.config.execution_context_messages,
            *self.config.conversation_history,
        ]

    @staticmethod
    def _request_context_refs(
        context: dict[str, Any] | None,
    ) -> tuple[ContextReference, ...]:
        if not isinstance(context, dict):
            return ()
        references: list[ContextReference] = []
        seen: set[str] = set()
        for key in ("file_info", "files", "attachments"):
            for reference in build_image_context_references(context.get(key)):
                if reference.file_id in seen:
                    continue
                seen.add(reference.file_id)
                references.append(reference)
        return tuple(references)

    def _execution_type(self) -> str:
        if self.config.pattern == "dag_plan_execute":
            return "agent_dag"
        if self.config.pattern == "auto":
            return "agent_auto"
        if self.config.pattern == "single_call":
            return "agent_single_call"
        return "agent_react"

    def _normalize_result(
        self,
        *,
        result: dict[str, Any],
        execution_type: str,
        execution_id: str,
    ) -> dict[str, Any]:
        status = result.get(
            "status",
            "completed" if result.get("success") else "failed",
        )
        output: Any
        if status == "interrupted":
            # Keep the pattern-specific error in ``error``/``agent_result`` for
            # diagnostics, but never expose implementation names such as
            # ``ReActPattern`` as user-facing output.
            output = INTERRUPTED_USER_MESSAGE
        else:
            output = result.get("output", result.get("response", result.get("error")))
            if not output and not result.get("_output_guardrail_applied"):
                # This backfill and the raw ``agent_result`` preserved below
                # must stay distinguishable: the delegated-child classifier
                # in ``agent_tool.py`` reads the pre-backfill answer from
                # ``agent_result`` specifically so a backfilled preamble
                # cannot be mistaken for a real final answer.
                output = self._latest_assistant_message(result.get("context"))
        if not output and result.get("success"):
            # A run that reports success with nothing to show is a bug in the
            # pattern that produced it, and the placeholder erases the evidence.
            # Log before substituting so there is something to debug from.
            #
            # Gated on ``success`` because an empty output is legitimate on every
            # non-success path: a ``waiting_for_user`` pause carries only its
            # message, so warning on emptiness alone would fire on the ordinary
            # first-turn clarification and drown the real signal.
            logger.warning(
                "Agent %r produced no output; substituting the placeholder. "
                "execution_type=%s pattern=%s status=%s success=%s task_id=%s",
                self.config.name,
                execution_type,
                self.config.pattern,
                status,
                result.get("success"),
                execution_id,
            )
        normalized = {
            "status": status,
            "output": output or NO_OUTPUT_PLACEHOLDER,
            "success": result.get("success", False),
            "error": result.get("error"),
            "metadata": {
                **self.config.execution_metadata,
                "agent_name": self.config.name,
                "execution_type": execution_type,
                "pattern": self.config.pattern,
                "task_id": execution_id,
            },
            "agent_result": result,
            "injection_outcome_unknown": result.get("injection_outcome_unknown", False),
        }
        if not output:
            # ``output`` above now holds the placeholder, which a reader cannot
            # tell from a real answer; this key is the supported way to know
            # the run produced none.
            normalized["output_missing"] = True
        if result.get("input_review_rejected") is True:
            normalized["input_review_rejected"] = True
            error_code = result.get("error_code")
            if isinstance(error_code, str):
                normalized["error_code"] = error_code
        completion_outcome = result.get("completion_outcome")
        if completion_outcome in COMPLETION_OUTCOMES:
            normalized["completion_outcome"] = completion_outcome
            normalized["metadata"]["completion_outcome"] = completion_outcome
        termination_reason = result.get("termination_reason")
        if termination_reason in ("max_iterations", "step_failed", "token_budget"):
            normalized["termination_reason"] = termination_reason
            normalized["metadata"]["termination_reason"] = termination_reason
        # The supported contract for whatever settles the run; only a value
        # the classifier recognises crosses this boundary.
        if not result.get("success"):
            interruption_reason = interruption_reason_value(classify_run_result(result))
            if interruption_reason is not None:
                normalized[INTERRUPTION_REASON_KEY] = interruption_reason
                normalized["metadata"][INTERRUPTION_REASON_KEY] = interruption_reason
        # The provider failure behind a failed run travels in its own keys;
        # ``output`` above is still backfilled from ``error``. Only a
        # well-formed value crosses this boundary.
        diagnostic_error = result.get("diagnostic_error")
        if type(diagnostic_error) is str and diagnostic_error.strip():
            normalized["diagnostic_error"] = diagnostic_error
        model_error = result.get("model_error")
        if type(model_error) is dict:
            normalized["model_error"] = model_error
        failure_code = normalize_tool_failure_code(result.get("failure_code"))
        if failure_code is not None:
            normalized["failure_code"] = failure_code
        # Run classification for whatever reports the settled run. Each value
        # crosses this boundary only in its expected type; ``metadata`` above
        # stays config-only because the resume path sends it to the browser.
        finish_reason = result.get("finish_reason")
        if type(finish_reason) is str and finish_reason.strip():
            normalized["finish_reason"] = finish_reason
        if result.get("empty_final_answer") is True:
            normalized["empty_final_answer"] = True
        raw_metadata = result.get("metadata")
        if isinstance(raw_metadata, dict):
            first_delta_at = raw_metadata.get("first_answer_delta_at")
            if type(first_delta_at) is str:
                normalized["first_answer_delta_at"] = first_delta_at
        if status == "waiting_for_user":
            message = str(result.get("message") or output or "")
            interactions = result.get("interactions")
            normalized.update(
                {
                    "message": message,
                    "message_type": result.get("message_type", "question"),
                    "interactions": interactions,
                    "chat_response": {
                        "message": message,
                        "interactions": interactions
                        if isinstance(interactions, list)
                        else [],
                    },
                    # This top-level key is the supported contract for
                    # readers of the clarification draft. ``agent_result``
                    # above is a diagnostic snapshot of the raw pattern
                    # result, already read by ``agent_tool.py`` and
                    # ``websocket.py`` for other purposes -- it happens to
                    # carry the same draft too, but callers should not dig
                    # it out from there.
                    "clarification_draft": result.get("clarification_draft"),
                    # Empty list rather than ``None`` so a reader only ever
                    # needs one check (``if superseded:``) instead of also
                    # distinguishing "key absent" from "key present but
                    # empty".
                    "clarification_superseded_step_ids": (
                        result.get("clarification_superseded_step_ids") or []
                    ),
                }
            )
        if status == "interrupted":
            # A losing waiting step can still be superseded in a batch whose
            # winner is an interrupt rather than a question (the DAG ranks
            # an interrupt ahead of a waiting result within the same
            # wakeup), so this key must reach the top level here too --
            # otherwise a reader has no way to tell "no sibling was
            # superseded" apart from "this status never carries the key".
            # Same empty-list default as the waiting branch above, for the
            # same reason: one ``if superseded:`` check covers both.
            normalized["clarification_superseded_step_ids"] = (
                result.get("clarification_superseded_step_ids") or []
            )
        return normalized

    def _latest_assistant_message(self, context: Any) -> str | None:
        messages = getattr(context, "messages", None)
        if not isinstance(messages, list):
            return None
        for message in reversed(messages):
            if getattr(message, "role", None) != "assistant":
                continue
            content = getattr(message, "content", None)
            if isinstance(content, str) and content:
                return content
        return None
