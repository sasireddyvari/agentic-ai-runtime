import json
import logging
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from .state import SQLiteStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Final:
    text: str


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]


class Model(Protocol):
    def decide(self, messages: list[dict], tools: list[Tool]) -> ToolCall | Final: ...


class RecoveryRequired(RuntimeError):
    pass


class Agent:
    def __init__(self, model: Model, tools: list[Tool], store: SQLiteStore,
                 max_steps: int = 8):
        if max_steps < 1 or len({t.name for t in tools}) != len(tools):
            raise ValueError("Invalid step limit or duplicate tool names")
        self.model = model
        self.tools = {t.name: t for t in tools}
        self.store = store
        self.max_steps = max_steps

    def run(self, session_id: str, prompt: str) -> str:
        if not session_id or not prompt.strip():
            raise ValueError("Session ID and prompt are required")
        saved = self.store.load(session_id)
        if saved:
            version, state = saved
            if state["messages"][0]["content"] != prompt:
                raise ValueError("Session already belongs to another prompt")
        else:
            state = {"messages": [{"role": "user", "content": prompt}],
                     "steps": 0, "pending": None, "answer": None}
            version = self.store.save(session_id, 0, state)
        if state["pending"] is not None:
            raise RecoveryRequired("Reconcile the pending tool before resuming")
        if state["answer"] is not None:
            return state["answer"]

        while state["steps"] < self.max_steps:
            decision = self.model.decide(state["messages"], list(self.tools.values()))
            state["steps"] += 1
            if isinstance(decision, Final):
                state["answer"] = decision.text
                self.store.save(session_id, version, state)
                return decision.text
            if not isinstance(decision, ToolCall) or decision.name not in self.tools:
                raise ValueError("Unknown or invalid tool decision")
            if not decision.id or not isinstance(decision.arguments, dict):
                raise ValueError("Invalid tool call")
            state["messages"].append({"role": "assistant", "content": None,
                "tool_calls": [{"id": decision.id, "type": "function", "function": {
                    "name": decision.name, "arguments": json.dumps(decision.arguments, allow_nan=False)
                }}]})
            # Persist intent before invoking a tool with possible side effects.
            state["pending"] = decision.id
            version = self.store.save(session_id, version, state)
            logger.info("tool_started", extra={"tool": decision.name})
            try:
                result = self.tools[decision.name].handler(**decision.arguments)
                self._record_result(state, result)
            except Exception as exc:
                raise RecoveryRequired("Tool outcome requires reconciliation") from exc
            version = self.store.save(session_id, version, state)
            logger.info("tool_completed", extra={"tool": decision.name})
        raise RuntimeError("Agent step limit reached")

    @staticmethod
    def _record_result(state: dict, result: Any):
        state["messages"].append({"role": "tool", "tool_call_id": state["pending"],
                                  "content": json.dumps(result, allow_nan=False)})
        state["pending"] = None

    def reconcile(self, session_id: str, tool_call_id: str, result: Any):
        """Record a verified outcome after the original worker has stopped."""
        saved = self.store.load(session_id)
        if not saved or not tool_call_id or saved[1]["pending"] != tool_call_id:
            raise ValueError("No matching pending tool call")
        version, state = saved
        self._record_result(state, result)
        self.store.save(session_id, version, state)
