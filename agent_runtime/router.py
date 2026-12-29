import logging
from dataclasses import dataclass
from math import isfinite
from time import monotonic
from typing import Callable, TypedDict

from jsonschema import ValidationError, validate
from langgraph.graph import END, START, StateGraph

from .runtime import Final, Model, Tool, ToolCall

logger = logging.getLogger(__name__)
Decision = Final | ToolCall


class RoutingError(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelRoute:
    name: str
    model: Model
    cost_micros: int
    latency_ms: int

    def __post_init__(self):
        if not self.name or self.cost_micros < 0 or self.latency_ms < 0:
            raise ValueError("Invalid model route")


@dataclass(frozen=True)
class RoutingPolicy:
    allowed_tools: frozenset[str]
    max_cost_micros: int
    max_latency_ms: int
    min_score: float = 0.8

    def __post_init__(self):
        if self.max_cost_micros < 0 or self.max_latency_ms <= 0:
            raise ValueError("Invalid routing budget")
        if not 0 <= self.min_score <= 1:
            raise ValueError("Invalid quality threshold")


@dataclass(frozen=True)
class RoutingResult:
    decision: Decision
    route: str
    score: float
    estimated_cost_micros: int
    elapsed_ms: float


class RoutingState(TypedDict, total=False):
    messages: list[dict]
    tools: list[Tool]
    started: float
    decision: Decision | None
    route: str
    score: float
    cost: int


class AdaptiveRouter:
    """A LangGraph decision controller compatible with the Agent model interface."""

    def __init__(
        self,
        primary: ModelRoute,
        fallback: ModelRoute,
        policy: RoutingPolicy,
        score: Callable[[list[dict], Decision], float],
        shortcut: Callable[[list[dict]], Final | None] | None = None,
        authorize: Callable[[ToolCall], bool] | None = None,
    ):
        self.primary = primary
        self.fallback = fallback
        self.policy = policy
        self.score = score
        self.shortcut = shortcut
        self.authorize = authorize

        graph = StateGraph(RoutingState)
        graph.add_node("shortcut", self._shortcut)
        graph.add_node("primary", self._primary)
        graph.add_node("fallback", self._fallback)
        graph.add_edge(START, "shortcut")
        graph.add_conditional_edges(
            "shortcut", self._after_shortcut, {"primary": "primary", "done": END}
        )
        graph.add_conditional_edges(
            "primary", self._after_primary, {"fallback": "fallback", "done": END}
        )
        graph.add_edge("fallback", END)
        self.graph = graph.compile()

    def decide(self, messages: list[dict], tools: list[Tool]) -> Decision:
        return self.route(messages, tools).decision

    def route(self, messages: list[dict], tools: list[Tool]) -> RoutingResult:
        allowed = [tool for tool in tools if tool.name in self.policy.allowed_tools]
        state = self.graph.invoke({
            "messages": messages,
            "tools": allowed,
            "started": monotonic(),
            "cost": 0,
        })
        elapsed = self._elapsed(state)
        if elapsed > self.policy.max_latency_ms:
            raise RoutingError("Decision exceeded latency budget")
        if state["score"] < self.policy.min_score:
            raise RoutingError("No decision met the quality threshold")
        result = RoutingResult(
            state["decision"], state["route"], state["score"], state["cost"], elapsed
        )
        logger.info("route_selected", extra={
            "route": result.route, "score": result.score,
            "estimated_cost_micros": result.estimated_cost_micros,
            "elapsed_ms": result.elapsed_ms,
        })
        return result

    @staticmethod
    def _elapsed(state: RoutingState) -> float:
        return (monotonic() - state["started"]) * 1000

    def _evaluate(self, state: RoutingState, decision: Decision) -> float:
        if isinstance(decision, ToolCall):
            tool = next((t for t in state["tools"] if t.name == decision.name), None)
            if tool is None or not decision.id or not isinstance(decision.arguments, dict):
                raise RoutingError("Tool call denied by policy")
            try:
                validate(decision.arguments, tool.parameters)
            except ValidationError as exc:
                raise RoutingError("Invalid tool arguments") from exc
            if self.authorize is not None and not self.authorize(decision):
                raise RoutingError("Tool call not authorized")
        elif not isinstance(decision, Final) or not isinstance(decision.text, str):
            raise RoutingError("Invalid model decision")

        value = self.score(state["messages"], decision)
        if not isfinite(value) or not 0 <= value <= 1:
            raise RoutingError("Quality score must be between zero and one")
        return value

    def _shortcut(self, state: RoutingState) -> dict:
        decision = self.shortcut(state["messages"]) if self.shortcut else None
        if decision is None:
            return {"decision": None, "score": 0.0}
        if not isinstance(decision, Final):
            raise RoutingError("Shortcut must return a final answer")
        return {
            "decision": decision, "route": "deterministic",
            "score": self._evaluate(state, decision),
        }

    def _call(self, state: RoutingState, route: ModelRoute) -> dict:
        cost = state["cost"] + route.cost_micros
        if cost > self.policy.max_cost_micros:
            raise RoutingError("Estimated cost budget exceeded")
        if self._elapsed(state) + route.latency_ms > self.policy.max_latency_ms:
            raise RoutingError("Estimated latency budget exceeded")
        decision = route.model.decide(state["messages"], state["tools"])
        return {
            "decision": decision, "route": route.name,
            "score": self._evaluate(state, decision), "cost": cost,
        }

    def _primary(self, state: RoutingState) -> dict:
        return self._call(state, self.primary)

    def _fallback(self, state: RoutingState) -> dict:
        return self._call(state, self.fallback)

    def _after_shortcut(self, state: RoutingState) -> str:
        if state["decision"] is not None and state["score"] >= self.policy.min_score:
            return "done"
        return "primary"

    def _after_primary(self, state: RoutingState) -> str:
        return "done" if state["score"] >= self.policy.min_score else "fallback"
