from unittest.mock import Mock

import pytest

from agent_runtime import Agent, Final, SQLiteStore, Tool, ToolCall
from agent_runtime.router import AdaptiveRouter, ModelRoute, RoutingError, RoutingPolicy


def build(primary, fallback, *, score=None, shortcut=None, authorize=None,
          allowed=frozenset(), budget=100, latency=5000):
    return AdaptiveRouter(
        ModelRoute("small", primary, 10, 10),
        ModelRoute("large", fallback, 50, 20),
        RoutingPolicy(allowed, budget, latency),
        score or (lambda messages, decision: float(decision == Final("good"))),
        shortcut, authorize,
    )


def model(decision):
    return Mock(decide=Mock(return_value=decision))


def messages():
    return [{"role": "user", "content": "question"}]


def test_deterministic_shortcut_skips_models():
    small, large = model(Final("bad")), model(Final("good"))
    result = build(small, large, shortcut=lambda _: Final("good")).route(messages(), [])
    assert result.route == "deterministic"
    assert result.estimated_cost_micros == 0
    small.decide.assert_not_called()
    large.decide.assert_not_called()


def test_primary_avoids_fallback():
    small, large = model(Final("good")), model(Final("good"))
    result = build(small, large).route(messages(), [])
    assert result.route == "small"
    assert result.estimated_cost_micros == 10
    large.decide.assert_not_called()


def test_low_quality_escalates():
    result = build(model(Final("bad")), model(Final("good"))).route(messages(), [])
    assert result.route == "large"
    assert result.estimated_cost_micros == 60
    assert result.decision == Final("good")


def test_cost_budget_blocks_fallback():
    large = model(Final("good"))
    with pytest.raises(RoutingError, match="cost budget"):
        build(model(Final("bad")), large, budget=20).route(messages(), [])
    large.decide.assert_not_called()


def test_latency_budget_blocks_primary():
    small = model(Final("good"))
    with pytest.raises(RoutingError, match="latency budget"):
        build(small, model(Final("good")), latency=1).route(messages(), [])
    small.decide.assert_not_called()


def test_quality_failure():
    with pytest.raises(RoutingError, match="quality threshold"):
        build(model(Final("bad")), model(Final("bad"))).route(messages(), [])


def stock_tool(handler):
    return Tool("stock", "Stock lookup", {
        "type": "object", "properties": {"sku": {"type": "string"}},
        "required": ["sku"], "additionalProperties": False,
    }, handler)


def test_disallowed_tool():
    handler = Mock()
    small = model(ToolCall("1", "stock", {"sku": "A100"}))
    with pytest.raises(RoutingError, match="denied"):
        build(small, model(Final("good"))).route(messages(), [stock_tool(handler)])
    assert small.decide.call_args.args[1] == []
    handler.assert_not_called()


def test_invalid_tool_arguments():
    small = model(ToolCall("1", "stock", {"sku": 123}))
    with pytest.raises(RoutingError, match="arguments"):
        build(small, model(Final("good")), allowed=frozenset({"stock"})).route(
            messages(), [stock_tool(Mock())]
        )


def test_authorization_denial():
    small = model(ToolCall("1", "stock", {"sku": "A100"}))
    with pytest.raises(RoutingError, match="authorized"):
        build(small, model(Final("good")), allowed=frozenset({"stock"}),
              authorize=lambda _: False).route(messages(), [stock_tool(Mock())])


def test_agent_integration_and_resume(tmp_path):
    small = Mock()
    small.decide.side_effect = [ToolCall("1", "stock", {"sku": "A100"}), Final("12")]
    handler = Mock(return_value=12)
    router = build(small, model(Final("bad")), allowed=frozenset({"stock"}),
                   score=lambda messages, decision: 1.0)
    agent = Agent(router, [stock_tool(handler)], SQLiteStore(tmp_path / "state.db"))
    assert agent.run("session", "stock?") == "12"
    assert agent.run("session", "stock?") == "12"
    handler.assert_called_once_with(sku="A100")
