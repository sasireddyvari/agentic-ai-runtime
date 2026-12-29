import pytest

from agent_runtime import Agent, Final, RecoveryRequired, SQLiteStore, Tool, ToolCall
from agent_runtime.state import CheckpointConflict


class Model:
    def decide(self, messages, tools):
        if messages[-1]["role"] == "tool":
            return Final(messages[-1]["content"])
        return ToolCall("call-1", "lookup", {})


def make_agent(tmp_path, handler, model=None, max_steps=8):
    return Agent(model or Model(), [Tool("lookup", "Lookup", {}, handler)],
                 SQLiteStore(tmp_path / "state.db"), max_steps)


def test_checkpoint_and_resume(tmp_path):
    calls = []
    agent = make_agent(tmp_path, lambda: calls.append(1) or 12)
    assert agent.run("s", "lookup") == "12"
    assert agent.run("s", "lookup") == "12"
    assert calls == [1]


def test_prompt_mismatch(tmp_path):
    agent = make_agent(tmp_path, lambda: 12)
    agent.run("s", "lookup")
    with pytest.raises(ValueError):
        agent.run("s", "another prompt")


def test_failed_tool_not_replayed(tmp_path):
    calls = []

    def fail():
        calls.append(1)
        raise TimeoutError()

    agent = make_agent(tmp_path, fail)
    with pytest.raises(RecoveryRequired):
        agent.run("s", "lookup")
    with pytest.raises(RecoveryRequired):
        agent.run("s", "lookup")
    assert calls == [1]
    with pytest.raises(ValueError):
        agent.reconcile("s", "wrong-id", 12)
    agent.reconcile("s", "call-1", 12)
    assert agent.run("s", "lookup") == "12"


def test_unknown_tool(tmp_path):
    class Unknown:
        def decide(self, messages, tools):
            return ToolCall("x", "missing", {})

    with pytest.raises(ValueError):
        make_agent(tmp_path, lambda: 12, Unknown()).run("s", "lookup")


def test_step_limit(tmp_path):
    agent = make_agent(tmp_path, lambda: 12, max_steps=1)
    with pytest.raises(RuntimeError, match="step limit"):
        agent.run("s", "lookup")
    with pytest.raises(RuntimeError, match="step limit"):
        agent.run("s", "lookup")


def test_checkpoint_conflict(tmp_path):
    store = SQLiteStore(tmp_path / "state.db")
    assert store.save("s", 0, {}) == 1
    assert store.save("s", 1, {"a": 1}) == 2
    with pytest.raises(CheckpointConflict):
        store.save("s", 1, {})
