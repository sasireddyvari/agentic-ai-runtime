from pathlib import Path
from tempfile import TemporaryDirectory

from agent_runtime import Agent, Final, SQLiteStore
from agent_runtime.router import AdaptiveRouter, ModelRoute, RoutingPolicy


class StaticModel:
    def __init__(self, answer: str):
        self.answer = answer

    def decide(self, messages, tools):
        return Final(self.answer)


def shortcut(messages):
    if messages[-1]["content"] == "health":
        return Final("ok")
    return None


def quality(messages, decision):
    # A deterministic task-specific check, not model-reported confidence.
    expected = {"health": "ok", "2 + 2": "4"}
    return float(isinstance(decision, Final)
                 and decision.text == expected.get(messages[-1]["content"]))


if __name__ == "__main__":
    router = AdaptiveRouter(
        primary=ModelRoute("small", StaticModel("unknown"), 10, 10),
        fallback=ModelRoute("large", StaticModel("4"), 50, 20),
        policy=RoutingPolicy(frozenset(), 100, 5000),
        score=quality,
        shortcut=shortcut,
    )
    with TemporaryDirectory() as directory:
        agent = Agent(router, [], SQLiteStore(Path(directory) / "state.db"))
        print(agent.run("health", "health"))
        print(agent.run("math", "2 + 2"))
