from tempfile import TemporaryDirectory
from pathlib import Path

from agent_runtime import Agent, Final, SQLiteStore, Tool, ToolCall


class DemoModel:
    def decide(self, messages, tools):
        if messages[-1]["role"] == "tool":
            return Final(f"Stock count: {messages[-1]['content']}")
        return ToolCall("lookup-1", "stock", {"sku": "A100"})


def stock(sku: str) -> int:
    return {"A100": 12, "B200": 5}.get(sku, 0)


if __name__ == "__main__":
    tool = Tool("stock", "Read stock count", {"type": "object", "properties": {
        "sku": {"type": "string"}}, "required": ["sku"]}, stock)
    with TemporaryDirectory() as directory:
        agent = Agent(DemoModel(), [tool], SQLiteStore(Path(directory) / "state.db"))
        print(agent.run("demo", "How many A100 units are available?"))
