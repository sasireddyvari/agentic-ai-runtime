import json
from typing import Any

from .runtime import Final, Tool, ToolCall


class OpenAIModel:
    def __init__(self, client: Any, model: str):
        self.client = client
        self.model = model

    def decide(self, messages: list[dict], tools: list[Tool]) -> ToolCall | Final:
        options = {}
        if tools:
            options = {"parallel_tool_calls": False, "tools": [
                {"type": "function", "function": {"name": t.name,
                 "description": t.description, "parameters": t.parameters}} for t in tools
            ]}
        response = self.client.chat.completions.create(
            model=self.model, messages=messages, **options
        )
        message = response.choices[0].message
        calls = message.tool_calls or []
        if len(calls) > 1:
            raise ValueError("Expected at most one tool call")
        if calls:
            call = calls[0]
            return ToolCall(call.id, call.function.name, json.loads(call.function.arguments))
        if message.content is None:
            raise ValueError("Model returned no answer")
        return Final(message.content)
