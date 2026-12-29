# Agentic AI Runtime

A small Python runtime for tool-calling agents with persistent checkpoints, an explicit tool registry and bounded execution. SQLite stores the conversation and pending tool calls so completed work is not replayed on resume.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
python -m examples.basic_agent
python -m pytest -q
```

The example runs without an API key using a deterministic model and synthetic stock data. For a real model, install `.[openai]` and pass `OpenAIModel(OpenAI(timeout=30), model_name)` from `agent_runtime.openai_model` to `Agent`. Configure credentials through the environment.

## Execution

Model decision → registered tool → checkpoint intent → execute tool → checkpoint result → next decision.

The runtime never automatically retries a tool with an uncertain outcome. After verifying the outcome and ensuring the original worker is stopped, an operator can call `agent.reconcile(session_id, tool_call_id, result)` and resume with the original prompt. Optimistic checkpoint versions prevent stale writes.

## Scope

This is a local reference implementation, not a distributed service. Tool handlers must enforce their own input validation, authorization, timeouts and idempotency. SQLite contains conversation data in plaintext; protect the file and avoid storing secrets. The model adapter expects a Chat Completions endpoint supporting single tool calls. No live provider or load testing is included.
