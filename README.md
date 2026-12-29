# Agentic AI Runtime

A deterministic-first, LLM-on-demand Python runtime for reliable tool-calling agents, with optional LangGraph-based adaptive routing. The execution layer persists tool intent and results in SQLite; the routing layer selects a deterministic answer, a smaller model or a stronger model using application-defined quality checks and budgets.

**Version:** 0.2.0

## Problem and approach — deterministic-first, LLM-on-demand architecture

An LLM is a reasoning component, not a replacement for every task. Use deterministic software for calculations, exact lookups, policy enforcement, data validation and known business rules. Invoke a language model only when the task requires interpretation, contextual reasoning or decisions over ambiguous inputs.

- **Deterministic first:** return a validated direct answer when an application-defined shortcut can resolve the request.
- **LLM on demand:** use the primary model only when the shortcut cannot meet the quality threshold.
- **Escalate selectively:** invoke the fallback model only if the primary decision fails the quality gate and the remaining estimated budget permits it.
- **Keep execution deterministic:** enforce tool permissions and schema validation in code; persist intent before executing tools and reconcile uncertain outcomes before resuming.

This separation makes decisions easier to test and audit, avoids unnecessary model calls and keeps critical execution rules outside the model. Quality checks must be defined by the application; model confidence alone is not evidence of correctness.

| Task | Execution approach |
| --- | --- |
| Exact record lookup, calculation or status check | Deterministic code or registered tool |
| Unstructured request interpretation | LLM when needed |
| Ambiguous reasoning | Primary model, then quality-gated fallback |
| Authorization, validation and state recovery | Deterministic controls |

The current shortcut interface returns a final answer directly. Deterministic tool execution is handled by registered handlers; it is not a separate model-free tool-routing graph in this version.

## Architecture

```mermaid
flowchart TD
    A[User request] --> B[Agent runtime]
    B --> C{Pending tool?}
    C -->|Yes| R[Reconcile verified outcome]
    R --> B
    C -->|No| D[Load conversation and registered tools]
    subgraph LG[LangGraph decision controller]
        D --> P[Filter tools by policy]
        P --> S[Deterministic shortcut]
        S --> Q{Quality accepted?}
        Q -->|No| M[Primary model]
        M --> V[Validate decision and tool arguments]
        V --> E{Quality accepted?}
        E -->|No| F[Fallback model if budget permits]
        F --> W[Validate decision and quality]
        Q -->|Yes| G[Accepted decision]
        E -->|Yes| G
        W --> G
    end
    G --> H{Tool call or final answer?}
    H -->|Tool call| I[Persist tool intent]
    I --> J[Execute registered tool]
    J --> K[Persist result]
    K --> D
    H -->|Final answer| L[Persist final response]
    L --> N[Return answer]
    I <--> DB[(SQLite checkpoints)]
    K <--> DB
    L <--> DB
    B <--> DB
```

Invalid or unauthorized tool calls, exhausted budgets and rejected fallback decisions terminate the decision. An uncertain tool outcome requires explicit reconciliation before resuming. LangGraph controls decision routing; SQLite is the durable execution checkpoint, not a LangGraph checkpointer.

## Advantages and trade-offs

| Concern | Basic tool-calling loop | Adaptive runtime |
| --- | --- | --- |
| Model usage | One model for every decision | Deterministic shortcut, primary model, quality-gated fallback |
| Cost | No admission control | Estimated per-decision cost budget |
| Latency | No admission control | Estimated latency admission and elapsed-time check |
| Quality | Accepts model output directly | Application-defined quality threshold |
| Tool safety | Model selects available tools | Allowlist, JSON Schema validation and optional authorization callback |
| Recovery | Depends on application implementation | Persist intent and result; block automatic replay of uncertain tools |

LangGraph already provides routing and orchestration primitives. This implementation combines them with explicit model admission, application-owned evaluation and a small persistent tool runtime. It is not intended as a replacement for LangGraph.

## Implemented capabilities

- Designed a deterministic-first, LLM-on-demand execution architecture.
- Implemented adaptive LangGraph model routing with quality thresholds and estimated cost and latency controls.
- Developed persistent SQLite state management, bounded tool execution and explicit tool recovery.
- Integrated JSON Schema argument validation, tool allowlists and configurable authorization.
- Established automated runtime and routing tests, a Python CI matrix and reproducible synthetic benchmarks.

## Repository structure

- `agent_runtime/` — execution loop, model adapter, routing and persistence.
- `examples/` — offline examples.
- `tests/` — runtime and routing tests.
- `benchmarks/` — synthetic routing comparison.
- `.github/workflows/ci.yml` — automated tests.

## Installation and usage

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
python -m examples.basic_agent
python -m examples.adaptive_agent
python -m pytest -q
python -m benchmarks.routing
```

Examples use synthetic data and deterministic stand-ins for models, so no API key is required. Install `.[graph,openai]` to use adaptive routing with a real model. Construct `OpenAIModel(OpenAI(timeout=30), model_name)` and pass it to `ModelRoute`. Configure credentials through the environment.

```python
from agent_runtime import Agent, SQLiteStore
from agent_runtime.router import AdaptiveRouter, ModelRoute, RoutingPolicy

# small_model and large_model implement decide(messages, tools).
# quality_check returns a task-specific score between 0 and 1.
router = AdaptiveRouter(
    primary=ModelRoute("small", small_model, 10, 200),
    fallback=ModelRoute("large", large_model, 50, 800),
    policy=RoutingPolicy(frozenset({"lookup"}), 100, 2000),
    score=quality_check,
)
agent = Agent(router, tools, SQLiteStore("state.db"))
answer = agent.run("session-1", "Look up the requested record")
```

Route costs are caller-supplied estimates in millionths of a chosen currency unit, not token billing. Latency estimates are admission controls, not enforced timeouts. The budget applies to each model decision, not the entire agent session. Use provider and tool timeouts independently.

## Testing and benchmarks

Run `python -m pytest -q` for runtime and routing tests. GitHub Actions runs the tests and examples on its configured Python matrix.

Run `python -m benchmarks.routing` to compare an always-large baseline with adaptive routing on a synthetic mix of known, easy and hard tasks. The script reports correctness on synthetic tasks, assumed model costs and local routing time. These results are specific to the synthetic workload.

## Recovery and limitations

After verifying a pending tool's outcome and ensuring the original worker has stopped, call `agent.reconcile(session_id, tool_call_id, result)` and resume using the original prompt. Optimistic checkpoint versions prevent stale writes.

The runtime uses local SQLite persistence and does not guarantee exactly-once tool execution, hard latency deadlines, session-wide cost limits or calibrated confidence. Tool handlers remain responsible for authorization, input semantics, timeouts and idempotency. SQLite stores conversation data in plaintext; protect the file. The model adapter expects a Chat Completions endpoint supporting single tool calls.
