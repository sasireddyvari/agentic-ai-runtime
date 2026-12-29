from statistics import mean

from agent_runtime import Final
from agent_runtime.router import AdaptiveRouter, ModelRoute, RoutingPolicy


class Model:
    def __init__(self, strong: bool):
        self.strong = strong

    def decide(self, messages, tools):
        task = messages[-1]["content"]
        return Final("correct" if self.strong or task == "easy" else "incorrect")


def score(messages, decision):
    return float(decision == Final("correct"))


def main():
    small = Model(False)
    large = Model(True)
    router = AdaptiveRouter(
        ModelRoute("small", small, 10, 1),
        ModelRoute("large", large, 50, 1),
        RoutingPolicy(frozenset(), 100, 5000),
        score,
        shortcut=lambda m: Final("correct") if m[-1]["content"] == "known" else None,
    )
    tasks = ["known"] * 20 + ["easy"] * 60 + ["hard"] * 20
    results = [router.route([{"role": "user", "content": t}], []) for t in tasks]
    baseline = sum(score([], large.decide([{"content": t}], [])) for t in tasks)
    print(f"Always-large: correct={baseline:.0f}/{len(tasks)}, estimated_cost_micros={50 * len(tasks)}")
    print(f"Adaptive: correct={sum(r.score for r in results):.0f}/{len(tasks)}, "
          f"estimated_cost_micros={sum(r.estimated_cost_micros for r in results)}")
    print(f"Adaptive local mean routing time: {mean(r.elapsed_ms for r in results):.2f} ms")
    print("Synthetic workload and assumed costs; not a live LLM performance benchmark.")


if __name__ == "__main__":
    main()
