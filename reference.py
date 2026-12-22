# -*- coding: utf-8 -*-
"""Four switches, four experiments / 四个开关，四次实验

Run: python reference.py       (Python 3.9+, standard library only)
     python reference.py --tree
中文说明：穷举 12 条等概率规则，计算三种选题策略在最优推断下的整组全对率。
固定策略在看到结果前选定四次试验，自适应策略可以根据灯的亮灭选择下一次。
只计算任务的精确基准，不连接或评测任何语言模型。研究构想配套的 AI 辅助实现。

This AI-assisted reference program evaluates experiment selection, not an AI
model. A run starts with a uniform prior on the 12 rules. Every probe starts
from the all-off state. The six held-out outputs uniquely identify the rule.
With optimal decoding, a deterministic policy can get exactly one hidden
rule right in each reachable leaf, even if several rules share that leaf.
Randomizing among deterministic policies cannot beat the best one.
"""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
import argparse


BUTTONS = "ABCD"
PAIRS = tuple("".join(p) for p in combinations(BUTTONS, 2))
RULES = tuple((p, gate) for p in PAIRS for gate in ("both", "either"))
PROBES = tuple("".join(p) for n in (1, 3) for p in combinations(BUTTONS, n))
BUDGET = 4


def light(rule, pressed):
    """Return one for on. 'either' includes pressing both active switches."""
    pair, gate = rule
    hits = len(set(pair).intersection(pressed))
    return int(hits == 2 if gate == "both" else hits >= 1)


def pattern(rule, questions):
    return tuple(light(rule, q) for q in questions)


def fixed_count(plan):
    # Each distinct observed pattern allows one correct whole-table prediction.
    return len({pattern(rule, plan) for rule in RULES})


def split(pool, probe, outcome):
    return tuple(r for r in pool if light(r, probe) == outcome)


@lru_cache(None)
def optimal(pool, remaining, budget):
    """Maximize the number of nonempty leaves and return a first action."""
    if not pool:
        return 0, None
    if not budget or len(pool) == 1:
        return 1, None
    best_count, best_action = -1, None
    for q in remaining:
        rest = tuple(x for x in remaining if x != q)
        count = sum(optimal(split(pool, q, v), rest, budget - 1)[0]
                    for v in (0, 1))
        if count > best_count:
            best_count, best_action = count, q
    return best_count, best_action


def replay(hidden, show=False):
    """Only the lamp oracle sees the hidden rule. Break unresolved ties by order."""
    pool, remaining = RULES, PROBES
    trace = []
    for left in range(BUDGET, 0, -1):
        action = optimal(pool, remaining, left)[1]
        if action is None:  # One candidate: spend any unused trials on distinct probes.
            action = remaining[0]
        observed = light(hidden, action)
        trace.append((action, observed))
        pool = split(pool, action, observed)
        remaining = tuple(x for x in remaining if x != action)
    guess = pool[0]
    correct = pattern(hidden, PAIRS) == pattern(guess, PAIRS)
    if show:
        history = " ".join(f"{q}={v}" for q, v in trace)
        print(f"{str(hidden):19s}  {history:24s}  guess={guess!s:19s}  {int(correct)}")
    return correct


def report(show=False):
    assert len(PROBES) == 8 and len(RULES) == 12
    assert not set(PROBES).intersection(PAIRS)
    assert len({pattern(r, PAIRS) for r in RULES}) == len(RULES)
    assert [r for r in RULES if light(r, "A")] == [
        ("AB", "either"), ("AC", "either"), ("AD", "either")]
    assert [r for r in RULES if light(r, "A") and light(r, "B")] == [("AB", "either")]

    plans = list(combinations(PROBES, BUDGET))
    counts = Counter(fixed_count(p) for p in plans)
    best_plan = max(plans, key=fixed_count)
    n = len(RULES)
    random_fixed = Fraction(sum(k * v for k, v in counts.items()), len(plans) * n)
    best_fixed = Fraction(fixed_count(best_plan), n)
    adaptive_count = optimal(RULES, PROBES, BUDGET)[0]
    adaptive = Fraction(adaptive_count, n)
    assert len(plans) == 70 and counts == {7: 38, 8: 32}
    assert adaptive_count == sum(replay(r, show) for r in RULES) == 10
    assert random_fixed == Fraction(87, 140) and best_fixed == Fraction(2, 3)
    assert adaptive - best_fixed == Fraction(1, 6)
    print("Exact whole-table accuracy with optimal decoding. No model runs.")
    print("Test order:", " ".join(PAIRS))
    print("Fixed plans by number of correct rules:", dict(sorted(counts.items())))
    print("One best fixed plan:", " ".join(best_plan))
    for label, value in (("Random fixed", random_fixed), ("Best fixed", best_fixed),
                         ("Best adaptive", adaptive)):
        print(f"{label:16s} {str(value):>6s}   {float(value):.1%}")
    print(f"Adaptive minus best fixed: {float(adaptive - best_fixed)*100:.1f} pp")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", action="store_true", help="Show a trace for each hidden rule")
    report(parser.parse_args().tree)
