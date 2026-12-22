"""Exact symbolic controls for the four-switch task. No language model is run.

The read-only decoder gets exactly the adaptive policy's four observations.
Both decoders use the same candidate space and break ties in RULES order.
Their agreement follows by construction and checks the implementation.
It cannot establish that an agent learns more by running experiments itself.
"""
import argparse
from functools import partial
from itertools import combinations

from reference import BUDGET, PAIRS, PROBES, RULES, fixed_count, light, optimal, pattern, split


def read_only(trace):
    """Start over with no access to the policy, its state, or the lamp."""
    assert len(trace) == BUDGET
    assert len({q for q, _ in trace}) == BUDGET
    for rule in RULES:
        if all(light(rule, q) == value for q, value in trace):
            return rule
    raise ValueError("Inconsistent observations")


def adaptive(observe):
    """The policy sees lamp feedback only after it has selected each probe."""
    pool, remaining, trace = RULES, PROBES, []
    for left in range(BUDGET, 0, -1):
        _, q = optimal(pool, remaining, left)
        if q is None:  # Spend unused probes even when only one rule remains.
            q = remaining[0]
        value = observe(q)
        trace.append((q, value))
        pool = split(pool, q, value)
        remaining = tuple(x for x in remaining if x != q)
    return pool[0], tuple(trace)


def verify(tree=False):
    """Compare complete six-bit tables for each equally likely hidden rule."""
    plan = max(combinations(PROBES, BUDGET), key=fixed_count)
    hits = [0, 0, 0]
    for hidden in RULES:
        observe = partial(light, hidden)
        fixed = read_only(tuple((q, observe(q)) for q in plan))
        active, trace = adaptive(observe)
        replay = read_only(trace)
        assert active == replay, (trace, active, replay)
        truth = pattern(hidden, PAIRS)
        for i, guess in enumerate((fixed, active, replay)):
            hits[i] += pattern(guess, PAIRS) == truth
        if tree:
            log = " ".join(f"{q}={v}" for q, v in trace)
            print(f"{hidden!s:18} {log:24} active={active} replay={replay}")
    assert hits[0] == fixed_count(plan) == 8
    assert hits[1] == hits[2] == optimal(RULES, PROBES, BUDGET)[0] == 10
    print("Symbolic exact matches:", "  ".join(
        f"{label}={n}/{len(RULES)}"
        for label, n in zip(("fixed", "adaptive", "read-only"), hits)
    ))
    print("Identical evidence and decoding imply agreement by construction. No model tested.")
    return tuple(hits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", action="store_true", help="Show all adaptive traces")
    verify(parser.parse_args().tree)
