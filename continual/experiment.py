"""Replay saved results with stdlib, or regenerate them on CPU using NumPy."""
import argparse
import csv
from collections import Counter
from pathlib import Path

from reference import PAIRS, RULES, pattern

BASE = Path(__file__).resolve().parent
SEEDS = (1205, 1206, 1207)
ARMS = ("before", "new48", "mix24_24", "new24")
# Freeze the original set and iteration order for dependency-free offline auditing.
TEST = tuple(tuple(x.split()) for x in (
    "A B C D", "A B C ABC", "A B D BCD", "A B ABC ABD", "A B ACD BCD",
    "A C D ABC", "A D ABC ACD", "A ABC ABD ACD", "A ABC ACD BCD",
    "B C D ABC", "B C ABC BCD", "B ABC ABD BCD", "C ABC ABD BCD", "C ABD ACD BCD",
))


def identifiable():
    for plan in TEST:
        counts = Counter(pattern(rule, plan) for rule in RULES)
        for rule in RULES:
            if counts[pattern(rule, plan)] == 1:
                yield plan, rule


ITEMS = tuple(identifiable())
assert len(ITEMS) == 68
TRUTH = bytes(int("".join(map(str, pattern(r, PAIRS))), 2) for _, r in ITEMS)


def regenerate():
    from . import train as t

    t.check()
    assert t.TEST == TEST and len(t.TRAIN) == 56
    assert sum(a.size for a in t.init(0).values()) == 5352
    x, _ = t.examples(ITEMS)
    for seed in SEEDS:
        for j, pair in enumerate(PAIRS):
            previous = [r for r in RULES if r[0] != pair]
            novel = [r for r in RULES if r[0] == pair]
            w0, _ = t.train(seed, previous, 1200)
            new, old = t.packed(novel), t.packed(previous)
            assert (len(new[0]), len(old[0])) == (112, 560)
            for arm in ARMS:
                w = w0 if arm == "before" else t.update(w0, new, old, seed*100+2*j, arm)
                values = bytes(int(t.bits(row), 2) for row in t.greedy(w, x))
                yield (seed, pair, arm), values
        print("Finished seed", seed, flush=True)


def read(path):
    records = {}
    with path.open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            key = (int(row["seed"]), row["heldout"], row["arm"])
            assert key not in records, key
            values = bytes.fromhex(row["predictions_hex"])
            assert len(values) == len(ITEMS) and max(values) < 64
            records[key] = values
    assert set(records) == {(s, p, a) for s in SEEDS for p in PAIRS for a in ARMS}
    return records


def show(records, check=False):
    totals = {arm: Counter() for arm in ARMS}
    wins = 0
    for seed in SEEDS:
        for pair in PAIRS:
            old = {}
            for arm in ARMS:
                answers = records[seed, pair, arm]
                old[arm] = set()
                for i, (_, rule) in enumerate(ITEMS):
                    group = "new" if rule[0] == pair else "old"
                    totals[arm][group + "_n"] += 1
                    if answers[i] == TRUTH[i]:
                        totals[arm][group] += 1
                        if group == "old":
                            old[arm].add(i)
                totals[arm]["retained"] += len(old[arm] & old["before"])
            wins += len(old["mix24_24"]) > len(old["new48"])
    for arm, result in totals.items():
        assert (result["new_n"], result["old_n"]) == (204, 1020)
        print(f"{arm:10} new {result['new']:3}/204   old {result['old']:3}/1020"
              f"   old previously correct {result['retained']:3}/{totals['before']['old']}")
    print(f"More old items correct with replay than with 48 new examples: {wins}/18")
    if check:
        assert [(r["new"], r["old"], r["retained"]) for r in totals.values()] == [
            (2, 954, 954), (200, 25, 24), (187, 750, 725), (200, 23, 22)]
        assert wins == 18


def export(records, path):
    """Expand all 4,896 records, preserving six-bit predictions and leading zeroes."""
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("seed heldout arm group plan pair gate truth prediction correct".split())
        for (seed, pair, arm), values in records.items():
            for i, (plan, (target, gate)) in enumerate(ITEMS):
                group = "new" if target == pair else "old"
                writer.writerow([seed, pair, arm, group, " ".join(plan), target, gate,
                                 f"{TRUTH[i]:06b}", f"{values[i]:06b}", int(TRUTH[i] == values[i])])


def verify():
    show(read(BASE / "predictions.csv"), check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--export", type=Path, help="New file for the per-item CSV")
    args = ap.parse_args()
    saved = read(BASE / "predictions.csv")
    records = dict(regenerate()) if args.retrain else saved
    show(records, check=not args.retrain)
    if args.export:
        export(records, args.export)
    if args.retrain:
        changed = sum(a != b for k in saved for a, b in zip(saved[k], records[k]))
        print(f"Predictions differing from the published run: {changed}/4896")
