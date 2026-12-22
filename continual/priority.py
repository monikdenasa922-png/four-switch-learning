"""Compare uniform and recent-loss-increase replay on the same 18 starts."""
import argparse
import csv
from pathlib import Path
from continual import experiment as exp

BASE = Path(__file__).resolve().parent
ARMS = ('uniform', 'priority')


def update(w0, new, old, key, priority):
    from continual import train as t
    import numpy as np
    w = {k: a.copy() for k, a in w0.items()}
    m = {k: np.zeros_like(a) for k, a in w.items()}
    v = {k: np.zeros_like(a) for k, a in w.items()}
    def draws(offset, n):
        return np.random.default_rng(key + offset).integers(n, size=(200, 24))
    fresh = draws(0, len(new[0]))
    pool = np.concatenate([draws(1, len(old[0])), draws(2, len(old[0]))], axis=1)
    last = None
    for i, (ix, candidates) in enumerate(zip(fresh, pool)):
        # Identical scoring/sorting cost in both arms. Train rows only.
        if i % 20 == 0:
            probs = t.softmax(t.model(w, old[0]))
            probabilities = np.take_along_axis(probs, old[1][:, :, None], axis=2)
            ce = -np.log(probabilities[:, :, 0] + 1e-30).mean(axis=1)
            delta = np.zeros_like(ce) if last is None else ce - last
            last = ce
        order = np.argsort(-delta[candidates], kind='stable')
        jx = candidates[order[:24]] if priority else candidates[:24]
        x, y = (np.concatenate([a[ix], b[jx]]) for a, b in zip(new, old))
        loss, dw = t.model(w, x, y)
        if not np.isfinite(loss):
            raise FloatingPointError('Nonfinite loss')
        step = i + 1
        alpha = .001 * ((1 - .999**step)**.5) / (1 - .9**step)
        for k in w:
            m[k] = .9*m[k] + .1*dw[k]
            v[k] = .999*v[k] + .001*dw[k]**2
            w[k] -= alpha*m[k] / (np.sqrt(v[k]) + 1e-8)
    return w


def regenerate(load_start=None):
    from continual import train as t
    import numpy as np
    assert t.TEST == exp.TEST and not set(t.TRAIN).intersection(exp.TEST)
    x_test, _ = t.examples(exp.ITEMS)
    def batch(rules):
        x, y = t.examples([(p, r) for p in t.TRAIN for r in rules])
        return np.concatenate([x, 17+y[:, :-1]], axis=1), y
    for seed in exp.SEEDS:
        for j, pair in enumerate(exp.PAIRS):
            old = [r for r in t.RULES if r[0] != pair]
            new = [r for r in t.RULES if r[0] == pair]
            w0 = load_start(seed, pair) if load_start else t.train(seed, old, 1200)[0]
            for arm in ARMS:
                w = update(w0, batch(new), batch(old), seed*100 + 2*j, arm == 'priority')
                pred = bytes(int(t.bits(row), 2) for row in t.greedy(w, x_test))
                yield (seed, pair, arm), pred
        print('Finished seed', seed, flush=True)


def verify():
    with (BASE/'priority.csv').open(encoding='utf8', newline='') as f:
        stored = {}
        for row in csv.DictReader(f):
            key = int(row['seed']), row['heldout'], row['arm']
            assert key not in stored
            values = bytes.fromhex(row['predictions_hex'])
            assert len(values) == len(exp.ITEMS) and max(values) < 64
            stored[key] = values
    reference = exp.read(exp.BASE/'predictions.csv')
    assert len(stored) == 36
    totals = {arm: [0, 0] for arm in ARMS}
    wins = ties = 0
    for seed in exp.SEEDS:
        for pair in exp.PAIRS:
            scores = {}
            for arm in ARMS:
                pred = stored[seed, pair, arm]
                if arm == 'uniform':
                    assert pred == reference[seed, pair, 'mix24_24']
                scores[arm] = [0, 0]
                for i, (_, rule) in enumerate(exp.ITEMS):
                    if pred[i] == exp.TRUTH[i]:
                        k = int(rule[0] == pair)
                        totals[arm][k] += 1
                        scores[arm][k] += 1
            wins += scores['priority'][0] > scores['uniform'][0]
            ties += scores['priority'][0] == scores['uniform'][0]
    for arm, (old, new) in totals.items():
        print(f'{arm}: old {old}/1020, new {new}/204')
    a, b = totals['uniform'], totals['priority']
    print('Old wins/ties/losses:', wins, ties, 18-wins-ties)
    print('Meets both criteria:', b[0] > a[0] and b[1] >= a[1])
    return stored


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--retrain', action='store_true', help='Rebuild from seed using NumPy')
    args = ap.parse_args()
    stored = verify()
    if args.retrain:
        assert dict(regenerate()) == stored
        print('All 36 prediction sets reproduced.')
