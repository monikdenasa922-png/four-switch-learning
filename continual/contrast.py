"""Same-example, same-step vs shuffled-step replay. Run as python -B -m continual.contrast."""
import argparse
import csv
from collections import Counter
from itertools import combinations
from pathlib import Path
from random import Random
from continual import experiment as e
from reference import PROBES, RULES, PAIRS, pattern

ROOT = Path(__file__).resolve().parent
TRAIN = tuple(p for p in combinations(PROBES,4) if p not in e.TEST)
ARMS = ('shuffled','paired')


def pool(pair):
    old = [r for r in RULES if r[0]!=pair]
    rows = [(p,r) for p in TRAIN for r in old]
    links = []
    for p in TRAIN:
        y = {r:pattern(r,p) for r in RULES}
        n = Counter(y.values())
        eligible = [r for r in old if n[y[r]]==1]
        for a,b in combinations(eligible,2):
            if sum(x!=z for x,z in zip(y[a],y[b]))==1:
                assert pattern(a,PAIRS)!=pattern(b,PAIRS)
                links.append((rows.index((p,a)),rows.index((p,b))))
    assert len(links)==92 and len({i for edge in links for i in edge})==115
    assert len({rows[a][0] for a,b in links})==23
    return links


def schedule(edges,key):
    rng = Random(key+11)
    draws = [rng.choice(edges) for _ in range(2400)]
    ordered = [(b,a) if rng.getrandbits(1) else (a,b) for a,b in draws]
    first = [[a for a,b in ordered[i:i+12]] for i in range(0,len(draws),12)]
    second = [[b for a,b in ordered[i:i+12]] for i in range(0,len(draws),12)]
    perm = list(range(200))
    while any(i==j for i,j in enumerate(perm)):
        rng.shuffle(perm)
    shuffled = [a+second[j] for a,j in zip(first,perm)]
    paired = [a+b for a,b in zip(first,second)]
    assert all(a[:12]==b[:12] for a,b in zip(shuffled,paired))
    assert sorted(tuple(v[12:]) for v in shuffled)==sorted(tuple(v[12:]) for v in paired)
    assert Counter(i for v in paired for i in v)==Counter(i for v in shuffled for i in v)
    valid = set(edges)
    for arm in (paired,shuffled):
        count = sum(tuple(sorted((x,y))) in valid for v in arm for x,y in zip(v[:12],v[12:]))
        if arm is paired:
            assert count==2400
        else:
            assert count<2400
    return shuffled,paired


def update(w0,new,old,fresh,review):
    from continual import train as t
    import numpy as np
    w = {k:a.copy() for k,a in w0.items()}
    m = {k:np.zeros_like(a) for k,a in w.items()}
    v = {k:np.zeros_like(a) for k,a in w.items()}
    for step,(ix,jx) in enumerate(zip(fresh,review),1):
        x,y = (np.concatenate([a[ix],b[jx]]) for a,b in zip(new,old))
        loss,dw = t.model(w,x,y)
        if not np.isfinite(loss):
            raise FloatingPointError('Nonfinite loss')
        alpha=.001*((1-.999**step)**.5)/(1-.9**step)
        for k in w:
            m[k]=.9*m[k]+.1*dw[k]
            v[k]=.999*v[k]+.001*dw[k]**2
            w[k]-=alpha*m[k]/(np.sqrt(v[k])+1e-8)
    return w


def regenerate(start=None):
    from continual import train as t
    import numpy as np
    assert t.TRAIN==TRAIN and not set(TRAIN)&set(e.TEST)
    xt,_ = t.examples(e.ITEMS)
    for seed in e.SEEDS:
        for j,pair in enumerate(PAIRS):
            prior = [r for r in RULES if r[0]!=pair]
            w0 = start(seed,pair) if start else t.train(seed,prior,1200)[0]
            old = t.packed(prior)
            new = t.packed([r for r in RULES if r[0]==pair])
            key=seed*100+2*j
            fresh=np.random.default_rng(key).integers(len(new[0]),size=(200,24))
            for arm,review in zip(ARMS,schedule(pool(pair),key)):
                w=update(w0,new,old,fresh,review)
                yield (seed,pair,arm), bytes(int(t.bits(v),2) for v in t.greedy(w,xt))
        print('Seed',seed,flush=True)


def verify():
    data = {}
    with (ROOT/'contrast.csv').open(encoding='utf8',newline='') as f:
        for row in csv.DictReader(f):
            k = int(row['seed']),row['heldout'],row['arm']
            pred = bytes.fromhex(row['predictions_hex'])
            assert k not in data and len(pred)==68 and max(pred)<64
            data[k]=pred
    assert len(data)==36
    totals = {a:[0,0] for a in ARMS}
    diffs = [Counter(),Counter()]
    for seed in e.SEEDS:
        for j,pair in enumerate(PAIRS):
            schedule(pool(pair),seed*100+2*j)
            scores = {}
            for arm in ARMS:
                vals = data[seed,pair,arm]
                scores[arm]=[0,0]
                for i,(_,rule) in enumerate(e.ITEMS):
                    if vals[i]==e.TRUTH[i]:
                        k=int(rule[0]==pair)
                        scores[arm][k]+=1
                        totals[arm][k]+=1
            for k in range(2):
                x,y=scores['paired'][k],scores['shuffled'][k]
                diffs[k][(x>y)-(x<y)]+=1
    for arm,(old,new) in totals.items():
        print(f'{arm}: old {old}/1020, new {new}/204')
    for tag,c in zip(('old','new'),diffs):
        print(tag,'wins/ties/losses:',c[1],c[0],c[-1])
    a,b=totals['shuffled'],totals['paired']
    print('Meets both criteria:', b[0]>a[0] and b[1]>=a[1])
    return data


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--retrain',action='store_true')
    stored=verify()
    if ap.parse_args().retrain:
        got=dict(regenerate())
        assert stored==got
        print('All 36 prediction sets reproduced.')
