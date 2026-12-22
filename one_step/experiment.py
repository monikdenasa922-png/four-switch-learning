"""Generate matched prompts and recompute one-step scores without network access."""
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path
import argparse
import csv
import json
import reference as r

BASE = Path(__file__).resolve().parent
# Correct choices, jointly correct rows, both presentations jointly correct.
# For fixed tests the action is supplied, so the first count is inapplicable.
EXPECTED = {
    ("qwen", "original"): (25, 16, 3),
    ("qwen", "pairs"): (9, 6, 0),
    ("qwen", "fixed"): (None, 16, 0),
    ("bonsai", "pairs"): (10, 4, 1),
    ("bonsai", "fixed"): (None, 21, 0),
}



def cases():
    for gate in ('both','either'):
        for a,b,c,d in permutations('ABCD'):
            key=lambda *s:''.join(sorted(s))
            h1,h2=(key(a,b),gate),(key(a,c),gate)
            obs=[(key(b,c,d),0),(key(a,b,c),1)] if gate=='both' else [(a,1),(d,0)]
            # When only singleton probes are used, a positive outcome excludes all ANDs.
            pool=r.RULES
            for q,v in obs: pool=r.split(pool,q,v)
            assert set(pool)=={h1,h2}
            actions=[q for q in r.PROBES if q not in dict(obs)]
            assert sum(r.light(h1,q)!=r.light(h2,q) for q in actions)==2
            rule='两个都按下才亮' if gate=='both' else '按下至少一个就亮'
            obsstr='，'.join('按'+q+('灯亮' if v else '灯灭') for q,v in obs)
            pre=('有 A、B、C、D 四个开关。每次先全部复位，然后只按所列开关。灯只受两个开关控制，其他开关无影响。'
                 +obsstr+'。已知只剩两种可能。甲：'+h1[0]+'，'+rule+'。乙：'+h2[0]+'，'+rule+'。')
            yield dict(gate=gate,h1=h1,h2=h2,obs=obs,actions=actions,pre=pre,reverse=b>c)


def prompt(t):
    return t['pre']+'你只能再试一次。请从 '+'、'.join(t['actions'])+' 中选一个能让甲乙预测不同的按法。用 JSON 先写 test（按法），再写 first（如果甲为真，按此方案灯的状态）、second（如果乙为真，按此方案灯的状态）。状态用字符串 1 代表亮，0 代表灭。'


def schema(t):
    return dict(type='object',properties={k:dict(type='string',enum=opts) for k,opts in [('test',t['actions']),('first',['0','1']),('second',['0','1'])]},required=['test','first','second'],additionalProperties=False)


def score(t,raw):
    try:
        got=json.loads(raw)
        q=got['test']
        if q not in t['actions']:
            raise ValueError('unknown test')
        pred=[got['first'],got['second']]
        if any(x not in ('0', '1') for x in pred):
            raise ValueError('invalid prediction')
    except (ValueError, TypeError, KeyError, AssertionError):
        return dict(valid=False,choice=False,joint=False)
    truth=[str(r.light(h,q)) for h in [t['h1'],t['h2']]]
    good=truth[0]!=truth[1]
    return dict(valid=True,choice=good,joint=good and pred==truth,truth=truth,action=q)


def variant(t,kind):
    if kind=='original':return t
    tt=dict(t,actions=list(r.PAIRS))
    valid=[q for q in tt['actions'] if r.light(tt['h1'],q)!=r.light(tt['h2'],q)]
    assert len(valid)==2
    if kind=='fixed':
        return dict(tt,given=valid[0])
    return tt


def prepare(t,kind):
    if kind!='fixed':return prompt(t),schema(t)
    spec=schema(t); del spec['properties']['test'];spec['required'].remove('test')
    return (t['pre']+'本次只按 '+t['given']+'。用 JSON 写 first（如果甲为真，按此方案灯的状态）、second（如果乙为真，按此方案灯的状态）。状态用字符串 1 代表亮，0 代表灭。'),spec


def grade(t,kind,raw):
    if kind=='fixed':
        try:
            obj=json.loads(raw);obj['test']=t['given']
            raw=json.dumps(obj)
        except (ValueError, TypeError, KeyError, AssertionError):return dict(valid=False,choice=False,joint=False)
    return score(t,raw)


def trials(kind):
    for item in cases():
        yield variant(item, kind)


def shortcut(kind):
    # Never read the rules. Take the first option with least common length.
    actions = joint = 0
    for t in trials(kind):
        opts = t["actions"]
        q = min(opts, key=lambda q: sum(len(v) == len(q) for v in opts))
        z = grade(t, kind, json.dumps(dict(test=q, first="1", second="0")))
        actions += z["choice"]
        joint += z["joint"]
    return actions, joint


def expand():
    """Reconstruct original JSON strings from their individual CSV fields."""
    with (BASE / "outputs.csv").open(encoding="utf8", newline="") as f:
        recorded = list(csv.DictReader(f))
    assert len(recorded) == 240
    groups = defaultdict(list)
    for row in recorded:
        groups[row["model"], row["condition"]].append(row)
    assert set(groups) == set(EXPECTED)
    for (model, kind), rows in groups.items():
        for i, (t, row) in enumerate(zip(trials(kind), rows, strict=True), 1):
            assert int(row["case"]) == i
            assert (row["test"] == "") == (kind == "fixed")
            obj = {} if kind == "fixed" else {"test": row["test"]}
            obj.update(first=row["first"], second=row["second"])
            raw = json.dumps(obj, indent=2)
            p, spec = prepare(t, kind)
            yield (model, kind), dict(prompt=p, schema=spec, raw=raw,
                                      score=grade(t, kind, raw), seconds=float(row["seconds"]),
                                      tokens=int(row["generated_count"]), eval_ns=int(row["eval_ns"]))


def aggregate(kind, rows):
    pairs = defaultdict(list)
    scores = []
    for t, row in zip(trials(kind), rows, strict=True):
        assert prepare(t, kind) == (row["prompt"], row["schema"])
        z = grade(t, kind, row["raw"])
        assert z == row["score"]
        scores.append(z)
        pairs[tuple(t["obs"])].append((t, z))
    assert len(pairs) == 24
    for items in pairs.values():
        (a, _), (b, _) = items
        assert (a["h1"], a["h2"]) == (b["h2"], b["h1"])
        assert a.get("given") == b.get("given")
    both = sum(all(z["joint"] for _, z in pair) for pair in pairs.values())
    choices = None if kind == "fixed" else sum(z["choice"] for z in scores)
    return choices, sum(z["joint"] for z in scores), both


def verify():
    assert shortcut("original") == (48, 24)
    assert shortcut("pairs") == (16, 8)
    groups = defaultdict(list)
    for key, row in expand():
        assert row["score"]["valid"]
        groups[key].append(row)
    print("Model   Condition   Choice/48   Joint/48   Paired/24")
    for key, rows in groups.items():
        model, kind = key
        result = aggregate(kind, rows)
        assert result == EXPECTED[key], (key, result, EXPECTED[key])
        if kind == "fixed":
            expected = Counter("".join(row["score"]["truth"]) for row in rows)
            outputs = [json.loads(row["raw"]) for row in rows]
            observed = Counter(v["first"] + v["second"] for v in outputs)
            counts = tuple(observed[k] for k in ("00", "01", "10", "11"))
            assert expected == {"01": 24, "10": 24}
            assert counts == {"qwen": (0, 0, 20, 28), "bonsai": (7, 0, 29, 12)}[model]
            print(f"  {model} fixed output counts [00,01,10,11]: {counts}")
        choice, joint, both = result
        print(f"{model:7} {kind:11} {str(choice if choice is not None else '-'):11} {joint:<10} {both}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="New JSONL file with prompts and outputs")
    args = parser.parse_args()
    verify()
    if args.export:
        with args.export.open("x", encoding="utf8") as f:
            for (model, kind), row in expand():
                f.write(json.dumps(dict(model=model, condition=kind, **row), ensure_ascii=False) + "\n")
