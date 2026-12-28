"""Score completed predictions independently of inference. Intervals resample templates."""
from collections import defaultdict
import json
import sys
import numpy as np
from common import rows, digest


def index(data):
    result = {}
    for r in data:
        key = r['group'],r['variant']
        if key in result:
            raise ValueError(key)
        result[key] = r
    return result


def checked(path, expected):
    actual = index(rows(path))
    if actual.keys()!=expected.keys():
        raise ValueError(f'{path}: {len(actual.keys() ^ expected.keys())} unmatched IDs')
    for key,r in actual.items():
        ref = expected[key]
        assert r['gold']==ref['gold'] and r['prompt_hash']==digest(ref['prompt'])
    return actual


def metrics(records,field):
    groups = defaultdict(dict)
    for r in records:
        groups[r['group']][r['variant']] = r
    ids = sorted(groups)
    grid = [[groups[g][i] for i in range(4)] for g in ids]
    pred = np.array([[r[field] for r in row] for row in grid])
    gold = np.array([[r['gold'] for r in row] for row in grid])
    valid = np.isin(pred,['True','False'])
    ok = gold==pred
    score = ok.all(1).astype(float)
    wrong = valid & ~ok
    def both(x,order):
        return x[:,order].reshape(-1,2).all(1).mean()
    return score, [row[0]['template'] for row in grid], dict(
        groups=len(ids), single=ok.mean(), quartet=score.mean(),
        flip=both(ok,[0,1,2,3]), invariant=both(ok,[0,2,1,3]),
        invariant_wrong=both(wrong,[0,2,1,3]), invalid=1-valid.mean())


def interval(scores,templates):
    unique,inv = np.unique(templates,return_inverse=True)
    n = len(unique)
    draws = np.random.default_rng(1701).integers(n,size=(10000,n))
    boot = np.bincount(inv,weights=scores)[draws].sum(1)/np.bincount(inv)[draws].sum(1)
    return list(np.quantile(boot,[.025,.975]))


def archive():
    from pathlib import Path
    from common import replay
    root = Path.home()/'projects/third-party-tools/Geometric-Reasoner-124M'
    expected = index(replay(root))
    prev = None
    for file in ['replay2.jsonl','hold.jsonl']:
        a = checked(file,expected)
        bad = [k for k,r in a.items() if r['pred']!=r['gold']]
        Path(file+'.diff').write_text(json.dumps([a[k] for k in bad]))
        print(file,6000-len(bad),3000-len({k[0] for k in bad}))
        if prev:
            print('changed',sum(a[k]['pred']!=prev[k]['pred'] for k in a),
                  'mean absolute margin change',np.mean([abs(a[k]['margin']-prev[k]['margin']) for k in a]))
        prev = a


if __name__=='__main__':
    if sys.argv[1:] == ['archive']:
        archive()
        sys.exit()
    expected = index(rows('all.jsonl'))
    baseline = {}
    for file in sys.argv[1:]:
        data = checked(file,expected)
        fields = {'controls.jsonl':['oracle','first','last','majority','query','bag'],
                  'qwen.jsonl':['pred','forced']}.get(file,['pred'])
        for field in fields:
            for split in sorted({r['split'] for r in data.values()}):
                subset = [r for r in data.values() if r['split']==split]
                for d in [None]+sorted({r['depth'] for r in subset}):
                    scores,templates,stats = metrics([r for r in subset if d in (None,r['depth'])],field)
                    if d is None:
                        ref = baseline.setdefault(split,scores)
                        stats.update(ci=interval(scores,templates),delta_vs_first=interval(scores-ref,templates))
                    print(json.dumps(dict(file=file,field=field,split=split,depth=d,**stats)))
