"""Pair each response with the frozen graph and bootstrap by anonymous template."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import numpy as np
from common import rows,digest
from score import interval,index,metrics

SEEDS = (1701,6019,23887)
ARMS = ('gated','fixed')
TESTS = ('primary','matched','language','depth')


def classify(data,outputs):
    result = []
    for i,r in enumerate(data):
        key = r['group'],r['variant']
        o = outputs[key]
        assert r['gold']==o['gold'] and digest(r['prompt'])==o['prompt_hash']
        assert r['template']==o['template']
        who = r['prompt'].split('True or false: ')[1].split()[0]
        facts = r['prompt'].split('. ')[-3:-1]
        assert len(facts)==2 and any(s.startswith(who+' ') for s in facts)
        same = facts[0].split()[-1]==facts[1].split()[-1]
        result.append(dict(o,same=same,query_first=facts[0].startswith(who+' '),
                           right=o['pred']==r['gold'],next_ok=o['first']=='correct',
                           faithful=o['exact'] and o['pred']==r['gold']))
    return result


def flags(items,field):
    return np.array([r[field] for r in items],dtype=float)


def quartet(items,field):
    return flags(items,field).reshape(-1,4).all(1).astype(float)


def rates(data):
    if not data:
        return {}
    eligible = [r for r in data if r['first'] is not None]
    rates = dict(n=len(data),accuracy=flags(data,'right').mean(),invalid=1-flags(data,'valid').mean(),
                 ties=sum(r['margin']==0 for r in data),eligible=len(eligible))
    if eligible:
        rates.update(first=flags(eligible,'next_ok').mean(),
                     errors=dict(Counter(r['first'] for r in eligible)))
    return rates


def main():
    hashes = {row.split()[1]:row.split()[0] for row in Path('checkpoints.sha').read_text().splitlines()}
    for split,meta in json.loads(Path('manifest.json').read_text()).items():
        assert digest(Path(split+'.jsonl').read_text())==meta['sha256']
    datasets = {split:list(rows(split+'.jsonl')) for split in TESTS}
    tables = []
    effects = []
    summary = []
    witnesses = []
    groups = {}
    for seed in SEEDS:
        orders = set()
        for arm in ARMS:
            root = Path(f'{arm}-{seed}')
            orders.add(root.with_suffix('.log').read_text().split('order ')[1].splitlines()[0])
            gates = list(rows(root/'gate.jsonl'))
            curve = list(rows(root/'curve.jsonl'))
            assert [r['step'] for r in curve]==list(range(1,1001))
            k = 0
            for j,g in enumerate(gates):
                assert g['k']==k and all(r['k']==k for r in curve[j*250:j*250+250])
                assert g['advance']==(j<3 and (arm=='fixed' or g['passed']))
                k += int(g['advance'])
            weights = root/'final.safetensors'
            rev = hashes[str(weights)]
            if weights.exists():
                assert hashlib.file_digest(weights.open('rb'),'sha256').hexdigest()==rev
            summary.append(dict(seed=seed,arm=arm,k=k,gates=gates,revision=rev,seconds=curve[-1]['elapsed'],
                                peak_bytes=max(r['peak_bytes'] for r in curve),
                                teacher_accuracy=np.mean([r['teacher_accuracy'] for r in curve[-250:]]),
                                category_tokens=sum(r['proof_tokens'] for r in curve)))
            outputs = list(rows(root/'responses.jsonl'))
            assert all(r['revision']==rev for r in outputs)
            assert len(outputs)==sum(map(len,datasets.values()))+4000*bool(k)
            for split,data in datasets.items():
                subset = [r for r in outputs if r['split']==split]
                pred = index(r for r in subset if r['mode']=='trained')
                assert len(pred)==len(data)
                obs = classify(data,pred)
                _,templates,stats = metrics(obs,'pred')
                assert np.isclose(stats['quartet'],quartet(obs,'right').mean())
                stats.update(exact=flags(obs,'exact').mean(),faithful=flags(obs,'faithful').mean(),
                             faithful_quartet=quartet(obs,'faithful').mean(),ties=sum(r['margin']==0 for r in obs))
                row = dict(arm=arm,seed=seed,split=split,k=k,stats=stats,
                           depth={d:rates([r for r in obs if r['depth']==d]) for d in sorted({r['depth'] for r in obs})})
                groups[split,arm,seed,'answer'] = quartet(obs,'right')
                groups[split,arm,seed,'single'] = flags(obs,'right').reshape(-1,4).mean(1)
                if split=='primary':
                    start = obs if not k else classify(data,index(r for r in subset if r['mode']=='first_only'))
                    assert all(r['k']==0 for r in start)
                    row['first_test'] = dict(first=flags(start,'next_ok').mean(),
                                             quartet=quartet(start,'next_ok').mean())
                    groups[split,arm,seed,'first'] = quartet(start,'next_ok')
                    row['breakdown'] = {key:rates([r for r in obs if cond(r)]) for key,cond in [
                        ('same',lambda r:r['same']), ('different',lambda r:not r['same']),
                        ('different_first',lambda r:not r['same'] and r['query_first']),
                        ('different_last',lambda r:not r['same'] and not r['query_first']),
                        ('start_branch',lambda r:r['branch_at_start']),
                        ('unique_start',lambda r:not r['branch_at_start']),
                        ('all',lambda r:True)]}
                    if not k:
                        chosen = set()
                        for i,r in enumerate(obs):
                            if r['first']!='opposite' or r['same'] or r['right'] or r['depth'] in chosen:
                                continue
                            chosen.add(r['depth'])
                            witnesses.append(dict(seed=seed,group=r['group'],variant=r['variant'],depth=r['depth'],
                                prompt=data[i]['prompt'],proof=data[i]['proof'],gold=r['gold'],
                                output=r['generated'],answer=r['pred']))
                        row['breakdown']['different_unique'] = rates(
                            [r for r in obs if not r['same'] and not r['branch_at_start']])
                tables.append(row)
        assert len(orders)==1
    for split,data in datasets.items():
        templates = [r['template'] for r in data[::4]]
        for metric in (['answer','single','first'] if split=='primary' else ['answer','single']):
            diff = np.array([groups[split,'gated',seed,metric]-groups[split,'fixed',seed,metric] for seed in SEEDS])
            effects.append(dict(split=split,metric=metric,mean=diff.mean(),seeds=diff.mean(1).tolist(),
                                ci=interval(diff.mean(0),templates)))
    for name,content in [('effects',effects),('results',tables),('training',summary),('witnesses',witnesses)]:
        Path(name+'.json').write_text(json.dumps(content,allow_nan=False,indent=2)+'\n')
    print(effects[:3])


if __name__=='__main__':
    main()
