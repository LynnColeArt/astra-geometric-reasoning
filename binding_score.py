"""Score saved rollouts and forced prefixes without loading the neural model."""
from collections import defaultdict
from pathlib import Path
import json
import re
import sys
import numpy as np
from common import rows,digest
from score import checked,index,interval,metrics

SEEDS = (1701,6019,23887)
TESTS = ('primary','matched','same','depth','language','dev')


def save(name,out):
    Path(name+'.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


def trace(path):
    return ''.join(' '+w+'.' for w in path)


def key(r):
    return r['group'],r['variant']


def check_prefixes(path,ref,slots):
    responses = list(rows(path))
    assert len(responses)==len(ref)*2*len(slots)
    out = []
    for slot in slots:
        tests = []
        for inverse in (False,True):
            data = index(r for r in responses if r['slot']==slot and r['inverse']==inverse)
            assert data.keys()==ref.keys()
            aligned = []
            for k,orig in ref.items():
                other = ref[k[0],k[1]^int(inverse)]
                r = data[k]
                assert digest(orig['prompt'])==r['prompt_hash']
                assert r['forced']==trace([other['proof'][slot]])
                assert r['expected']==trace(other['proof'][slot+1:-1])
                assert r['target']==other['gold'] and r['gold']==orig['gold']
                assert r['exact']==(r['pred']!='invalid' and r['continuation']==r['expected'])
                aligned.append(r)
            tests.append(aligned)
        for d in [None,2,3,4]:
            pairs = [(x,y) for x,y in zip(*tests) if d is None or x['depth']==d]
            record = dict(slot=slot,depth=d,n=len(pairs))
            for i,label in enumerate(('correct','opposite')):
                data = [pair[i] for pair in pairs]
                record[label] = dict(answer=np.mean([r['pred']==r['target'] for r in data]),
                                     exact=np.mean([r['exact'] for r in data]),
                                     both=np.mean([r['exact'] and r['pred']==r['target'] for r in data]),
                                     invalid=np.mean([r['pred']=='invalid' for r in data]))
            record['follows_both'] = np.mean([all(r['pred']==r['target'] for r in pair) for pair in pairs])
            if 'baseline' in pairs[0][0]:
                record['baseline'] = np.mean([r['baseline']==r['gold'] for r,_ in pairs])
            out.append(record)
    return out


def prior():
    ref = index(rows('prior-primary.jsonl'))
    assert len(ref)==4000
    save('prior_results',{seed:check_prefixes(f'prior-{seed}.jsonl',ref,(0,1)) for seed in SEEDS})


def free(data,pred,arm):
    observations = []
    for r in data:
        o = pred[key(r)]
        full = r['proof'][:-1]
        expected = full[int(arm=='TR'):]
        valid = o['pred']!='invalid'
        text = o['generated']
        parts = re.findall(r' ([a-z]+)\.',text)
        well_formed = trace(parts)==text
        exact = text==trace(expected) and valid
        observations.append(dict(**o,correct=o['pred']==r['gold'],exact=exact,
                                 faithful=exact and o['pred']==r['gold'],
                                 bound=text.startswith(trace(full[:1])),
                                 stop=valid and well_formed and len(parts)==len(expected),
                                 first=text.startswith(trace(expected[:1]))))
    scores,templates,stats = metrics(observations,'pred')
    for field in ['exact','faithful','stop','first']+(['bound'] if arm=='BTR' else []):
        values = np.array([r[field] for r in observations])
        stats[field] = values.mean()
        stats[field+'_quartet'] = values.reshape(-1,4).all(1).mean()
    def measure(field,position):
        return np.mean([r[field] for r in observations if r['query_first']==position])
    for label,pos in [('first',True),('last',False)]:
        stats['queried_'+label] = measure('correct',pos)
        if arm=='BTR':
            stats['binding_'+label] = measure('bound',pos)
    pairs = list(zip(observations[::2],observations[1::2]))
    stats['changed'] = np.mean([
        x['pred']!=y['pred'] and 'invalid' not in (x['pred'],y['pred']) for x,y in pairs])
    stats['identical'] = np.mean([x['generated']==y['generated'] and 'invalid' not in
                                  (x['pred'],y['pred']) for x,y in pairs])
    stats['ties'] = sum(x['margin']==0 for x in observations)
    if arm=='BTR':
        stats['binding_pair'] = np.mean([x['bound'] and y['bound'] for x,y in pairs])
        stats['exact_given_bound'] = np.mean([x['exact'] for x in observations if x['bound']]) if stats['bound'] else None
    return scores,templates,stats


def score():
    manifest = json.loads(Path('manifest.json').read_text())
    for split,details in manifest.items():
        assert digest(Path(split+'.jsonl').read_text())==details['sha256']
    sets = {s:list(rows(s+'.jsonl')) for s in TESTS}
    expected = index(r for data in sets.values() for r in data)
    ref = index(sets['primary'])
    summary,training,effects = [],[],[]
    samples = defaultdict(list)
    temp = {}
    checksums = {s.split()[1]:s.split()[0] for s in Path('checkpoints.sha').read_text().splitlines()}
    for seed in SEEDS:
        orders = set()
        for arm in ('BTR','TR'):
            path = Path(f'{arm}-{seed}')
            orders.add(path.with_suffix('.log').read_text().split('order ')[1].splitlines()[0])
            curve = list(rows(path/'curve.jsonl'))
            assert [r['step'] for r in curve]==list(range(1,1001))
            training.append(dict(arm=arm,seed=seed,revision=checksums[str(path/'final.safetensors')],
                                 seconds=curve[-1]['elapsed'],peak_bytes=max(r['peak_bytes'] for r in curve),
                                 binding_tokens=sum(r['binding_tokens'] for r in curve),
                                 traversal_tokens=sum(r['traversal_tokens'] for r in curve),
                                 last100={k:np.mean([r[k] for r in curve[-100:]]) for k in (
                                     'binding','traversal','stop','readout','teacher_accuracy')}))
            pred = checked(path/'predictions.jsonl',expected)
            readout = index(rows(path/'readout.jsonl'))
            assert readout.keys()==ref.keys() and all(r['gold']==ref[k]['gold'] for k,r in readout.items())
            for split,data in sets.items():
                scores,t,stats = free(data,pred,arm)
                assert temp.setdefault(split,t)==t
                samples[arm,split].append(scores)
                row = dict(arm=arm,seed=seed,split=split,stats=stats,
                           by_depth={d:free([r for r in data if r['depth']==d],pred,arm)[2]
                                     for d in sorted({r['depth'] for r in data})})
                if split=='primary':
                    row['readout'] = np.mean([r['pred']==r['gold'] for r in readout.values()])
                    row['interventions'] = check_prefixes(path/'interventions.jsonl',ref,(0,))
                summary.append(row)
        assert len(orders)==1
    for split in TESTS:
        delta = np.array(samples['BTR',split])-np.array(samples['TR',split])
        effects.append(dict(split=split,delta=delta.mean(),seeds=delta.mean(1).tolist(),
                            ci=interval(delta.mean(0),temp[split])))
    save('summary',summary)
    save('effects',effects)
    save('training',training)


if __name__=='__main__':
    prior()
    if '--prior' not in sys.argv:
        score()
