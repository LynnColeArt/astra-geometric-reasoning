"""A quartet crosses the named subject with the order of the same two facts."""
from itertools import product
import json
from pathlib import Path
import random
from common import digest
from corpus import encode
from deductions import check
from puzzles import make,parse,oracle

SIZES = dict(train=8000,dev=240,primary=1000,matched=500,depth=500,language=500,same=500)


def quartet(split,i,template,rng):
    source = list(make(split,i,template,rng))
    # Pick a uniformly oriented pair, retaining the sampled first subject's root.
    for r in source[::2]:
        edges,facts,who,prop = parse(r['prompt'],r['style'])
        if (len(set(facts.values()))==1)==(split=='same'):
            break
    assert len(set(facts.values()))==(1 if split=='same' else 2)
    body = r['prompt'].split('. ')[:-3]
    names = list(facts)
    for v in range(4):
        subject = names[v&1]
        order = names[::-1] if v&2 else names
        lines = [f'{a} is a {facts[a]}' for a in order]
        prompt = '. '.join(body+lines+[f'True or false: {subject} is {prop}?'])
        assert parse(prompt,r['style'])==(edges,facts,subject,prop)
        sign,proof = oracle(edges,facts[subject],prop)
        row = dict(r,prompt=prompt,proof=proof,gold=str(sign==1),variant=v,
                   query_first=subject==order[0])
        check(row)
        yield row


def dataset(split):
    rng = random.Random('astra-binding-01-'+split)
    depths = range(5,9) if split=='depth' else range(2,5)
    counts = dict.fromkeys(depths,0)
    for i in range(SIZES[split]):
        d = depths[(i//2)%len(depths)]
        islands = range(5,9) if split in ('primary','same') else range(1,5)
        templates = list(product([d],range(d),range(d),(0,1),islands))
        t = templates[counts[d]%len(templates)]
        counts[d]+=1
        group = list(quartet(split,i,t,rng))
        for v,r in enumerate(group):
            assert r['proof']==group[v^2]['proof']
            assert r['query_first']!=group[v^2]['query_first']
            assert (r['gold']==group[v^1]['gold'])==(split=='same')
            assert r['prompt'].rsplit('True or false:',1)[0]==group[v^1]['prompt'].rsplit('True or false:',1)[0]
        yield from group


def example(row):
    steps = [encode(' '+w+'.') for w in row['proof'][:-1]]
    return encode(row['prompt']+'\n'),steps,int(row['gold']=='True')


if __name__=='__main__':
    manifest = {}
    seen = set()
    for split in SIZES:
        data = list(dataset(split))
        templates = {r['template'] for r in data}
        if split=='train':
            train = templates
        if split in ('primary','same'):
            assert not templates & train
        if split in ('matched','dev','language'):
            assert templates<=train
        for r in data:
            assert r['prompt'] not in seen
            seen.add(r['prompt'])
        text = ''.join(json.dumps(r)+'\n' for r in data)
        prefix = max(len(example(r)[0]) for r in data)
        assert split!='train' or prefix<=128
        manifest[split] = dict(sha256=digest(text),groups=len(data)//4,templates=len(templates),
                               prefix=prefix,trace_max=max(sum(map(len,example(r)[1])) for r in data))
        Path(split+'.jsonl').write_text(text)
    Path('manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(manifest)
