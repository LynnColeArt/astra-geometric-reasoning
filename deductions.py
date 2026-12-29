"""Verified paths, one proof target per intermediate category. No terminal sign."""
from itertools import product
import json
from pathlib import Path
import random
from common import digest, rows
from corpus import encode
from puzzles import make, parse

SIZES = dict(train=8000, gate=240, primary=1000, matched=500, depth=500, language=500)


def check(row):
    edges,facts,subject,target = parse(row['prompt'],row['style'])
    assert {k for _,b,k in edges if b==target}=={-1,1}
    # Enumerate every path independently of the generator's closure witness.
    def paths(node):
        for a,b,k in edges:
            if a!=node:
                continue
            if not k:
                for rest,sign in paths(b):
                    yield [a]+rest,sign
            elif b==target:
                yield [a,b],k
    found = list(paths(facts[subject]))
    assert found==[(row['proof'],1 if row['gold']=='True' else -1)]
    assert len(row['proof'])==row['depth']+1
    row['branch_at_start'] = sum(a==row['proof'][0] for a,_,_ in edges)>1


def dataset(split):
    rng = random.Random('astra-deduction-01-'+split)
    depths = range(5,9) if split=='depth' else range(2,5)
    for i in range(SIZES[split]):
        d = depths[(i//2)%len(depths)]
        tails = (4,5) if split=='primary' else (0,1)
        templates = list(product([d],range(d),range(d),tails,range(1,5)))
        j = 2*(i//(len(depths)*2)) + i%2
        group = list(make(split,i,templates[j%len(templates)],rng))
        for r in group:
            check(r)
        assert group[0]['proof']==group[2]['proof'] and group[1]['proof']==group[3]['proof']
        assert group[0]['proof'][1]!=group[1]['proof'][1]
        yield from group


def example(row):
    steps = [encode(' '+word+'.') for word in row['proof'][1:-1]]
    return encode(row['prompt']+'\n'),steps,int(row['gold']=='True')


if __name__=='__main__':
    manifest = {}
    seen = set()
    for split in SIZES:
        data = list(dataset(split))
        templates = {r['template'] for r in data}
        if split=='train':
            train = templates
        if split=='primary':
            assert not templates & train
        if split in ('gate','matched','language'):
            assert templates<=train
        for r in data:
            assert r['prompt'] not in seen
            seen.add(r['prompt'])
        text = ''.join(json.dumps(r)+'\n' for r in data)
        prefix = max(len(example(r)[0]) for r in data)
        assert split!='train' or prefix<=128
        manifest[split] = dict(sha256=digest(text),groups=len(data)//4,templates=len(templates),
                               prefix=prefix,step_cap=max(len(s) for r in data for s in example(r)[1]))
        Path(split+'.jsonl').write_text(text)
    Path('manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(manifest)
