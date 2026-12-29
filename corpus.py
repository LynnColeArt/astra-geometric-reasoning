"""Generate and freeze the matched experiment before any optimization."""
import json
import random
from itertools import product
from pathlib import Path
import tiktoken
from puzzles import make, oracle, parse
from common import digest, rows

sizes = dict(train=8000, dev=200, primary=1000, matched=500, depth=500, language=500)
enc = tiktoken.get_encoding('gpt2')
encode = enc.encode_ordinary
answers = [encode(s)[0] for s in [' False',' True']]
assert [encode(s) for s in [' False',' True']] == [[10352],[6407]]


def clean(row):
    # Alter only the unreachable terminal, leaving exactly one matching rule.
    edges, facts, who, prop = parse(row['prompt'],0)
    query_sign = 1 if row['gold']=='True' else -1
    a,b,k = next(edge for edge in edges if edge[2]==-query_sign)
    old = f'All {a} are {prop}.' if k==1 else f'No {a} is {prop}.'
    assert row['prompt'].count(old)==1
    row['prompt'] = row['prompt'].replace(old,old.replace(' '+prop+'.',' striped.'))
    edges.remove((a,b,k))
    edges.append((a,'striped',k))
    assert oracle(edges,facts[who],prop)==(query_sign,row['proof'])


def generate(split):
    rng = random.Random('astra-locked-v2-'+split)
    depths = range(5,9) if split=='depth' else range(2,5)
    counts = {d:0 for d in depths}
    for i in range(sizes[split]):
        # Even bucket sizes for two-group microbatches. Cycle subject position within depth.
        d = depths[(i//2)%len(depths)]
        novel = split=='primary'
        templates = list(product([d],range(d),range(d),
                                 [2,3] if novel else [0,1],
                                 range(5,9) if novel else range(1,5)))
        template = templates[counts[d]%len(templates)]
        counts[d]+=1
        for r in make(split,i,template,rng):
            r['clean'] = split=='train' and (i//(2*len(depths)))%2==1
            # 8000 = 666 full 12-group cycles + 8. Balance the final eight.
            if split=='train' and i>=7992:
                r['clean'] = i>=7996
            if r['clean']:
                clean(r)
            yield r


def tokens(row):
    # A transition names the reached category, then the final signed predicate.
    steps = [' '+v+'.' for v in row['proof'][1:-1]]
    steps.append((' ' if row['gold']=='True' else ' not ')+row['proof'][-1]+'.')
    return encode(row['prompt']+'\n'),[encode(s) for s in steps]


if __name__=='__main__':
    manifest = {}
    seen = set()
    old = {r['template'] for r in rows('../astra/primary.jsonl')}
    for split in sizes:
        data = list(generate(split))
        templates = {r['template'] for r in data}
        if split=='train':
            train = templates
            assert sum(r['clean'] for r in data)==16000
        if split=='primary':
            assert not templates & (train|old)
        if split in ('matched','language'):
            assert templates <= train
        text = ''.join(json.dumps(r)+'\n' for r in data)
        for r in data:
            assert r['prompt'] not in seen
            seen.add(r['prompt'])
        p = Path(split+'.jsonl')
        p.write_text(text)
        manifest[split] = dict(groups=len(data)//4,templates=len(templates),
                               max_prefix=max(len(tokens(r)[0]) for r in data),sha256=digest(text))
    Path('manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(manifest)
