"""Signed unary DAGs. Template coordinates are relative to polarity, never spelling."""
from collections import defaultdict
from graphlib import TopologicalSorter
from itertools import product
import json
import random
import re
from common import digest

SEED = 1701
SIZES = dict(smoke=24, dev=200, matched=500, primary=1000, depth=500, language=500)
NAMES = 'Knox Mira Sam Alice Dana Lily Owen Fred Max June Finn Grace'.split()
WORDS = 'sour opaque dull cold rough kind liquid warm quiet sweet green red'.split()
RULES = [
    ('All {} are {}', 'All {} are {}', 'No {} is {}'),
    ('Every {} is a {}', 'Each {} is {}', 'Each {} is not {}')
]


def oracle(edges, start, query):
    # Edge kind 0 denotes category inclusion, +/-1 denotes a signed property.
    if len(set(edges)) != len(edges):
        raise ValueError('duplicate')
    down, up = defaultdict(list), defaultdict(list)
    graph = TopologicalSorter()
    terms, cats = set(), {start}
    for a,b,k in edges:
        cats.add(a)
        if k:
            terms.add(b)
        else:
            cats.add(b)
        graph.add(b,a)
        down[a].append((b,k))
        up[b].append((a,k))
    if terms & cats:
        raise ValueError('alias')
    paths = {start: [start]}
    hits = []
    for a in graph.static_order():
        if a in paths:
            for b,k in down[a]:
                if k and b == query:
                    hits.append((k,paths[a]+[b]))
                elif not k:
                    paths.setdefault(b,paths[a]+[b])

    def ancestors(node):
        return node == start or any(ancestors(a) for a,k in up[node] if not k)

    signs = {k for a,k in up[query] if k and ancestors(a)}
    if len(signs) != 1 or len(hits) != 1 or signs != {hits[0][0]}:
        raise ValueError('unknown, ambiguous or contradictory')
    return hits[0]


def parse(text, style):
    parts = text.split('. ')
    who, prop = re.fullmatch(r'True or false: (\w+) is (\w+)\?',parts.pop()).groups()
    facts = {}
    edges = []
    for line in parts:
        m = re.fullmatch(r'(\w+) is a (\w+)',line)
        if m and m[1] != 'Every':
            facts[m[1]] = m[2]
            continue
        for k in (-1,0,1):
            m = re.fullmatch(RULES[style][k].format(r'(\w+)',r'(\w+)'),line)
            if m:
                edges.append((*m.groups(), k or int(m[2] == prop)))
                break
        else:
            raise ValueError(line)
    return edges,facts,who,prop


def make(split, index, template, rng):
    d,p,n,tail,island = template
    style = int(split == 'language')
    names = 'Inez Kai Otto Noor Ada Ben Tess Vic'.split() if style else NAMES
    words = 'loud pale swift calm smooth wet dry bright'.split() if style else WORDS
    who,other = rng.sample(names,2)
    prop = rng.choice(words)
    vocab = [''.join(x) for x in product('hjkw' if style else 'bdflmnprstvz',
                                          'aeiou', 'qz' if style else 'bkmpvx')]
    vocab = [w for w in vocab if w not in words + ['all','are','not','for','has','was']]
    rng.shuffle(vocab)
    edges, roots = [], []
    shared = vocab.pop()
    for sign,branch in [(1,p),(-1,n)]:
        path = [vocab.pop() for _ in range(d)]
        roots.append(path[0])
        edges.extend((a,b,0) for a,b in zip(path,path[1:]))
        edges.append((path[-1],prop,sign))
        edges.append((path[branch],shared,0))
    for node,length in [(shared,tail),(vocab.pop(),island)]:
        for _ in range(length):
            nxt = vocab.pop()
            edges.append((node,nxt,0))
            node = nxt
    rng.shuffle(edges)
    rules = [RULES[style][k].format(a,b) for a,b,k in edges]
    first, second = rng.randrange(2), rng.randrange(2)
    group = f'{split}-{index:04}'
    for v in range(4):
        facts = {who:roots[first ^ (v&1)],other:roots[second ^ (v>>1)]}
        lines = [f'{a} is a {b}' for a,b in facts.items()]
        if index % 2:
            lines.reverse()
        prompt = '. '.join(rules+lines+[f'True or false: {who} is {prop}?'])
        assert parse(prompt,style) == (edges,facts,who,prop)
        sign, proof = oracle(edges,facts[who],prop)
        oracle(edges,facts[other],prop)
        assert len(proof)==d+1 and (sign==1)==(first==(v&1))
        yield dict(split=split,group=group,variant=v,template='-'.join(map(str,template)),
                   depth=d,style=style,prompt=prompt,proof=proof,gold=str(sign==1))


def generate(split):
    rng = random.Random(f'{SEED}-{split}')
    depths = range(5,9) if split=='depth' else range(2,5)
    for i in range(SIZES[split]):
        d = depths[i%len(depths)]
        # A longer shared suffix is exclusive to primary transfer.
        templates = list(product([d],range(d),range(d),
                                 [2,3] if split=='primary' else [0,1],range(1,5)))
        yield from make(split,i,templates[(i//len(depths))%len(templates)],rng)


if __name__ == '__main__':
    for split in SIZES:
        data = list(generate(split))
        text = ''.join(json.dumps(r)+'\n' for r in data)
        print(split,len(data),len({r['template'] for r in data}),digest(text))
        with open(split+'.jsonl','x') as f:
            f.write(text)
