"""Unary MiniBench shortcut. Abstain on relational questions."""
from collections import Counter
from pathlib import Path
from common import replay

stats = Counter()
hits = Counter()
root = Path.home()/'projects/third-party-tools/Geometric-Reasoner-124M'
for r in replay(root):
    body,query = r['prompt'].rstrip('.').split('True or false: ')
    family = r['group'].split('-')[2]
    if ' than ' in query:
        continue
    prop = query.split()[-1]
    matches = [s for s in body.strip().rstrip('.').split('. ') if s.endswith(' '+prop)]
    pred = str(bool(matches) and (' not ' in query)==(' not ' in matches[0]))
    stats[family] += pred==r['gold']
    hits[family,r['group']] += pred==r['gold']
for family in sorted(stats):
    print(family,stats[family],sum(v==2 for (f,g),v in hits.items() if f==family))
print('unary',sum(stats.values()),sum(v==2 for v in hits.values()),len(hits))
