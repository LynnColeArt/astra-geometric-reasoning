"""Post hoc C1 control. Keep each original proof and add one disconnected rule."""
from pathlib import Path
from common import replay, rows
from collections import Counter
import json
import sys

root = Path.home()/'projects/third-party-tools/Geometric-Reasoner-124M'
if __name__=='__main__' and len(sys.argv)==1:
    for r in replay(root):
        if '-c1-' not in r['group']:
            continue
        body,query = r['prompt'].split('True or false: ')
        name, rest = query.split(' is ')
        target = rest.rstrip('.').split()[-1]
        assert 'zavik' not in body.lower()
        rules = [line for line in body.split('. ') if line.endswith(' '+target)]
        assert len(rules)==1
        positive = ' not ' in rules[0]
        before, fact = body.rstrip('. ').rsplit('. ',1)
        assert fact.startswith(name+' is a ')
        for kind in ['neutral','opposite']:
            prop = target if kind=='opposite' else 'striped'
            assert kind=='opposite' or prop!=target
            extra = 'Every zavik is '+('' if positive else 'not ')+prop
            for order in ['first','last']:
                lines = [before,extra] if order=='last' else [extra,before]
                prompt = '. '.join(lines+[fact,'True or false: '+query])
                print(json.dumps(dict(r,prompt=prompt,split=kind+'-'+order)))
elif __name__=='__main__':
    for split in ['neutral-first','neutral-last','opposite-first','opposite-last']:
        data = [r for r in rows(sys.argv[1]) if r['split']==split]
        assert len(data)==len({(r['group'],r['variant']) for r in data})==1000
        counts = Counter(r['group'] for r in data if r['pred']==r['gold'])
        print(split,sum(counts.values()),sum(x==2 for x in counts.values()))
