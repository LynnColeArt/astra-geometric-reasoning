"""Freeze a common head panel using only the three BTR development screens."""
import csv
import json
from pathlib import Path
import random
from statistics import mean

seeds = (1701,6019,23887)
heads = [(i,h) for i in range(12) for h in range(12)]


def choose():
    runs = []
    for s in seeds:
        with open(f'BTR-{s}.csv') as f:
            runs.append({(r['task'],(int(r['layer']),int(r['head']))):float(r['drop'])/float(r['base'])
                         for r in csv.DictReader(f)})
    def effect(task,h):
        return mean(r[task,h] for r in runs)
    def difference(h):
        return effect('B',h)-effect('T',h)
    # Separate shared effects before ranking differential effects.
    shared = sorted(heads,key=lambda h:min(effect('B',h),effect('T',h)),reverse=True)[:3]
    rest = sorted([h for h in heads if h not in shared],key=difference)
    panels = dict(bind=rest[-5:][::-1],walk=rest[:5],shared=shared)
    blocked = sum(panels.values(),[])
    rng = random.Random(1701)
    for family in ('bind','walk','shared'):
        for j in range(10):
            controls = []
            for layer,_ in panels[family]:
                controls.append(rng.choice([x for x in heads if x[0]==layer and x not in blocked+controls]))
            panels[f'{family}_control{j}'] = controls
    return panels


if __name__=='__main__':
    panels = choose()
    Path('panels.json').write_text(json.dumps(panels,indent=2)+'\n')
    for g in ('bind','walk','shared'):
        print(g,panels[g])
