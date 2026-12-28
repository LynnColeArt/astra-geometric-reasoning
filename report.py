"""Write a compact scorecard, behavioral changes, and proof-carrying disagreements."""
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
import numpy as np
from common import rows
from score import index, checked

source = 'scores.txt' if Path('scores.txt').exists() else 'preliminary.txt'
summary = defaultdict(dict)
for r in rows(source):
    if r['depth'] is None:
        summary[r['file'],r['field']][r['split']] = r

inputs = index(rows('all.jsonl'))
phase = checked('phase.jsonl',inputs)
fixed = checked('fixed.jsonl',inputs)
other = checked('qwen.jsonl',inputs) if source=='scores.txt' else fixed


def pct(x):
    return f'{100*x:.2f}'


with open('scorecard.md','w') as f:
    print('# Frozen unary transfer\n',file=f)
    print('Rates in percent. Only single, flip, invariant and invalid refer to primary prompts or pairs. '
          'Split columns require an entire quartet. Intervals resample templates 10,000 times. '
          'The last column is the paired difference from Phase 4b in percentage points.\n',file=f)
    print('| Run | Single | Flip | Invariant | Invalid | Matched | Primary [95% CI] | Depth | Language | Difference [95% CI] |',file=f)
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',file=f)
    for (path,field),splits in summary.items():
        p = splits['primary']
        values = [pct(p[k]) for k in ('single','flip','invariant','invalid')]
        values.extend(pct(splits[k]['quartet']) for k in ('matched','primary','depth','language'))
        values[5] += ' ['+', '.join(map(pct,p['ci']))+']'
        delta = p['quartet']-summary['phase.jsonl','pred']['primary']['quartet']
        values.append(pct(delta)+' ['+', '.join(map(pct,p['delta_vs_first']))+']')
        print('|',path.split('.')[0],field,'|',' | '.join(values),'|',file=f)
    print('\n## Four fixed placeholder embeddings\n',file=f)
    keys = [k for k in inputs if inputs[k]['split']=='primary']
    changes = [k for k in keys if phase[k]['pred'] != fixed[k]['pred']]
    lost = sum(phase[k]['pred']==inputs[k]['gold'] for k in changes)
    won = sum(fixed[k]['pred']==inputs[k]['gold'] for k in changes)
    shift = mean(abs(phase[k]['margin']-fixed[k]['margin']) for k in keys)
    print(f'Of {len(keys)} primary prompts, {len(changes)} predictions changed. '
          f'{lost} became incorrect and {won} became correct. Mean absolute logit gap change was {shift:.4f}.',file=f)
    print('\n## Batched inference\n',file=f)
    for name in ['replay2','hold','phase','fixed','qwen']:
        if name=='qwen' and source!='scores.txt':
            continue
        data = list(rows(name+'.jsonl'))
        wall = float(Path(name+'.log').read_text().split('wall ')[-1].split()[0])
        peak = max(r['peak_bytes'] for r in data)/2**30
        available = min(r['available_kib'] for r in data)/2**20
        print(f'* {name} completed {len(data)} prompts in {wall:.1f} s at batch size {data[0]["batch"]} '
              f'({len(data)/wall:.2f} prompts/s). Peak PyTorch allocation was {peak:.2f} GiB. '
              f'Minimum sampled system availability was {available:.2f} GiB.',file=f)
    controls = list(rows('controls.jsonl'))
    print(f'* All six CPU controls together took {np.quantile([r["seconds"] for r in controls],.95)*1e6:.1f} µs at p95 per request, excluding fitting and file I/O.',file=f)
    print('\n## Disagreements\n',file=f)
    seen = set()
    for k in keys:
        if phase[k]['pred']==other[k]['pred'] or k[0] in seen:
            continue
        seen.add(k[0])
        r = inputs[k]
        print(f'**{k[0]} / {k[1]}**  \n{r["prompt"]}\n\n'
              f'Proof follows {" → ".join(r["proof"][:-1])} → {"" if r["gold"]=="True" else "¬"}{r["proof"][-1]} '
              f'with answer **{r["gold"]}**. Phase returned {phase[k]["pred"]!r}. '
              f'Qwen ({other[k]["mode"]}) returned {other[k]["pred"]!r}.\n',file=f)
        if len(seen)==10:
            break
