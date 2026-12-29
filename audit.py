"""Recompute clean, BF16, and FP32 comparisons from the saved prediction records."""
from pathlib import Path
import json
import numpy as np
from common import rows
from score import index,checked,metrics,interval

seeds = (1701,6019,23887)
primary = index(rows('primary.jsonl'))
clean = index(rows('clean-dev.jsonl'))
dev = index(rows('dev.jsonl'))
assert len(primary)==4000 and len(clean)==len(dev)==800
assert clean.keys()==dev.keys()
assert all(r['gold']==dev[key]['gold'] and r['prompt']!=dev[key]['prompt'] for key,r in clean.items())
table,results = [],{}
for arm in 'ADEF':
    for seed in seeds:
        path = Path(f'{arm}-{seed}')
        clean_set = checked(path/'clean.jsonl',clean)
        fp = checked(path/'fp32.jsonl',primary)
        raw = index(rows(path/'predictions.jsonl'))
        selected = [raw[key] for key in primary]
        assert all(fp[k]['gold']==raw[k]['gold'] and fp[k]['prompt_hash']==raw[k]['prompt_hash'] for k in primary)
        for r in selected:
            r['alternate'] = str(r['margin']>=0)
        for mode,subset,field in [('clean',clean_set.values(),'pred'),('dev',[raw[k] for k in dev],'pred'),
                                  ('fp32',fp.values(),'pred'),('bf16',selected,'pred'),
                                  ('ties_true',selected,'alternate')]:
            s,t,m = metrics(subset,field)
            table.append(dict(arm=arm,seed=seed,mode=mode,**m))
            results.setdefault((arm,mode),[]).append(s)
effects = []
for mode in ('bf16','ties_true','fp32'):
    for arm in 'DFA':
        d = np.array(results['E',mode])-np.array(results[arm,mode])
        effects.append(dict(mode=mode,contrast='E-'+arm,delta=d.mean(),seeds=d.mean(1).tolist(),
                            ci=interval(d.mean(0),t)))
Path('audit.json').write_text(json.dumps(dict(table=table,effects=effects),indent=2)+'\n')
for e in effects:
    print(e)
