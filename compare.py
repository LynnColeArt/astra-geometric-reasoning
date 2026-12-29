"""All comparisons use paired prompts and template resampling after averaging seeds."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from common import rows
from score import checked,index,metrics,interval
from evaluate import records,SPLITS
from corpus import answers

SEEDS = (1701,6019,23887)
ARMS = 'ADEF'


def main():
    expected = index(r for split in SPLITS for r in records(split))
    grouped = defaultdict(list)
    templates = {}
    seed_rows,diagnostics,curves = [],[],[]
    for seed in SEEDS:
        order = set()
        for arm in ARMS:
            path = Path(f'{arm}-{seed}')
            log = path.with_suffix('.log').read_text()
            order.add(log.split('order ')[1].splitlines()[0])
            curve = list(rows(path/'curve.jsonl'))
            assert [r['step'] for r in curve] == list(range(1,1001))
            timing = json.loads((path/'timing.json').read_text())
            probe = json.loads((path/'probe.json').read_text())
            pred = checked(path/'predictions.jsonl',expected)
            assert all(r['revision']==timing['checkpoint'] for r in pred.values())
            diagnostics.append(dict(seed=seed,arm=arm,probe=probe,timing=timing,
                training_s=curve[-1]['elapsed'],peak=max(r['peak_bytes'] for r in curve),
                passes=sum(r['passes'] for r in curve),
                tokens=sum(r['proof_tokens']+r['answer_tokens'] for r in curve)))
            for i in range(0,1000,25):
                block = curve[i:i+25]
                curves.append(dict(seed=seed,arm=arm,step=i+25,k=block[0]['k'],
                    **{f:np.mean([r[f] for r in block]) for f in (
                        'accuracy','loss','text','answer','mlp','invariance','hinge',
                        'grad_inv_z','grad_hinge_z','grad_norm')}))
            for split in SPLITS:
                subset = [r for r in pred.values() if r['split']==split]
                for head in (['pred'] if arm=='A' else ['pred','mlp']):
                    for depth in [None]+sorted({r['depth'] for r in subset}):
                        sub = [r for r in subset if depth is None or depth==r['depth']]
                        scores,t,stats = metrics(sub,head)
                        if depth is None:
                            grouped[split,arm,head].append(scores)
                            assert templates.setdefault(split,t)==t
                        if head=='pred':
                            stats.update(top_unexpected=np.mean([r['top_token'] not in answers for r in sub]),
                                         ties=np.mean([r['margin']==0 for r in sub]),
                                         signed_gap=np.mean([(1 if r['gold']=='True' else -1)*r['margin'] for r in sub]))
                        seed_rows.append(dict(seed=seed,arm=arm,split=split,head=head,depth=depth,**stats))
        assert len(order)==1
    effects = []
    for split in SPLITS:
        for left,right in [('E','D'),('E','F'),('E','A'),('D','A'),('F','D')]:
            diff = np.array(grouped[split,left,'pred'])-np.array(grouped[split,right,'pred'])
            effects.append(dict(split=split,contrast=left+'-'+right,delta=diff.mean(),
                                by_seed=diff.mean(1).tolist(),ci=interval(diff.mean(0),templates[split])))
    for name,result in [('effects',effects),('by_seed',seed_rows),('diagnostics',diagnostics),('curves',curves)]:
        Path(name+'.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for r in effects[:5]:
        print(r)


if __name__=='__main__':
    main()
