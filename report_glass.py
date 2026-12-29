"""Aggregate Looking Glass case records in glass/ without using the checkpoints."""
from pathlib import Path
import csv
import json
import numpy as np
from families import seeds,choose
from score import interval


def save(name,rows):
    with open(name+'.csv','w') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_swaps(filename,fields):
    groups = {}
    with open(filename+'.csv') as f:
        for r in csv.DictReader(f):
            key = tuple(r[k] for k in fields)
            base, after = float(r['base']), float(r['margin'])
            groups.setdefault(key, []).append((base > 0, after < 0, base > 0 and after < 0))
    output = []
    for key, trials in groups.items():
        native, donor, switched = np.mean(trials, axis=0)
        output.append(dict(zip(fields,key), n=len(trials), native=native,
                           donor=donor, switched=switched))
    save(filename+'_summary',output)


def aggregate():
    summarize_swaps('later', ['hop','mode'])
    summarize_swaps('mediation', ['task','tag'])
    panels = json.loads(Path('panels.json').read_text())
    assert panels==json.loads(json.dumps(choose()))
    stats,confidence,controls,rollouts,routes,attention = [],[],[],[],[],[]
    for task in 'BT':
        outcomes = {}
        for arm in ['BTR','TR']:
            for seed in seeds:
                name = f'{arm}-{seed}'
                z = np.load(name+'-'+task+'.npz')
                tags = dict(zip(z['tags'],z['margins']))
                base = tags['base']
                assert len(base)==476 and np.isfinite(z['margins']).all()
                assert (z['group'][::2]==z['group'][1::2]).all()
                if arm=='BTR':
                    assert (base>0).all()
                    template = z['template']
                for tag,x in tags.items():
                    turned = (x<0)&(base>0)
                    stats.append(dict(name=name,task=task,tag=tag,accuracy=(x>0).mean(),
                        turned=turned.mean(),margin=x.mean(),drop=(base-x).mean()))
                    if arm=='BTR':
                        outcomes[seed,tag] = turned.astype(float)
                for g in ['bind','walk','shared']:
                    for mode in ('swap','zero'):
                        samples = np.array([tags[f'{g}_control{j}:{mode}:None'] for j in range(10)])
                        turns = ((samples<0)&(base>0)).mean(1)
                        controls.append(dict(name=name,task=task,family=g,mode=mode,
                                            mean=turns.mean(),maximum=turns.max(),drop=(base-samples).mean()))
                if arm=='TR':
                    continue
                raw = [json.loads(s) for s in Path(name+'-rollout.jsonl').read_text().splitlines()]
                keys = set()
                for tag in ('native','replay','swap','off','zero','control','joint'):
                    records = [r for r in raw if r['task']==task and r['tag']==tag]
                    ids = {(r['group'],r['variant']) for r in records}
                    if not keys:
                        keys=ids
                    assert len(records)==len(ids)==250 and keys==ids
                    rollouts.append(dict(name=name,task=task,tag=tag,**{k:np.mean([r[k] for r in records])
                          for k in ['own_first','donor_first','own_trace','donor_trace']},
                          donor_answer=np.mean([r['pred']==r['donor_gold'] for r in records]),
                          own_answer=np.mean([r['pred']==r['gold'] for r in records]),
                          invalid=np.mean([r['pred'] is None for r in records])))
                r = np.load(name+'-'+task+'-routes.npz')
                for k,x in r.items():
                    if x.ndim==1:
                        routes.append(dict(name=name,task=task,tag=k,accuracy=(x>0).mean(),
                                  turned=((x<0)&(r['base']>0)).mean(),drop=(r['base']-x).mean()))
                for i in range(12):
                    for h in range(12):
                        attention.append(dict(name=name,task=task,layer=i,head=h,**{
                            label:r[label][:,i,h].mean() for label in ('B_mass','B_other','T_mass','T_other')}))
        for g in ('bind','walk','shared','bind+shared','walk+shared'):
            turn = np.mean([outcomes[s,g+':swap:None'] for s in seeds],axis=0)
            low,high = interval(turn,template)
            confidence.append(dict(task=task,family=g,rate=turn.mean(),low=low,high=high))
        own,other = ('bind','walk') if task=='B' else ('walk','bind')
        diff = np.mean([outcomes[s,own+':swap:None']-outcomes[s,other+':swap:None'] for s in seeds],axis=0)
        low,high = interval(diff,template)
        confidence.append(dict(task=task,family='selectivity',rate=diff.mean(),low=low,high=high))
    for tag,rows in zip(['effects','intervals','controls','generation','routes','attention'],
                        [stats,confidence,controls,rollouts,routes,attention]):
        save(tag,rows)


if __name__=='__main__':
    aggregate()
