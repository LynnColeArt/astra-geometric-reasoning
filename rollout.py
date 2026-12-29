"""Once at prefill only, transplant activations. Then decode with no further hooks."""
import json
from pathlib import Path
import time
import torch
import torch.nn.functional as F
from lg_adapter import Trial,examples,model_for,inputs,guard,NAMES,answers
from corpus import encode,enc
from batches import DELIMITER

STOP = DELIMITER[0]


def generate(trial,selected,mode):
    model = trial.net.model
    tr = trial
    tokens,pos,mask,goal = inputs(tr.cases,tr.task)
    gap = tr.run(selected,mode)
    cache = tr.net.cache
    h = tr.last
    b = len(h)
    done = torch.zeros(b,device='cuda',dtype=torch.bool)
    margin = torch.zeros(b,device='cuda')
    k_mask = mask[:,:,-1:]
    emitted = []
    for step in range(32):
        next_id = F.linear(h,model.wte.weight).argmax(-1)
        emitted.append(next_id)
        x = model.wte(next_id[:,None])+model.wpe(pos[:,-1:]+1+step)
        k_mask = F.pad(k_mask,(0,1),value=True)
        out,cache = model.run(x,k_mask,cache)
        h = out[:,-1]
        scores = F.linear(h,model.wte.weight[answers])
        margin = torch.where((next_id==STOP)&~done,scores[:,1]-scores[:,0],margin)
        done |= next_id==STOP
        if done.all():
            break
    for ids,diff,g in zip(torch.stack(emitted,1).tolist(),margin.tolist(),gap.tolist()):
        if STOP in ids:
            yield ids[:ids.index(STOP)],str(diff>0),g
        else:
            yield ids,None,g


@torch.inference_mode()
def run(name):
    model = model_for(name)
    panels = {k:list(map(tuple,v)) for k,v in json.loads(Path('panels.json').read_text()).items()}
    start = time.monotonic()
    with open(name+'-rollout.jsonl','x') as f:
        for task in ('B','T'):
            cases = examples('depth','BTR')
            own = 'bind' if task=='B' else 'walk'
            other = 'walk' if task=='B' else 'bind'
            tests = [('native',[],'identity'),('replay',panels[own],'identity'),
                     ('swap',panels[own],'swap'),('off',panels[other],'swap'),
                     ('control',panels[own+'_control0'],'swap'),('zero',panels[own],'zero'),
                     ('joint',panels[own]+panels['shared'],'swap')]
            for i in range(0,len(cases),64):
                guard()
                group = cases[i:i+64]
                tr = Trial(model,group,task)
                for tag,selected,mode in tests:
                    out = list(generate(tr,selected,mode))
                    if tag=='native':
                        native = out
                    if tag=='replay':
                        assert out==native
                    for j,(ids,pred,gap) in enumerate(out):
                        ref = group[j]
                        donor = group[j^1]
                        def suffix(case):
                            return sum([encode(' '+word+'.') for word in case['proof'][int(task=='T'):-1]],[])
                        def first(case):
                            target = case[task][1]
                            return ids[:len(target)]==target
                        rec = dict(name=name,task=task,tag=tag,group=ref['group'],variant=ref['variant'],
                                   template=ref['template'],generated=enc.decode(ids),pred=pred,
                                   gold=ref['gold'],donor_gold=donor['gold'],first_gap=gap,
                                   own_first=first(ref),donor_first=first(donor),
                                   own_trace=ids==suffix(ref) and pred is not None,
                                   donor_trace=ids==suffix(donor) and pred is not None)
                        print(json.dumps(rec),file=f)
                f.flush()
            print(name,task,len(cases),time.monotonic()-start,flush=True)


if __name__=='__main__':
    for name in NAMES[::2]:
        run(name)
